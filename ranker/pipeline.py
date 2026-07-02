"""
Main ranking pipeline — orchestrates all three stages end-to-end.

Stages:
  1. JD Parsing      : extract structured role requirements
  2. Multi-signal scoring : score all 100K candidates (streaming JSONL)
  3. Semantic re-rank: embed top-K shortlist and blend with composite score

Design:
  - JSONL streaming — constant memory regardless of dataset size
  - Structured logging with per-stage timing
  - Returns typed PipelineResult for downstream use / testing
  - Outputs ranked_candidates_full.json + ranked_output.csv
"""
from __future__ import annotations

import csv
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Iterator

import numpy as np

from ranker.config import PipelineConfig
from ranker.embed_filter import embed_candidates, embed_query
from ranker.jd_parser import JDStructure, parse_jd
from ranker.scorer import ScoreResult, score_candidate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Structured result of a pipeline run."""
    ranked: list[dict]                   # top_k_final entries (serialisable dicts)
    jd_parsed: dict                      # JD structure (minus internal sets)
    total_candidates_scored: int = 0
    runtime_seconds: float = 0.0
    config: PipelineConfig = field(default_factory=PipelineConfig)


# ---------------------------------------------------------------------------
# Streaming JSONL reader
# ---------------------------------------------------------------------------

def _stream_jsonl(path: str, max_records: int | None = None) -> Generator[dict, None, None]:
    """
    Lazily yield parsed records from a JSONL file.

    Args:
        path:        Path to .jsonl file.
        max_records: If set, stop after this many records.

    Yields:
        Parsed dict per non-empty line.

    Raises:
        FileNotFoundError: If path does not exist.
        json.JSONDecodeError: On malformed line (logged and skipped).
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Candidates file not found: {path}")

    count = 0
    with open(path_obj, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed JSON on line %d: %s", lineno, exc)
                continue
            count += 1
            if max_records is not None and count >= max_records:
                break


def _count_lines(path: str) -> int:
    """Count non-empty lines in a file (fast, no JSON parsing)."""
    count = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


# ---------------------------------------------------------------------------
# Progress bar helper
# ---------------------------------------------------------------------------

def _progress_iter(iterable: Iterator, total: int | None, desc: str):
    """Wrap an iterator with tqdm if available, otherwise return as-is."""
    try:
        from tqdm import tqdm
        return tqdm(iterable, total=total, desc=desc, unit="cand", leave=True)
    except ImportError:
        logger.info("%s (install tqdm for progress bar)…", desc)
        return iterable


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

def _write_submission_csv(ranked: list[dict], csv_path: Path) -> None:
    """Write the submission CSV in the required format."""
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for i, r in enumerate(ranked, start=1):
            writer.writerow([
                r["candidate_id"],
                i,
                r.get("final_score", r.get("composite_score", 0.0)),
                r.get("reasoning", ""),
            ])
    logger.info("Submission CSV written: %s", csv_path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(cfg: PipelineConfig | None = None) -> PipelineResult:
    """
    Run the full candidate ranking pipeline.

    Args:
        cfg: PipelineConfig instance. If None, reads from environment / defaults.

    Returns:
        PipelineResult with ranked candidates and metadata.
    """
    if cfg is None:
        cfg = PipelineConfig()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    # Suppress noisy third-party loggers
    for noisy in ("sentence_transformers", "transformers", "torch"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    t_start = time.perf_counter()
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Stage 1: Parse JD ────────────────────────────────────────────────────
    logger.info("=== Stage 1: Parsing job description ===")
    jd_text = Path(cfg.jd_path).read_text(encoding="utf-8")
    jd_struct: JDStructure = parse_jd(jd_text)
    logger.info(
        "JD parsed: role='%s' (%s), min_years=%s",
        jd_struct.get("role_title"),
        jd_struct.get("seniority_level"),
        jd_struct.get("min_years_experience"),
    )

    saveable_jd = {k: v for k, v in jd_struct.items() if not k.startswith("_")}
    (output_dir / "jd_parsed.json").write_text(
        json.dumps(saveable_jd, indent=2), encoding="utf-8"
    )

    # ── Stage 2: Multi-signal scoring ────────────────────────────────────────
    logger.info("=== Stage 2: Scoring candidates (streaming) ===")

    if cfg.sample:
        total = cfg.sample
        logger.info("Sample mode: processing first %d candidates", total)
    else:
        logger.info("Counting candidates in %s…", cfg.candidates_path)
        total = _count_lines(cfg.candidates_path)
        logger.info("Total candidates: %d", total)

    import heapq

    scored_heap = []
    scored_count = 0
    stream = _stream_jsonl(cfg.candidates_path, max_records=cfg.sample)
    weights = cfg.weights

    for candidate in _progress_iter(stream, total=total, desc="Scoring"):
        result: ScoreResult = score_candidate(
            candidate,
            jd_struct,
            weights=weights,
            non_backend_penalty=cfg.non_backend_title_penalty,
        )
        res_dict = result.to_dict()
        scored_count += 1

        # Keep only the top embed_top_k candidates in a min-heap
        item = (res_dict["composite_score"], res_dict["candidate_id"], res_dict, candidate)
        if len(scored_heap) < cfg.embed_top_k:
            heapq.heappush(scored_heap, item)
        else:
            if res_dict["composite_score"] > scored_heap[0][0]:
                heapq.heappushpop(scored_heap, item)

    logger.info("Scored %d candidates", scored_count)

    # Sort the heap items descending by composite score
    pre_shortlist_items = sorted(scored_heap, key=lambda x: x[0], reverse=True)
    pre_shortlist = [x[2] for x in pre_shortlist_items]
    ordered_originals = [x[3] for x in pre_shortlist_items]

    # ── Stage 3: Semantic re-rank ─────────────────────────────────────────────
    logger.info("=== Stage 3: Semantic re-ranking top %d ===", len(pre_shortlist))

    search_query = jd_struct.get("search_query", "")
    logger.info("Encoding %d candidates…", len(ordered_originals))
    cand_embs = embed_candidates(ordered_originals, batch_size=cfg.batch_size)
    q_emb = embed_query(search_query)
    sem_scores = np.dot(cand_embs, q_emb.T).flatten()

    alpha = cfg.semantic_alpha
    for r, sem in zip(pre_shortlist, sem_scores):
        r["semantic_score"] = round(float(sem), 4)
        r["final_score"] = round(
            alpha * r["composite_score"] + (1.0 - alpha) * r["semantic_score"], 4
        )

    pre_shortlist.sort(key=lambda r: (-r["final_score"], r["candidate_id"]))
    final = pre_shortlist[: cfg.top_k_final]
    logger.info("Final ranked shortlist: %d candidates", len(final))

    # ── Write outputs ─────────────────────────────────────────────────────────
    (output_dir / "ranked_candidates_full.json").write_text(
        json.dumps(final, indent=2), encoding="utf-8"
    )
    csv_path = output_dir / "ranked_output.csv"
    _write_submission_csv(final, csv_path)

    t_end = time.perf_counter()
    runtime = t_end - t_start
    logger.info("Pipeline complete in %.1f s", runtime)

    # ── Console summary ───────────────────────────────────────────────────────
    _print_top10(final)

    return PipelineResult(
        ranked=final,
        jd_parsed=saveable_jd,
        total_candidates_scored=scored_count,
        runtime_seconds=runtime,
        config=cfg,
    )


def _print_top10(final: list[dict]) -> None:
    """Print a readable top-10 summary to stdout."""
    # Ensure stdout is UTF-8 safe
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print("\n=== TOP 10 CANDIDATES ===========================================")
    for i, r in enumerate(final[:10], start=1):
        print(
            f"  {i:2d}. [{r['candidate_id']}] {r.get('name', '?'):<28} "
            f"final={r.get('final_score', 0):.4f}  "
            f"skill={r['scores']['skill_match']:.3f}  "
            f"exp={r['scores']['experience_relevance']:.3f}"
        )
        print(f"      {r.get('reasoning', '')[:100]}")
    print("=================================================================\n")
