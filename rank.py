#!/usr/bin/env python3
"""
rank.py — CLI entry point for the india-runs candidate ranking system.

Usage:
    python rank.py [options]

Examples:
    # Full run (produces submission.csv):
    python rank.py

    # Custom paths:
    python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

    # Quick smoke test on first 1000 candidates:
    python rank.py --sample 1000 --out ./submission_test.csv

    # Adjust shortlist sizes:
    python rank.py --embed-top-k 1000 --top-k 100
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

# Ensure ranker package is importable when run from project root
sys.path.insert(0, str(Path(__file__).parent))

from ranker.config import PipelineConfig
from ranker.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="India Runs — Candidate Ranking System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--candidates",
        default="./data/candidates.jsonl",
        metavar="PATH",
        help="Path to candidates JSONL file (default: ./data/candidates.jsonl)",
    )
    p.add_argument(
        "--jd",
        default="./data/job_description.txt",
        metavar="PATH",
        help="Path to job description text file (default: ./data/job_description.txt)",
    )
    p.add_argument(
        "--out",
        default="./submission.csv",
        metavar="PATH",
        help="Output submission CSV path (default: ./submission.csv)",
    )
    p.add_argument(
        "--output-dir",
        default="./output",
        metavar="DIR",
        help="Directory for full JSON output and parsed JD (default: ./output)",
    )
    p.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N candidates (fast testing mode)",
    )
    p.add_argument(
        "--embed-top-k",
        type=int,
        default=500,
        metavar="N",
        help="Candidates passed to semantic re-ranking stage (default: 500)",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=100,
        metavar="N",
        help="Final shortlist size (default: 100)",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # Build config — raises FileNotFoundError fast if paths don't exist
    try:
        cfg = PipelineConfig(
            jd_path=args.jd,
            candidates_path=args.candidates,
            output_dir=args.output_dir,
            embed_top_k=args.embed_top_k,
            top_k_final=args.top_k,
            sample=args.sample,
            log_level=args.log_level,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] Configuration error: {exc}", file=sys.stderr)
        return 1

    # Run the full pipeline
    try:
        result = run_pipeline(cfg)
    except Exception as exc:
        logging.getLogger(__name__).exception("Pipeline failed")
        print(f"[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        return 1

    # Copy ranked_output.csv to the requested --out path
    src_csv = Path(cfg.output_dir) / "ranked_output.csv"
    dst_csv = Path(args.out)
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_csv, dst_csv)

    print(f"\nSubmission written to : {dst_csv.resolve()}")
    print(f"Full JSON output      : {Path(cfg.output_dir).resolve()}/ranked_candidates_full.json")
    print(f"Candidates scored     : {result.total_candidates_scored:,}")
    print(f"Runtime               : {result.runtime_seconds:.1f} s")
    print(f"\nValidate with: python data/validate_submission.py {dst_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
