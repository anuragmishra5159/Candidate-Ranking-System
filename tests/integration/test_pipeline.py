"""
Integration tests for the ranking pipeline.
Executes the pipeline end-to-end on a mock subset of candidates.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest
from ranker.config import PipelineConfig
from ranker.pipeline import run_pipeline


def test_pipeline_integration(tmp_path, sample_candidates):
    # Setup mock files in temporary directory
    candidates_file = tmp_path / "candidates.jsonl"
    with open(candidates_file, "w", encoding="utf-8") as fh:
        for cand in sample_candidates:
            fh.write(json.dumps(cand) + "\n")

    jd_file = tmp_path / "jd.txt"
    jd_file.write_text("Senior Python Backend Engineer. 4 years exp. Django or FastAPI.", encoding="utf-8")

    output_dir = tmp_path / "output"

    # Configure pipeline with tmp paths
    # Set embed_top_k to 3 so it only re-ranks the top 3 candidates by composite score
    cfg = PipelineConfig(
        jd_path=str(jd_file),
        candidates_path=str(candidates_file),
        output_dir=str(output_dir),
        embed_top_k=3,
        top_k_final=2,
        log_level="DEBUG"
    )

    # Run the pipeline
    result = run_pipeline(cfg)

    # Check results
    assert result.total_candidates_scored == len(sample_candidates)
    assert len(result.ranked) == 2  # top_k_final was 2

    # Verify generated output files
    assert (output_dir / "jd_parsed.json").exists()
    assert (output_dir / "ranked_candidates_full.json").exists()
    assert (output_dir / "ranked_output.csv").exists()

    # Load outputs and verify structure
    with open(output_dir / "ranked_candidates_full.json", encoding="utf-8") as fh:
        ranked_data = json.load(fh)
    assert len(ranked_data) == 2
    assert "candidate_id" in ranked_data[0]
    assert "composite_score" in ranked_data[0]
    assert "final_score" in ranked_data[0]
    assert "semantic_score" in ranked_data[0]
