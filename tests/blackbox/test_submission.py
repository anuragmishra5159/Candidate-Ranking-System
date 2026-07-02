"""
Blackbox verification tests for submission.csv.
Validates formatting, output constraints, column structure, ranking continuity,
and basic integrity checks on the generated submission.csv file.
"""
from __future__ import annotations

import csv
from pathlib import Path
import pytest


def test_submission_csv_structure():
    csv_path = Path("submission.csv")
    if not csv_path.exists():
        pytest.skip("submission.csv has not been generated yet. Run rank.py first.")

    with open(csv_path, encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)

        # 1. Check header columns match the Redrob submission spec
        assert header == ["candidate_id", "rank", "score", "reasoning"]

        rows = list(reader)

        # 2. Check total ranked candidates
        # Redrob submission spec typically requires top 100
        assert len(rows) == 100, f"Expected exactly 100 candidates in shortlist, got {len(rows)}"

        # 3. Check integrity of values in rows
        candidate_ids = set()
        last_rank = 0
        last_score = float("inf")

        for idx, row in enumerate(rows, start=1):
            assert len(row) == 4, f"Row {idx} does not have exactly 4 columns: {row}"
            cid, rank_str, score_str, reasoning = row

            # Verify candidate ID format
            assert cid.startswith("CAND_"), f"Invalid candidate ID: {cid}"
            candidate_ids.add(cid)

            # Verify rank is sequential and correct
            rank = int(rank_str)
            assert rank == idx, f"Rank mismatch at row {idx}: expected {idx}, got {rank}"
            assert rank == last_rank + 1, "Ranks must be strictly sequential"
            last_rank = rank

            # Verify score is descending
            score = float(score_str)
            assert 0.0 <= score <= 1.0, f"Score out of bounds [0.0, 1.0]: {score}"
            assert score <= last_score, f"Scores are not sorted in descending order: {score} > {last_score} at rank {rank}"
            last_score = score

            # Verify reasoning is non-empty and has text
            assert len(reasoning.strip()) > 10, f"Reasoning should be descriptive, got: '{reasoning}'"

        # 4. Check uniqueness of candidates (no duplicates)
        assert len(candidate_ids) == len(rows), "Duplicate candidate IDs found in ranked shortlist"
