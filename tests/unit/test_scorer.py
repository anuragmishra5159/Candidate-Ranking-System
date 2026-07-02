"""
Unit tests for the scorer module (ranker/scorer.py).
Focuses on white-box testing of the logic and mathematical scaling.
"""
from __future__ import annotations

import pytest
from ranker.scorer import (
    _clamp,
    _sigmoid,
    _title_seniority_rank,
    _backend_title_score,
    _backend_desc_density,
    score_skill_match,
    score_experience_relevance,
    score_trajectory,
    score_platform,
    score_availability,
    score_candidate,
    ScoreResult
)

def test_helpers():
    # Clamp test
    assert _clamp(1.5) == 1.0
    assert _clamp(-0.5) == 0.0
    assert _clamp(0.5) == 0.5

    # Sigmoid test
    assert 0.0 < _sigmoid(0) < 1.0
    assert _sigmoid(10) > _sigmoid(0)

    # Seniority rank test
    assert _title_seniority_rank("Intern") == 0
    assert _title_seniority_rank("Senior Software Engineer") == 6
    assert _title_seniority_rank("VP of Engineering") == 12
    assert _title_seniority_rank("Unknown Role") == 3  # mid-level default

    # Backend title check
    assert _backend_title_score("Backend Engineer") > 0.0
    assert _backend_title_score("HR Manager") == 0.0

    # Backend description keywords density
    assert _backend_desc_density("Python django postgresql fastAPI microservices AWS") == 1.0
    assert _backend_desc_density("") == 0.0


def test_score_skill_match(strong_backend_candidate, weak_candidate, empty_skills_candidate, jd_struct):
    # Strong candidate
    score, matched = score_skill_match(strong_backend_candidate, jd_struct)
    assert score > 0.5
    assert "Python" in matched
    assert "Django" in matched

    # Weak candidate
    score_w, matched_w = score_skill_match(weak_candidate, jd_struct)
    assert score_w == 0.0
    assert len(matched_w) == 0

    # Empty skills but has backend text in career description
    score_e, matched_e = score_skill_match(empty_skills_candidate, jd_struct)
    assert score_e > 0.0  # Description mining works
    # Carol Empty has no explicit skills listed, so matched should contain mined skills
    assert len(matched_e) > 0
    assert any("mined" in s for s in matched_e)


def test_score_experience_relevance(strong_backend_candidate, weak_candidate, jd_struct):
    score_s = score_experience_relevance(strong_backend_candidate, jd_struct)
    score_w = score_experience_relevance(weak_candidate, jd_struct)
    assert score_s > score_w


def test_score_trajectory(strong_backend_candidate, weak_candidate, minimal_candidate):
    score_s, flags_s = score_trajectory(strong_backend_candidate)
    assert score_s > 0.4
    assert len(flags_s) == 0 or "No career history" not in flags_s

    # Bob Weak only has 1 job of 24 months, average tenure is good but no progression data
    score_w, flags_w = score_trajectory(weak_candidate)
    assert score_w > 0.0

    # Minimal candidate
    score_m, flags_m = score_trajectory(minimal_candidate)
    assert score_m == 0.30
    assert "No career history provided" in flags_m


def test_score_platform(strong_backend_candidate, weak_candidate, jd_struct):
    score_s = score_platform(strong_backend_candidate, jd_struct)
    score_w = score_platform(weak_candidate, jd_struct)
    assert score_s > score_w
    # Strong candidate has GitHub score 72
    assert score_s > 0.4


def test_score_availability(strong_backend_candidate, weak_candidate):
    score_s = score_availability(strong_backend_candidate)
    score_w = score_availability(weak_candidate)
    assert score_s > score_w


def test_score_candidate(strong_backend_candidate, weak_candidate, jd_struct):
    res_s = score_candidate(strong_backend_candidate, jd_struct)
    assert isinstance(res_s, ScoreResult)
    assert res_s.composite_score > 0.4
    assert "Alice Strong" in res_s.name

    res_w = score_candidate(weak_candidate, jd_struct)
    # Penalized because QA Engineer is non-backend
    assert res_w.composite_score < 0.2
    assert any("Non-backend current title" in f for f in res_w.flags)
