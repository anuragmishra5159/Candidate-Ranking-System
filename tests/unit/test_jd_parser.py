"""
Unit tests for the jd_parser module (ranker/jd_parser.py).
Focuses on verifying static parsing and LLM fallback logic.
"""
from __future__ import annotations

import os
from unittest.mock import patch
import pytest
from ranker.jd_parser import parse_jd

def test_static_parse():
    # When GEMINI_API_KEY is not set, it should fall back to static parse
    with patch.dict(os.environ, {}, clear=True):
        res = parse_jd("Some random JD text")
        assert res["role_title"] == "Senior Backend Engineer (Python)"
        assert res["min_years_experience"] == 4
        assert "python" in res["_must_have_set"]

@patch("ranker.llm_client.call_llm")
def test_llm_parse_success(mock_call_llm):
    # Mock LLM returning a valid JSON string
    mock_json = """
    {
      "role_title": "Custom Role Title",
      "seniority_level": "senior",
      "must_have_skills": ["Python", "CustomSkill"],
      "nice_to_have_skills": ["Git"],
      "min_years_experience": 5,
      "core_responsibilities": ["Build stuff"],
      "implicit_signals": ["Mentors"],
      "search_query": "Ideal candidate query"
    }
    """
    mock_call_llm.return_value = mock_json

    with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_key"}):
        res = parse_jd("Some raw JD text")
        assert res["role_title"] == "Custom Role Title"
        assert res["min_years_experience"] == 5
        # It should inject the default sets
        assert "python" in res["_must_have_set"]
        assert "kafka" in res["_nice_to_have_set"]

@patch("ranker.llm_client.call_llm")
def test_llm_parse_failure_fallback(mock_call_llm):
    # Mock LLM failing or returning invalid JSON
    mock_call_llm.side_effect = Exception("API error")

    with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_key"}):
        res = parse_jd("Some raw JD text")
        # Should gracefully fall back to static parse
        assert res["role_title"] == "Senior Backend Engineer (Python)"
        assert res["min_years_experience"] == 4
