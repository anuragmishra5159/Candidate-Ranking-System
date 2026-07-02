"""
Shared pytest fixtures for the india-runs-ranker test suite.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

# Ensure the project root is on sys.path so 'ranker' is importable
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Minimal candidate fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def strong_backend_candidate() -> dict:
    """A well-qualified senior Python backend engineer."""
    return {
        "candidate_id": "TEST_001",
        "profile": {
            "anonymized_name": "Alice Strong",
            "current_title": "Senior Software Engineer",
            "current_company": "Flipkart",
            "years_of_experience": 7.0,
            "headline": "Python backend specialist",
            "summary": "Building scalable REST APIs with Django and FastAPI.",
        },
        "skills": [
            {"name": "Python", "proficiency": "expert", "duration_months": 60},
            {"name": "Django", "proficiency": "advanced", "duration_months": 48},
            {"name": "FastAPI", "proficiency": "advanced", "duration_months": 24},
            {"name": "PostgreSQL", "proficiency": "advanced", "duration_months": 36},
            {"name": "REST APIs", "proficiency": "expert", "duration_months": 60},
            {"name": "Microservices", "proficiency": "intermediate", "duration_months": 18},
            {"name": "Docker", "proficiency": "intermediate", "duration_months": 12},
        ],
        "career_history": [
            {
                "title": "Senior Software Engineer",
                "company": "Flipkart",
                "start_date": "2021-01-01",
                "duration_months": 36,
                "description": (
                    "Built Python/Django REST APIs handling 10M requests/day. "
                    "Optimised PostgreSQL queries reducing p99 latency by 40%."
                ),
            },
            {
                "title": "Software Engineer",
                "company": "Swiggy",
                "start_date": "2018-01-01",
                "duration_months": 36,
                "description": "Developed backend microservices using Python and FastAPI.",
            },
        ],
        "education": [
            {
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "institution": "IIT Delhi",
            }
        ],
        "redrob_signals": {
            "github_activity_score": 72,
            "open_to_work_flag": True,
            "notice_period_days": 30,
            "interview_completion_rate": 0.9,
            "offer_acceptance_rate": 0.8,
            "recruiter_response_rate": 0.85,
            "endorsements_received": 25,
            "saved_by_recruiters_30d": 8,
            "skill_assessment_scores": {"Python": 85, "Django": 78},
        },
    }


@pytest.fixture
def weak_candidate() -> dict:
    """A candidate with no relevant backend skills."""
    return {
        "candidate_id": "TEST_002",
        "profile": {
            "anonymized_name": "Bob Weak",
            "current_title": "QA Engineer",
            "current_company": "Acme Corp",
            "years_of_experience": 2.0,
        },
        "skills": [
            {"name": "Selenium", "proficiency": "intermediate", "duration_months": 18},
            {"name": "JIRA", "proficiency": "advanced", "duration_months": 24},
        ],
        "career_history": [
            {
                "title": "QA Engineer",
                "company": "Acme Corp",
                "start_date": "2022-01-01",
                "duration_months": 24,
                "description": "Manual and automated testing using Selenium.",
            }
        ],
        "education": [],
        "redrob_signals": {
            "github_activity_score": -1,
            "open_to_work_flag": False,
            "notice_period_days": 90,
            "interview_completion_rate": 0.4,
            "offer_acceptance_rate": -1,
            "recruiter_response_rate": 0.3,
            "endorsements_received": 2,
            "saved_by_recruiters_30d": 0,
            "skill_assessment_scores": {},
        },
    }


@pytest.fixture
def empty_skills_candidate() -> dict:
    """Candidate with empty skills list but backend content in description."""
    return {
        "candidate_id": "TEST_003",
        "profile": {
            "anonymized_name": "Carol Empty",
            "current_title": "Software Engineer",
            "current_company": "Startup",
            "years_of_experience": 5.0,
        },
        "skills": [],
        "career_history": [
            {
                "title": "Software Engineer",
                "company": "Startup",
                "start_date": "2020-01-01",
                "duration_months": 48,
                "description": "Built Python/FastAPI backend services with PostgreSQL.",
            }
        ],
        "education": [],
        "redrob_signals": {
            "github_activity_score": 45,
            "open_to_work_flag": True,
            "notice_period_days": 30,
            "interview_completion_rate": 0.7,
            "offer_acceptance_rate": 0.6,
            "recruiter_response_rate": 0.7,
            "endorsements_received": 10,
            "saved_by_recruiters_30d": 3,
            "skill_assessment_scores": {},
        },
    }


@pytest.fixture
def minimal_candidate() -> dict:
    """Absolute minimum — all fields empty/None."""
    return {
        "candidate_id": "TEST_004",
        "profile": {},
        "skills": [],
        "career_history": [],
        "education": [],
        "redrob_signals": {},
    }


@pytest.fixture
def jd_struct() -> dict:
    """The static JD structure used as ground truth."""
    from ranker.jd_parser import _STATIC_JD_PARSE
    return dict(_STATIC_JD_PARSE)


@pytest.fixture
def sample_candidates(strong_backend_candidate, weak_candidate,
                      empty_skills_candidate, minimal_candidate) -> list[dict]:
    return [
        strong_backend_candidate,
        weak_candidate,
        empty_skills_candidate,
        minimal_candidate,
    ]
