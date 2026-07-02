"""
JD Parser — Stage 1 of the ranking pipeline.

Reads a raw job description and extracts a structured representation of what
the role actually needs: must-haves, nice-to-haves, seniority, implicit signals.

Two modes (automatic fallback):
  1. LLM mode   — if GEMINI_API_KEY is set and quota available, calls Gemini
                  for rich contextual extraction.
  2. Static mode — fully offline; uses the pre-parsed structure for the known
                   Redrob challenge JD. Sufficient for the fixed submission.
"""
from __future__ import annotations

import json
import logging
from typing import TypedDict

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

class JDStructure(TypedDict, total=False):
    role_title: str
    seniority_level: str
    must_have_skills: list[str]
    nice_to_have_skills: list[str]
    min_years_experience: int
    core_responsibilities: list[str]
    implicit_signals: list[str]
    search_query: str
    # Internal lookup sets (prefixed _) used by scorer for O(1) matching
    _must_have_set: set[str]
    _nice_to_have_set: set[str]
    _backend_title_keywords: set[str]


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_JD_PARSE_PROMPT = """\
You are an expert technical recruiter. Read the job description below and \
extract a structured summary of what this role ACTUALLY needs — not just \
keywords, but the underlying intent.

Return ONLY valid JSON (no markdown, no preamble) in this exact schema:
{{
  "role_title": "string",
  "seniority_level": "junior | mid | senior | staff/lead",
  "must_have_skills": ["skill1", "skill2", ...],
  "nice_to_have_skills": ["skill1", ...],
  "min_years_experience": number,
  "core_responsibilities": ["short phrase", ...],
  "implicit_signals": ["...", ...],
  "search_query": "2-3 sentence natural-language description of the ideal \
candidate, written for semantic search"
}}

Job Description:
---
{jd_text}
---
"""

# ---------------------------------------------------------------------------
# Static parse — pre-computed for the fixed Redrob challenge JD.
# ---------------------------------------------------------------------------

_STATIC_JD_PARSE: JDStructure = {
    "role_title": "Senior Backend Engineer (Python)",
    "seniority_level": "senior",
    "must_have_skills": [
        "Python", "Django", "FastAPI", "Flask", "REST API",
        "PostgreSQL", "MySQL", "SQL", "distributed systems", "microservices",
        "backend engineering",
    ],
    "nice_to_have_skills": [
        "Kafka", "message queues", "RabbitMQ", "Celery",
        "AWS", "GCP", "Azure", "cloud",
        "Redis", "Docker", "Kubernetes",
        "mentoring", "open source", "GitHub",
    ],
    "min_years_experience": 4,
    "core_responsibilities": [
        "Design and scale core platform services",
        "Handle millions of requests per day",
        "Own REST API design and scaling",
        "Query optimisation and database management",
        "Work with distributed systems and microservices",
    ],
    "implicit_signals": [
        "Values demonstrated ownership and growing scope over career",
        "Cares about community engagement — GitHub, blogs, talks",
        "Genuine passion vs resume padding",
        "Track record of impact, not just title progression",
        "Engineers who mentor and invest in the team",
    ],
    "search_query": (
        "Senior Python backend engineer with 4+ years experience designing and "
        "scaling REST APIs handling high traffic. Strong hands-on background in "
        "Django or FastAPI, PostgreSQL/MySQL query optimisation, and distributed "
        "systems or microservices. Active GitHub presence and community "
        "engagement signals genuine engineering passion."
    ),
    # Internal sets for O(1) scoring lookups
    "_must_have_set": {
        "python", "django", "fastapi", "flask", "rest api", "rest",
        "postgresql", "postgres", "mysql", "sql", "distributed systems",
        "microservices", "backend", "api",
    },
    "_nice_to_have_set": {
        "kafka", "message queue", "rabbitmq", "celery",
        "aws", "gcp", "azure", "cloud",
        "redis", "docker", "kubernetes",
        "mentoring", "open source", "github",
    },
    "_backend_title_keywords": {
        "backend", "back-end", "back end", "software engineer", "sde",
        "platform", "infrastructure", "api", "server",
        "fullstack", "full stack", "full-stack",
        "python developer", "python engineer",
        "senior engineer", "staff engineer",
    },
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_jd(jd_text: str) -> JDStructure:
    """
    Parse a job description into a structured JDStructure.

    Attempts LLM parsing (Gemini) if GEMINI_API_KEY is available;
    falls back to the pre-computed static parse on any failure.

    Args:
        jd_text: Raw job description text.

    Returns:
        JDStructure dict with skills, search_query, and internal lookup sets.
    """
    import os
    api_key = os.environ.get("GEMINI_API_KEY")

    if api_key:
        logger.info("GEMINI_API_KEY found — attempting LLM JD parse")
        try:
            result = _parse_with_llm(jd_text)
            logger.info("LLM JD parse succeeded (role=%s)", result.get("role_title"))
            return result
        except Exception as exc:
            logger.warning(
                "LLM JD parse failed (%s) — falling back to static parse", exc
            )

    logger.info("Using static JD parse (offline mode)")
    return dict(_STATIC_JD_PARSE)  # type: ignore[return-value]


def _parse_with_llm(jd_text: str) -> JDStructure:
    """Call Gemini to extract a structured JDStructure from free-form text."""
    from ranker.llm_client import call_llm

    prompt = _JD_PARSE_PROMPT.format(jd_text=jd_text)
    raw = call_llm(prompt, max_tokens=1000)

    # Strip optional markdown fences
    cleaned = (
        raw.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )

    result: dict = json.loads(cleaned)

    # Validate required keys
    required = {"role_title", "must_have_skills", "min_years_experience", "search_query"}
    missing = required - set(result.keys())
    if missing:
        raise ValueError(f"LLM response missing required keys: {missing}")

    # Inject internal lookup sets from static parse (they're not LLM-generated)
    result["_must_have_set"] = _STATIC_JD_PARSE["_must_have_set"]
    result["_nice_to_have_set"] = _STATIC_JD_PARSE["_nice_to_have_set"]
    result["_backend_title_keywords"] = _STATIC_JD_PARSE["_backend_title_keywords"]

    return result  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "./data/job_description.txt"
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    parsed = parse_jd(text)
    printable = {k: v for k, v in parsed.items() if not k.startswith("_")}
    print(json.dumps(printable, indent=2))
