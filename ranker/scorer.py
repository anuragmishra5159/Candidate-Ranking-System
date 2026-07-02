"""
Multi-Signal Rule-Based Scorer — Stage 2 of the ranking pipeline.

Scores each candidate across five sub-dimensions using only structured data
from the Redrob schema. No LLM calls — runs across 100 K candidates in minutes.

Scoring dimensions (configurable weights, default):
  skill_match           0.40  depth + relevance of demonstrated skills
  experience_relevance  0.30  years + career history title/description fit
  trajectory_signal     0.15  career progression, growing scope vs stagnation
  platform_signal       0.10  GitHub activity, skill assessments
  availability_signal   0.05  open-to-work, notice period, reliability

Design:
  - Pure functions — no global state; easy to unit-test in isolation
  - Typed dataclass return (ScoreResult) — no bare dicts
  - Structured logging (DEBUG level) — zero production noise
  - Explicit handling of None / missing fields throughout
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Skill relevance tables — tuned for Senior Backend Engineer (Python)
# ---------------------------------------------------------------------------

_MUST_HAVE_SKILLS: dict[str, float] = {
    "python": 1.00,
    "django": 0.95,
    "fastapi": 0.95,
    "flask": 0.75,
    "rest api": 0.90,
    "rest apis": 0.90,
    "rest": 0.80,
    "postgresql": 0.90,
    "postgres": 0.90,
    "mysql": 0.85,
    "sql": 0.75,
    "distributed systems": 0.90,
    "microservices": 0.90,
    "backend": 0.70,
    "api design": 0.85,
    "sqlalchemy": 0.80,
    "celery": 0.70,
    "redis": 0.70,
    "docker": 0.65,
    "linux": 0.60,
    "git": 0.55,
}

_NICE_TO_HAVE_SKILLS: dict[str, float] = {
    "kafka": 0.80,
    "rabbitmq": 0.70,
    "aws": 0.75,
    "gcp": 0.70,
    "azure": 0.65,
    "cloud": 0.60,
    "kubernetes": 0.65,
    "mentoring": 0.60,
    "open source": 0.55,
    "github": 0.55,
    "grpc": 0.70,
    "graphql": 0.60,
    "elasticsearch": 0.60,
    "mongodb": 0.55,
    "terraform": 0.55,
    "ci/cd": 0.55,
    "jenkins": 0.50,
    "airflow": 0.60,
    "spark": 0.55,
}

_PROFICIENCY_WEIGHT: dict[str, float] = {
    "expert": 1.00,
    "advanced": 0.85,
    "intermediate": 0.65,
    "beginner": 0.35,
    "": 0.50,
}

_MAX_MUST_HAVE = sum(_MUST_HAVE_SKILLS.values())
_MAX_NICE_HAVE = sum(_NICE_TO_HAVE_SKILLS.values())

# Seniority rank — higher index = more senior
_SENIORITY_PATTERNS: list[str] = [
    r"\bintern\b", r"\bjunior\b", r"\bjr\b",
    r"\bassociate\b",
    r"\bmid\b", r"\bii\b",
    r"\bsenior\b", r"\bsr\b",
    r"\blead\b", r"\bstaff\b", r"\bprincipal\b",
    r"\bdirector\b", r"\bvp\b", r"\bhead\b",
]

# Backend-adjacent title keywords (presence → positive)
_BACKEND_TITLE_KWS: frozenset[str] = frozenset({
    "backend", "back-end", "back end", "software engineer", "sde", "platform",
    "infrastructure", "api", "fullstack", "full stack", "full-stack",
    "python", "engineer", "developer", "architect", "devops", "site reliability",
    "sre", "cloud engineer",
})

# Non-backend current titles → score penalised by config.non_backend_title_penalty
_NON_BACKEND_TITLE_KWS: frozenset[str] = frozenset({
    "qa engineer", "quality assurance", "tester", "test engineer",
    "mobile developer", "ios developer", "android developer", "mobile engineer",
    "frontend", "front-end", "front end", "ui developer", "ux engineer",
    "graphic designer", "visual designer",
    "data scientist", "data analyst", "business analyst",
    "hr manager", "marketing manager", "sales", "operations manager",
    "accountant", "content writer", "customer support",
})

# Backend description keywords (presence in role description → positive)
_BACKEND_DESC_KWS: frozenset[str] = frozenset({
    "python", "django", "fastapi", "flask", "rest", "api", "postgres", "mysql",
    "sql", "microservice", "distributed", "scalab", "kafka", "redis", "docker",
    "kubernetes", "aws", "gcp", "backend", "server", "database", "endpoint",
    "latency", "throughput", "service", "pipeline", "queue", "async",
})


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class ScoreResult:
    """Typed result from score_candidate()."""
    candidate_id: str
    name: str
    skill_score: float
    experience_score: float
    trajectory_score: float
    platform_score: float
    availability_score: float
    composite_score: float
    matched_skills: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    reasoning: str = ""

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "name": self.name,
            "scores": {
                "skill_match": self.skill_score,
                "experience_relevance": self.experience_score,
                "trajectory_signal": self.trajectory_score,
                "platform_signal": self.platform_score,
                "availability_signal": self.availability_score,
            },
            "composite_score": self.composite_score,
            "matched_skills": self.matched_skills,
            "flags": self.flags,
            "reasoning": self.reasoning,
        }


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def _sigmoid(x: float, scale: float = 0.4) -> float:
    return 1.0 / (1.0 + math.exp(-x * scale))


def _title_seniority_rank(title: str) -> int:
    """Return a seniority rank (0 = intern, 11 = VP/Head) for a job title."""
    title_lower = title.lower()
    rank = -1
    for i, pattern in enumerate(_SENIORITY_PATTERNS):
        if re.search(pattern, title_lower):
            rank = max(rank, i)
    if rank == -1:
        rank = 3  # default = mid-level
    return rank


def _backend_title_score(title: str) -> float:
    """How backend-relevant is this job title? Returns 0-1."""
    title_lower = title.lower()
    hits = sum(1 for kw in _BACKEND_TITLE_KWS if kw in title_lower)
    return _clamp(hits * 0.4)


def _backend_desc_density(description: str) -> float:
    """Fraction of key backend terms present in a role description (0-1)."""
    if not description:
        return 0.0
    desc_lower = description.lower()
    hits = sum(1 for kw in _BACKEND_DESC_KWS if kw in desc_lower)
    return _clamp(hits / 6.0)  # 6+ hits → full score


# ---------------------------------------------------------------------------
# Sub-dimension scorers (pure functions)
# ---------------------------------------------------------------------------

def score_skill_match(
    candidate: dict,
    jd_struct: dict,
) -> tuple[float, list[str]]:
    """
    Score how well the candidate's demonstrated skills match the JD.

    Algorithm:
      1. Primary: explicit skills list — weighted by proficiency + duration
      2. Fallback: keyword mining from most-recent 2 career descriptions
         (lower weight — no proficiency signal)

    Returns:
        (score in [0, 1], list of matched skill names from explicit list)
    """
    skills: list[dict] = candidate.get("skills", []) or []
    must_total = 0.0
    nice_total = 0.0
    matched: list[str] = []
    matched_lower: set[str] = set()

    # ── Primary: explicit skills list ────────────────────────────────────────
    for skill in skills:
        name_raw = skill.get("name") or ""
        name = name_raw.lower().strip()
        if not name:
            continue

        prof = (skill.get("proficiency") or "").lower()
        duration = skill.get("duration_months") or 0

        duration_mult = _clamp(duration / 24.0) if duration > 0 else 0.5
        prof_mult = _PROFICIENCY_WEIGHT.get(prof, 0.5)
        quality = prof_mult * (0.5 + 0.5 * duration_mult)

        # Must-have: exact then substring
        if name in _MUST_HAVE_SKILLS:
            must_total += _MUST_HAVE_SKILLS[name] * quality
            matched.append(name_raw)
            matched_lower.add(name)
        else:
            for key, base_w in _MUST_HAVE_SKILLS.items():
                if key in name or name in key:
                    must_total += base_w * quality * 0.85
                    matched.append(name_raw)
                    matched_lower.add(name)
                    break

        # Nice-to-have
        if name in _NICE_TO_HAVE_SKILLS:
            nice_total += _NICE_TO_HAVE_SKILLS[name] * quality
        else:
            for key, base_w in _NICE_TO_HAVE_SKILLS.items():
                if key in name or name in key:
                    nice_total += base_w * quality * 0.85
                    break

    # ── Fallback: mine keywords from recent career descriptions ───────────────
    desc_quality = 0.35  # flat quality; no proficiency signal
    recent_jobs: list[dict] = (candidate.get("career_history", []) or [])[:2]
    full_desc = " ".join(
        (job.get("description") or "") for job in recent_jobs
    ).lower()

    if full_desc:
        for key, base_w in _MUST_HAVE_SKILLS.items():
            if key in full_desc and key not in matched_lower:
                must_total += base_w * desc_quality * 0.70
                matched.append(f"{key.title()} (mined)")
                matched_lower.add(key)
        for key, base_w in _NICE_TO_HAVE_SKILLS.items():
            if key in full_desc:
                nice_total += base_w * desc_quality * 0.70

    if must_total == 0.0 and nice_total == 0.0:
        return 0.0, []

    must_score = _clamp(must_total / (_MAX_MUST_HAVE * 0.40))
    nice_score = _clamp(nice_total / (_MAX_NICE_HAVE * 0.35))
    final = 0.75 * must_score + 0.25 * nice_score
    return round(final, 4), matched[:8]


def score_experience_relevance(candidate: dict, jd_struct: dict) -> float:
    """
    Score experience relevance: years of experience + career history fit.

    Combines a sigmoid-scaled years score with a recency-weighted
    average of per-role relevance (title + description).
    """
    profile: dict = candidate.get("profile", {}) or {}
    years: float = profile.get("years_of_experience") or 0.0
    min_years: int = jd_struct.get("min_years_experience", 4)

    years_score = _sigmoid(years - min_years)

    career: list[dict] = candidate.get("career_history", []) or []
    if not career:
        return round(0.4 * years_score, 4)

    history_scores: list[tuple[float, float]] = []
    for i, job in enumerate(career):
        title = job.get("title") or ""
        desc = job.get("description") or ""
        title_sc = _backend_title_score(title)
        desc_sc = _backend_desc_density(desc)
        role_sc = 0.4 * title_sc + 0.6 * desc_sc
        weight = 1.0 / (1.0 + i * 0.5)  # recency decay
        history_scores.append((role_sc, weight))

    total_w = sum(w for _, w in history_scores)
    history_avg = (
        sum(s * w for s, w in history_scores) / total_w if total_w > 0 else 0.0
    )

    final = 0.45 * years_score + 0.55 * history_avg
    return round(_clamp(final), 4)


def score_trajectory(candidate: dict) -> tuple[float, list[str]]:
    """
    Score career trajectory: growth in scope and seniority over time.

    Penalises: lateral moves (no seniority growth), job-hopping (<12 m avg
    tenure), and declining backend depth.

    Returns:
        (score in [0, 1], list of warning flags)
    """
    career: list[dict] = candidate.get("career_history", []) or []
    flags: list[str] = []

    if not career:
        return 0.30, ["No career history provided"]

    # Chronological sort (oldest first)
    def _parse_date(d: Optional[str]) -> str:
        return d or "0000-00-00"

    sorted_career = sorted(career, key=lambda j: _parse_date(j.get("start_date")))

    # ── Seniority trend ───────────────────────────────────────────────────────
    seniority_ranks = [_title_seniority_rank(j.get("title", "")) for j in sorted_career]
    if len(seniority_ranks) >= 2:
        growth = sum(
            1 for a, b in zip(seniority_ranks, seniority_ranks[1:]) if b > a
        )
        lateral = sum(
            1 for a, b in zip(seniority_ranks, seniority_ranks[1:]) if b == a
        )
        transitions = len(seniority_ranks) - 1
        progression_ratio = growth / transitions
        if lateral == transitions:
            flags.append("All lateral — no title progression detected")
    else:
        progression_ratio = 0.5

    # ── Job-hopping penalty ───────────────────────────────────────────────────
    durations = [(j.get("duration_months") or 0) for j in sorted_career]
    avg_tenure = sum(durations) / len(durations) if durations else 0.0
    if avg_tenure < 12:
        hop_penalty = 0.40
        flags.append(f"Average tenure {avg_tenure:.0f}m — possible job hopper")
    elif avg_tenure < 18:
        hop_penalty = 0.20
    else:
        hop_penalty = 0.0

    # ── Backend depth trend ───────────────────────────────────────────────────
    desc_scores = [_backend_desc_density(j.get("description", "")) for j in sorted_career]
    if len(desc_scores) >= 2:
        mid = len(desc_scores) // 2
        later_avg = sum(desc_scores[mid:]) / max(1, len(desc_scores) - mid)
        earlier_avg = sum(desc_scores[:mid]) / max(1, mid)
        depth_trend_raw = _clamp(later_avg - earlier_avg, lo=-0.5, hi=0.5)
        depth_trend = (depth_trend_raw + 0.5) / 1.0  # normalise to [0,1]
    else:
        depth_trend = 0.50

    # ── Absolute seniority level ──────────────────────────────────────────────
    max_rank = len(_SENIORITY_PATTERNS) - 1
    seniority_abs = seniority_ranks[-1] / max_rank if max_rank > 0 else 0.0

    raw = (
        0.35 * progression_ratio
        + 0.25 * depth_trend
        + 0.25 * seniority_abs
        + 0.15 * _clamp((avg_tenure - 6.0) / 30.0)
    ) * (1.0 - hop_penalty)

    return round(_clamp(raw), 4), flags


def score_platform(candidate: dict, jd_struct: dict) -> float:
    """
    Score platform and community engagement signals.

    Signals: GitHub activity, Redrob skill assessments on relevant skills,
    endorsements, recruiter interest.
    """
    signals: dict = candidate.get("redrob_signals", {}) or {}
    must_have_set: set = jd_struct.get("_must_have_set", set())
    nice_have_set: set = jd_struct.get("_nice_to_have_set", set())

    # GitHub
    github_raw = signals.get("github_activity_score", -1)
    if not isinstance(github_raw, (int, float)) or github_raw < 0:
        github_score = 0.0
    else:
        github_score = _clamp(github_raw / 80.0)

    # Skill assessments on relevant skills
    assessments: dict = signals.get("skill_assessment_scores", {}) or {}
    if assessments:
        relevant = [
            v for k, v in assessments.items()
            if any(kw in k.lower() for kw in must_have_set | nice_have_set)
        ]
        assess_score = _clamp(sum(relevant) / len(relevant) / 80.0) if relevant else 0.30
    else:
        assess_score = 0.30

    endorsements = min(1.0, (signals.get("endorsements_received") or 0) / 50.0)
    recruiter_int = min(1.0, (signals.get("saved_by_recruiters_30d") or 0) / 15.0)

    final = (
        0.50 * github_score
        + 0.25 * assess_score
        + 0.15 * endorsements
        + 0.10 * recruiter_int
    )
    return round(_clamp(final), 4)


def score_availability(candidate: dict) -> float:
    """
    Score availability and work-readiness signals.

    Signals: open_to_work flag, notice period, interview completion rate,
    offer acceptance rate, recruiter response rate.
    """
    signals: dict = candidate.get("redrob_signals", {}) or {}

    open_flag = 1.0 if signals.get("open_to_work_flag") else 0.30

    notice = signals.get("notice_period_days", 60) or 60
    notice_score = 1.0 - _clamp(notice / 90.0)

    interview_rate = _clamp(signals.get("interview_completion_rate", 0.5) or 0.5)

    offer_rate_raw = signals.get("offer_acceptance_rate", -1)
    offer_score = _clamp(offer_rate_raw) if (offer_rate_raw is not None and offer_rate_raw >= 0) else 0.5

    recruiter_rr = _clamp(signals.get("recruiter_response_rate", 0.5) or 0.5)

    final = (
        0.30 * open_flag
        + 0.20 * notice_score
        + 0.20 * interview_rate
        + 0.15 * offer_score
        + 0.15 * recruiter_rr
    )
    return round(_clamp(final), 4)


# ---------------------------------------------------------------------------
# Main scorer — ties everything together
# ---------------------------------------------------------------------------

def score_candidate(
    candidate: dict,
    jd_struct: dict,
    weights: Optional[dict[str, float]] = None,
    non_backend_penalty: float = 0.20,
) -> ScoreResult:
    """
    Compute the full multi-dimensional score for a single candidate.

    Args:
        candidate:           Raw Redrob candidate dict (from JSONL).
        jd_struct:           Parsed JD structure from jd_parser.parse_jd().
        weights:             Optional dict overriding default dimension weights.
                             Keys: skill, experience, trajectory, platform, availability.
        non_backend_penalty: Fraction to reduce score for non-backend current titles.

    Returns:
        ScoreResult dataclass with sub-scores, composite, reasoning, and flags.
    """
    if weights is None:
        weights = {
            "skill": 0.40,
            "experience": 0.30,
            "trajectory": 0.15,
            "platform": 0.10,
            "availability": 0.05,
        }

    # ── Sub-dimension scores ──────────────────────────────────────────────────
    skill_score, matched_skills = score_skill_match(candidate, jd_struct)
    exp_score = score_experience_relevance(candidate, jd_struct)
    traj_score, traj_flags = score_trajectory(candidate)
    platform_sc = score_platform(candidate, jd_struct)
    avail_score = score_availability(candidate)

    # ── Weighted composite ────────────────────────────────────────────────────
    composite = (
        weights["skill"] * skill_score
        + weights["experience"] * exp_score
        + weights["trajectory"] * traj_score
        + weights["platform"] * platform_sc
        + weights["availability"] * avail_score
    )
    # If no skills matched at all (listed or mined), candidate is disqualified
    if skill_score == 0.0:
        composite = 0.0
    else:
        composite = _clamp(composite)

    # ── Profile fields for reasoning + penalty ────────────────────────────────
    profile: dict = candidate.get("profile", {}) or {}
    name = profile.get("anonymized_name") or candidate.get("candidate_id", "?")
    title = profile.get("current_title") or ""
    years: float = profile.get("years_of_experience") or 0.0
    company = profile.get("current_company") or ""

    # ── Flags ─────────────────────────────────────────────────────────────────
    flags = list(traj_flags)
    if skill_score < 0.20:
        flags.append("Low skill match for backend Python role")
    if exp_score < 0.30:
        flags.append(f"Low experience relevance ({years:.1f} yrs / low backend depth)")
    if not any("mined" not in s for s in matched_skills):
        flags.append("No explicit must-have skills matched")

    # ── Non-backend title penalty ──────────────────────────────────────────────
    title_lower = title.lower()
    for bad_kw in _NON_BACKEND_TITLE_KWS:
        if bad_kw in title_lower:
            composite = round(composite * (1.0 - non_backend_penalty), 4)
            flags.append(
                f"Non-backend current title '{title}' — score penalised {non_backend_penalty*100:.0f}%"
            )
            break
    else:
        composite = round(composite, 4)

    # ── Human-readable reasoning ──────────────────────────────────────────────
    github_raw = (candidate.get("redrob_signals", {}) or {}).get("github_activity_score", -1)
    github_note = f"GitHub {github_raw:.0f}/100" if isinstance(github_raw, (int, float)) and github_raw >= 0 else "no GitHub"
    top_skills_str = ", ".join(matched_skills[:4]) if matched_skills else "none matched"

    reasoning = (
        f"{title} at {company} with {years:.1f} yrs experience. "
        f"Matched skills: {top_skills_str}. "
        f"{github_note}. "
        f"Skill={skill_score:.2f}, Exp={exp_score:.2f}, Traj={traj_score:.2f}."
    )
    if flags:
        reasoning += " Note: " + "; ".join(flags)

    cid = candidate.get("candidate_id") or "UNKNOWN"
    logger.debug(
        "Scored %s: composite=%.4f (skill=%.3f exp=%.3f traj=%.3f)",
        cid, composite, skill_score, exp_score, traj_score,
    )

    return ScoreResult(
        candidate_id=cid,
        name=name,
        skill_score=skill_score,
        experience_score=exp_score,
        trajectory_score=traj_score,
        platform_score=platform_sc,
        availability_score=avail_score,
        composite_score=composite,
        matched_skills=matched_skills,
        flags=flags,
        reasoning=reasoning,
    )
