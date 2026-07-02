"""
Embedding Filter — Stage 3 semantic re-ranker.

Converts structured candidate records to rich text blobs, encodes them with
a sentence-transformer model, and scores them against the JD search query
by cosine similarity.

Design decisions:
  - Thread-safe model singleton (import-time lock)
  - Text blob capped at 2 000 chars to avoid edge-case OOM on very long CVs
  - Batched encoding with configurable batch_size
  - Structured logging; no bare print
"""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thread-safe model singleton
# ---------------------------------------------------------------------------
_model: "SentenceTransformer | None" = None
_model_lock = threading.Lock()
_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_MAX_TEXT_CHARS = 2_000  # guard against extreme CV lengths


def get_model(model_name: str = _MODEL_NAME) -> "SentenceTransformer":
    """Load and cache the sentence-transformer model (thread-safe)."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:  # double-checked locking
                logger.info("Loading embedding model: %s", model_name)
                from sentence_transformers import SentenceTransformer
                _model = SentenceTransformer(model_name)
                logger.info("Embedding model loaded")
    return _model


# ---------------------------------------------------------------------------
# Candidate → text
# ---------------------------------------------------------------------------

def candidate_to_text(candidate: dict) -> str:
    """
    Flatten a Redrob candidate record into a rich text blob for embedding.

    Covers: headline, summary, career history (title + description),
    skills with proficiency, platform signals, and education.

    The blob is capped at _MAX_TEXT_CHARS to prevent memory issues with
    pathologically long records.
    """
    profile = candidate.get("profile", {}) or {}
    signals = candidate.get("redrob_signals", {}) or {}
    parts: list[str] = []

    # Identity
    headline = profile.get("headline", "")
    current_title = profile.get("current_title", "")
    years_exp = profile.get("years_of_experience", 0)
    if headline:
        parts.append(f"Headline: {headline}")
    if current_title:
        parts.append(
            f"Current role: {current_title} at {profile.get('current_company', '')}"
        )
    parts.append(f"Years of experience: {years_exp}")

    # Professional summary
    summary = profile.get("summary", "")
    if summary:
        parts.append(f"Summary: {summary}")

    # Career history — most signal-rich section
    for job in candidate.get("career_history", []) or []:
        title = job.get("title", "")
        company = job.get("company", "")
        duration = job.get("duration_months", 0) or 0
        desc = job.get("description", "") or ""
        yrs = round(duration / 12, 1)
        parts.append(f"{title} at {company} ({yrs} yrs): {desc}")

    # Skills with proficiency depth
    skills = candidate.get("skills", []) or []
    if skills:
        skill_strs = [
            f"{s.get('name', '')} ({s.get('proficiency', '')})"
            for s in skills
            if s.get("name")
        ]
        parts.append(f"Skills: {', '.join(skill_strs)}")

    # Platform signals
    github = signals.get("github_activity_score", -1)
    if isinstance(github, (int, float)) and github >= 0:
        parts.append(f"GitHub activity score: {github}/100")

    assessments = signals.get("skill_assessment_scores", {}) or {}
    if assessments:
        assess_str = ", ".join(f"{k}: {v}" for k, v in assessments.items())
        parts.append(f"Skill assessment scores: {assess_str}")

    # Education
    for edu in candidate.get("education", []) or []:
        degree = edu.get("degree", "")
        field = edu.get("field_of_study", "")
        institution = edu.get("institution", "")
        if degree and field:
            parts.append(f"Education: {degree} in {field} from {institution}")

    text = "\n".join(parts)
    # Cap to avoid edge-case OOM / tokenisation issues
    return text[:_MAX_TEXT_CHARS]


# ---------------------------------------------------------------------------
# Batch encoding
# ---------------------------------------------------------------------------

def embed_candidates(
    candidates: list[dict],
    batch_size: int = 256,
    model_name: str = _MODEL_NAME,
) -> np.ndarray:
    """
    Encode all candidates in batches.

    Args:
        candidates:  List of raw Redrob candidate dicts.
        batch_size:  Number of texts per encoding batch.
        model_name:  Sentence-transformer model identifier.

    Returns:
        Float32 ndarray of shape (N, D), L2-normalised.
    """
    model = get_model(model_name)
    texts = [candidate_to_text(c) for c in candidates]
    logger.debug("Encoding %d candidates (batch_size=%d)", len(texts), batch_size)

    all_embs: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        embs = model.encode(
            batch,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        all_embs.append(embs)

    return np.vstack(all_embs)


def embed_query(query: str, model_name: str = _MODEL_NAME) -> np.ndarray:
    """Encode a single query string. Returns (1, D) normalised embedding."""
    model = get_model(model_name)
    return model.encode([query], normalize_embeddings=True, convert_to_numpy=True)


def semantic_scores(
    query: str,
    candidates: list[dict],
    batch_size: int = 256,
) -> np.ndarray:
    """
    Compute cosine similarity between query and each candidate.

    Returns:
        1-D float array of length N, values in [-1, 1].
    """
    q_emb = embed_query(query)
    c_embs = embed_candidates(candidates, batch_size=batch_size)
    return np.dot(c_embs, q_emb.T).flatten()
