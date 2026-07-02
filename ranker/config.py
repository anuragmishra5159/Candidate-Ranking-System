"""
Centralised configuration for the ranking pipeline.

All tuneable parameters live here. Values are read from environment variables
(with sensible defaults) so the pipeline can be configured without code changes.

Usage:
    from ranker.config import PipelineConfig
    cfg = PipelineConfig()          # reads from env / defaults
    cfg = PipelineConfig(top_k_final=50)  # override programmatically
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


@dataclass
class PipelineConfig:
    """All configurable parameters for the ranking pipeline."""

    # ── Paths ─────────────────────────────────────────────────────────────────
    jd_path: str = field(
        default_factory=lambda: _env("RANKER_JD_PATH", "./data/job_description.txt")
    )
    candidates_path: str = field(
        default_factory=lambda: _env("RANKER_CANDIDATES_PATH", "./data/candidates.jsonl")
    )
    output_dir: str = field(
        default_factory=lambda: _env("RANKER_OUTPUT_DIR", "./output")
    )

    # ── Scoring weights (must sum to 1.0) ─────────────────────────────────────
    weight_skill: float = 0.40
    weight_experience: float = 0.30
    weight_trajectory: float = 0.15
    weight_platform: float = 0.10
    weight_availability: float = 0.05

    # ── Pipeline sizing ───────────────────────────────────────────────────────
    embed_top_k: int = field(
        default_factory=lambda: _env_int("RANKER_EMBED_TOP_K", 500)
    )
    top_k_final: int = field(
        default_factory=lambda: _env_int("RANKER_FINAL_TOP_K", 100)
    )
    batch_size: int = field(
        default_factory=lambda: _env_int("RANKER_BATCH_SIZE", 256)
    )
    sample: int | None = None  # if set, only process first N candidates

    # ── Model ─────────────────────────────────────────────────────────────────
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "gemini-2.0-flash"

    # ── Scoring thresholds ────────────────────────────────────────────────────
    # Composite blend: final = composite*alpha + semantic*(1-alpha)
    semantic_alpha: float = 0.85  # weight of composite vs semantic re-rank

    # Penalty multiplier for non-backend current titles (QA, mobile, etc.)
    non_backend_title_penalty: float = 0.20

    # Minimum average tenure (months) before job-hopping flag kicks in
    hopping_threshold_months: float = 12.0

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = field(
        default_factory=lambda: _env("RANKER_LOG_LEVEL", "INFO")
    )

    def __post_init__(self) -> None:
        """Validate config on creation."""
        total = (
            self.weight_skill
            + self.weight_experience
            + self.weight_trajectory
            + self.weight_platform
            + self.weight_availability
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Scoring weights must sum to 1.0, got {total:.4f}. "
                "Adjust weight_skill / weight_experience / weight_trajectory / "
                "weight_platform / weight_availability."
            )
        if not Path(self.jd_path).exists():
            raise FileNotFoundError(f"Job description not found: {self.jd_path}")
        if not Path(self.candidates_path).exists():
            raise FileNotFoundError(f"Candidates file not found: {self.candidates_path}")

    @property
    def weights(self) -> dict[str, float]:
        return {
            "skill": self.weight_skill,
            "experience": self.weight_experience,
            "trajectory": self.weight_trajectory,
            "platform": self.weight_platform,
            "availability": self.weight_availability,
        }
