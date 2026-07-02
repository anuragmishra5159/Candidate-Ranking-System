"""
india-runs-ranker — Candidate Ranking System

A production-grade hybrid (rule-based + semantic) candidate ranking pipeline
for the Redrob hackathon challenge.

Public API:
    from ranker import run_pipeline, PipelineConfig
"""

from ranker.config import PipelineConfig
from ranker.pipeline import run_pipeline

__all__ = ["run_pipeline", "PipelineConfig"]
__version__ = "1.0.0"
