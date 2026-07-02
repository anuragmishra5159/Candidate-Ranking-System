"""
Unit tests for the embed_filter module (ranker/embed_filter.py).
Checks candidate flattening logic and mock embeddings.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from ranker.embed_filter import candidate_to_text, embed_candidates, get_model


def test_candidate_to_text(strong_backend_candidate, minimal_candidate):
    # Strong candidate text representation
    text_s = candidate_to_text(strong_backend_candidate)
    assert "Headline: Python backend specialist" in text_s
    assert "Years of experience: 7.0" in text_s
    assert "IIT Delhi" in text_s
    assert "Python (expert)" in text_s

    # Minimal candidate representation should handle empty/None fields
    text_m = candidate_to_text(minimal_candidate)
    assert len(text_m) > 0
    assert "Years of experience: 0" in text_m


@patch("sentence_transformers.SentenceTransformer")
def test_embed_candidates(mock_transformer_class, sample_candidates):
    # Mock SentenceTransformer encode output
    mock_model = MagicMock()
    # Let's say vector dimension is 384 (MiniLM-L6-v2 size)
    mock_model.encode.side_effect = lambda batch, **kwargs: np.random.randn(len(batch), 384).astype(np.float32)
    mock_transformer_class.return_value = mock_model

    # Injecting the mock model into our cache so it doesn't try to load from disk/internet during test
    with patch("ranker.embed_filter._model", mock_model):
        embs = embed_candidates(sample_candidates, batch_size=2)
        assert embs.shape == (len(sample_candidates), 384)
        assert mock_model.encode.call_count >= 2  # due to batching size 2
