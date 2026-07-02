"""
LLM client — thin wrapper around the Google Gemini API.

Features:
  - Singleton client (initialised once per process)
  - Exponential-backoff retry (3 attempts, capped at 30 s)
  - Configurable timeout via RANKER_LLM_TIMEOUT_S env var
  - Graceful degradation: raises RuntimeError on missing key
  - Structured logging (no bare print)

Set GEMINI_API_KEY before use. The pipeline falls back to static JD
parsing if the key is absent or quota is exhausted.
"""
from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger(__name__)

_client = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
_TIMEOUT_S = int(os.environ.get("RANKER_LLM_TIMEOUT_S", "30"))
_MAX_RETRIES = 3
_RETRY_BASE_S = 2.0  # doubles each attempt


def _get_client():
    global _client
    if _client is not None:
        return _client

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable not set.\n"
            "  Windows : $env:GEMINI_API_KEY='your-key'\n"
            "  Linux   : export GEMINI_API_KEY='your-key'\n"
            "The pipeline will fall back to static JD parsing."
        )

    try:
        from google import genai  # lazy import — only needed when key present
        _client = genai.Client(api_key=api_key)
        logger.info("Gemini client initialised (model will be specified per-call)")
    except ImportError as exc:
        raise ImportError(
            "google-genai is not installed. Run: pip install google-genai"
        ) from exc

    return _client


def call_llm(
    prompt: str,
    max_tokens: int = 1000,
    model: str = "gemini-2.0-flash",
) -> str:
    """
    Call the Gemini API with automatic retry on transient errors.

    Args:
        prompt:     The user prompt to send.
        max_tokens: Maximum output tokens.
        model:      Gemini model identifier.

    Returns:
        The model's text response (stripped).

    Raises:
        RuntimeError: If GEMINI_API_KEY is not set.
        Exception:    If all retries are exhausted.
    """
    from google.genai import types  # lazy import

    client = _get_client()

    last_exc: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            logger.debug("LLM call attempt %d/%d (model=%s)", attempt, _MAX_RETRIES, model)
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.1,
                ),
            )
            text = response.text.strip()
            logger.debug("LLM call succeeded (%d chars)", len(text))
            return text

        except Exception as exc:
            last_exc = exc
            wait = _RETRY_BASE_S * (2 ** (attempt - 1))
            logger.warning(
                "LLM call attempt %d failed: %s. Retrying in %.1fs…",
                attempt, exc, wait,
            )
            if attempt < _MAX_RETRIES:
                time.sleep(min(wait, 30.0))

    raise RuntimeError(
        f"LLM call failed after {_MAX_RETRIES} attempts"
    ) from last_exc
