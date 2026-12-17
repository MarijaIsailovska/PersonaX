"""
Helpers shared by every LLM agent: API-key check, rate-limit detection,
retry-delay parsing and the all-zero fallback scores.
"""

from __future__ import annotations

import re
from typing import Any

from agents.base_agent import BigFiveScores

ZERO_SCORES: BigFiveScores = {
    "openness": 0,
    "conscientiousness": 0,
    "extraversion": 0,
    "agreeableness": 0,
    "neuroticism": 0,
}

RETRY_BUFFER_SECONDS = 2.0
DEFAULT_RETRY_SECONDS = 30.0

_PLACEHOLDER_KEY_MARKERS = ("your_", "xxx", "changeme", "placeholder")

# Retry hints found in provider error messages, e.g. Gemini's
# "retryDelay': '23.5s'" or "Please retry in 23.5s".
_RETRY_PATTERNS = (
    r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*s",
    r"(?:please )?retry in\s+(\d+(?:\.\d+)?)\s*s",
)


def looks_like_real_key(value: str | None) -> bool:
    """False for an empty key or a placeholder copied from .env.example."""
    if not value or not value.strip():
        return False
    lowered = value.strip().lower()
    return not any(m in lowered for m in _PLACEHOLDER_KEY_MARKERS)


def is_rate_limit_error(exc: BaseException) -> bool:
    """True for HTTP 429 / quota errors from Gemini, OpenAI or Groq."""
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code == 429:
        return True
    text = str(exc).upper()
    return any(
        marker in text
        for marker in ("429", "RATE LIMIT", "RATE_LIMIT", "RESOURCE_EXHAUSTED")
    )


def parse_retry_delay_seconds(exc: BaseException) -> float:
    """
    Seconds to wait before retrying: the Retry-After header if present,
    else a retry hint in the error text, else DEFAULT_RETRY_SECONDS.
    """
    response: Any = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None) or {}
    retry_after = None
    if hasattr(headers, "get"):
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after is not None:
        try:
            return float(retry_after)
        except (TypeError, ValueError):
            pass

    text = str(exc)
    for pattern in _RETRY_PATTERNS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
    return DEFAULT_RETRY_SECONDS
