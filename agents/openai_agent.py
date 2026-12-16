"""
OpenAI agent — ChatGPT-4o-latest via the OpenAI API.

Mirrors GeminiAgent scoring behavior (Prompt A JSON OCEAN scores 0–3) with
soft failure to all-zeros on API/parse errors. Construction is safe without a
key; OPENAI_API_KEY is only required when score_athlete() is called.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from agents.base_agent import BaseAgent, BigFiveScores
from agents.gemini_agent import compose_biography, parse_big_five_json
from config.config import OPENAI_API_KEY, OPENAI_MODEL
from prompts.big_five_prompt import PromptVariant, build_prompt

logger = logging.getLogger(__name__)

_ZERO_SCORES: BigFiveScores = {
    "openness": 0,
    "conscientiousness": 0,
    "extraversion": 0,
    "agreeableness": 0,
    "neuroticism": 0,
}

_RETRY_BUFFER_SECONDS = 2.0
_DEFAULT_RETRY_SECONDS = 30.0
_PLACEHOLDER_KEY_MARKERS = ("your_", "xxx", "changeme", "placeholder")


def _looks_like_real_key(value: str | None) -> bool:
    if not value or not value.strip():
        return False
    lowered = value.strip().lower()
    return not any(m in lowered for m in _PLACEHOLDER_KEY_MARKERS)


def _is_rate_limit_error(exc: BaseException) -> bool:
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code == 429:
        return True
    text = str(exc).upper()
    return "429" in text or "RATE LIMIT" in text or "RATE_LIMIT" in text


def _parse_retry_delay_seconds(exc: BaseException) -> float:
    headers = getattr(exc, "headers", None) or {}
    retry_after = None
    if isinstance(headers, dict):
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after is not None:
        try:
            return float(retry_after)
        except (TypeError, ValueError):
            pass
    match = re.search(
        r"(?:retry in|please retry in)\s+(\d+(?:\.\d+)?)\s*s",
        str(exc),
        flags=re.IGNORECASE,
    )
    if match:
        return float(match.group(1))
    return _DEFAULT_RETRY_SECONDS


class OpenAIAgent(BaseAgent):
    """Scores Big Five traits using OpenAI's ChatGPT-4o-latest model."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        super().__init__(name="openai", model=model or OPENAI_MODEL)
        self.api_key = api_key if api_key is not None else OPENAI_API_KEY
        self.last_raw_response: str | None = None
        self.last_error: str | None = None
        self._client: Any = None  # lazy — created on first score call

    @property
    def has_api_key(self) -> bool:
        return _looks_like_real_key(self.api_key)

    def _require_client(self) -> Any:
        if not self.has_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your project-root .env "
                "(see .env.example), then re-run. OpenAIAgent can be imported "
                "without a key; the key is only required when scoring."
            )
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The 'openai' package is required. Install with: pip install openai"
                ) from exc
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def score_athlete(
        self,
        athlete: dict[str, Any],
        variant: PromptVariant,
        *,
        biography: str | None = None,
        photo_path: str | None = None,
    ) -> BigFiveScores:
        """
        Call ChatGPT-4o-latest and parse Big Five JSON scores.

        On API failure (after one 429 retry), refusal, or unparseable output,
        returns all-zero scores and records details on `last_error` /
        `last_raw_response` instead of raising (except missing API key).
        """
        self.last_raw_response = None
        self.last_error = None
        client = self._require_client()

        bio = compose_biography(athlete, biography)
        prompt = build_prompt(
            athlete,
            variant,
            biography=bio,
            photo_path=photo_path,
            has_photo=photo_path is not None,
        )
        _ = photo_path  # variant B image attachment not wired yet

        try:
            response = self._generate_with_retry(client, prompt)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"API error: {exc}"
            logger.warning(
                "OpenAI API error for %s: %s",
                athlete.get("name", "?"),
                exc,
            )
            return dict(_ZERO_SCORES)

        text = ""
        try:
            text = (response.choices[0].message.content or "").strip()
        except Exception:  # noqa: BLE001
            text = ""
        self.last_raw_response = text or None

        if not text:
            self.last_error = "empty or blocked model response"
            logger.warning(
                "Empty OpenAI response for %s",
                athlete.get("name", "?"),
            )
            return dict(_ZERO_SCORES)

        try:
            scores = parse_big_five_json(text)
            return self.validate_scores(scores)
        except (ValueError, json.JSONDecodeError) as exc:
            self.last_error = f"parse error: {exc}"
            logger.warning(
                "Failed to parse OpenAI response for %s: %s | raw=%r",
                athlete.get("name", "?"),
                exc,
                text[:300],
            )
            return dict(_ZERO_SCORES)

    def _generate_with_retry(self, client: Any, prompt: str) -> Any:
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            if not _is_rate_limit_error(exc):
                raise
            delay = _parse_retry_delay_seconds(exc) + _RETRY_BUFFER_SECONDS
            print(f"  [openai] rate limited (429); waiting {delay:.1f}s then retrying once...")
            logger.warning("OpenAI 429 for model=%s; sleeping %.1fs", self.model, delay)
            time.sleep(delay)
            return client.chat.completions.create(**kwargs)
