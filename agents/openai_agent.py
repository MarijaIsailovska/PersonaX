"""
OpenAI agent — model from OPENAI_MODEL (config) via the OpenAI API.

The configured `chatgpt-4o-latest` was retired on 2026-02-17; choose a
replacement before running (see NOTES.md).

Mirrors GeminiAgent scoring behavior (PersonaX Prompt 1 text, Big Five 0–3) with
soft failure to all-zeros on API/parse errors. Construction is safe without a
key; OPENAI_API_KEY is only required when score_athlete() is called.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from agents.base_agent import BaseAgent, BigFiveScores
from agents.common import (
    RETRY_BUFFER_SECONDS,
    ZERO_SCORES,
    is_rate_limit_error,
    looks_like_real_key,
    parse_retry_delay_seconds,
)
from agents.response_parser import parse_big_five_json
from config.config import OPENAI_API_KEY, OPENAI_MODEL
from prompts.big_five_prompt import PromptVariant, build_prompt, compose_biography

logger = logging.getLogger(__name__)


class OpenAIAgent(BaseAgent):
    """Scores Big Five traits with an OpenAI chat model (OPENAI_MODEL)."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        super().__init__(name="openai", model=model or OPENAI_MODEL)
        self.api_key = api_key if api_key is not None else OPENAI_API_KEY
        self.last_raw_response: str | None = None
        self.last_error: str | None = None
        self._client: Any = None  # lazy — created on first score call

    @property
    def has_api_key(self) -> bool:
        return looks_like_real_key(self.api_key)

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
        Call the OpenAI model and parse the Big Five scores from its answer.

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
        _ = photo_path  # Prompt B not implemented yet (image vs embedding: see NOTES.md)

        try:
            response = self._generate_with_retry(client, prompt)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"API error: {exc}"
            logger.warning(
                "OpenAI API error for %s: %s",
                athlete.get("name", "?"),
                exc,
            )
            return dict(ZERO_SCORES)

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
            return dict(ZERO_SCORES)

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
            return dict(ZERO_SCORES)

    def _generate_with_retry(self, client: Any, prompt: str) -> Any:
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            if not is_rate_limit_error(exc):
                raise
            delay = parse_retry_delay_seconds(exc) + RETRY_BUFFER_SECONDS
            print(f"  [openai] rate limited (429); waiting {delay:.1f}s then retrying once...")
            logger.warning("OpenAI 429 for model=%s; sleeping %.1fs", self.model, delay)
            time.sleep(delay)
            return client.chat.completions.create(**kwargs)
