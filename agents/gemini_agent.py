"""
Gemini agent — Flash model via Google AI Studio (`google.genai` SDK).

Uses the pinned GEMINI_MODEL (config; `gemini-3.6-flash`), falling back to
`gemini-2.5-flash-lite` only when model discovery shows the pin is unavailable.
Returns Big Five scores in {0, 1, 2, 3}. Malformed / refused / empty responses
map to all-zeros (0 = not enough info) so a single bad call cannot crash a batch.
429 RESOURCE_EXHAUSTED errors wait for the API's retryDelay (plus buffer) and
retry once before falling back to zeros.

Token usage of each successful response is exposed on `last_usage`; failed
calls leave it as None so they are never counted as spend.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

from google import genai

from agents.base_agent import BaseAgent, BigFiveScores
from agents.common import (
    RETRY_BUFFER_SECONDS,
    ZERO_SCORES,
    is_rate_limit_error,
    parse_retry_delay_seconds,
)
from agents.gemini_usage import extract_usage
from agents.response_parser import parse_big_five_json
from config.config import (
    GEMINI_MODEL,
    GEMINI_MODEL_FALLBACK,
    GEMINI_MODEL_PREFERRED,
    GEMINI_THINKING,
    GOOGLE_API_KEY,
)
from prompts.big_five_prompt import PromptVariant, build_prompt, compose_biography

logger = logging.getLogger(__name__)


def _normalize_model_id(name: str) -> str:
    """Strip a leading 'models/' prefix from a list_models name."""
    name = (name or "").strip()
    return name.split("/", 1)[-1] if name.startswith("models/") else name


def list_generate_content_models(client: genai.Client) -> list[str]:
    """
    Return model ids available to this API key that support generateContent.

    Prints nothing — callers decide how to display the list.
    Raises on auth/API errors (callers should catch if listing is optional).
    """
    available: list[str] = []
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        if "generateContent" not in actions:
            continue
        mid = _normalize_model_id(getattr(model, "name", "") or "")
        if mid:
            available.append(mid)
    return sorted(set(available))


def resolve_gemini_model(
    client: genai.Client,
    *,
    preferred: str | None = None,
    fallback: str | None = None,
    available: list[str] | None = None,
) -> tuple[str, list[str]]:
    """
    Pick a usable Gemini model for this API key.

    Preference order when listing succeeds:
      1. explicit preferred (or GEMINI_MODEL / GEMINI_MODEL_PREFERRED)
      2. gemini-flash-latest
      3. gemini-2.5-flash-lite (GEMINI_MODEL_FALLBACK)
      4. first available *flash* model that supports generateContent

    If listing fails (e.g. 401 on models.list), fall back to the configured
    GEMINI_MODEL without raising — scoring via generate_content can still work.

    Returns:
        (chosen_model_id, available_generateContent_model_ids)
    """
    models: list[str]
    if available is not None:
        models = available
    else:
        try:
            models = list_generate_content_models(client)
        except Exception as exc:  # noqa: BLE001
            configured = preferred or GEMINI_MODEL or GEMINI_MODEL_PREFERRED
            logger.warning(
                "models.list() failed (%s); skipping model discovery and using "
                "configured model %r",
                exc,
                configured,
            )
            print(
                f"[gemini] WARNING: models.list() failed ({type(exc).__name__}: {exc}). "
                f"Skipping model discovery; using configured model: {configured}"
            )
            return configured, []

    available_set = set(models)

    candidates = [
        preferred or GEMINI_MODEL or GEMINI_MODEL_PREFERRED,
        GEMINI_MODEL_PREFERRED,
        fallback or GEMINI_MODEL_FALLBACK,
    ]
    for candidate in candidates:
        if candidate and candidate in available_set:
            return candidate, models

    # Listing returned models but preferred ids missing — still prefer config
    # over an arbitrary list entry when the preferred alias is known-good for
    # generate_content (common for free-tier API keys).
    configured = preferred or GEMINI_MODEL or GEMINI_MODEL_PREFERRED
    if configured:
        return configured, models

    for mid in models:
        if "flash" in mid and "tts" not in mid and "image" not in mid and "audio" not in mid:
            return mid, models

    if models:
        return models[0], models

    return GEMINI_MODEL_FALLBACK, models


class GeminiAgent(BaseAgent):
    """Scores Big Five traits using a pinned Gemini Flash model."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        auto_resolve_model: bool = True,
        print_available_models: bool = False,
        thinking_level: str | None = GEMINI_THINKING,
    ) -> None:
        self.api_key = api_key or GOOGLE_API_KEY
        self.thinking_level = thinking_level
        self.last_raw_response: str | None = None
        self.last_error: str | None = None
        self.last_usage: dict[str, int] | None = None
        self.last_prompt_sha256: str | None = None
        self.available_models: list[str] = []

        if not self.api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
                "Google AI Studio key."
            )

        # Always pass api_key explicitly — never rely on ADC/default credentials.
        self._client = genai.Client(api_key=self.api_key)

        if auto_resolve_model and model is None:
            chosen, available = resolve_gemini_model(self._client)
            self.available_models = available
            resolved = chosen
        else:
            if print_available_models:
                try:
                    self.available_models = list_generate_content_models(self._client)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not list Gemini models: %s", exc)
                    print(
                        f"[gemini] WARNING: models.list() failed ({type(exc).__name__}); "
                        "continuing without model catalog."
                    )
                    self.available_models = []
            else:
                self.available_models = []
            resolved = model or GEMINI_MODEL

        super().__init__(name="gemini", model=resolved)
        if print_available_models:
            self.print_available_models()
        print(
            f"GeminiAgent using model: {self.model} "
            f"(thinking: {self.thinking_level or 'model default'})"
        )

    def print_available_models(self) -> None:
        """Print generateContent-capable models for this API key."""
        print("Available Gemini models (generateContent):")
        if not self.available_models:
            print("  (none found)")
            return
        for mid in self.available_models:
            marker = " <-- selected" if mid == getattr(self, "model", None) else ""
            # selected marker applied after super().__init__; print plain list at startup
            print(f"  - {mid}{marker}")

    def score_athlete(
        self,
        athlete: dict[str, Any],
        variant: PromptVariant,
        *,
        biography: str | None = None,
        photo_path: str | None = None,
    ) -> BigFiveScores:
        """
        Call Gemini and parse the Big Five scores from its answer.

        On API failure (after one 429 retry), refusal, or unparseable output,
        returns all-zero scores and records details on `last_error` /
        `last_raw_response` instead of raising.
        """
        self.last_raw_response = None
        self.last_error = None
        self.last_usage = None

        bio = compose_biography(athlete, biography)
        prompt = build_prompt(
            athlete,
            variant,
            biography=bio,
            photo_path=photo_path,
            has_photo=photo_path is not None,
        )
        self.last_prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        # Prompt B not implemented yet (image vs embedding: see NOTES.md).
        _ = photo_path

        try:
            response = self._generate_with_retry(prompt)
        except Exception as exc:  # noqa: BLE001 — batch runs must not crash
            self.last_error = f"API error: {exc}"
            logger.warning(
                "Gemini API error for %s: %s",
                athlete.get("name", "?"),
                exc,
            )
            return dict(ZERO_SCORES)

        self.last_usage = extract_usage(response)
        text = self._extract_response_text(response)
        self.last_raw_response = text

        if not text:
            self.last_error = "empty or blocked model response"
            logger.warning(
                "Empty/blocked Gemini response for %s",
                athlete.get("name", "?"),
            )
            return dict(ZERO_SCORES)

        try:
            scores = parse_big_five_json(text)
            return self.validate_scores(scores)
        except (ValueError, json.JSONDecodeError) as exc:
            self.last_error = f"parse error: {exc}"
            logger.warning(
                "Failed to parse Gemini response for %s: %s | raw=%r",
                athlete.get("name", "?"),
                exc,
                (text or "")[:300],
            )
            return dict(ZERO_SCORES)

    def _generate_with_retry(self, prompt: str) -> Any:
        """Call generate_content; on 429 wait retryDelay (+ buffer) and retry once."""
        # Plain-text output: the PersonaX prompt asks for the Analysis/Score/
        # Justification format, which a JSON mime type would override.
        config: dict[str, Any] = {"temperature": 0.2}
        if self.thinking_level:
            config["thinking_config"] = {"thinking_level": self.thinking_level}
        try:
            return self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001
            if not is_rate_limit_error(exc):
                raise

            delay = parse_retry_delay_seconds(exc) + RETRY_BUFFER_SECONDS
            print(
                f"  rate limited (429); waiting {delay:.1f}s then retrying once..."
            )
            logger.warning("Gemini 429 for model=%s; sleeping %.1fs", self.model, delay)
            time.sleep(delay)
            return self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )

    def _extract_response_text(self, response: Any) -> str:
        """Best-effort text extraction; handles blocked / partial candidates."""
        try:
            text = getattr(response, "text", None)
            if text:
                return str(text).strip()
        except Exception:  # noqa: BLE001 — .text can throw on blocked content
            pass

        try:
            candidates = getattr(response, "candidates", None) or []
            for candidate in candidates:
                content = getattr(candidate, "content", None)
                parts = getattr(content, "parts", None) or []
                chunks = [p.text for p in parts if getattr(p, "text", None)]
                if chunks:
                    return "\n".join(chunks).strip()
        except Exception:  # noqa: BLE001
            pass

        return ""
