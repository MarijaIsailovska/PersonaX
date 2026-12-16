"""
Groq agent — openai/gpt-oss-120b via the Groq API.

Replaces the original Llama-4-Maverick third agent (deprecated on Groq,
2026-03-09). Groq's deprecation notice recommends openai/gpt-oss-120b as the
replacement; see NOTES.md for the methodology write-up.

Mirrors GeminiAgent scoring behavior (PersonaX OCEAN scores 0–3) with
soft failure to all-zeros on API/parse errors. Construction is safe without a
key; GROQ_API_KEY is only required when score_athlete() is called.

Prompt B attaches the photo as a base64 data URL (longest side 512px) for
vision-capable models (on this key: qwen/qwen3.8-27b only). Token usage and
rate-limit headers of the last call are kept on `last_usage` /
`last_rate_limits`, and every call is appended to `usage_log_path` if set.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.base_agent import BaseAgent, BigFiveScores
from agents.gemini_agent import compose_biography, parse_big_five_json
from config.config import GROQ_API_KEY, GROQ_MODEL
from prompts.big_five_prompt import PromptVariant, build_prompt, build_prompt_package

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
_MAX_RETRY_SECONDS = 120.0
_PLACEHOLDER_KEY_MARKERS = ("your_", "xxx", "changeme", "placeholder")
_PHOTO_MAX_SIDE = 512
_RATE_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
)


def is_daily_limit_error(text: str | None) -> bool:
    """Groq 429 messages name the exhausted limit, e.g. 'tokens per day (TPD)'."""
    if not text:
        return False
    lowered = text.lower()
    return "per day" in lowered or "(tpd)" in lowered or "(rpd)" in lowered


def photo_data_url(path: str | Path, max_side: int = _PHOTO_MAX_SIDE) -> str:
    """JPEG data URL of the photo, downscaled so the longest side is <= max_side."""
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def extract_groq_usage(response: Any) -> dict[str, int] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) if details is not None else None
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "reasoning_tokens": int(reasoning or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return text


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
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or getattr(exc, "headers", None) or {}
    retry_after = None
    if hasattr(headers, "get"):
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


class GroqAgent(BaseAgent):
    """
    Scores Big Five traits using openai/gpt-oss-120b hosted on Groq.

    This is the third FemAthletePersona agent (PersonaX paper: Llama-4-Maverick).
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        usage_log_path: str | Path | None = None,
    ) -> None:
        super().__init__(name="groq", model=model or GROQ_MODEL)
        self.api_key = api_key if api_key is not None else GROQ_API_KEY
        self.usage_log_path = Path(usage_log_path) if usage_log_path else None
        self.last_raw_response: str | None = None
        self.last_error: str | None = None
        self.last_usage: dict[str, int] | None = None
        self.last_rate_limits: dict[str, str] = {}
        self.last_effective_variant: PromptVariant | None = None
        self.last_prompt_sha256: str | None = None
        self._client: Any = None  # lazy — created on first score call

    @property
    def has_api_key(self) -> bool:
        return _looks_like_real_key(self.api_key)

    def _require_client(self) -> Any:
        if not self.has_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to your project-root .env "
                "(see .env.example), then re-run. GroqAgent can be imported "
                "without a key; the key is only required when scoring."
            )
        if self._client is None:
            try:
                from groq import Groq
            except ImportError as exc:
                raise RuntimeError(
                    "The 'groq' package is required. Install with: pip install groq"
                ) from exc
            self._client = Groq(api_key=self.api_key)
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
        Call the Groq model and parse PersonaX Big Five scores.

        Prompt B with an existing photo sends the image as a data URL; without
        a photo it falls back to A. On API failure (after one 429 retry; daily
        limits are not retried), refusal, or unparseable output, returns
        all-zero scores and records details on `last_error` /
        `last_raw_response` instead of raising (except missing API key).
        """
        self.last_raw_response = None
        self.last_error = None
        self.last_usage = None
        self.last_rate_limits = {}
        client = self._require_client()

        bio = compose_biography(athlete, biography)
        if variant == "B":
            package = build_prompt_package(athlete, "B", biography=bio, photo_path=photo_path)
            self.last_effective_variant = package.effective_variant
            self.last_prompt_sha256 = hashlib.sha256(package.text.encode("utf-8")).hexdigest()
            if package.photo_path is not None:
                content: Any = [
                    {"type": "text", "text": package.text},
                    {"type": "image_url", "image_url": {"url": photo_data_url(package.photo_path)}},
                ]
            else:
                content = package.text
        else:
            self.last_effective_variant = "A"
            content = build_prompt(athlete, variant, biography=bio)
            self.last_prompt_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()

        try:
            response = self._generate_with_retry(client, content)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"API error: {exc}"
            logger.warning(
                "Groq API error for %s: %s",
                athlete.get("name", "?"),
                exc,
            )
            self._log_call(athlete)
            return dict(_ZERO_SCORES)

        self.last_usage = extract_groq_usage(response)
        text = ""
        try:
            text = (response.choices[0].message.content or "").strip()
        except Exception:  # noqa: BLE001
            text = ""
        self.last_raw_response = text or None

        scores = dict(_ZERO_SCORES)
        if not text:
            self.last_error = "empty or blocked model response"
            logger.warning(
                "Empty Groq response for %s",
                athlete.get("name", "?"),
            )
        else:
            try:
                scores = self.validate_scores(parse_big_five_json(_strip_think(text)))
            except (ValueError, json.JSONDecodeError) as exc:
                self.last_error = f"parse error: {exc}"
                logger.warning(
                    "Failed to parse Groq response for %s: %s | raw=%r",
                    athlete.get("name", "?"),
                    exc,
                    text[:300],
                )
        self._log_call(athlete)
        return scores

    def _log_call(self, athlete: dict[str, Any]) -> None:
        if self.usage_log_path is None:
            return
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "model": self.model,
            "wikidata_id": athlete.get("wikidata_id"),
            "variant": self.last_effective_variant,
            "prompt_sha256": self.last_prompt_sha256,
            "ok": self.last_error is None,
            "error": self.last_error,
            "usage": self.last_usage,
            "rate_limits": self.last_rate_limits,
        }
        self.usage_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.usage_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _create(self, client: Any, kwargs: dict[str, Any]) -> Any:
        raw = client.chat.completions.with_raw_response.create(**kwargs)
        self.last_rate_limits = {h: raw.headers[h] for h in _RATE_HEADERS if h in raw.headers}
        return raw.parse()

    def _generate_with_retry(self, client: Any, content: Any) -> Any:
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.2,
        }
        try:
            return self._create(client, kwargs)
        except Exception as exc:  # noqa: BLE001
            resp = getattr(exc, "response", None)
            if resp is not None:
                self.last_rate_limits = {
                    h: resp.headers[h] for h in _RATE_HEADERS if h in resp.headers
                }
            if not _is_rate_limit_error(exc) or is_daily_limit_error(str(exc)):
                raise
            delay = min(_parse_retry_delay_seconds(exc), _MAX_RETRY_SECONDS) + _RETRY_BUFFER_SECONDS
            print(f"  [groq] rate limited (429); waiting {delay:.1f}s then retrying once...")
            logger.warning("Groq 429 for model=%s; sleeping %.1fs", self.model, delay)
            time.sleep(delay)
            return self._create(client, kwargs)
