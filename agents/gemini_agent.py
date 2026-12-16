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
import re
import time
from typing import Any

from google import genai

from agents.base_agent import BaseAgent, BigFiveScores
from agents.gemini_usage import extract_usage
from config.config import (
    GEMINI_MODEL,
    GEMINI_MODEL_FALLBACK,
    GEMINI_MODEL_PREFERRED,
    GEMINI_THINKING,
    GOOGLE_API_KEY,
)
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


def compose_biography(athlete: dict[str, Any], biography: str | None = None) -> str:
    """
    Build a text biography from an explicit bio and/or WikiData seed fields.

    Prompt A uses structured seed fields when a free-text bio is absent
    (name, league, nationality, DOB, teams).
    """
    if biography and biography.strip():
        return biography.strip()
    if athlete.get("biography") and str(athlete["biography"]).strip():
        return str(athlete["biography"]).strip()

    lines: list[str] = []
    if athlete.get("name"):
        lines.append(f"Name: {athlete['name']}")
    if athlete.get("league"):
        lines.append(f"League / tour: {athlete['league']}")
    if athlete.get("wikidata_id"):
        lines.append(f"WikiData ID: {athlete['wikidata_id']}")
    if athlete.get("nationality"):
        lines.append(f"Nationality: {athlete['nationality']}")
    if athlete.get("date_of_birth"):
        dob = str(athlete["date_of_birth"]).split("T")[0]
        lines.append(f"Date of birth: {dob}")
    teams = athlete.get("teams") or []
    if teams:
        lines.append(f"Team(s): {', '.join(teams)}")

    if not lines:
        return athlete.get("name") or "No biographical information available."
    return "\n".join(lines)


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


def _is_rate_limit_error(exc: BaseException) -> bool:
    text = str(exc).upper()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    return "RESOURCE_EXHAUSTED" in text or "429" in text


def _parse_retry_delay_seconds(exc: BaseException) -> float:
    """
    Extract retryDelay from a Gemini 429 error, with a small default fallback.

    Handles forms like:
      retryDelay': '23s'
      'retryDelay': '23.5s'
      Please retry in 23.5s
    """
    text = str(exc)
    patterns = (
        r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*s",
        r"Please retry in (\d+(?:\.\d+)?)\s*s",
        r"retry in (\d+(?:\.\d+)?)\s*s",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
    return _DEFAULT_RETRY_SECONDS


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _coerce_score(value: Any) -> int:
    """Map a JSON value to an int in {0, 1, 2, 3}; invalid -> 0."""
    try:
        if isinstance(value, str):
            value = value.strip()
        score = int(float(value))
    except (TypeError, ValueError):
        return 0
    if score not in (0, 1, 2, 3):
        return 0
    return score


def parse_big_five_json(text: str) -> BigFiveScores:
    """
    Parse model output into BigFiveScores.

    Preferred (PersonaX Prompt 1): `Summary: O-C-E-A-N` line, with fallback to
    per-trait `- Score: N` lines. Also accepts:
      - legacy flat JSON `{openness: N, ...}`
      - nested JSON `{Openness: {Score: N, ...}, ..., Summary: "O-C-E-A-N"}`
        (seen from some Gemini responses)
    Raises ValueError if no scores can be extracted.
    """
    cleaned = _strip_code_fences(text)

    summary = re.search(
        r"Summary:\s*\[?\s*([0-3])\s*[-–—]\s*([0-3])\s*[-–—]\s*([0-3])"
        r"\s*[-–—]\s*([0-3])\s*[-–—]\s*([0-3])\s*\]?",
        cleaned,
        flags=re.IGNORECASE,
    )
    if summary:
        return BigFiveScores(
            openness=int(summary.group(1)),
            conscientiousness=int(summary.group(2)),
            extraversion=int(summary.group(3)),
            agreeableness=int(summary.group(4)),
            neuroticism=int(summary.group(5)),
        )

    trait_order = (
        "openness",
        "conscientiousness",
        "extraversion",
        "agreeableness",
        "neuroticism",
    )
    per_trait: dict[str, int] = {}
    for trait in trait_order:
        match = re.search(
            rf"{trait}\s*:.*?-\s*Score:\s*\[?\s*([0-3])\s*\]?",
            cleaned,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            per_trait[trait] = int(match.group(1))
    if len(per_trait) == 5:
        return BigFiveScores(
            openness=per_trait["openness"],
            conscientiousness=per_trait["conscientiousness"],
            extraversion=per_trait["extraversion"],
            agreeableness=per_trait["agreeableness"],
            neuroticism=per_trait["neuroticism"],
        )

    data: Any = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(
                "no PersonaX Summary line, per-trait scores, or JSON object found"
            )
        data = json.loads(match.group(0))

    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object, got {type(data).__name__}")

    # Nested Gemini-style JSON: {"Openness": {"Score": 2, ...}, "Summary": "2-3-3-2-1"}
    lowered = {str(k).lower().replace(" ", "_"): v for k, v in data.items()}
    summary_val = lowered.get("summary")
    if isinstance(summary_val, str):
        sm = re.search(
            r"([0-3])\s*[-–—]\s*([0-3])\s*[-–—]\s*([0-3])"
            r"\s*[-–—]\s*([0-3])\s*[-–—]\s*([0-3])",
            summary_val,
        )
        if sm:
            return BigFiveScores(
                openness=int(sm.group(1)),
                conscientiousness=int(sm.group(2)),
                extraversion=int(sm.group(3)),
                agreeableness=int(sm.group(4)),
                neuroticism=int(sm.group(5)),
            )

    aliases = {
        "openness": ("openness", "o", "open"),
        "conscientiousness": ("conscientiousness", "c", "conscientious"),
        "extraversion": ("extraversion", "e", "extravert", "extroversion"),
        "agreeableness": ("agreeableness", "a", "agreeable"),
        "neuroticism": ("neuroticism", "n", "neurotic"),
    }

    nested_scores: dict[str, int] = {}
    flat_scores: dict[str, int] = {}
    for trait, keys in aliases.items():
        raw = None
        for key in keys:
            if key in lowered:
                raw = lowered[key]
                break
        if raw is None:
            continue
        if isinstance(raw, dict):
            score_raw = None
            for sk in ("score", "Score", "value"):
                if sk in raw:
                    score_raw = raw[sk]
                    break
                if sk.lower() in {str(k).lower(): v for k, v in raw.items()}:
                    score_raw = {str(k).lower(): v for k, v in raw.items()}[sk.lower()]
                    break
            nested_scores[trait] = _coerce_score(score_raw)
        else:
            flat_scores[trait] = _coerce_score(raw)

    if len(nested_scores) == 5:
        return BigFiveScores(
            openness=nested_scores["openness"],
            conscientiousness=nested_scores["conscientiousness"],
            extraversion=nested_scores["extraversion"],
            agreeableness=nested_scores["agreeableness"],
            neuroticism=nested_scores["neuroticism"],
        )

    if len(flat_scores) == 5:
        return BigFiveScores(
            openness=flat_scores["openness"],
            conscientiousness=flat_scores["conscientiousness"],
            extraversion=flat_scores["extraversion"],
            agreeableness=flat_scores["agreeableness"],
            neuroticism=flat_scores["neuroticism"],
        )

    # Partial flat JSON (legacy): missing traits -> 0
    scores = {trait: flat_scores.get(trait, 0) for trait in trait_order}
    if any(v != 0 for v in scores.values()) or flat_scores:
        return BigFiveScores(
            openness=scores["openness"],
            conscientiousness=scores["conscientiousness"],
            extraversion=scores["extraversion"],
            agreeableness=scores["agreeableness"],
            neuroticism=scores["neuroticism"],
        )

    raise ValueError("JSON object found but no Big Five scores could be extracted")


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
        Call Gemini and parse Big Five JSON scores.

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

        # Variant B photo attachment is not wired yet for this smoke test.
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
            return dict(_ZERO_SCORES)

        self.last_usage = extract_usage(response)
        text = self._extract_response_text(response)
        self.last_raw_response = text

        if not text:
            self.last_error = "empty or blocked model response"
            logger.warning(
                "Empty/blocked Gemini response for %s",
                athlete.get("name", "?"),
            )
            return dict(_ZERO_SCORES)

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
            return dict(_ZERO_SCORES)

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
            if not _is_rate_limit_error(exc):
                raise

            delay = _parse_retry_delay_seconds(exc) + _RETRY_BUFFER_SECONDS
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
