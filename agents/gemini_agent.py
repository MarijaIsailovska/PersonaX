"""
Gemini agent — Gemini-2.5-Flash via Google AI Studio.

Uses the current `google.genai` SDK (successor to deprecated google-generativeai).
Returns Big Five scores in {0, 1, 2, 3}. Malformed / refused / empty responses
map to all-zeros (0 = not enough info) so a single bad call cannot crash a batch.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from google import genai

from agents.base_agent import BaseAgent, BigFiveScores
from config.config import GEMINI_MODEL, GOOGLE_API_KEY
from prompts.big_five_prompt import PromptVariant, build_prompt

logger = logging.getLogger(__name__)

_ZERO_SCORES: BigFiveScores = {
    "openness": 0,
    "conscientiousness": 0,
    "extraversion": 0,
    "agreeableness": 0,
    "neuroticism": 0,
}


def compose_biography(athlete: dict[str, Any], biography: str | None = None) -> str:
    """
    Build a text biography from an explicit bio and/or WikiData seed fields.

    Prompt A has no interviews/photos yet, so we surface whatever structured
    fields we already have (name, league, nationality, DOB, teams).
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
    Parse model text into BigFiveScores.

    Accepts raw JSON or markdown-fenced JSON. Missing/invalid traits become 0.
    Raises ValueError only when no JSON object can be located at all.
    """
    cleaned = _strip_code_fences(text)
    data: Any = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("no JSON object found in model response")
        data = json.loads(match.group(0))

    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object, got {type(data).__name__}")

    lowered = {str(k).lower().replace(" ", "_"): v for k, v in data.items()}
    aliases = {
        "openness": ("openness", "o", "open"),
        "conscientiousness": ("conscientiousness", "c", "conscientious"),
        "extraversion": ("extraversion", "e", "extravert", "extroversion"),
        "agreeableness": ("agreeableness", "a", "agreeable"),
        "neuroticism": ("neuroticism", "n", "neurotic"),
    }

    scores: dict[str, int] = {}
    for trait, keys in aliases.items():
        raw = None
        for key in keys:
            if key in lowered:
                raw = lowered[key]
                break
        scores[trait] = _coerce_score(raw)

    return BigFiveScores(
        openness=scores["openness"],
        conscientiousness=scores["conscientiousness"],
        extraversion=scores["extraversion"],
        agreeableness=scores["agreeableness"],
        neuroticism=scores["neuroticism"],
    )


class GeminiAgent(BaseAgent):
    """Scores Big Five traits using Google Gemini-2.5-Flash."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        super().__init__(name="gemini", model=model or GEMINI_MODEL)
        self.api_key = api_key or GOOGLE_API_KEY
        self.last_raw_response: str | None = None
        self.last_error: str | None = None

        if not self.api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
                "Google AI Studio key."
            )

        self._client = genai.Client(api_key=self.api_key)

    def score_athlete(
        self,
        athlete: dict[str, Any],
        variant: PromptVariant,
        *,
        biography: str | None = None,
        photo_path: str | None = None,
        interview_transcript: str | None = None,
        social_media_text: str | None = None,
    ) -> BigFiveScores:
        """
        Call Gemini-2.5-Flash and parse Big Five JSON scores.

        On API failure, refusal, or unparseable output, returns all-zero scores
        (0 = not enough info) and records details on `last_error` /
        `last_raw_response` instead of raising.
        """
        self.last_raw_response = None
        self.last_error = None

        bio = compose_biography(athlete, biography)
        prompt = build_prompt(
            athlete,
            variant,
            biography=bio,
            interview_transcript=interview_transcript,
            social_media_text=social_media_text,
            has_photo=photo_path is not None,
        )

        # Variant B+ photo attachment is not wired yet for this smoke test.
        _ = photo_path

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={
                    "temperature": 0.2,
                    "response_mime_type": "application/json",
                },
            )
        except Exception as exc:  # noqa: BLE001 — batch runs must not crash
            self.last_error = f"API error: {exc}"
            logger.warning(
                "Gemini API error for %s: %s",
                athlete.get("name", "?"),
                exc,
            )
            return dict(_ZERO_SCORES)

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
                "Failed to parse Gemini JSON for %s: %s | raw=%r",
                athlete.get("name", "?"),
                exc,
                text[:300],
            )
            return dict(_ZERO_SCORES)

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
                chunks = [
                    p.text for p in parts if getattr(p, "text", None)
                ]
                if chunks:
                    return "\n".join(chunks).strip()
        except Exception:  # noqa: BLE001
            pass

        return ""
