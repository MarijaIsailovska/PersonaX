"""
Parse an LLM answer into Big Five scores (0-3).

Shared by every agent. Preferred format is the PersonaX Prompt 1 `Summary: O-C-E-A-N`
line; per-trait `- Score:` lines and legacy JSON are accepted as fallbacks.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agents.base_agent import BigFiveScores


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
