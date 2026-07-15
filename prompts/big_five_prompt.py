"""
Big Five (OCEAN) prompt variants for FemAthletePersona.

Scoring scale (per trait, per LLM):
  0 = not enough information
  1 = disagree
  2 = neutral
  3 = agree

Variants:
  A — biography only (baseline, matches original AthlePersona paper)
  B — biography + photo
  C — biography + photo + interview transcript
  D — biography + photo + interview + social media
"""

from __future__ import annotations

from typing import Any, Literal

PromptVariant = Literal["A", "B", "C", "D"]

TRAIT_INSTRUCTIONS = """
Score each Big Five trait on a 0–3 scale:
  0 = not enough information to judge
  1 = disagree (athlete does NOT exhibit this trait)
  2 = neutral
  3 = agree (athlete exhibits this trait)

Traits:
  - openness
  - conscientiousness
  - extraversion
  - agreeableness
  - neuroticism

Return ONLY a JSON object with those five keys and integer scores.
""".strip()


def build_prompt(
    athlete: dict[str, Any],
    variant: PromptVariant,
    *,
    biography: str | None = None,
    interview_transcript: str | None = None,
    social_media_text: str | None = None,
    has_photo: bool = False,
) -> str:
    """
    Build a structured Big Five scoring prompt for the given modality variant.

    Args:
        athlete: Athlete metadata (name, league, nationality, etc.).
        variant: One of A/B/C/D controlling which modalities are included.
        biography: Free-text biography (required for all variants in practice).
        interview_transcript: Optional interview text (variants C, D).
        social_media_text: Optional social posts (variant D).
        has_photo: Whether an image will be attached separately by the agent (B+).

    Returns:
        Prompt string to send to an LLM agent.
    """
    name = athlete.get("name", "Unknown athlete")
    league = athlete.get("league", "Unknown league")
    parts: list[str] = [
        f"You are scoring Big Five personality traits for professional athlete "
        f"{name} ({league}).",
        "",
        TRAIT_INSTRUCTIONS,
        "",
        "=== Available modalities ===",
    ]

    # Variant A: biography only
    bio = biography or athlete.get("biography") or athlete.get("name", "")
    parts.append(f"[Biography]\n{bio}")

    if variant in ("B", "C", "D"):
        # TODO: agents attach the actual image bytes/URL separately
        photo_note = (
            "[Photo] An athlete photo is attached to this request."
            if has_photo
            else "[Photo] Photo modality requested but no image was provided."
        )
        parts.append(photo_note)

    if variant in ("C", "D"):
        interview = interview_transcript or athlete.get("interview") or ""
        parts.append(
            f"[Interview transcript]\n{interview}"
            if interview
            else "[Interview transcript]\n(none available)"
        )

    if variant == "D":
        social = social_media_text or athlete.get("social_media") or ""
        parts.append(
            f"[Social media]\n{social}"
            if social
            else "[Social media]\n(none available)"
        )

    parts.append("")
    parts.append("Respond with JSON only.")
    return "\n".join(parts)


def get_prompt_variant_description(variant: PromptVariant) -> str:
    """Human-readable description of what modalities a variant includes."""
    descriptions: dict[PromptVariant, str] = {
        "A": "biography only (baseline)",
        "B": "biography + photo",
        "C": "biography + photo + interview transcript",
        "D": "biography + photo + interview + social media",
    }
    return descriptions[variant]
