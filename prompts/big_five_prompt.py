"""
Big Five (OCEAN) prompt variants for FemAthletePersona.

Prompt text follows PersonaX (arXiv 2509.11362) Appendix A4, Prompt 1,
adapted only for FemAthletePersona athlete fields (name / gender / league /
country). See NOTES.md.

Active modality variants:
  A — biography fields only (baseline; all athletes)
  B — same prompt + photo attached (athletes with a WikiData/Commons portrait)

Fallback: B → A when no usable photo is available.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

PromptVariant = Literal["A", "B"]

logger = logging.getLogger(__name__)

# PersonaX Appendix A4, Prompt 1 — task / instructions / scale / expected format.
# Individual Information fields are filled per athlete at build time.
PERSONAX_PROMPT_1_BODY = """
Task Description: Analyze the Big Five behavior traits of the individual described below. Base the analysis on publicly available information, such as direct quotes from interviews, observed public behavior, documented career patterns, and biographical details. Avoid speculation or information from unreliable gossip sources. The analysis should reflect the public persona, not a definitive psychological diagnosis or clinical evaluation.

Individual Information:
- Name: {name}
- Gender: {gender}
- Description: {league} player, from {country}
{photo_block}
Instructions:
1. For each of the five Big Five behavior traits (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism):
   - Analysis: Provide a concise (1-2 sentences) analysis. If there is sufficient public information, identify specific examples of behaviors, statements, or patterns and explain how they relate to the definition of the trait. If there is insufficient information, state that clearly.
   - Score: Assign a score from 0 to 3 based on the scale below.
   - Justification: Provide a brief (1 sentence) justification for the score, directly referencing the evidence mentioned in the analysis or the lack thereof.
2. Summary: After analyzing all five traits, provide a summary string containing the five scores separated by hyphens.
3. Anonymity: Do not explicitly mention the name of the individual in the output, use pronouns (He/His or She/Her) instead.
4. Distinguishing Scores: When analyzing each trait, carefully consider whether the information is insufficient (Score 0) or if it's present but indecisive (Score 2). If the available information is too sparse or vague to form any meaningful analysis, assign Score 0. If there is sufficient information but it leads to an indecisive conclusion, assign Score 2.
5. Strict Formatting: Adhere EXACTLY to the Expected Output Format below, including line breaks. Do not add any introductory or concluding remarks outside this structure.

Scoring Scale:
0 = Insufficient information — Not enough reliable public information to assess the trait.
1 = Disagree — Clear evidence contradicts the trait
2 = Neutral — Evidence is mixed or the trait is not prominent
3 = Agree — Clear evidence supports the trait

Expected Output Format:
Openness:
- Analysis: [Analysis]
- Score: [0-3]
- Justification: [Justification]
Conscientiousness:
- Analysis: [Analysis]
- Score: [0-3]
- Justification: [Justification]
Extraversion:
- Analysis: [Analysis]
- Score: [0-3]
- Justification: [Justification]
Agreeableness:
- Analysis: [Analysis]
- Score: [0-3]
- Justification: [Justification]
Neuroticism:
- Analysis: [Analysis]
- Score: [0-3]
- Justification: [Justification]
Summary: [ScoreO-ScoreC-ScoreE-ScoreA-ScoreN]
""".strip()

PHOTO_BLOCK_B = (
    "\nAdditional modality (Prompt B):\n"
    "A portrait photograph of the individual is attached to this request as a "
    "separate image part. Use visible appearance/context only as a weak secondary "
    "signal consistent with publicly observable presentation; do not invent "
    "biography from the image alone.\n"
)


@dataclass(frozen=True)
class PromptPackage:
    """
    Fully resolved prompt ready for an agent — no live API calls.

    Agents attach `photo_path` bytes/URL using their own multimodal APIs;
    `text` is the shared PersonaX Prompt 1 body (+ Prompt B photo note).
    """

    requested_variant: PromptVariant
    effective_variant: PromptVariant
    text: str
    photo_path: Path | None
    fallback_reason: str | None

    @property
    def has_photo(self) -> bool:
        return self.photo_path is not None

    def as_openai_user_content(self) -> list[dict[str, Any]]:
        """
        OpenAI Chat Completions multimodal `user` content parts.

        Image is referenced by local path; callers must base64-encode or upload
        before the live API call.
        """
        parts: list[dict[str, Any]] = [{"type": "text", "text": self.text}]
        if self.photo_path is not None:
            parts.append(
                {
                    "type": "image_path",
                    "image_path": str(self.photo_path),
                }
            )
        return parts

    def as_gemini_parts(self) -> list[dict[str, Any]]:
        """
        Google GenAI-style parts list (text + local image path marker).

        Agents replace `image_path` with uploaded/inline image bytes at call time.
        """
        parts: list[dict[str, Any]] = [{"text": self.text}]
        if self.photo_path is not None:
            parts.append({"image_path": str(self.photo_path)})
        return parts


def get_prompt_variant_description(variant: PromptVariant) -> str:
    """Human-readable description of what modalities a variant includes."""
    descriptions: dict[PromptVariant, str] = {
        "A": "biography only (baseline)",
        "B": "biography + photo",
    }
    return descriptions[variant]


def _normalize_photo_path(photo_path: str | Path | None) -> Path | None:
    if photo_path is None:
        return None
    path = Path(photo_path)
    if path.is_file() and path.stat().st_size > 0:
        return path
    return None


def resolve_effective_variant(
    requested: PromptVariant,
    *,
    has_photo: bool,
) -> tuple[PromptVariant, str | None]:
    """
    Choose the richest prompt variant supported by available modalities.

    Fallback chain: B → A.
    """
    if requested == "A":
        return "A", None

    if has_photo:
        return "B", None
    reason = "Prompt B requested but no photo — falling back to A (bio only)"
    logger.info(reason)
    return "A", reason


def _athlete_prompt_fields(athlete: dict[str, Any]) -> dict[str, str]:
    """Map FemAthletePersona athlete dict → PersonaX Individual Information fields."""
    name = str(athlete.get("name") or "Unknown athlete")
    league = str(athlete.get("league") or "Unknown league")
    country = str(
        athlete.get("nationality")
        or athlete.get("country")
        or "Unknown"
    )
    # Cohort is female professional athletes; allow override if seed ever includes sex/gender.
    gender = str(athlete.get("gender") or athlete.get("sex") or "Female")
    return {
        "name": name,
        "gender": gender,
        "league": league,
        "country": country,
    }


def build_prompt_text(
    athlete: dict[str, Any],
    variant: PromptVariant,
    *,
    biography: str | None = None,
    has_photo: bool = False,
) -> str:
    """
    Build PersonaX Prompt 1 text for an already-resolved effective variant.

    `biography` is accepted for call-site compatibility but is not injected into
    the paper template (Individual Information uses name/gender/league/country).
    """
    _ = biography  # reserved for future enrichment; paper Prompt 1 uses structured fields
    fields = _athlete_prompt_fields(athlete)
    photo_block = PHOTO_BLOCK_B if (variant == "B" and has_photo) else ""
    return PERSONAX_PROMPT_1_BODY.format(photo_block=photo_block, **fields)


def build_prompt_package(
    athlete: dict[str, Any],
    requested_variant: PromptVariant,
    *,
    biography: str | None = None,
    photo_path: str | Path | None = None,
) -> PromptPackage:
    """
    Resolve modality fallbacks and build a PromptPackage for agents.

    Safe to call with a missing photo — never raises for that reason;
    degrades B → A and records `fallback_reason`.
    """
    photo = _normalize_photo_path(photo_path)
    bio = biography or athlete.get("biography")

    effective, reason = resolve_effective_variant(
        requested_variant,
        has_photo=photo is not None,
    )

    use_photo = effective == "B" and photo is not None

    text = build_prompt_text(
        athlete,
        effective,
        biography=bio if isinstance(bio, str) else None,
        has_photo=use_photo,
    )

    return PromptPackage(
        requested_variant=requested_variant,
        effective_variant=effective,
        text=text,
        photo_path=photo if use_photo else None,
        fallback_reason=reason,
    )


def build_prompt(
    athlete: dict[str, Any],
    variant: PromptVariant,
    *,
    biography: str | None = None,
    has_photo: bool = False,
    photo_path: str | Path | None = None,
    interview_transcript: str | None = None,
    social_media_text: str | None = None,
) -> str:
    """
    Backwards-compatible text builder.

    Prefer `build_prompt_package` for Prompt B (photo path + fallback).
    """
    _ = interview_transcript, social_media_text

    if photo_path is not None or variant == "B":
        if photo_path is None and has_photo:
            effective, _reason = resolve_effective_variant("B", has_photo=True)
            return build_prompt_text(
                athlete,
                effective,
                biography=biography,
                has_photo=True,
            )
        package = build_prompt_package(
            athlete,
            variant,
            biography=biography,
            photo_path=photo_path,
        )
        return package.text

    return build_prompt_text(
        athlete,
        variant,
        biography=biography,
        has_photo=has_photo,
    )


def _self_test() -> None:
    athlete = {
        "name": "Test Athlete",
        "league": "WNBA",
        "wikidata_id": "Q1",
        "nationality": "United States",
    }
    bio = "Name: Test Athlete\nLeague: WNBA"

    pkg_a = build_prompt_package(athlete, "A", biography=bio)
    assert pkg_a.effective_variant == "A" and pkg_a.photo_path is None
    assert "Task Description:" in pkg_a.text
    assert "Name: Test Athlete" in pkg_a.text
    assert "Gender: Female" in pkg_a.text
    assert "WNBA player, from United States" in pkg_a.text
    assert "Summary: [ScoreO-ScoreC-ScoreE-ScoreA-ScoreN]" in pkg_a.text
    assert "Respond with JSON only." not in pkg_a.text

    pkg_b = build_prompt_package(athlete, "B", biography=bio, photo_path=None)
    assert pkg_b.effective_variant == "A"
    assert pkg_b.fallback_reason and "falling back to A" in pkg_b.fallback_reason

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as fh:
        fh.write(b"fake-image-bytes")
        tmp = Path(fh.name)
    try:
        pkg_b_ok = build_prompt_package(
            athlete,
            "B",
            biography=bio,
            photo_path=tmp,
        )
        assert pkg_b_ok.effective_variant == "B", pkg_b_ok
        assert pkg_b_ok.photo_path == tmp
        assert pkg_b_ok.fallback_reason is None
        assert "image_path" in str(pkg_b_ok.as_openai_user_content())
        assert any("image_path" in p for p in pkg_b_ok.as_gemini_parts())
        assert "Additional modality (Prompt B)" in pkg_b_ok.text
        assert "portrait photograph" in pkg_b_ok.text
    finally:
        tmp.unlink(missing_ok=True)

    print("prompts/big_five_prompt.py self-test: PASS")


if __name__ == "__main__":
    _self_test()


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
