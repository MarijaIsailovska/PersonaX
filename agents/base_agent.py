"""
Abstract base class for LLM personality-scoring agents.

Every concrete agent (OpenAI, Gemini, Llama/Groq) must implement `score_athlete`,
returning integer Big Five scores in {0, 1, 2, 3} for O, C, E, A, N.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypedDict

from prompts.big_five_prompt import PromptVariant


class BigFiveScores(TypedDict):
    """Big Five trait scores on the 0–3 AthlePersona scale."""

    openness: int
    conscientiousness: int
    extraversion: int
    agreeableness: int
    neuroticism: int


class BaseAgent(ABC):
    """
    Interface for an independent LLM agent that infers Big Five traits.

    Subclasses wrap a specific provider/model and must return structured scores.
    """

    name: str
    model: str

    def __init__(self, name: str, model: str) -> None:
        self.name = name
        self.model = model

    @abstractmethod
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
        Score an athlete's Big Five traits for a given modality prompt variant.

        Args:
            athlete: Athlete metadata dict (name, wikidata_id, league, ...).
            variant: Prompt variant A/B/C/D.
            biography: Optional biography text override.
            photo_path: Optional local path to athlete photo (variants B+).
            interview_transcript: Optional interview text (variants C+).
            social_media_text: Optional social media text (variant D).

        Returns:
            BigFiveScores with each trait in {0, 1, 2, 3}.
        """
        ...

    def validate_scores(self, scores: BigFiveScores) -> BigFiveScores:
        """
        Ensure all traits are present and in {0, 1, 2, 3}.

        Raises:
            ValueError: If a trait is missing or out of range.
        """
        required = (
            "openness",
            "conscientiousness",
            "extraversion",
            "agreeableness",
            "neuroticism",
        )
        for trait in required:
            if trait not in scores:
                raise ValueError(f"{self.name}: missing trait '{trait}'")
            value = scores[trait]  # type: ignore[literal-required]
            if not isinstance(value, int) or value not in (0, 1, 2, 3):
                raise ValueError(
                    f"{self.name}: trait '{trait}' must be int in 0–3, got {value!r}"
                )
        return scores
