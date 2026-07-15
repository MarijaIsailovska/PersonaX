"""
OpenAI agent — ChatGPT-4o-latest via the OpenAI API.
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import BaseAgent, BigFiveScores
from config.config import OPENAI_API_KEY, OPENAI_MODEL
from prompts.big_five_prompt import PromptVariant, build_prompt


class OpenAIAgent(BaseAgent):
    """Scores Big Five traits using OpenAI's ChatGPT-4o-latest model."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        super().__init__(name="openai", model=model or OPENAI_MODEL)
        self.api_key = api_key or OPENAI_API_KEY
        # TODO: initialize OpenAI / LangChain chat client when wiring API calls
        self._client = None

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
        Call ChatGPT-4o-latest and parse Big Five JSON scores.

        TODO:
          - Build prompt via build_prompt(...)
          - Attach photo for variants B/C/D if photo_path is set
          - Invoke OpenAI API (LangChain ChatOpenAI or openai SDK)
          - Parse JSON response into BigFiveScores
          - Return self.validate_scores(...)
        """
        _prompt = build_prompt(
            athlete,
            variant,
            biography=biography,
            interview_transcript=interview_transcript,
            social_media_text=social_media_text,
            has_photo=photo_path is not None,
        )
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        # Placeholder until Month 2 agent wiring
        raise NotImplementedError(
            "OpenAIAgent.score_athlete is not implemented yet "
            f"(model={self.model}, variant={variant})"
        )
