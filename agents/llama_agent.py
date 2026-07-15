"""
Llama agent — Llama-4-Maverick via the Groq API.
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import BaseAgent, BigFiveScores
from config.config import GROQ_API_KEY, LLAMA_MODEL
from prompts.big_five_prompt import PromptVariant, build_prompt


class LlamaAgent(BaseAgent):
    """Scores Big Five traits using Llama-4-Maverick hosted on Groq."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        super().__init__(name="llama", model=model or LLAMA_MODEL)
        self.api_key = api_key or GROQ_API_KEY
        # TODO: initialize Groq / LangChain ChatGroq client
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
        Call Llama-4-Maverick on Groq and parse Big Five JSON scores.

        TODO:
          - Build prompt via build_prompt(...)
          - Handle photo modality (Groq vision support may be limited —
            document fallback if image cannot be sent)
          - Invoke Groq API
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
            raise RuntimeError("GROQ_API_KEY is not set")

        raise NotImplementedError(
            "LlamaAgent.score_athlete is not implemented yet "
            f"(model={self.model}, variant={variant})"
        )
