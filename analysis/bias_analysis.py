"""
Bias analysis: compare FemAthletePersona (female) vs AthlePersona (male) results.

The original paper noted the absence of female athletes as a limitation; this
module will quantify gender differences in LLM-inferred Big Five distributions.
"""

from __future__ import annotations

from typing import Any

from config.config import MALE_LEAGUE_COUNTERPARTS


def load_male_athlepersona(path: str | None = None) -> list[dict[str, Any]]:
    """
    Load male AthlePersona trait scores for comparison.

    TODO:
      - Accept HuggingFace dataset id or local JSON/CSV path
      - Normalize schema to match FemAthletePersona records
    """
    raise NotImplementedError("load_male_athlepersona not implemented yet")


def compare_trait_distributions(
    female_scores: list[dict[str, Any]],
    male_scores: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Compare Big Five score distributions between female and male cohorts.

    TODO:
      - Per-trait histograms / summary stats
      - Significance tests (e.g. Mann–Whitney, chi-square on discrete 0–3)
      - Optional league-paired comparisons via MALE_LEAGUE_COUNTERPARTS
    """
    _ = MALE_LEAGUE_COUNTERPARTS  # referenced for future paired analyses
    raise NotImplementedError("compare_trait_distributions not implemented yet")


def modality_bias_summary(
    female_by_variant: dict[str, list[dict[str, Any]]],
    male_by_variant: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """
    Summarize whether modality (A vs B) shifts traits differently by gender.

    TODO: implement once both pipelines produce variant-tagged scores.
    """
    raise NotImplementedError("modality_bias_summary not implemented yet")
