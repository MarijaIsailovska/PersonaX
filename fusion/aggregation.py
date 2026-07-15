"""
Fusion layer: aggregate Big Five scores across independent LLM agents.

Primary strategy for FemAthletePersona: majority voting per trait.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from agents.base_agent import BigFiveScores
from config.config import BIG_FIVE_TRAITS


def majority_vote(scores_list: Iterable[BigFiveScores]) -> BigFiveScores:
    """
    Aggregate multiple agents' Big Five scores via per-trait majority vote.

    Ties: TODO — decide policy (e.g. prefer median, or mark as 0 / uncertain).

    Args:
        scores_list: Iterable of BigFiveScores from independent agents
            (expected: OpenAI, Gemini, Llama).

    Returns:
        Single BigFiveScores dict with majority-voted integers in 0–3.
    """
    scores = list(scores_list)
    if not scores:
        raise ValueError("majority_vote requires at least one score dict")

    aggregated: dict[str, int] = {}
    for trait in BIG_FIVE_TRAITS:
        votes = [s[trait] for s in scores]  # type: ignore[literal-required]
        # Most common vote; Counter.most_common breaks ties by first-seen order
        winner, _count = Counter(votes).most_common(1)[0]
        # TODO: explicit tie-breaking policy when all three disagree
        aggregated[trait] = winner

    return BigFiveScores(
        openness=aggregated["openness"],
        conscientiousness=aggregated["conscientiousness"],
        extraversion=aggregated["extraversion"],
        agreeableness=aggregated["agreeableness"],
        neuroticism=aggregated["neuroticism"],
    )


def vote_agreement(scores_list: Iterable[BigFiveScores]) -> dict[str, float]:
    """
    Fraction of agents agreeing with the majority vote, per trait.

    Useful later for consistency / modality-effect analysis.

    TODO: implement fully once scoring pipeline is live.
    """
    scores = list(scores_list)
    if not scores:
        return {trait: 0.0 for trait in BIG_FIVE_TRAITS}

    agreement: dict[str, float] = {}
    for trait in BIG_FIVE_TRAITS:
        votes = [s[trait] for s in scores]  # type: ignore[literal-required]
        _winner, count = Counter(votes).most_common(1)[0]
        agreement[trait] = count / len(votes)
    return agreement
