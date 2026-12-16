"""
Fusion layer: aggregate Big Five scores across independent LLM agents.

Primary strategy for FemAthletePersona: majority voting per trait.
Works with any non-empty subset of agents (1–3+) so partial runs
(e.g. Gemini-only before OpenAI/Groq keys exist) still fuse cleanly.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

from agents.base_agent import BigFiveScores
from config.config import BIG_FIVE_TRAITS


def majority_vote(scores_list: Iterable[BigFiveScores]) -> BigFiveScores:
    """
    Aggregate multiple agents' Big Five scores via per-trait majority vote.

    Tie-break: Counter.most_common keeps the first-seen winning value among
    ties (stable for a fixed agent order). When all three disagree, the first
    agent's score for that trait wins — documented limitation until a
    median/uncertain policy is chosen.

    Args:
        scores_list: Iterable of BigFiveScores from independent agents.

    Returns:
        Single BigFiveScores dict with majority-voted integers in 0–3.
    """
    scores = list(scores_list)
    if not scores:
        raise ValueError("majority_vote requires at least one score dict")

    aggregated: dict[str, int] = {}
    for trait in BIG_FIVE_TRAITS:
        votes = [s[trait] for s in scores]  # type: ignore[literal-required]
        winner, _count = Counter(votes).most_common(1)[0]
        aggregated[trait] = winner

    return BigFiveScores(
        openness=aggregated["openness"],
        conscientiousness=aggregated["conscientiousness"],
        extraversion=aggregated["extraversion"],
        agreeableness=aggregated["agreeableness"],
        neuroticism=aggregated["neuroticism"],
    )


def fuse_available(
    agent_scores: Mapping[str, BigFiveScores | None],
) -> tuple[BigFiveScores, list[str]]:
    """
    Majority-vote over whichever agents produced scores (skip None / missing).

    Args:
        agent_scores: e.g. {"gemini": {...}, "openai": None, "groq": {...}}

    Returns:
        (fused_scores, list of agent names that contributed)
    """
    contributing = [name for name, scores in agent_scores.items() if scores is not None]
    if not contributing:
        raise ValueError("fuse_available requires at least one non-None agent score")
    fused = majority_vote(agent_scores[name] for name in contributing)  # type: ignore[misc]
    return fused, contributing


def vote_agreement(scores_list: Iterable[BigFiveScores]) -> dict[str, float]:
    """Fraction of agents agreeing with the majority vote, per trait."""
    scores = list(scores_list)
    if not scores:
        return {trait: 0.0 for trait in BIG_FIVE_TRAITS}

    agreement: dict[str, float] = {}
    for trait in BIG_FIVE_TRAITS:
        votes = [s[trait] for s in scores]  # type: ignore[literal-required]
        _winner, count = Counter(votes).most_common(1)[0]
        agreement[trait] = count / len(votes)
    return agreement


def _demo() -> None:
    """Hardcoded multi-agent example — run: python -m fusion.aggregation"""
    gemini: BigFiveScores = {
        "openness": 3,
        "conscientiousness": 3,
        "extraversion": 2,
        "agreeableness": 2,
        "neuroticism": 1,
    }
    openai: BigFiveScores = {
        "openness": 3,
        "conscientiousness": 2,
        "extraversion": 2,
        "agreeableness": 3,
        "neuroticism": 1,
    }
    groq: BigFiveScores = {
        "openness": 2,
        "conscientiousness": 3,
        "extraversion": 2,
        "agreeableness": 2,
        "neuroticism": 0,
    }

    print("Three agents:")
    print("  gemini:", gemini)
    print("  openai:", openai)
    print("  groq:  ", groq)
    fused = majority_vote([gemini, openai, groq])
    print("  fused: ", fused)
    print("  agreement:", vote_agreement([gemini, openai, groq]))

    print("\nGemini + Groq only (OpenAI missing):")
    fused2, used = fuse_available({"gemini": gemini, "openai": None, "groq": groq})
    print("  used:  ", used)
    print("  fused: ", fused2)

    # Expected: O=3 (2/3), C=3 (2/3), E=2 (3/3), A=2 (2/3), N=1 (2/3)
    expected = {
        "openness": 3,
        "conscientiousness": 3,
        "extraversion": 2,
        "agreeableness": 2,
        "neuroticism": 1,
    }
    assert fused == expected, f"majority_vote mismatch: {fused} != {expected}"
    print("\nmajority_vote demo: PASS")


if __name__ == "__main__":
    _demo()
