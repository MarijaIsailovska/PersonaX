"""
FemAthletePersona entry point.

Pipeline (Month 1–3):
  1. Scraping   — WikiData seed + photo enrichment (bios, portraits)
  2. Scoring    — three independent LLM agents × prompt variants A–B
  3. Fusion     — majority vote across agents
  4. Analysis   — modality independence tests + gender bias vs AthlePersona
  5. Publish    — GitHub + HuggingFace Datasets (later)

Modality scope: Prompt A (bio only) and Prompt B (bio+photo). See NOTES.md.

For now this is a stub that documents the stages; flesh out incrementally.
"""

from __future__ import annotations

from config.config import LEAGUE_QIDS, PROMPT_VARIANTS, RAW_DATA_DIR


def run_scraping() -> None:
    """Stage 1: collect athlete identities and multimodal content."""
    # TODO: WikidataScraper().scrape(save_path=RAW_DATA_DIR / "wikidata_athletes.json")
    # TODO: per-league enrichment scrapers (start with WNBAScraper)
    print("[TODO] scraping — WikiData seed + bio/photo enrichment")
    print(f"       leagues configured: {', '.join(LEAGUE_QIDS)}")


def run_scoring() -> None:
    """Stage 2: score Big Five traits with OpenAI, Gemini, and Groq agents."""
    # TODO: load processed athletes
    # TODO: for each athlete × variant in PROMPT_VARIANTS:
    #         OpenAIAgent / GeminiAgent / GroqAgent .score_athlete(...)
    # TODO: persist raw per-agent scores under data/processed/
    print("[TODO] scoring — 3 LLM agents × prompt variants A–B")
    print(f"       variants: {', '.join(PROMPT_VARIANTS)}")


def run_fusion() -> None:
    """Stage 3: majority-vote aggregation across the three agents."""
    # TODO: load per-agent scores
    # TODO: fusion.aggregation.majority_vote(...)
    # TODO: save fused trait values
    print("[TODO] fusion — majority voting across agents")


def run_analysis() -> None:
    """Stage 4: statistical tests, bias analysis, and figures."""
    # TODO: analysis.statistical_tests.run_all_independence_tests(...)
    # TODO: analysis.bias_analysis.compare_trait_distributions(...)
    # TODO: analysis.visualization.* plots
    print("[TODO] analysis — independence tests + gender bias + plots")


def main() -> None:
    print("=" * 60)
    print("FemAthletePersona")
    print("=" * 60)
    run_scraping()
    run_scoring()
    run_fusion()
    run_analysis()
    print("=" * 60)
    print("Done (stub). Implement stages incrementally.")
    print(f"Raw data dir: {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()
