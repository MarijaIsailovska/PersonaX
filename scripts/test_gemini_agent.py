"""
End-to-end smoke test: GeminiAgent + Prompt A on a small multi-league sample.

Success criteria for this test
------------------------------
1. Every sampled athlete gets a complete, valid 5-score JSON response
   (openness, conscientiousness, extraversion, agreeableness, neuroticism),
   each in {0, 1, 2, 3}. Parse failures / refusals surface as all-zeros rather
   than crashing the run — but a healthy run should have few or no all-zero rows
   for well-known athletes.
2. Scores are not degenerate: not every athlete (or every trait) sharing the
   exact same pattern (e.g. all 2s). Some variation across people/traits is
   expected if the model is using bio content.
3. Spot-check `raw_response` in the saved JSON: values should relate to the
   WikiData bio fields we sent (name, league, nationality, teams), not look
   like a generic copy-paste for every athlete. (Prompt A is the PersonaX
   Analysis/Score/Justification format; scores come from the Summary line.)
4. Token usage + estimated cost are recorded per row; failed calls are not
   counted as spend. A projection for all athletes is printed at the end.

Usage
-----
  1. Copy .env.example -> .env and set GOOGLE_API_KEY (Google AI Studio).
  2. pip install google-genai python-dotenv
  3. python -u scripts/test_gemini_agent.py
  4. python -u scripts/test_gemini_agent.py --limit 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Project root on sys.path for `python scripts/test_gemini_agent.py`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agents.gemini_agent import GeminiAgent
from prompts.big_five_prompt import compose_biography
from agents.gemini_usage import CostTracker
from config.config import (
    GEMINI_MIN_REQUEST_INTERVAL_SECONDS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)

INPUT_PATH = RAW_DATA_DIR / "wikidata_test_results.json"
OUTPUT_PATH = PROCESSED_DATA_DIR / "gemini_test_results.json"

# Mix of well-known and lesser-known athletes across leagues.
# First five match scripts/test_all_agents.py for cross-agent comparison.
# Names must match WikiData labels in the feasibility JSON.
SAMPLE_NAMES = [
    # Cross-agent comparison set (--limit 5)
    "Caitlin Clark",       # WNBA
    "Serena Williams",     # WTA
    "Alex Morgan",         # NWSL
    "Merle Barth",         # Frauen-Bundesliga (lesser-known)
    "Sarah Bujold",        # PWHL (lesser-known)
    # Extra well-known / thinner bios for fuller smoke runs
    "Nelly Korda",         # LPGA
    "Alexia Putellas",     # WSL
    "Hilary Knight",       # PWHL
    "Jamie Redd",          # WNBA (earlier era)
    "Meghan Cox",          # NWSL
]

DELAY_SECONDS = float(GEMINI_MIN_REQUEST_INTERVAL_SECONDS)


def load_athletes_by_name(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_name: dict[str, dict] = {}
    for league_block in payload.get("leagues", []):
        for athlete in league_block.get("athletes", []):
            name = athlete.get("name")
            if name:
                by_name[name] = athlete
    return by_name


def count_unique_athletes(path: Path) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return len(
        {
            a["wikidata_id"]
            for block in payload.get("leagues", [])
            for a in block.get("athletes", [])
            if a.get("wikidata_id")
        }
    )


def select_sample(by_name: dict[str, dict], *, limit: int | None = None) -> list[dict]:
    selected: list[dict] = []
    missing: list[str] = []
    for name in SAMPLE_NAMES:
        athlete = by_name.get(name)
        if athlete is None:
            missing.append(name)
            continue
        selected.append(athlete)
        if limit is not None and len(selected) >= limit:
            break
    if missing:
        print(f"Warning: not found in WikiData dump, skipping: {', '.join(missing)}")
    min_needed = 1 if limit is not None else 5
    if len(selected) < min_needed:
        raise RuntimeError(
            f"Need at least {min_needed} athlete(s) for the smoke test, found {len(selected)}"
        )
    return selected


def print_table(rows: list[dict]) -> None:
    headers = ("Name", "League", "O", "C", "E", "A", "N", "Status")
    name_w = max(len(headers[0]), max(len(r["name"]) for r in rows))
    league_w = max(len(headers[1]), max(len(r["league"]) for r in rows))
    fmt = f"{{:<{name_w}}}  {{:<{league_w}}}  {{:>2}} {{:>2}} {{:>2}} {{:>2}} {{:>2}}  {{}}"
    print()
    print(fmt.format(*headers))
    print("-" * (name_w + league_w + 22))
    for r in rows:
        s = r["scores"]
        print(
            fmt.format(
                r["name"],
                r["league"],
                s["openness"],
                s["conscientiousness"],
                s["extraversion"],
                s["agreeableness"],
                s["neuroticism"],
                r["status"],
            )
        )


def score_patterns_degenerate(rows: list[dict]) -> bool:
    """True if every successful row shares an identical OCEAN tuple."""
    patterns = [
        tuple(r["scores"][k] for k in (
            "openness",
            "conscientiousness",
            "extraversion",
            "agreeableness",
            "neuroticism",
        ))
        for r in rows
        if r["status"] == "ok"
    ]
    if len(patterns) < 2:
        return False
    return len(set(patterns)) == 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GeminiAgent Prompt A smoke test")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Score only the first N athletes from SAMPLE_NAMES (default: all)",
    )
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    print("=" * 60)
    print("FemAthletePersona — Gemini agent smoke test (Prompt A)")
    print("=" * 60)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_PATH}. Run scraping/wikidata_scraper.py first."
        )

    by_name = load_athletes_by_name(INPUT_PATH)
    total_athletes = count_unique_athletes(INPUT_PATH)
    sample = select_sample(by_name, limit=args.limit)
    print(f"Scoring {len(sample)} athletes with delay={DELAY_SECONDS:.2f}s between calls")

    agent = GeminiAgent(auto_resolve_model=False, print_available_models=False)
    tracker = CostTracker(model=agent.model)
    results: list[dict] = []

    for i, athlete in enumerate(sample):
        bio = compose_biography(athlete)
        print(f"\n[{i + 1}/{len(sample)}] {athlete['name']} ({athlete['league']})...")
        scores = agent.score_athlete(athlete, "A", biography=bio)

        all_zero = all(scores[t] == 0 for t in scores)
        status = "ok"
        if agent.last_error:
            status = "error_fallback_zeros"
        elif all_zero:
            status = "all_zero"

        usage = agent.last_usage
        cost = tracker.add(usage)

        row = {
            "name": athlete["name"],
            "wikidata_id": athlete.get("wikidata_id"),
            "league": athlete["league"],
            "biography_sent": bio,
            "prompt_variant": "A",
            "model": agent.model,
            "scores": scores,
            "status": status,
            "error": agent.last_error,
            "usage": usage,
            "cost_usd": cost,
            "raw_response": agent.last_raw_response,
        }
        results.append(row)
        usage_txt = (
            f" | tokens in={usage['prompt_tokens']} out={usage['output_tokens']} "
            f"think={usage['thinking_tokens']}"
            if usage
            else " | no usage (not billed)"
        )
        print(f"  -> {scores} [{status}]{usage_txt}")

        if i < len(sample) - 1:
            time.sleep(DELAY_SECONDS)

    print_table(results)

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_err = sum(1 for r in results if r["status"] == "error_fallback_zeros")
    degenerate = score_patterns_degenerate(results)

    print()
    print("Smoke-test checklist:")
    print(f"  valid non-error rows: {n_ok}/{len(results)}")
    print(f"  API/parse fallbacks:  {n_err}/{len(results)}")
    print(f"  identical score pattern across all ok rows: {degenerate}")
    if n_ok == len(results) and not degenerate:
        print("  verdict: PASS (parseable + non-degenerate)")
    elif n_ok >= min(5, len(results)) and not degenerate:
        print("  verdict: PARTIAL PASS (enough valid rows, some issues)")
    else:
        print("  verdict: INSPECT — check errors / degeneracy / raw_response fields")

    tracker.print_summary(total_athletes)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": agent.model,
        "prompt_variant": "A",
        "n_athletes": len(results),
        "delay_seconds": DELAY_SECONDS,
        "usage_totals": {
            "billed_calls": tracker.n_calls,
            "prompt_tokens": tracker.prompt_tokens,
            "output_tokens": tracker.output_tokens,
            "thinking_tokens": tracker.thinking_tokens,
            "estimated_cost_usd": tracker.cost_usd if tracker.priced else None,
        },
        "results": results,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
