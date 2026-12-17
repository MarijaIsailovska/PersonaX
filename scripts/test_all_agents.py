"""
Multi-agent smoke test: Gemini + OpenAI + Groq on the same athlete sample.

Athletes come from the shared sample manifest (--sample, default
data/processed/sample_manifest.json), in manifest order, so every agent sees
exactly the same athletes. --limit takes the first N (default 5; 0 = whole
sample). This script has no checkpoint — use it for small comparisons.

Agents whose API keys are missing are skipped (not crashed). The third agent
is GroqAgent (openai/gpt-oss-120b) — Groq's recommended replacement for the
deprecated Llama-4-Maverick; see NOTES.md.

Usage
-----
  python -u scripts/test_all_agents.py
  python -u scripts/test_all_agents.py --limit 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agents.base_agent import BigFiveScores
from agents.gemini_agent import GeminiAgent
from prompts.big_five_prompt import compose_biography
from agents.groq_agent import GroqAgent
from agents.openai_agent import OpenAIAgent
from config.config import (
    GOOGLE_API_KEY,
    GROQ_API_KEY,
    LLM_DELAY_SECONDS,
    OPENAI_API_KEY,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from fusion.aggregation import fuse_available, majority_vote, vote_agreement
from scripts.make_sample import MANIFEST_PATH, load_sample_athletes, verify_manifest_hash

INPUT_PATH = RAW_DATA_DIR / "wikidata_test_results.json"
OUTPUT_PATH = PROCESSED_DATA_DIR / "all_agents_test_results.json"
DEFAULT_LIMIT = 5

DELAY_SECONDS = max(float(LLM_DELAY_SECONDS), 15.0)

_PLACEHOLDER_MARKERS = ("your_", "xxx", "changeme", "placeholder")


def _key_ready(value: str | None) -> bool:
    if not value or not value.strip():
        return False
    lowered = value.strip().lower()
    return not any(m in lowered for m in _PLACEHOLDER_MARKERS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-agent Prompt A smoke test")
    p.add_argument(
        "--sample",
        type=Path,
        default=MANIFEST_PATH,
        help="Sample manifest (scripts/make_sample.py); athletes scored in its order",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Score the first N manifest athletes (default {DEFAULT_LIMIT}; 0 = all)",
    )
    return p.parse_args()


def demo_majority_vote() -> None:
    """Hardcoded fusion check — no API calls."""
    print("=" * 60)
    print("Fusion demo — majority_vote (hardcoded, no API)")
    print("=" * 60)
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
    fused = majority_vote([gemini, openai, groq])
    print("gemini:", gemini)
    print("openai:", openai)
    print("groq:  ", groq)
    print("fused: ", fused)
    print("agree: ", vote_agreement([gemini, openai, groq]))
    fused_partial, used = fuse_available(
        {"gemini": gemini, "openai": None, "groq": groq}
    )
    print(f"partial fuse (openai=None) used={used}: {fused_partial}")
    expected = {
        "openness": 3,
        "conscientiousness": 3,
        "extraversion": 2,
        "agreeableness": 2,
        "neuroticism": 1,
    }
    assert fused == expected, f"unexpected fused scores: {fused}"
    print("majority_vote: PASS\n")


def print_comparison(results: list[dict[str, Any]], agent_names: list[str]) -> None:
    print()
    print("Per-athlete agent comparison (O C E A N)")
    print("-" * 72)
    for row in results:
        print(f"{row['name']} ({row['league']})")
        for name in agent_names:
            block = row["agents"].get(name)
            if block is None:
                print(f"  {name:8s}  skipped — no API key")
                continue
            if block.get("skipped"):
                print(f"  {name:8s}  skipped — {block.get('reason', 'no API key')}")
                continue
            s = block["scores"]
            print(
                f"  {name:8s}  "
                f"{s['openness']} {s['conscientiousness']} {s['extraversion']} "
                f"{s['agreeableness']} {s['neuroticism']}  [{block['status']}]"
            )
        if row.get("fused"):
            f = row["fused"]
            print(
                f"  {'fused':8s}  "
                f"{f['openness']} {f['conscientiousness']} {f['extraversion']} "
                f"{f['agreeableness']} {f['neuroticism']}  "
                f"(from: {', '.join(row.get('fused_from', []))})"
            )
        print()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    print(f"Sample manifest SHA-256 verified: {verify_manifest_hash(args.sample)}")
    demo_majority_vote()

    print("=" * 60)
    print("FemAthletePersona — multi-agent smoke test (Prompt A)")
    print("=" * 60)

    sample = load_sample_athletes(args.sample, INPUT_PATH)
    if args.limit > 0:
        sample = sample[: args.limit]
    print(f"Sample manifest: {args.sample}")
    print(f"Sample size: {len(sample)} athletes (manifest order)")
    print(f"Inter-call delay: {DELAY_SECONDS:.1f}s (Gemini free-tier courtesy)")

    # Build agents — OpenAI/Groq construct fine without keys.
    agents: dict[str, Any] = {}
    skip_reasons: dict[str, str] = {}

    if _key_ready(GOOGLE_API_KEY):
        agents["gemini"] = GeminiAgent(
            auto_resolve_model=False,
            print_available_models=False,
        )
    else:
        skip_reasons["gemini"] = "no API key"
        print("gemini: skipped — no API key")

    openai_agent = OpenAIAgent()
    if openai_agent.has_api_key:
        agents["openai"] = openai_agent
        print(f"openai: ready ({openai_agent.model})")
    else:
        skip_reasons["openai"] = "no API key"
        print("openai: skipped — no API key")

    groq_agent = GroqAgent()
    if groq_agent.has_api_key:
        agents["groq"] = groq_agent
        print(f"groq:   ready ({groq_agent.model})")
    else:
        skip_reasons["groq"] = "no API key"
        print("groq:   skipped — no API key")

    agent_order = ["gemini", "openai", "groq"]
    results: list[dict[str, Any]] = []
    call_count = 0

    for i, athlete in enumerate(sample):
        bio = compose_biography(athlete)
        print(f"\n[{i + 1}/{len(sample)}] {athlete['name']} ({athlete['league']})...")
        per_agent: dict[str, Any] = {}
        score_map: dict[str, BigFiveScores | None] = {}

        for name in agent_order:
            if name in skip_reasons:
                per_agent[name] = {"skipped": True, "reason": skip_reasons[name]}
                score_map[name] = None
                print(f"  {name}: skipped — no API key")
                continue

            agent = agents[name]
            if call_count > 0:
                time.sleep(DELAY_SECONDS)

            scores = agent.score_athlete(athlete, "A", biography=bio)
            call_count += 1
            all_zero = all(scores[t] == 0 for t in scores)
            status = "ok"
            if getattr(agent, "last_error", None):
                status = "error_fallback_zeros"
            elif all_zero:
                status = "all_zero"

            per_agent[name] = {
                "model": agent.model,
                "scores": scores,
                "status": status,
                "error": getattr(agent, "last_error", None),
                "usage": getattr(agent, "last_usage", None),
                "raw_response": getattr(agent, "last_raw_response", None),
            }
            score_map[name] = scores
            print(f"  {name}: {scores} [{status}]")

        fused = None
        fused_from: list[str] = []
        available = {k: v for k, v in score_map.items() if v is not None}
        if available:
            fused, fused_from = fuse_available(score_map)
            print(f"  fused ({', '.join(fused_from)}): {fused}")

        results.append(
            {
                "name": athlete["name"],
                "wikidata_id": athlete.get("wikidata_id"),
                "league": athlete["league"],
                "biography_sent": bio,
                "prompt_variant": "A",
                "agents": per_agent,
                "fused": fused,
                "fused_from": fused_from,
            }
        )

    print_comparison(results, agent_order)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "prompt_variant": "A",
        "n_athletes": len(results),
        "agents_run": list(agents.keys()),
        "agents_skipped": skip_reasons,
        "delay_seconds": DELAY_SECONDS,
        "results": results,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
