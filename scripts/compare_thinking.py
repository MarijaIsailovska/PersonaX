"""
Compare Gemini thinking levels on the first N athletes of the shared sample.

Each athlete is scored twice with the PersonaX Prompt A:
  - default thinking (model default; gemini-3.6-flash = "medium")
  - reduced thinking (--reduced, default "minimal" — the lowest level the
    model supports; it cannot be turned off fully)

Prints per-trait agreement (exact match %, mean absolute difference) over
athletes where both calls succeeded, plus tokens and estimated cost per
setting. Stops early if the estimated total cost reaches --max-cost.
Raw outputs are saved to data/processed/thinking_comparison.json.

Usage:
  python -u scripts/compare_thinking.py
  python -u scripts/compare_thinking.py --n 20 --reduced low
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agents.gemini_agent import GeminiAgent
from prompts.big_five_prompt import compose_biography
from agents.gemini_usage import CostTracker
from config.config import (
    BIG_FIVE_TRAITS,
    GEMINI_MIN_REQUEST_INTERVAL_SECONDS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from scripts.make_sample import MANIFEST_PATH, load_sample_athletes

SEED_PATH = RAW_DATA_DIR / "wikidata_test_results.json"
OUTPUT_PATH = PROCESSED_DATA_DIR / "thinking_comparison.json"
RAW_PATH = PROCESSED_DATA_DIR / "thinking_comparison_raw.jsonl"
FULL_SEED_SIZE = 9121


def append_raw(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_raw_cache(path: Path, model: str) -> dict[tuple[str, str], dict]:
    """Latest billed, successfully parsed call per (wikidata_id, setting) for `model`."""
    cache: dict[tuple[str, str], dict] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("model") != model or rec.get("usage") is None:
            continue
        if rec.get("status") == "error_fallback_zeros":
            continue
        run = {k: rec[k] for k in
               ("thinking_level", "scores", "status", "error", "usage", "cost_usd", "raw_response")}
        cache[(rec["wikidata_id"], rec["setting"])] = run
    return cache


def score_once(agent: GeminiAgent, tracker: CostTracker, athlete: dict, bio: str) -> dict:
    scores = agent.score_athlete(athlete, "A", biography=bio)
    usage = agent.last_usage
    cost = tracker.add(usage)
    if agent.last_error:
        status = "error_fallback_zeros"
    elif all(v == 0 for v in scores.values()):
        status = "all_zero"
    else:
        status = "ok"
    return {
        "thinking_level": agent.thinking_level or "default",
        "scores": scores,
        "status": status,
        "error": agent.last_error,
        "usage": usage,
        "cost_usd": cost,
        "raw_response": agent.last_raw_response,
    }


def agreement(pairs: list[tuple[dict, dict]]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    n = len(pairs)
    for trait in BIG_FIVE_TRAITS:
        diffs = [abs(a[trait] - b[trait]) for a, b in pairs]
        stats[trait] = {
            "exact_match_pct": 100 * sum(d == 0 for d in diffs) / n if n else 0.0,
            "mean_abs_diff": sum(diffs) / n if n else 0.0,
        }
    all_diffs = [abs(a[t] - b[t]) for a, b in pairs for t in BIG_FIVE_TRAITS]
    stats["ALL"] = {
        "exact_match_pct": 100 * sum(d == 0 for d in all_diffs) / len(all_diffs)
        if all_diffs else 0.0,
        "mean_abs_diff": sum(all_diffs) / len(all_diffs) if all_diffs else 0.0,
    }
    return stats


def zero_rate(score_dicts: list[dict]) -> float:
    vals = [s[t] for s in score_dicts for t in BIG_FIVE_TRAITS]
    return 100 * sum(v == 0 for v in vals) / len(vals) if vals else 0.0


def print_cost_table(trackers: dict[str, CostTracker], sample_size: int) -> None:
    print()
    print(f"{'Setting':<16} {'Calls':>5} {'Prompt':>8} {'Output':>8} {'Think':>8} "
          f"{'Cost $':>8} {'$/athl':>8} {f'$ {sample_size} smp':>11} {'$ 9,121':>8}")
    print("-" * 88)
    for label, t in trackers.items():
        per = t.avg_cost_per_athlete
        print(f"{label:<16} {t.n_calls:>5} {t.prompt_tokens:>8,} {t.output_tokens:>8,} "
              f"{t.thinking_tokens:>8,} {t.cost_usd:>8.4f} {per:>8.5f} "
              f"{per * sample_size:>11.2f} {per * FULL_SEED_SIZE:>8.2f}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Default vs reduced Gemini thinking")
    p.add_argument("--sample", type=Path, default=MANIFEST_PATH)
    p.add_argument("--n", type=int, default=20, help="First N manifest athletes")
    p.add_argument("--reduced", default="minimal", choices=("minimal", "low"),
                   help="Reduced thinking level to compare against the default")
    p.add_argument("--max-cost", type=float, default=0.40,
                   help="Stop when estimated total cost (USD) reaches this")
    p.add_argument("--output", type=Path, default=OUTPUT_PATH)
    p.add_argument("--raw", type=Path, default=RAW_PATH,
                   help="Append-only JSONL; every API result is written here before printing")
    p.add_argument("--fresh", action="store_true",
                   help="Do not reuse earlier successful calls from --raw")
    args = p.parse_args()

    sample = load_sample_athletes(args.sample, SEED_PATH)
    sample_size = len(sample)
    athletes = sample[: args.n]

    default_agent = GeminiAgent(auto_resolve_model=False, thinking_level=None)
    reduced_agent = GeminiAgent(auto_resolve_model=False, thinking_level=args.reduced)
    labels = ("default", args.reduced)
    trackers = {
        labels[0]: CostTracker(model=default_agent.model),
        labels[1]: CostTracker(model=reduced_agent.model),
    }
    interval = float(GEMINI_MIN_REQUEST_INTERVAL_SECONDS)

    print("=" * 72)
    print(f"Thinking comparison — {len(athletes)} athletes, model {default_agent.model}")
    print(f"default (model default = medium) vs {args.reduced}; "
          f"cost limit ${args.max_cost:.2f}")
    print("=" * 72)

    cached = {} if args.fresh else load_raw_cache(args.raw, default_agent.model)
    if cached:
        print(f"Reusing {len(cached)} saved calls from {args.raw} (use --fresh to ignore)")
    new_spend = 0.0

    rows: list[dict[str, Any]] = []
    stopped_reason = None
    try:
        for i, athlete in enumerate(athletes, 1):
            bio = compose_biography(athlete)
            qid = athlete["wikidata_id"]
            row: dict[str, Any] = {
                "name": athlete.get("name"),
                "wikidata_id": qid,
                "league": athlete.get("league"),
                "biography_sent": bio,
                "runs": {},
            }
            for label, agent in ((labels[0], default_agent), (labels[1], reduced_agent)):
                run = cached.get((qid, label))
                if run is not None:
                    trackers[label].add(run["usage"])
                    run = {**run, "reused": True}
                else:
                    run = score_once(agent, trackers[label], athlete, bio)
                    new_spend += run["cost_usd"] or 0.0
                    append_raw(args.raw, {
                        "saved_at": datetime.now(timezone.utc).isoformat(),
                        "model": agent.model,
                        "wikidata_id": qid,
                        "name": athlete.get("name"),
                        "league": athlete.get("league"),
                        "setting": label,
                        **run,
                    })
                    time.sleep(interval)
                row["runs"][label] = run
            rows.append(row)

            d, r = row["runs"][labels[0]], row["runs"][labels[1]]
            fmt = lambda s: " ".join(str(s[t]) for t in BIG_FIVE_TRAITS)  # noqa: E731
            think = lambda x: (x["usage"] or {}).get("thinking_tokens", "-")  # noqa: E731
            print(f"[{i:>2}/{len(athletes)}] {str(row['name'])[:24]:<24} {row['league']:<17} "
                  f"default {fmt(d['scores'])} ({d['status']}, think={think(d)}) | "
                  f"{args.reduced} {fmt(r['scores'])} ({r['status']}, think={think(r)})")

            if new_spend >= args.max_cost:
                stopped_reason = f"cost limit ${args.max_cost:.2f} reached (${new_spend:.4f})"
                print(f"\nStopping early: {stopped_reason}")
                break
    except KeyboardInterrupt:
        stopped_reason = "interrupted"
        print("\nInterrupted — summarizing completed athletes.")
    except Exception as exc:  # keep already-paid results
        stopped_reason = f"error: {exc!r}"
        print(f"\nStopping on unexpected error: {exc!r} — summarizing completed athletes.")

    pairs = [
        (row["runs"][labels[0]]["scores"], row["runs"][labels[1]]["scores"])
        for row in rows
        if all(row["runs"][lb]["status"] != "error_fallback_zeros" for lb in labels)
    ]
    stats = agreement(pairs)

    print()
    print(f"Per-trait agreement, default vs {args.reduced} "
          f"({len(pairs)} athletes where both calls succeeded)")
    print(f"{'Trait':<20} {'Exact match':>12} {'Mean |diff|':>12}")
    print("-" * 46)
    for trait, s in stats.items():
        print(f"{trait:<20} {s['exact_match_pct']:>11.1f}% {s['mean_abs_diff']:>12.2f}")

    print()
    print(f"Share of 0 (insufficient info) scores: default "
          f"{zero_rate([a for a, _ in pairs]):.1f}% | {args.reduced} "
          f"{zero_rate([b for _, b in pairs]):.1f}%")

    print_cost_table(trackers, sample_size)
    total_cost = sum(t.cost_usd for t in trackers.values())
    print(f"\nEstimated cost of all calls in this comparison: ${total_cost:.4f}")
    print(f"New spend in this run (excludes reused calls):  ${new_spend:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": default_agent.model,
        "settings": {"default": "model default (medium)", "reduced": args.reduced},
        "n_requested": args.n,
        "n_completed": len(rows),
        "n_compared": len(pairs),
        "stopped_reason": stopped_reason,
        "new_spend_usd": new_spend,
        "agreement": stats,
        "totals": {
            label: {
                "calls": t.n_calls,
                "prompt_tokens": t.prompt_tokens,
                "output_tokens": t.output_tokens,
                "thinking_tokens": t.thinking_tokens,
                "cost_usd": t.cost_usd,
            }
            for label, t in trackers.items()
        },
        "results": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved raw outputs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
