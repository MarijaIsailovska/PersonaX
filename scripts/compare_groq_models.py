"""
Pilot: can qwen/qwen3.8-27b replace openai/gpt-oss-120b as the third agent?

Uses the same 20 athletes as scripts/compare_thinking.py (read by wikidata_id
from data/processed/thinking_comparison_raw.jsonl) and compares against the
Gemini default-thinking scores saved there — no new Gemini calls.

Per athlete:
  - Prompt A, qwen/qwen3.8-27b
  - Prompt A, openai/gpt-oss-120b
  - Prompt B (bio + photo, 512px data URL), qwen/qwen3.8-27b — only if a photo exists

Every call is logged by GroqAgent to data/processed/groq_usage_log.jsonl and
every result is appended to data/processed/groq_pilot_raw.jsonl before it is
printed. Earlier successful results in the raw file are reused (--fresh to
ignore). Requests are paced per model against the per-minute token limit, and
the run stops cleanly before a daily request/token limit is reached.

Usage:
  python -u scripts/compare_groq_models.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from prompts.big_five_prompt import compose_biography
from agents.groq_agent import GroqAgent, is_daily_limit_error
from config.config import BIG_FIVE_TRAITS, PHOTOS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from scraping.photo_scraper import existing_photo_path
from scripts.make_sample import MANIFEST_PATH, load_sample_athletes

QWEN = "qwen/qwen3.8-27b"
GPT_OSS = "openai/gpt-oss-120b"
GEMINI_MODEL_ID = "gemini-3.6-flash"

THINKING_RAW = PROCESSED_DATA_DIR / "thinking_comparison_raw.jsonl"
PILOT_RAW = PROCESSED_DATA_DIR / "groq_pilot_raw.jsonl"
USAGE_LOG = PROCESSED_DATA_DIR / "groq_usage_log.jsonl"
SEED_PATH = RAW_DATA_DIR / "wikidata_test_results.json"

TPM_LIMIT = 8_000
RPD_LIMIT = 1_000
TPD_LIMIT = 200_000  # assumed; Groq does not return a daily token header
TPM_HEADROOM = 0.9
DAILY_MARGIN_REQUESTS = 5
DEFAULT_EST_TOKENS = {"A": 2_500, "B": 3_500}
SAMPLE_SIZE = 1_050
SAMPLE_WITH_PHOTO = 599

SUMMARY_RE = re.compile(
    r"Summary:\s*\[?\s*([0-3])\s*[-–—]\s*([0-3])\s*[-–—]\s*([0-3])"
    r"\s*[-–—]\s*([0-3])\s*[-–—]\s*([0-3])",
    re.IGNORECASE,
)


class DailyLimitReached(Exception):
    pass


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_gemini_default(path: Path) -> tuple[list[str], dict[str, dict]]:
    """Athlete order and latest successful Gemini default-thinking scores."""
    order: list[str] = []
    scores: dict[str, dict] = {}
    for rec in read_jsonl(path):
        if rec.get("setting") != "default" or rec.get("model") != GEMINI_MODEL_ID:
            continue
        qid = rec["wikidata_id"]
        if qid not in order:
            order.append(qid)
        if rec.get("status") != "error_fallback_zeros" and rec.get("usage"):
            scores[qid] = rec["scores"]
    return order, scores


class Pacer:
    """Per-model sliding 60 s token window plus rolling 24 h request/token totals."""

    def __init__(self, usage_log: Path) -> None:
        self.minute: dict[str, deque[tuple[float, int]]] = {}
        self.day: dict[str, list[tuple[datetime, int]]] = {}
        self.avg: dict[tuple[str, str], list[int]] = {}
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        for rec in read_jsonl(usage_log):
            t = datetime.fromisoformat(rec["time"])
            if t >= cutoff:
                tokens = (rec.get("usage") or {}).get("total_tokens", 0)
                self.day.setdefault(rec["model"], []).append((t, tokens))

    def estimate(self, model: str, variant: str) -> int:
        seen = self.avg.get((model, variant))
        return int(sum(seen) / len(seen)) if seen else DEFAULT_EST_TOKENS[variant]

    def day_totals(self, model: str) -> tuple[int, int]:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        rows = [r for r in self.day.get(model, []) if r[0] >= cutoff]
        return len(rows), sum(t for _, t in rows)

    def before_call(self, model: str, variant: str) -> None:
        est = self.estimate(model, variant)
        reqs, toks = self.day_totals(model)
        if reqs >= RPD_LIMIT - DAILY_MARGIN_REQUESTS:
            raise DailyLimitReached(f"{model}: {reqs} requests in last 24h (limit {RPD_LIMIT})")
        if toks + est > TPD_LIMIT:
            raise DailyLimitReached(f"{model}: {toks:,} tokens in last 24h (+{est:,} est > {TPD_LIMIT:,})")
        window = self.minute.setdefault(model, deque())
        budget = TPM_LIMIT * TPM_HEADROOM
        while True:
            now = time.monotonic()
            while window and now - window[0][0] >= 60:
                window.popleft()
            used = sum(t for _, t in window)
            if used + est <= budget or not window:
                return
            wait = 60 - (now - window[0][0]) + 0.5
            print(f"    [pace] {model}: {used:,}+{est:,} tokens in last minute; waiting {wait:.0f}s")
            time.sleep(wait)

    def after_call(self, model: str, variant: str, usage: dict | None, rate: dict) -> None:
        tokens = (usage or {}).get("total_tokens", 0)
        self.minute.setdefault(model, deque()).append((time.monotonic(), tokens))
        self.day.setdefault(model, []).append((datetime.now(timezone.utc), tokens))
        if usage:
            self.avg.setdefault((model, variant), []).append(tokens)
        remaining = rate.get("x-ratelimit-remaining-requests")
        if remaining is not None and int(remaining) <= DAILY_MARGIN_REQUESTS:
            raise DailyLimitReached(f"{model}: only {remaining} requests left today (header)")


def classify(agent: GroqAgent, scores: dict) -> str:
    if agent.last_usage is None:
        return "api_error"
    if agent.last_error:
        return "error_fallback_zeros"
    if all(v == 0 for v in scores.values()):
        return "all_zero"
    return "ok"


def summary_parsed(raw: str | None, scores: dict) -> bool:
    if not raw:
        return False
    text = raw.rsplit("</think>", 1)[-1]
    m = SUMMARY_RE.search(text)
    return bool(m) and [int(g) for g in m.groups()] == [scores[t] for t in BIG_FIVE_TRAITS]


def agreement(pairs: list[tuple[dict, dict]]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    n = len(pairs)
    for trait in BIG_FIVE_TRAITS:
        d = [abs(a[trait] - b[trait]) for a, b in pairs]
        out[trait] = (100 * sum(x == 0 for x in d) / n, sum(d) / n) if n else (0.0, 0.0)
    d = [abs(a[t] - b[t]) for a, b in pairs for t in BIG_FIVE_TRAITS]
    out["ALL"] = (100 * sum(x == 0 for x in d) / len(d), sum(d) / len(d)) if d else (0.0, 0.0)
    return out


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Groq third-agent pilot: qwen vs gpt-oss")
    p.add_argument("--fresh", action="store_true", help="Ignore earlier results in the raw file")
    args = p.parse_args()

    order, gemini = load_gemini_default(THINKING_RAW)
    if not order:
        print(f"No Gemini default-thinking records in {THINKING_RAW}; run compare_thinking.py first.")
        return 1
    by_qid = {a["wikidata_id"]: a for a in load_sample_athletes(MANIFEST_PATH, SEED_PATH)}
    athletes = [by_qid[q] for q in order if q in by_qid]

    agents = {m: GroqAgent(model=m, usage_log_path=USAGE_LOG) for m in (QWEN, GPT_OSS)}
    jobs = (("qwen_A", QWEN, "A"), ("gptoss_A", GPT_OSS, "A"), ("qwen_B", QWEN, "B"))

    cached: dict[tuple[str, str], dict] = {}
    if not args.fresh:
        for rec in read_jsonl(PILOT_RAW):
            if rec.get("status") != "api_error":
                cached[(rec["wikidata_id"], rec["job"])] = rec
    pacer = Pacer(USAGE_LOG)

    print("=" * 78)
    print(f"Groq third-agent pilot — {len(athletes)} athletes (same as compare_thinking)")
    print(f"Limits per model: {TPM_LIMIT:,} TPM, {RPD_LIMIT:,} RPD, {TPD_LIMIT:,} TPD (assumed)")
    for m in (QWEN, GPT_OSS):
        reqs, toks = pacer.day_totals(m)
        print(f"  {m}: already used in last 24h: {reqs} requests, {toks:,} tokens")
    if cached:
        print(f"Reusing {len(cached)} saved results from {PILOT_RAW.name} (--fresh to ignore)")
    print("=" * 78)

    results: dict[tuple[str, str], dict] = {}
    stopped = None
    try:
        for i, athlete in enumerate(athletes, 1):
            qid = athlete["wikidata_id"]
            photo = existing_photo_path(PHOTOS_DIR, qid)
            bio = compose_biography(athlete)
            print(f"[{i:>2}/{len(athletes)}] {str(athlete.get('name'))[:28]:<28} "
                  f"{athlete.get('league', ''):<17} photo={'yes' if photo else 'no'}")
            for job, model, variant in jobs:
                if variant == "B" and photo is None:
                    continue
                if (qid, job) in cached:
                    rec = cached[(qid, job)]
                    results[(qid, job)] = rec
                    print(f"    {job:<9} {' '.join(str(rec['scores'][t]) for t in BIG_FIVE_TRAITS)}"
                          f"  ({rec['status']}, reused)")
                    continue
                pacer.before_call(model, variant)
                agent = agents[model]
                scores = agent.score_athlete(
                    athlete, variant, biography=bio,
                    photo_path=str(photo) if variant == "B" else None,
                )
                status = classify(agent, scores)
                rec = {
                    "saved_at": datetime.now(timezone.utc).isoformat(),
                    "wikidata_id": qid,
                    "name": athlete.get("name"),
                    "league": athlete.get("league"),
                    "job": job,
                    "model": model,
                    "variant": agent.last_effective_variant,
                    "photo": photo.name if (variant == "B" and photo) else None,
                    "scores": scores,
                    "status": status,
                    "summary_parsed": summary_parsed(agent.last_raw_response, scores),
                    "error": agent.last_error,
                    "usage": agent.last_usage,
                    "rate_limits": agent.last_rate_limits,
                    "raw_response": agent.last_raw_response,
                }
                append_jsonl(PILOT_RAW, rec)
                results[(qid, job)] = rec
                u = rec["usage"] or {}
                print(f"    {job:<9} {' '.join(str(scores[t]) for t in BIG_FIVE_TRAITS)}"
                      f"  ({status}, prompt={u.get('prompt_tokens', '-')}, "
                      f"compl={u.get('completion_tokens', '-')}, "
                      f"reason={u.get('reasoning_tokens', '-')})")
                if status == "api_error" and is_daily_limit_error(agent.last_error):
                    raise DailyLimitReached(f"{model}: API reported a daily limit")
                if status == "api_error":
                    print(f"      error: {str(agent.last_error)[:160]}")
                pacer.after_call(model, variant, agent.last_usage, agent.last_rate_limits)
    except DailyLimitReached as exc:
        stopped = str(exc)
        print(f"\nStopping cleanly: {stopped}")
    except KeyboardInterrupt:
        stopped = "interrupted"
        print("\nInterrupted — summarizing completed calls.")

    # ---- per model / prompt stats ----
    print("\n" + "=" * 78)
    print("Per model / prompt")
    print(f"{'Job':<10} {'Calls':>5} {'API err':>7} {'Parsed':>8} {'All-zero':>9} "
          f"{'Prompt':>7} {'Compl':>7} {'Reason':>7} {'Total':>7}")
    print("-" * 78)
    avg_total: dict[str, float] = {}
    for job, _, _ in jobs:
        recs = [r for (q, j), r in results.items() if j == job]
        answered = [r for r in recs if r["status"] != "api_error"]
        us = [r["usage"] for r in answered if r["usage"]]
        n = len(answered)
        parsed = 100 * sum(r["summary_parsed"] for r in answered) / n if n else 0.0
        zero = 100 * sum(r["status"] == "all_zero" for r in answered) / n if n else 0.0
        avg_total[job] = mean([u["total_tokens"] for u in us])
        print(f"{job:<10} {len(recs):>5} {len(recs) - n:>7} {parsed:>7.1f}% {zero:>8.1f}% "
              f"{mean([u['prompt_tokens'] for u in us]):>7.0f} "
              f"{mean([u['completion_tokens'] for u in us]):>7.0f} "
              f"{mean([u['reasoning_tokens'] for u in us]):>7.0f} {avg_total[job]:>7.0f}")

    photo_pairs = [
        (results[(q, "qwen_B")]["usage"]["prompt_tokens"], results[(q, "qwen_A")]["usage"]["prompt_tokens"])
        for (q, j) in list(results) if j == "qwen_B"
        and (q, "qwen_A") in results
        and results[(q, "qwen_B")]["usage"] and results[(q, "qwen_A")]["usage"]
    ]
    photo_extra = mean([b - a for b, a in photo_pairs])
    print(f"\nExtra prompt tokens for the photo (qwen B minus A, {len(photo_pairs)} athletes): "
          f"{photo_extra:,.0f} per call")

    # ---- agreement ----
    def valid(q: str, job: str) -> dict | None:
        r = results.get((q, job))
        return r["scores"] if r and r["status"] in ("ok", "all_zero") else None

    def gem(q: str, _job: str) -> dict | None:
        return gemini.get(q)

    comparisons = (
        ("qwen A vs gpt-oss A", lambda q: valid(q, "qwen_A"), lambda q: valid(q, "gptoss_A")),
        ("qwen A vs Gemini default", lambda q: valid(q, "qwen_A"), lambda q: gem(q, "")),
        ("gpt-oss A vs Gemini default", lambda q: valid(q, "gptoss_A"), lambda q: gem(q, "")),
        ("qwen B vs qwen A (photo)", lambda q: valid(q, "qwen_B"), lambda q: valid(q, "qwen_A")),
    )
    print()
    header = "".join(f"{t[:5].capitalize():>13}" for t in BIG_FIVE_TRAITS) + f"{'ALL':>13}"
    print(f"Per-trait agreement: exact match % / mean |diff|")
    print(f"{'Comparison':<29} {'n':>3}{header}")
    print("-" * (33 + 13 * 6))
    agreement_out: dict[str, Any] = {}
    for label, fa, fb in comparisons:
        pairs = [(fa(q), fb(q)) for q in order if fa(q) is not None and fb(q) is not None]
        stats = agreement(pairs)
        agreement_out[label] = {"n": len(pairs), **{k: list(v) for k, v in stats.items()}}
        cells = "".join(f"{f'{m:.0f}% / {d:.2f}':>13}" for m, d in stats.values())
        print(f"{label:<29} {len(pairs):>3}{cells}")

    # ---- capacity ----
    print("\nDaily capacity per model (limits: "
          f"{TPD_LIMIT:,} tokens/day assumed, {RPD_LIMIT:,} requests/day)")
    for job, label in (("qwen_A", "qwen A"), ("gptoss_A", "gpt-oss A"), ("qwen_B", "qwen B")):
        tok = avg_total.get(job) or 0
        per_day = min(TPD_LIMIT / tok, RPD_LIMIT) if tok else 0
        n_needed = SAMPLE_WITH_PHOTO if job == "qwen_B" else SAMPLE_SIZE
        days = n_needed / per_day if per_day else float("inf")
        print(f"  {label:<10} ~{tok:,.0f} tokens/call -> {per_day:,.0f} athletes/day; "
              f"{n_needed:,} athletes -> {days:.1f} days")
    qa, qb = avg_total.get("qwen_A") or 0, avg_total.get("qwen_B") or 0
    if qa and qb:
        tokens_needed = SAMPLE_SIZE * qa + SAMPLE_WITH_PHOTO * qb
        calls_needed = SAMPLE_SIZE + SAMPLE_WITH_PHOTO
        days = max(tokens_needed / TPD_LIMIT, calls_needed / RPD_LIMIT)
        print(f"  qwen A+B on the full sample ({SAMPLE_SIZE:,} A + {SAMPLE_WITH_PHOTO} B calls, "
              f"same model budget): {tokens_needed:,.0f} tokens -> {days:.1f} days")

    if stopped:
        print(f"\nRun stopped early: {stopped}")
    print(f"\nRaw results: {PILOT_RAW}")
    print(f"Usage log:   {USAGE_LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
