"""
Gemini Big Five scoring (Prompt A) over the shared sample, with checkpoint/resume.

Scores exactly the athletes in the sample manifest (--sample, default
data/processed/sample_manifest.json), in manifest order — the same athletes
and order every other agent uses. Build it with scripts/make_sample.py.

Writes one JSONL record per athlete to data/processed/gemini_full_results.jsonl
immediately after scoring so crashes / Ctrl+C lose at most the in-flight athlete.
Only checkpoint rows from the current GEMINI_MODEL count as done; rows from
other models (e.g. the old gemini-flash-latest test rows) are ignored.

Pacing / budget (configurable in config/config.py / .env):
  - GEMINI_RPM / GEMINI_RPD: Tier 1 local pacing caps (defaults 300 / 10,000).
  - GEMINI_MAX_COST_USD (default 4.00): stop cleanly once the estimated
    cumulative cost (this run + cost_usd already recorded in the checkpoint)
    reaches the limit. The checkpoint stays intact; re-run to resume.

API failures (401/403/429/503 fallbacks) are logged but NOT checkpointed, so a
re-run retries those athletes. They carry no usage and are never counted as spend.

Usage
-----
  # Validation pass (first 100 unfinished athletes)
  python -u scripts/run_gemini_full.py --limit 100

  # Full corpus
  python -u scripts/run_gemini_full.py

  # Progress anytime
  python scripts/summarize_gemini_full.py
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from zoneinfo import ZoneInfo

    _PT = ZoneInfo("America/Los_Angeles")
except Exception:  # noqa: BLE001 — Windows without tzdata fallback
    _PT = timezone.utc

from agents.gemini_agent import GeminiAgent
from prompts.big_five_prompt import compose_biography
from agents.gemini_usage import CostTracker
from config.config import (
    GEMINI_MAX_COST_USD,
    GEMINI_MIN_REQUEST_INTERVAL_SECONDS,
    GEMINI_MODEL,
    GEMINI_RPD,
    GEMINI_RPM,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from scripts.make_sample import MANIFEST_PATH, load_sample_athletes, verify_manifest_hash

INPUT_PATH = RAW_DATA_DIR / "wikidata_test_results.json"
RESULTS_PATH = PROCESSED_DATA_DIR / "gemini_full_results.jsonl"
ERRORS_PATH = PROCESSED_DATA_DIR / "gemini_full_errors.log"
PROGRESS_EVERY = 100
MAX_CONSECUTIVE_API_ERRORS = 10

REQUEST_INTERVAL = float(GEMINI_MIN_REQUEST_INTERVAL_SECONDS)


class GracefulStop(Exception):
    """Raised when a clean shutdown was requested (SIGINT / quota / cost limit)."""


def pacific_today() -> str:
    return datetime.now(_PT).date().isoformat()


def iter_checkpoint(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_checkpoint_state(
    path: Path, day: str, model: str
) -> tuple[set[str], int, float, int]:
    """
    Return (done_ids, requests on Pacific `day`, recorded cost_usd, ignored rows)
    counting only rows scored with `model`.
    """
    done: set[str] = set()
    today = 0
    cost = 0.0
    ignored = 0
    for row in iter_checkpoint(path) or []:
        if row.get("model") != model:
            ignored += 1
            continue
        qid = row.get("wikidata_id")
        if qid:
            done.add(qid)
        cost += float(row.get("cost_usd") or 0.0)
        scored_at = row.get("scored_at")
        if not scored_at:
            continue
        try:
            dt = datetime.fromisoformat(scored_at)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt.astimezone(_PT).date().isoformat() == day:
                today += 1
        except ValueError:
            continue
    return done, today, cost, ignored


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def append_error_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{ts} {message}\n")
        fh.flush()


def classify_status(scores: dict[str, int], last_error: str | None) -> str:
    if last_error:
        return "error_fallback_zeros"
    if all(scores.get(t, 0) == 0 for t in scores):
        return "all_zero"
    return "ok"


def is_daily_quota_error(exc_or_msg: Any) -> bool:
    text = str(exc_or_msg).lower()
    markers = (
        "perday",
        "per day",
        "requests per day",
        "rpd",
        "daily quota",
        "quota exceeded",
        "generaterequestsperday",
    )
    return any(m in text for m in markers)


def format_eta(seconds: float) -> str:
    if seconds < 0 or seconds != seconds:  # NaN
        return "unknown"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Full Gemini Prompt-A scoring run")
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of *new* athletes to score this invocation (for validation)",
    )
    p.add_argument(
        "--sample",
        type=Path,
        default=MANIFEST_PATH,
        help="Sample manifest (scripts/make_sample.py); athletes scored in its order",
    )
    p.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="Path to WikiData feasibility JSON (seed records for the manifest IDs)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=RESULTS_PATH,
        help="JSONL checkpoint / results path",
    )
    p.add_argument(
        "--errors",
        type=Path,
        default=ERRORS_PATH,
        help="Append-only error log path",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        default=PROGRESS_EVERY,
        help="Print progress + running cost every N newly scored athletes",
    )
    p.add_argument(
        "--max-cost",
        type=float,
        default=GEMINI_MAX_COST_USD,
        help="Stop when estimated cumulative cost (USD) reaches this value",
    )
    return p.parse_args()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    print(f"Sample manifest SHA-256 verified: {verify_manifest_hash(args.sample)}")
    stop_requested = False

    def _handle_sigint(signum: int, frame: Any) -> None:  # noqa: ARG001
        nonlocal stop_requested
        if stop_requested:
            print("\n[run] Second interrupt — forcing exit after current athlete.")
        else:
            print(
                "\n[run] Ctrl+C received — will stop after the current athlete "
                "and flush checkpoint."
            )
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sigint)
    if hasattr(signal, "SIGTERM"):
        try:
            signal.signal(signal.SIGTERM, _handle_sigint)
        except Exception:  # noqa: BLE001
            pass

    if not args.input.exists():
        print(f"Missing input: {args.input}", file=sys.stderr)
        return 1

    today = pacific_today()
    try:
        all_athletes = load_sample_athletes(args.sample, args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    sample_ids = {a["wikidata_id"] for a in all_athletes}
    done_ids, used_today, recorded_cost, ignored_rows = load_checkpoint_state(
        args.output, today, GEMINI_MODEL
    )
    done_ids &= sample_ids
    pending = [a for a in all_athletes if a.get("wikidata_id") not in done_ids]
    if args.limit is not None:
        pending = pending[: max(args.limit, 0)]
    remaining_today = max(GEMINI_RPD - used_today, 0)
    already_done = len(done_ids)

    print("=" * 64)
    print("FemAthletePersona — Gemini full run (Prompt A)")
    print("=" * 64)
    print(f"Sample manifest:         {args.sample}")
    print(f"Sample athletes:         {len(all_athletes):,}")
    print(f"Already checkpointed:    {already_done:,}  (model {GEMINI_MODEL})")
    if ignored_rows:
        print(f"Ignored checkpoint rows: {ignored_rows:,}  (other models; will not count as done)")
    print(f"Queued this invocation:  {len(pending):,}"
          + (f" (--limit {args.limit})" if args.limit is not None else ""))
    print(f"Output JSONL:            {args.output}")
    print(f"Error log:               {args.errors}")
    print(
        f"Pacing (Tier 1 caps):    {GEMINI_RPM} RPM, "
        f"{GEMINI_RPD:,} RPD, interval={REQUEST_INTERVAL:.2f}s"
    )
    print(f"Pacific date:            {today}  (used today: {used_today:,}, "
          f"budget left: {remaining_today:,})")
    print(f"Cost already recorded:   ${recorded_cost:.4f}  "
          f"(limit ${args.max_cost:.2f})")
    print("=" * 64)

    if not pending:
        print("Nothing to do — all queued athletes already checkpointed.")
        return 0
    if remaining_today <= 0:
        print(f"Local RPD cap ({GEMINI_RPD:,}) reached for {today}. Re-run tomorrow.")
        return 0
    if recorded_cost >= args.max_cost:
        print(
            f"Recorded cost ${recorded_cost:.4f} already >= limit ${args.max_cost:.2f}. "
            "Raise GEMINI_MAX_COST_USD (or --max-cost) to continue."
        )
        return 0

    agent = GeminiAgent(auto_resolve_model=False, print_available_models=False)
    print(f"Model: {agent.model}")
    tracker = CostTracker(model=agent.model, baseline_cost_usd=recorded_cost)
    if not tracker.priced:
        print(
            f"WARNING: no pricing configured for {agent.model}; "
            "cost limit cannot be enforced."
        )

    n_ok = n_zero = n_err = n_api_fail = 0
    consecutive_api_errors = 0
    scored_this_run = 0
    started = time.monotonic()
    last_request_ended = 0.0

    try:
        for athlete in pending:
            if stop_requested:
                raise GracefulStop("interrupt")

            if used_today >= GEMINI_RPD:
                print(f"\n[run] Hit local RPD cap ({GEMINI_RPD:,}) for {today}.")
                raise GracefulStop("daily_rpd_budget")

            qid = athlete["wikidata_id"]
            if qid in done_ids:
                continue

            if last_request_ended > 0:
                wait = REQUEST_INTERVAL - (time.monotonic() - last_request_ended)
                if wait > 0:
                    end = time.monotonic() + wait
                    while time.monotonic() < end:
                        if stop_requested:
                            raise GracefulStop("interrupt")
                        time.sleep(min(0.5, end - time.monotonic()))

            bio = compose_biography(athlete)
            name = athlete.get("name", qid)
            league = athlete.get("league", "?")

            try:
                scores = agent.score_athlete(athlete, "A", biography=bio)
            except Exception as exc:  # noqa: BLE001 — never kill the whole run
                agent.last_error = f"EXCEPTION: {exc}"
                agent.last_raw_response = None
                agent.last_usage = None
                scores = {}
            last_request_ended = time.monotonic()
            used_today += 1

            usage = agent.last_usage
            if usage is None:
                # API failure (401/403/429/503/...): not billed, not checkpointed.
                n_api_fail += 1
                consecutive_api_errors += 1
                append_error_log(
                    args.errors,
                    f"{qid} | {name} | {league} | API_FAILURE | {agent.last_error}",
                )
                if agent.last_error and is_daily_quota_error(agent.last_error):
                    print(f"\n[run] Quota signal from API for {name}: {agent.last_error}")
                    raise GracefulStop("quota_api")
                if consecutive_api_errors >= MAX_CONSECUTIVE_API_ERRORS:
                    print(
                        f"\n[run] {consecutive_api_errors} consecutive API failures; "
                        f"last error: {agent.last_error}"
                    )
                    raise GracefulStop("consecutive_api_errors")
                continue

            consecutive_api_errors = 0
            cost = tracker.add(usage)
            status = classify_status(scores, agent.last_error)
            if status == "ok":
                n_ok += 1
            elif status == "all_zero":
                n_zero += 1
            else:
                n_err += 1
                append_error_log(
                    args.errors,
                    f"{qid} | {name} | {league} | {status} | {agent.last_error}",
                )

            row = {
                "name": name,
                "wikidata_id": qid,
                "league": league,
                "biography_sent": bio,
                "prompt_variant": "A",
                "model": agent.model,
                "thinking_level": agent.thinking_level or "default",
                "prompt_sha256": agent.last_prompt_sha256,
                "has_photo": athlete.get("has_photo", False),
                "scores": scores,
                "status": status,
                "error": agent.last_error,
                "usage": usage,
                "cost_usd": cost,
                "raw_response": agent.last_raw_response,
                "scored_at": datetime.now(timezone.utc).isoformat(),
            }
            append_jsonl(args.output, row)
            done_ids.add(qid)
            scored_this_run += 1

            if scored_this_run % args.progress_every == 0 or scored_this_run == 1:
                elapsed = time.monotonic() - started
                rate = scored_this_run / elapsed if elapsed > 0 else 0.0
                remaining_queue = len(pending) - scored_this_run
                eta = (remaining_queue / rate) if rate > 0 else float("inf")
                print(
                    f"[progress] {len(done_ids):,} / {len(all_athletes):,} done "
                    f"(+{scored_this_run} this run) | "
                    f"ok={n_ok} all_zero={n_zero} parse_err={n_err} "
                    f"api_fail={n_api_fail} | ETA {format_eta(eta)}"
                )
                print(f"[cost]     {tracker.running_line()}")

            if tracker.priced and tracker.total_cost_usd >= args.max_cost:
                print(
                    f"\n[run] Estimated cumulative cost ${tracker.total_cost_usd:.4f} "
                    f"reached limit ${args.max_cost:.2f}."
                )
                raise GracefulStop("cost_limit")

    except GracefulStop as stop:
        print(f"\n[run] Stopped ({stop}). Checkpoint intact.")
    finally:
        elapsed = time.monotonic() - started
        print()
        print("=" * 64)
        print("Run summary")
        print("=" * 64)
        print(f"Scored this invocation: {scored_this_run}")
        print(f"  ok={n_ok}  all_zero={n_zero}  parse_err={n_err}  "
              f"api_fail(not saved, will retry)={n_api_fail}")
        print(f"Checkpoint file:        {args.output}")
        print(f"Unique IDs saved:       {len(done_ids):,} / {len(all_athletes):,}")
        print(f"Elapsed:                {format_eta(elapsed)}")
        tracker.print_summary(len(all_athletes), already_done=already_done)
        print()
        print(
            "Resume with:            python -u scripts/run_gemini_full.py"
            + (f" --limit {args.limit}" if args.limit else "")
        )
        print("Summarize anytime:      python scripts/summarize_gemini_full.py")
        print("=" * 64)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
