"""
Summarize Gemini full-run checkpoint progress (safe to run mid-job).

Reads data/processed/gemini_full_results.jsonl and compares against the
WikiData seed list to report done / remaining / status breakdown.

Usage:
  python scripts/summarize_gemini_full.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from zoneinfo import ZoneInfo

    _PT = ZoneInfo("America/Los_Angeles")
except Exception:  # noqa: BLE001
    _PT = timezone.utc

from config.config import (
    GEMINI_MAX_COST_USD,
    GEMINI_MODEL,
    GEMINI_RPD,
    PROCESSED_DATA_DIR,
)
from scripts.make_sample import MANIFEST_PATH

RESULTS_PATH = PROCESSED_DATA_DIR / "gemini_full_results.jsonl"
ERRORS_PATH = PROCESSED_DATA_DIR / "gemini_full_errors.log"


def load_sample_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {a["wikidata_id"] for a in payload.get("athletes", [])}


def iter_results(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"WARNING: bad JSONL at line {line_no}", file=sys.stderr)


def main() -> int:
    sample_ids = load_sample_ids(MANIFEST_PATH)
    total = len(sample_ids)
    ignored = 0
    statuses: Counter[str] = Counter()
    leagues: Counter[str] = Counter()
    ids: set[str] = set()
    today = datetime.now(_PT).date().isoformat()
    today_count = 0
    cost_usd = 0.0
    prompt_tokens = output_tokens = thinking_tokens = 0

    for row in iter_results(RESULTS_PATH) or []:
        qid = row.get("wikidata_id")
        if row.get("model") != GEMINI_MODEL or qid not in sample_ids:
            ignored += 1
            continue
        ids.add(qid)
        cost_usd += float(row.get("cost_usd") or 0.0)
        usage = row.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        output_tokens += int(usage.get("output_tokens") or 0)
        thinking_tokens += int(usage.get("thinking_tokens") or 0)
        statuses[row.get("status", "unknown")] += 1
        leagues[row.get("league", "?")] += 1
        scored_at = row.get("scored_at")
        if scored_at:
            try:
                dt = datetime.fromisoformat(scored_at)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if dt.astimezone(_PT).date().isoformat() == today:
                    today_count += 1
            except ValueError:
                pass

    processed = len(ids)
    remaining = max(total - processed, 0)
    n_ok = statuses.get("ok", 0)
    n_zero = statuses.get("all_zero", 0)
    n_err = statuses.get("error_fallback_zeros", 0) + statuses.get("error", 0)

    err_lines = 0
    if ERRORS_PATH.exists():
        err_lines = sum(1 for _ in ERRORS_PATH.open("r", encoding="utf-8"))

    print("=" * 56)
    print("Gemini full-run summary (Prompt A)")
    print("=" * 56)
    print(f"Checkpoint:     {RESULTS_PATH}")
    print(f"Model:          {GEMINI_MODEL}")
    print(f"Sample size:    {total:,}  ({MANIFEST_PATH.name})")
    print(f"Ignored rows:   {ignored:,}  (other model or not in sample)")
    print(f"Processed:      {processed:,}")
    print(f"Remaining:      {remaining:,}")
    print(f"  ok:           {n_ok:,}")
    print(f"  all_zero:     {n_zero:,}")
    print(f"  errors:       {n_err:,}")
    print(f"Other statuses: {dict(statuses)}")
    print(f"Today (PT {today}): {today_count:,} / {GEMINI_RPD:,} RPD cap")
    print(f"Tokens: prompt={prompt_tokens:,}  output={output_tokens:,}  "
          f"thinking={thinking_tokens:,}")
    print(f"Estimated spend recorded: ${cost_usd:.4f}  (limit ${GEMINI_MAX_COST_USD:.2f})")
    print(f"Error log lines: {err_lines:,}  ({ERRORS_PATH.name})")
    if leagues:
        print("By league:")
        for league, count in sorted(leagues.items(), key=lambda x: (-x[1], x[0])):
            print(f"  {league:20s} {count:5d}")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
