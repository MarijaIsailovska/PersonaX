"""
Build the fixed, shared scoring sample (stratified by league).

Every agent scores exactly the athletes in this manifest, in manifest order,
so per-athlete majority-vote fusion is valid.

  - Deduplicated seed: data/raw/wikidata_test_results.json (first league wins
    for cross-league duplicates, in seed file order; see NOTES.md).
  - Up to --per-league athletes per league (default 150), fixed --seed (42).
    Leagues with fewer athletes contribute all of them.
  - Unnamed athletes (name empty or equal to the QID) are replaced by a named
    athlete from the same league who is not in the sample, chosen with a
    separate RNG seeded with the same --seed. Replacements are listed in the
    manifest.
  - Order: each league's athletes are shuffled, then interleaved round-robin
    in sorted league order. With 7 leagues of 150, every consecutive block of
    7 (positions 1-7, 8-14, ...) holds exactly one athlete per league, so a
    run stopped early is league-balanced to within one athlete.

A SHA-256 of the written manifest is saved next to it (sample_manifest.sha256);
load_sample_athletes() refuses to load a manifest whose hash does not match.

Usage:
  python scripts/make_sample.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.config import PHOTOS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from scraping.photo_scraper import existing_photo_path, load_athletes

SEED_PATH = RAW_DATA_DIR / "wikidata_test_results.json"
MANIFEST_PATH = PROCESSED_DATA_DIR / "sample_manifest.json"
DEFAULT_PER_LEAGUE = 150
DEFAULT_SEED = 42


def is_unnamed(athlete: dict[str, Any]) -> bool:
    name = (athlete.get("name") or "").strip()
    return not name or name == athlete.get("wikidata_id")


def hash_path_for(manifest_path: Path) -> Path:
    return manifest_path.with_suffix(".sha256")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest_hash(manifest_path: Path = MANIFEST_PATH) -> str:
    """Return the manifest hash; exit with a clear message if it does not match."""
    hash_path = hash_path_for(manifest_path)
    if not hash_path.exists():
        raise SystemExit(
            f"REFUSING TO RUN: no hash file {hash_path}. The sample manifest cannot be "
            "verified. Rebuild it with: python scripts/make_sample.py"
        )
    expected = hash_path.read_text(encoding="utf-8").split()[0].strip().lower()
    actual = file_sha256(manifest_path)
    if actual != expected:
        raise SystemExit(
            f"REFUSING TO RUN: {manifest_path.name} has changed since it was built.\n"
            f"  expected SHA-256 {expected}\n  actual   SHA-256 {actual}\n"
            "Every agent must score the identical sample. Restore the original manifest "
            "(see NOTES.md for the recorded hash) or deliberately rebuild it and update NOTES.md."
        )
    return actual


def build_sample(
    athletes: list[dict[str, Any]], per_league: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    rng = random.Random(seed)
    by_league: dict[str, list[str]] = {}
    for a in athletes:
        by_league.setdefault(a["league"], []).append(a["wikidata_id"])
    by_qid = {a["wikidata_id"]: a for a in athletes}
    leagues = sorted(by_league)

    # All per-league draws happen first, in sorted league order, so the
    # selected sets do not depend on the shuffling/replacement steps below.
    chosen: dict[str, list[str]] = {}
    for league in leagues:
        qids = sorted(by_league[league])
        chosen[league] = sorted(qids if len(qids) <= per_league else rng.sample(qids, per_league))

    replace_rng = random.Random(seed)
    replacements: list[dict[str, str]] = []
    for league in leagues:
        in_sample = set(chosen[league])
        candidates = sorted(
            q for q in by_league[league] if q not in in_sample and not is_unnamed(by_qid[q])
        )
        for i, qid in enumerate(chosen[league]):
            if not is_unnamed(by_qid[qid]):
                continue
            if not candidates:
                raise ValueError(f"No named replacement left in {league} for {qid}")
            new = replace_rng.choice(candidates)
            candidates.remove(new)
            chosen[league][i] = new
            replacements.append({"league": league, "old_id": qid, "new_id": new,
                                 "new_name": by_qid[new].get("name")})

    for league in leagues:
        rng.shuffle(chosen[league])
    picked: list[dict[str, Any]] = []
    for i in range(max(len(chosen[lg]) for lg in leagues)):
        picked.extend({"league": lg, "wikidata_id": chosen[lg][i]}
                      for lg in leagues if i < len(chosen[lg]))

    for entry in picked:
        entry["name"] = by_qid[entry["wikidata_id"]].get("name")
        entry["has_photo"] = existing_photo_path(PHOTOS_DIR, entry["wikidata_id"]) is not None
    return picked, replacements


def load_sample_athletes(
    manifest_path: Path = MANIFEST_PATH, seed_path: Path = SEED_PATH
) -> list[dict[str, Any]]:
    """Full seed records for the manifest athletes, in manifest order (hash-verified)."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing sample manifest {manifest_path}. Run: python scripts/make_sample.py"
        )
    verify_manifest_hash(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_qid = {a["wikidata_id"]: a for a in load_athletes(seed_path)}
    missing = [e["wikidata_id"] for e in manifest["athletes"] if e["wikidata_id"] not in by_qid]
    if missing:
        raise ValueError(f"{len(missing)} manifest IDs not in seed, e.g. {missing[:5]}")
    return [
        {**by_qid[e["wikidata_id"]], "has_photo": e.get("has_photo", False)}
        for e in manifest["athletes"]
    ]


def print_table(sample: list[dict[str, Any]], pool: Counter[str]) -> None:
    n_by_league = Counter(e["league"] for e in sample)
    photo_by_league = Counter(e["league"] for e in sample if e["has_photo"])
    print(f"{'League':<20} {'Pool':>6} {'Sampled':>8} {'Photo':>6} {'Photo %':>8}")
    print("-" * 52)
    for league in sorted(n_by_league):
        n = n_by_league[league]
        ph = photo_by_league[league]
        print(f"{league:<20} {pool[league]:>6,} {n:>8} {ph:>6} {100 * ph / n:>7.1f}%")
    print("-" * 52)
    total = len(sample)
    total_ph = sum(photo_by_league.values())
    print(f"{'Total':<20} {sum(pool.values()):>6,} {total:>8} {total_ph:>6} "
          f"{100 * total_ph / total:>7.1f}%")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Build the stratified shared scoring sample")
    p.add_argument("--per-league", type=int, default=DEFAULT_PER_LEAGUE)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--input", type=Path, default=SEED_PATH)
    p.add_argument("--output", type=Path, default=MANIFEST_PATH)
    args = p.parse_args()

    athletes = load_athletes(args.input)
    pool = Counter(a["league"] for a in athletes)
    sample, replacements = build_sample(athletes, args.per_league, args.seed)

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(args.input.relative_to(_ROOT)) if args.input.is_relative_to(_ROOT)
        else str(args.input),
        "seed_unique_athletes": len(athletes),
        "per_league_cap": args.per_league,
        "random_seed": args.seed,
        "ordering": "round-robin by league (sorted), shuffled within league",
        "n_athletes": len(sample),
        "replacements": replacements,
        "athletes": sample,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    digest = file_sha256(args.output)
    hash_path_for(args.output).write_text(f"{digest}  {args.output.name}\n", encoding="utf-8")

    unnamed_total = sum(is_unnamed(a) for a in athletes)
    print(f"Seed: {len(athletes):,} unique athletes ({unnamed_total} unnamed) | "
          f"cap {args.per_league}/league | random seed {args.seed}")
    print()
    print_table(sample, pool)
    print()
    print(f"Unnamed athletes replaced: {len(replacements)}")
    for r in replacements:
        print(f"  {r['league']:<18} {r['old_id']:<11} -> {r['new_id']:<11} {r['new_name']}")
    print()
    print(f"Saved {len(sample):,} athletes to {args.output}")
    print(f"SHA-256 {digest} -> {hash_path_for(args.output).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
