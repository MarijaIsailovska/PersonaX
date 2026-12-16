"""
Report modality coverage for Prompt A (bio) and Prompt B (bio + photo).

Safe to run anytime — no LLM API calls.

Usage:
  python scripts/validate_modality_coverage.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.config import PHOTOS_DIR, RAW_DATA_DIR

ATHLETES_PATH = RAW_DATA_DIR / "wikidata_test_results.json"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".gif")


def load_athlete_ids(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for league_block in payload.get("leagues", []):
        for athlete in league_block.get("athletes", []):
            qid = athlete.get("wikidata_id")
            if not qid or qid in seen:
                continue
            seen.add(qid)
            out.append((qid, athlete.get("name") or qid))
    return out


def has_photo(qid: str) -> bool:
    for ext in IMAGE_EXTENSIONS:
        p = PHOTOS_DIR / f"{qid}{ext}"
        if p.is_file() and p.stat().st_size > 0:
            return True
    return False


def _pct(n: int, total: int) -> str:
    if total <= 0:
        return "0%"
    return f"{100.0 * n / total:.1f}%"


def main() -> int:
    athletes = load_athlete_ids(ATHLETES_PATH)
    total = len(athletes)
    n_photo = sum(1 for qid, _ in athletes if has_photo(qid))

    photo_files = (
        [p for p in PHOTOS_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        if PHOTOS_DIR.exists()
        else []
    )

    print("=" * 56)
    print("Modality coverage (Prompt A / B)")
    print("=" * 56)
    print(f"Seed athletes:     {total:,}")
    print(f"Photos dir:        {PHOTOS_DIR}")
    print()
    print(f"Prompt A eligible:    {total:,} / {total:,}  (100%)")
    print(f"Prompt B eligible:    {n_photo:,} / {total:,}  ({_pct(n_photo, total)})")
    print(f"Photo files on disk:  {len(photo_files):,}")
    print()
    print("Fallback: athletes without a photo use Prompt A (B -> A).")
    print("See NOTES.md for the A/B scope decision (interviews dropped).")
    print("=" * 56)
    print("Tips:")
    print("  python scraping/photo_scraper.py --max-width 512")
    print("  python scripts/verify_no_p18_sample.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
