"""
Download athlete portrait photos from WikiData (P18) / Wikimedia Commons.

For each athlete in data/raw/wikidata_test_results.json:
  1. Batch-query WikiData for P18 (image) filenames
  2. Resolve a resized Commons thumbnail URL (default max-width 512px)
  3. Download into data/raw/photos/{wikidata_id}.jpg (or native ext)
  4. Skip athletes already on disk (checkpoint / resume)

Thumbnails are requested via the Commons imageinfo API (iiurlwidth) so we never
store multi‑MB originals — enough for LLM multimodal prompts and ImageBind.

No LLM API keys required.

Usage:
  python scraping/photo_scraper.py --limit 20
  python scraping/photo_scraper.py --max-width 512
  python scraping/photo_scraper.py
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from SPARQLWrapper import JSON, SPARQLWrapper

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.config import (
    PHOTO_DELAY_SECONDS,
    PHOTO_SPARQL_BATCH_SIZE,
    PHOTOS_DIR,
    RAW_DATA_DIR,
    WIKIDATA_DELAY_SECONDS,
    WIKIDATA_ENDPOINT,
    WIKIDATA_USER_AGENT,
)
from scraping.base_scraper import BaseScraper

DEFAULT_ATHLETES_PATH = RAW_DATA_DIR / "wikidata_test_results.json"
MANIFEST_PATH = PHOTOS_DIR / "photo_manifest.json"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".gif")
DEFAULT_MAX_WIDTH = 512
COMMONS_API = "https://commons.wikimedia.org/w/api.php"


def _safe_print(msg: str) -> None:
    """Print without crashing on Windows cp1252 consoles."""
    try:
        print(msg)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(msg.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def load_athletes(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    athletes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for league_block in payload.get("leagues", []):
        for athlete in league_block.get("athletes", []):
            qid = athlete.get("wikidata_id")
            if not qid or qid in seen:
                continue
            seen.add(qid)
            athletes.append(athlete)
    return athletes


def existing_photo_path(photos_dir: Path, qid: str) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        candidate = photos_dir / f"{qid}{ext}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def commons_filename_from_p18(image_value: str) -> str:
    """
    Normalize a WikiData P18 value to a Commons filename.

    P18 may be:
      - https://commons.wikimedia.org/wiki/Special:FilePath/Foo.jpg
      - http://commons.wikimedia.org/wiki/Special:FilePath/Foo.jpg
      - Foo.jpg
    """
    value = (image_value or "").strip()
    if "Special:FilePath/" in value:
        value = value.split("Special:FilePath/", 1)[1]
    if value.startswith("File:"):
        value = value[5:]
    return urllib.parse.unquote(value.split("?")[0])


def commons_filepath_thumb_url(filename: str, max_width: int) -> str:
    """Fallback thumb URL via Special:FilePath?width=…"""
    encoded = urllib.parse.quote(filename.replace(" ", "_"))
    return (
        f"https://commons.wikimedia.org/wiki/Special:FilePath/{encoded}"
        f"?width={int(max_width)}"
    )


class PhotoScraper(BaseScraper):
    """Fetch WikiData P18 images into data/raw/photos/ with resume support."""

    def __init__(
        self,
        delay_seconds: float | None = None,
        sparql_delay_seconds: float | None = None,
        photos_dir: Path | None = None,
        batch_size: int | None = None,
        max_width: int = DEFAULT_MAX_WIDTH,
    ) -> None:
        super().__init__(
            name="photos",
            delay_seconds=PHOTO_DELAY_SECONDS if delay_seconds is None else delay_seconds,
        )
        self.sparql_delay_seconds = (
            min(WIKIDATA_DELAY_SECONDS, 5.0)
            if sparql_delay_seconds is None
            else sparql_delay_seconds
        )
        self.photos_dir = Path(photos_dir or PHOTOS_DIR)
        self.batch_size = batch_size or PHOTO_SPARQL_BATCH_SIZE
        self.max_width = max(int(max_width), 64)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": WIKIDATA_USER_AGENT})

    def fetch_p18_batch(self, qids: list[str]) -> dict[str, str | None]:
        """Return {qid: commons_filename_or_None} for a batch of WikiData IDs."""
        if not qids:
            return {}
        values = " ".join(f"wd:{qid}" for qid in qids)
        query = f"""
SELECT ?athlete ?image WHERE {{
  VALUES ?athlete {{ {values} }}
  OPTIONAL {{ ?athlete wdt:P18 ?image . }}
}}
"""
        sparql = SPARQLWrapper(WIKIDATA_ENDPOINT)
        sparql.setQuery(query)
        sparql.setReturnFormat(JSON)
        sparql.setTimeout(120)
        sparql.addCustomHttpHeader("User-Agent", WIKIDATA_USER_AGENT)
        results = sparql.query().convert()

        out: dict[str, str | None] = {qid: None for qid in qids}
        for row in results["results"]["bindings"]:
            uri = row["athlete"]["value"]
            qid = uri.rsplit("/", 1)[-1]
            if "image" in row:
                out[qid] = commons_filename_from_p18(row["image"]["value"])
        return out

    def resolve_thumb_url(self, filename: str) -> str:
        """
        Ask Commons imageinfo for a thumburl at max_width.

        Falls back to Special:FilePath?width=… if the API omits thumburl
        (e.g. when the original is already smaller than max_width — then use url).
        """
        title = filename if filename.startswith("File:") else f"File:{filename}"
        params = {
            "action": "query",
            "titles": title,
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": str(self.max_width),
            "format": "json",
            "formatversion": "2",
        }
        try:
            resp = self.session.get(COMMONS_API, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            pages = data.get("query", {}).get("pages", [])
            if pages:
                info_list = pages[0].get("imageinfo") or []
                if info_list:
                    info = info_list[0]
                    # Prefer generated thumb; else original if already small
                    thumb = info.get("thumburl")
                    if thumb:
                        return thumb
                    if info.get("url"):
                        return info["url"]
        except Exception as exc:  # noqa: BLE001
            _safe_print(f"  imageinfo lookup failed ({exc}); using FilePath fallback")

        return commons_filepath_thumb_url(filename, self.max_width)

    def download_image(self, qid: str, filename: str) -> Path | None:
        """Download one Commons thumbnail; return local path or None on failure."""
        url = self.resolve_thumb_url(filename)
        try:
            resp = self.session.get(url, timeout=60, allow_redirects=True)
            resp.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            _safe_print(f"  [{qid}] download failed: {exc}")
            return None

        content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip()
        ext = mimetypes.guess_extension(content_type) or Path(filename).suffix.lower()
        if ext == ".jpe":
            ext = ".jpg"
        if ext not in IMAGE_EXTENSIONS:
            # Commons thumbs are usually jpeg even when the original is png/tiff
            ext = ".jpg"
        if ext == ".jpeg":
            ext = ".jpg"

        dest = self.photos_dir / f"{qid}{ext}"
        self.photos_dir.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        return dest

    def scrape(self, **kwargs: Any) -> list[dict[str, Any]]:
        """
        Download photos for athletes from the WikiData seed dump.

        kwargs:
            athletes_path: Path to wikidata_test_results.json
            limit: optional max *new* downloads this run
            skip_existing: bool (default True)
            max_width: optional override for thumbnail width
        """
        athletes_path = Path(kwargs.get("athletes_path") or DEFAULT_ATHLETES_PATH)
        limit = kwargs.get("limit")
        skip_existing = kwargs.get("skip_existing", True)
        if kwargs.get("max_width") is not None:
            self.max_width = max(int(kwargs["max_width"]), 64)

        athletes = load_athletes(athletes_path)
        records: list[dict[str, Any]] = []
        n_have = n_missing_p18 = n_download_fail = n_skipped = n_new = 0
        max_downloads = None if limit is None else max(int(limit), 0)

        todo: list[dict[str, Any]] = []
        for athlete in athletes:
            qid = athlete["wikidata_id"]
            existing = existing_photo_path(self.photos_dir, qid)
            if existing and skip_existing:
                n_skipped += 1
                n_have += 1
                records.append(
                    {
                        "wikidata_id": qid,
                        "name": athlete.get("name"),
                        "status": "exists",
                        "path": str(existing),
                    }
                )
                continue
            todo.append(athlete)

        _safe_print(f"Athletes in seed:     {len(athletes):,}")
        _safe_print(f"Already on disk:      {n_skipped:,}")
        _safe_print(f"Need photo check:     {len(todo):,}")
        _safe_print(
            f"Download cap (--limit): "
            f"{max_downloads if max_downloads is not None else 'none'}"
        )
        _safe_print(f"Thumb max-width:      {self.max_width}px")
        _safe_print(f"Photos dir:           {self.photos_dir}")
        _safe_print(f"Download delay:       {self.delay_seconds:.1f}s")

        download_attempts = 0
        stop = False
        for i in range(0, len(todo), self.batch_size):
            if stop:
                break
            batch = todo[i : i + self.batch_size]
            qids = [a["wikidata_id"] for a in batch]
            _safe_print(
                f"\n[SPARQL] batch {i // self.batch_size + 1} ({len(qids)} ids)..."
            )
            try:
                p18_map = self.fetch_p18_batch(qids)
            except Exception as exc:  # noqa: BLE001
                _safe_print(f"  SPARQL batch failed: {exc}")
                p18_map = {qid: None for qid in qids}

            for athlete in batch:
                if stop:
                    break
                qid = athlete["wikidata_id"]
                name = athlete.get("name", qid)
                filename = p18_map.get(qid)
                if not filename:
                    n_missing_p18 += 1
                    records.append(
                        {
                            "wikidata_id": qid,
                            "name": name,
                            "status": "no_p18",
                            "path": None,
                        }
                    )
                    continue

                _safe_print(
                    f"Downloading {name}: {filename!r} (thumb ≤{self.max_width}px)..."
                )
                path = self.download_image(qid, filename)
                download_attempts += 1
                if path is None:
                    n_download_fail += 1
                    records.append(
                        {
                            "wikidata_id": qid,
                            "name": name,
                            "status": "download_failed",
                            "commons_filename": filename,
                            "path": None,
                            "max_width": self.max_width,
                        }
                    )
                else:
                    n_new += 1
                    n_have += 1
                    size_kb = path.stat().st_size / 1024.0
                    records.append(
                        {
                            "wikidata_id": qid,
                            "name": name,
                            "status": "downloaded",
                            "commons_filename": filename,
                            "path": str(path),
                            "max_width": self.max_width,
                            "bytes": path.stat().st_size,
                        }
                    )
                    _safe_print(f"  -> {path.name} ({size_kb:.1f} KB)")

                if max_downloads is not None and download_attempts >= max_downloads:
                    stop = True
                    _safe_print(f"Reached --limit={max_downloads} downloads.")
                    break

                self.pause()

            if not stop and i + self.batch_size < len(todo):
                time.sleep(self.sparql_delay_seconds)

        on_disk = sum(
            1
            for a in athletes
            if existing_photo_path(self.photos_dir, a["wikidata_id"]) is not None
        )

        summary = {
            "total_athletes": len(athletes),
            "with_photo_on_disk": on_disk,
            "no_p18_seen_this_run": n_missing_p18,
            "download_failed": n_download_fail,
            "skipped_existing": n_skipped,
            "newly_downloaded": n_new,
            "max_width": self.max_width,
            "coverage_pct": round(100.0 * on_disk / len(athletes), 2) if athletes else 0.0,
        }
        _safe_print("\n" + "=" * 56)
        _safe_print("Photo scrape summary")
        _safe_print("=" * 56)
        for key, value in summary.items():
            _safe_print(f"  {key:24s} {value}")
        _safe_print("=" * 56)

        self.photos_dir.mkdir(parents=True, exist_ok=True)
        self.save_json(
            {"summary": summary, "records": records},
            MANIFEST_PATH,
        )
        _safe_print(f"Manifest: {MANIFEST_PATH}")
        return records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download WikiData P18 athlete photo thumbs")
    p.add_argument("--limit", type=int, default=None, help="Max new downloads this run")
    p.add_argument(
        "--athletes",
        type=Path,
        default=DEFAULT_ATHLETES_PATH,
        help="WikiData seed JSON",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Seconds between image downloads",
    )
    p.add_argument(
        "--max-width",
        type=int,
        default=DEFAULT_MAX_WIDTH,
        help="Commons thumbnail width in pixels (default: 512)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    scraper = PhotoScraper(delay_seconds=args.delay, max_width=args.max_width)
    scraper.scrape(athletes_path=args.athletes, limit=args.limit, max_width=args.max_width)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
