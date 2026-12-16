"""
Resize oversized photos already in data/raw/photos/ (in place).

Use after an earlier full-resolution Commons scrape to reclaim disk space.
Images larger than --min-bytes (default 200KB) are downscaled so the longest
side is at most --max-width (default 512px), then rewritten (JPEG quality 85
for photographic formats).

Usage:
  python scripts/resize_existing_photos.py
  python scripts/resize_existing_photos.py --max-width 512 --min-bytes 200000
  python scripts/resize_existing_photos.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.config import PHOTOS_DIR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
DEFAULT_MAX_WIDTH = 512
DEFAULT_MIN_BYTES = 200_000


def _safe_print(msg: str) -> None:
    try:
        print(msg)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(msg.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def resize_image(path: Path, max_width: int, dry_run: bool = False) -> tuple[bool, int, int]:
    """
    Resize `path` in place if wider (or taller) than max_width.

    Returns: (changed, old_bytes, new_bytes)
    """
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise SystemExit(
            "Pillow is required. Install with: pip install Pillow"
        ) from exc

    old_bytes = path.stat().st_size
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        w, h = img.size
        if w <= max_width and h <= max_width:
            return False, old_bytes, old_bytes

        # Scale so the longest side == max_width
        scale = max_width / float(max(w, h))
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        if dry_run:
            _safe_print(
                f"  would resize {path.name}: {w}x{h} -> {new_size[0]}x{new_size[1]} "
                f"({old_bytes / 1024:.1f} KB)"
            )
            return True, old_bytes, old_bytes

        resample = getattr(Image, "Resampling", Image).LANCZOS
        out = img.resize(new_size, resample)

        suffix = path.suffix.lower()
        save_kwargs: dict = {}
        if suffix in {".jpg", ".jpeg"}:
            if out.mode not in ("RGB", "L"):
                out = out.convert("RGB")
            save_kwargs = {"quality": 85, "optimize": True}
        elif suffix == ".png":
            save_kwargs = {"optimize": True}
        elif suffix == ".webp":
            save_kwargs = {"quality": 85, "method": 4}

        out.save(path, **save_kwargs)

    new_bytes = path.stat().st_size
    _safe_print(
        f"  resized {path.name}: {w}x{h} -> {new_size[0]}x{new_size[1]} "
        f"({old_bytes / 1024:.1f} KB -> {new_bytes / 1024:.1f} KB)"
    )
    return True, old_bytes, new_bytes


def main() -> int:
    p = argparse.ArgumentParser(description="Resize oversized local athlete photos")
    p.add_argument("--photos-dir", type=Path, default=PHOTOS_DIR)
    p.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    p.add_argument(
        "--min-bytes",
        type=int,
        default=DEFAULT_MIN_BYTES,
        help="Only consider files larger than this many bytes (default: 200000)",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    photos_dir: Path = args.photos_dir
    if not photos_dir.is_dir():
        _safe_print(f"No photos dir: {photos_dir}")
        return 1

    files = sorted(
        f
        for f in photos_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )
    candidates = [f for f in files if f.stat().st_size > args.min_bytes]

    before = sum(f.stat().st_size for f in files)
    _safe_print(f"Photos dir:     {photos_dir}")
    _safe_print(f"Total images:   {len(files):,}")
    _safe_print(f"Over threshold: {len(candidates):,} (>{args.min_bytes / 1024:.0f} KB)")
    _safe_print(f"Max width:      {args.max_width}px")
    _safe_print(f"Disk before:    {before / (1024 ** 2):.1f} MB")
    if args.dry_run:
        _safe_print("Mode: DRY RUN")

    n_changed = 0
    saved = 0
    for path in candidates:
        changed, old_b, new_b = resize_image(path, args.max_width, dry_run=args.dry_run)
        if changed:
            n_changed += 1
            if not args.dry_run:
                saved += max(old_b - new_b, 0)

    after = sum(f.stat().st_size for f in files) if not args.dry_run else before
    _safe_print("=" * 56)
    _safe_print(f"Resized:        {n_changed:,}")
    if not args.dry_run:
        _safe_print(f"Disk after:     {after / (1024 ** 2):.1f} MB")
        _safe_print(f"Reclaimed:      {saved / (1024 ** 2):.1f} MB")
    _safe_print("=" * 56)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
