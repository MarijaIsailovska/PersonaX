"""
Isolated Groq API key check — raw REST, no SDK.

Lists the models the key can see, sends a tiny chat request to every chat
model (plus a few explicit candidates), and for each model that answers 200
sends one image request to test vision support. Prints only key length +
first 4 characters, HTTP status, error code/type and rate-limit headers.
Never prints the key.

Usage:
  python -u scripts/check_groq_auth.py
"""

from __future__ import annotations

import base64
import sys
import time
from pathlib import Path

import requests

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.config import GROQ_API_KEY, PHOTOS_DIR

BASE_URL = "https://api.groq.com/openai/v1"
CANDIDATES = ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")
NON_CHAT_MARKERS = ("whisper", "tts", "prompt-guard", "safeguard", "guard")
RATE_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
)
IMAGE_SUFFIXES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
PAUSE_SECONDS = 3.0


def error_fields(resp: requests.Response) -> tuple[str | None, str | None]:
    try:
        err = resp.json().get("error") or {}
    except ValueError:
        return None, None
    if not isinstance(err, dict):
        return None, None
    return err.get("code"), err.get("type")


def post_chat(key: str, model: str, content: object, max_tokens: int) -> requests.Response | None:
    try:
        return requests.post(
            f"{BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
            },
            timeout=60,
        )
    except requests.RequestException as exc:
        print(f"  request failed ({type(exc).__name__})")
        return None


def first_photo() -> Path | None:
    if not PHOTOS_DIR.exists():
        return None
    for path in sorted(PHOTOS_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            return path
    return None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    key = (GROQ_API_KEY or "").strip()
    print(f"GROQ_API_KEY length: {len(key)}")
    print(f"GROQ_API_KEY first 4: {key[:4]!r}")
    if not key:
        print("GROQ_API_KEY is not set.")
        return 1

    print("\n== GET /models ==")
    listed: list[str] = []
    try:
        resp = requests.get(
            f"{BASE_URL}/models", headers={"Authorization": f"Bearer {key}"}, timeout=30
        )
        print(f"HTTP {resp.status_code}")
        if resp.status_code == 200:
            listed = sorted(m["id"] for m in resp.json().get("data", []) if "id" in m)
        else:
            code, etype = error_fields(resp)
            print(f"  error code={code} type={etype}")
    except requests.RequestException as exc:
        print(f"  request failed ({type(exc).__name__})")
    print(f"Listed models ({len(listed)}):")
    for mid in listed:
        print(f"  {mid}")

    chat_models = [m for m in listed if not any(x in m.lower() for x in NON_CHAT_MARKERS)]
    skipped = [m for m in listed if m not in chat_models]
    if skipped:
        print(f"Skipped non-chat models: {skipped}")
    to_test = chat_models + [c for c in CANDIDATES if c not in chat_models]

    print(f"\n== Text test ({len(to_test)} models, {PAUSE_SECONDS:.0f}s pause) ==")
    text_ok: list[str] = []
    limits: dict[str, dict[str, str]] = {}
    for i, model in enumerate(to_test):
        if i:
            time.sleep(PAUSE_SECONDS)
        tag = "" if model in listed else "  (not listed)"
        print(f"{model}{tag}")
        resp = post_chat(key, model, "Reply only: OK", 50)
        if resp is None:
            continue
        code, etype = error_fields(resp) if resp.status_code != 200 else (None, None)
        line = f"  HTTP {resp.status_code}"
        if code or etype:
            line += f"  error code={code} type={etype}"
        print(line)
        seen = {h: resp.headers[h] for h in RATE_HEADERS if h in resp.headers}
        for h, v in seen.items():
            print(f"  {h}: {v}")
        limits[model] = seen
        if resp.status_code == 200:
            text_ok.append(model)

    vision_ok: list[str] = []
    photo = first_photo()
    print("\n== Image test ==")
    if photo is None:
        print(f"No image found in {PHOTOS_DIR}; skipping.")
    elif not text_ok:
        print("No model returned 200 on text; skipping.")
    else:
        mime = IMAGE_SUFFIXES[photo.suffix.lower()]
        data_url = f"data:{mime};base64," + base64.b64encode(photo.read_bytes()).decode("ascii")
        print(f"Photo: {photo.name} ({photo.stat().st_size:,} bytes)")
        content = [
            {"type": "text", "text": "Describe this image in one word"},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
        for model in text_ok:
            time.sleep(PAUSE_SECONDS)
            resp = post_chat(key, model, content, 30)
            if resp is None:
                print(f"{model}: request failed -> text-only (unknown)")
                continue
            verdict = "vision-capable" if resp.status_code == 200 else "text-only"
            print(f"{model}: HTTP {resp.status_code} -> {verdict}")
            if resp.status_code == 200:
                vision_ok.append(model)

    print("\n== Summary ==")
    print(f"Models returning 200 (text): {text_ok}")
    print(f"Models accepting images: {vision_ok}")
    print("Rate limits seen per model:")
    for model, seen in limits.items():
        if seen:
            parts = ", ".join(f"{h.removeprefix('x-ratelimit-')}={v}" for h, v in seen.items())
        else:
            parts = "no rate-limit headers"
        print(f"  {model}: {parts}")
    return 0 if text_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
