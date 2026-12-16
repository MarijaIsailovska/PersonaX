"""
Isolated Gemini API key check — raw REST, no SDK.

Prints only key length + first 4 characters, then the HTTP status per model
and, on error, error.status and details[].reason. Never prints the key.

Usage:
  python -u scripts/check_gemini_auth.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import requests

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.config import GOOGLE_API_KEY

MODELS = ("gemini-3.6-flash", "gemini-flash-latest", "gemini-2.5-flash-lite")
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
BODY = {"contents": [{"parts": [{"text": "Reply only: OK"}]}]}


def check_model(key: str, model: str) -> int:
    try:
        resp = requests.post(
            URL.format(model=model),
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json=BODY,
            timeout=60,
        )
    except requests.RequestException as exc:
        print(f"{model}: request failed ({type(exc).__name__})")
        return 0

    if resp.status_code == 200:
        print(f"{model}: HTTP 200")
        return 200

    status = None
    reasons: list[str] = []
    try:
        err = resp.json().get("error", {})
        status = err.get("status")
        reasons = [d["reason"] for d in err.get("details", []) if "reason" in d]
    except ValueError:
        pass
    print(f"{model}: HTTP {resp.status_code}  status={status}  reasons={reasons}")
    return resp.status_code


def main() -> int:
    key = (GOOGLE_API_KEY or "").strip()
    print(f"GOOGLE_API_KEY length: {len(key)}")
    print(f"GOOGLE_API_KEY first 4: {key[:4]!r}")
    if not key:
        print("GOOGLE_API_KEY is not set.")
        return 1

    ok = [m for m in MODELS if check_model(key, m) == 200]
    print(f"Models returning 200: {ok if ok else 'none'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
