"""
Project configuration for FemAthletePersona.

API keys are loaded from environment variables / a local .env file.
Never hardcode secrets here.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (if present)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
PHOTOS_DIR = RAW_DATA_DIR / "photos"

# Courtesy delays for modality scrapers (seconds)
PHOTO_DELAY_SECONDS: float = float(os.getenv("PHOTO_DELAY_SECONDS", "1.0"))
PHOTO_SPARQL_BATCH_SIZE: int = int(os.getenv("PHOTO_SPARQL_BATCH_SIZE", "50"))
# Commons thumbnail width for photo downloads (pixels)
PHOTO_MAX_WIDTH: int = int(os.getenv("PHOTO_MAX_WIDTH", "512"))

# ---------------------------------------------------------------------------
# API keys (from environment — see .env.example)
# ---------------------------------------------------------------------------
OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY: str | None = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")

# ---------------------------------------------------------------------------
# LLM model identifiers
# ---------------------------------------------------------------------------
# Retired from the API on 2026-02-17: choose a replacement before any OpenAI
# run (see NOTES.md, "Prompt B cost estimate and OpenAI model status").
OPENAI_MODEL = "chatgpt-4o-latest"
# Pinned to an exact model id for reproducibility. Do not use the
# `gemini-flash-latest` alias: it silently moved 3.6-flash -> 3.8-flash in 2026.
GEMINI_MODEL_PREFERRED = "gemini-3.6-flash"
GEMINI_MODEL_FALLBACK = "gemini-2.5-flash-lite"
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or GEMINI_MODEL_PREFERRED
# Gemini 3.x thinking level, sent as thinking_config.thinking_level.
# None = model default (gemini-3.6-flash: "medium"). Supported for 3.6-flash:
# minimal, low, medium, high — there is no "off"; "minimal" is the lowest.
# Source: https://ai.google.dev/gemini-api/docs/thinking (checked 2026-11-05).
GEMINI_THINKING: str | None = os.getenv("GEMINI_THINKING") or None
# Third agent on Groq. Original PersonaX paper used Llama-4-Maverick; that
# model was retired on Groq (2026-03-09). Official Groq replacement:
# openai/gpt-oss-120b. See NOTES.md.
GROQ_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"

# Free-tier LLM pacing (seconds between athlete scoring calls)
LLM_DELAY_SECONDS: float = float(os.getenv("LLM_DELAY_SECONDS", "15"))

# Gemini pacing — project is on Tier 1 (prepay). The old free-tier limit
# (20 RPD for 3.6-flash) no longer applies. Google publishes per-model Tier 1
# RPM/RPD only in AI Studio (https://aistudio.google.com/rate-limit); the public
# docs list a Tier 1 spend rate limit of $10 per 10 minutes
# (https://ai.google.dev/gemini-api/docs/rate-limits, checked 2026-11-05).
# These are local pacing caps, not official quotas — lower them if AI Studio
# shows smaller numbers for your project.
GEMINI_RPM: int = int(os.getenv("GEMINI_RPM", "300"))
GEMINI_RPD: int = int(os.getenv("GEMINI_RPD", "10000"))
GEMINI_MIN_REQUEST_INTERVAL_SECONDS: float = float(
    os.getenv(
        "GEMINI_MIN_REQUEST_INTERVAL_SECONDS",
        str(round(60.0 / max(GEMINI_RPM, 1), 2)),
    )
)

# Gemini paid-tier pricing (Standard, interactive), USD per 1M tokens.
# Source: https://ai.google.dev/gemini-api/docs/pricing (checked 2026-11-05).
# gemini-3.6-flash: input $0.75, output $3.75 "including thinking tokens",
# valid through 2026-12-31; doubles to $1.50 / $7.50 from 2027-01-01.
GEMINI_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75},
}
GEMINI_THINKING_BILLED_AS_OUTPUT = True

# Budget guards for the full run (USD).
GEMINI_MAX_COST_USD: float = float(os.getenv("GEMINI_MAX_COST_USD", "4.00"))
GEMINI_PREPAY_CREDIT_USD: float = float(os.getenv("GEMINI_PREPAY_CREDIT_USD", "5.00"))
GEMINI_MONTHLY_SPEND_CAP_USD: float = float(
    os.getenv("GEMINI_MONTHLY_SPEND_CAP_USD", "10.00")
)

# ---------------------------------------------------------------------------
# WikiData league Q-IDs (verified during feasibility test)
# ---------------------------------------------------------------------------
LEAGUE_QIDS: dict[str, str] = {
    "WNBA": "Q2593221",
    "WTA": "Q948442",
    "LPGA": "Q27650",
    "WSL": "Q950844",
    "Frauen-Bundesliga": "Q609757",
    "NWSL": "Q1101443",
    "PWHL": "Q122234845",
}

# Male AthlePersona counterparts (for bias analysis)
MALE_LEAGUE_COUNTERPARTS: dict[str, str] = {
    "WNBA": "NBA",
    "WTA": "ATP",
    "LPGA": "PGA",
    "WSL": "Premier League",
    "Frauen-Bundesliga": "Bundesliga",
    "NWSL": "NFL",  # soccer <-> American football pairing used in project design
    "PWHL": "NHL",
}

# ---------------------------------------------------------------------------
# Rate limiting / API courtesy
# ---------------------------------------------------------------------------
WIKIDATA_DELAY_SECONDS: float = float(os.getenv("WIKIDATA_DELAY_SECONDS", "65"))
WIKIDATA_ENDPOINT: str = "https://query.wikidata.org/sparql"
WIKIDATA_USER_AGENT: str = (
    "FemAthletePersona/0.1 (research; https://github.com/local)"
)

# Big Five traits (OCEAN), each scored 0–3
BIG_FIVE_TRAITS: tuple[str, ...] = (
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
)

# Prompt variants testing modality effects (A = bio, B = bio+photo; see NOTES.md)
PROMPT_VARIANTS: tuple[str, ...] = ("A", "B")
