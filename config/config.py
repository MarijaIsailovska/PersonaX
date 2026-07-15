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

# ---------------------------------------------------------------------------
# API keys (from environment — see .env.example)
# ---------------------------------------------------------------------------
OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY: str | None = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")

# ---------------------------------------------------------------------------
# LLM model identifiers
# ---------------------------------------------------------------------------
OPENAI_MODEL = "chatgpt-4o-latest"
GEMINI_MODEL = "gemini-2.5-flash"
LLAMA_MODEL = "meta-llama/llama-4-maverick-17b-128e-instruct"  # TODO: confirm Groq slug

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

# Delay between LLM scoring calls (seconds)
LLM_DELAY_SECONDS: float = float(os.getenv("LLM_DELAY_SECONDS", "1.0"))

# Big Five traits (OCEAN), each scored 0–3
BIG_FIVE_TRAITS: tuple[str, ...] = (
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
)

# Prompt variants testing modality effects
PROMPT_VARIANTS: tuple[str, ...] = ("A", "B", "C", "D")
