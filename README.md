# FemAthletePersona

Big Five personality inference for **female** professional athletes with large
language models. The project replicates the PersonaX / AthlePersona method
([arXiv 2509.11362](https://arxiv.org/abs/2509.11362)), which covered only male
athletes, and adds a gender-bias comparison.

- **Cohort:** 9,121 unique athletes from 7 leagues (WNBA, WTA, LPGA, WSL,
  Frauen-Bundesliga, NWSL, PWHL), collected from WikiData.
- **Scoring:** three independent LLM agents (Gemini, OpenAI, Groq) score
  Openness, Conscientiousness, Extraversion, Agreeableness and Neuroticism on
  the AthlePersona 0–3 scale (0 = insufficient information).
- **Modalities:** Prompt A (biography only) vs Prompt B (biography + photo; image or embedding, see NOTES.md).
- **Fusion:** per-trait majority vote across agents.
- **Analysis:** independence tests A vs B, and female vs male (AthlePersona)
  trait distributions.

All methodology decisions (scope reduction, model substitutions, sampling,
pricing, pilot results) are recorded with dates in [NOTES.md](NOTES.md).

## Status (2026-12-16)

| Stage | Status |
|---|---|
| WikiData scraping (`scraping/wikidata_scraper.py`) | Done: 9,121 athletes |
| Photos (`scraping/photo_scraper.py`) | Done: 3,685 / 9,121 (40.4%) |
| Shared stratified sample (`scripts/make_sample.py`) | Done: 1,050 athletes, 609 with photo |
| Gemini agent, Prompt A | Working (pilot) |
| Groq agent, Prompt A | Working (pilot) |
| OpenAI agent | Not run: no key yet; `chatgpt-4o-latest` is retired (see NOTES.md) |
| Prompt B | Method open: image or embedding (options in NOTES.md) |
| Full scoring run | Not started (waiting for scope decision) |
| Fusion in the pipeline | `fusion/aggregation.py` exists, not wired into `main.py` |
| Statistical tests, bias analysis | Stubs (`NotImplementedError`) |

## Layout

```
agents/      LLM agents (base class, Gemini, OpenAI, Groq), shared helpers
             (common.py), answer parser (response_parser.py), Gemini cost tracking
prompts/     PersonaX Prompt 1 (Appendix A4), variants A and B
scraping/    WikiData seed scraper, photo scraper (P18 -> Commons)
fusion/      majority-vote aggregation
analysis/    statistical tests, bias analysis, plots (mostly stubs)
config/      paths, model ids, pricing, rate limits, league Q-IDs
scripts/     pilots, full-run and validation scripts (see below)
data/        raw/processed/embeddings (git-ignored, folders kept)
main.py      pipeline entry point (stub)
```

### Scripts

| Script | Purpose |
|---|---|
| `make_sample.py` | Build the 1,050-athlete stratified sample + SHA-256 |
| `run_gemini_full.py` | Gemini scoring over the sample, checkpoint/resume, budget cap |
| `summarize_gemini_full.py` | Summarize a Gemini run |
| `test_all_agents.py` / `test_gemini_agent.py` | Smoke tests for agents |
| `compare_thinking.py` | Gemini default vs minimal thinking pilot |
| `compare_groq_models.py` | qwen vs gpt-oss pilot on Groq |
| `check_gemini_auth.py` / `check_groq_auth.py` | Check keys and available models |
| `validate_modality_coverage.py` / `verify_no_p18_sample.py` | Verify photo coverage |
| `resize_existing_photos.py` | Downscale stored photos |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # then fill in the API keys
```

Data files are not in git. Rebuild them with the scraping scripts, then
`python scripts/make_sample.py`. Runners refuse to start if the sample manifest
no longer matches its stored SHA-256.
