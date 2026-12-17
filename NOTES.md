# FemAthletePersona — project notes

## Modality scope (deliberate reduction)

**Decision date:** 2026-08-03

FemAthletePersona tests **two** modality variants only:

| Variant | Modalities | Coverage |
|---------|------------|----------|
| **Prompt A** | Biography only (WikiData seed fields) | All **9,121** unique athletes |
| **Prompt B** | Biography + photo (WikiData P18 → Commons thumb ≤512px) | **3,685 / 9,121 (40.4%)** |

Athletes without a usable photo are scored with Prompt A via automatic **B → A**
fallback (not treated as errors).

### Why interviews (Prompt C) and social media (Prompt D) were dropped

The initial research plan mirrored a four-variant ladder (A bio → B +photo →
C +interview → D +social). Interview transcripts have **no reliable structured
source** for this population; collecting them would require heavy manual
curation with uncertain gain for the core research question (whether *additional*
modalities improve LLM Big Five consistency). That curation cost was judged too
high relative to benefit for this project timeline.

This is a **deliberate scope reduction from the initial 4-variant plan**, not a
limitation discovered late in analysis. The paper’s methodology section should
describe the study as comparing Prompt A vs Prompt B (bio vs bio+photo), with
photo coverage reported as an independently verified WikiData/Commons property
rate rather than as incomplete data collection.

### Photo coverage verification

Coverage of 40.4% was checked by sampling athletes the scraper marked as having
no P18 image and confirming via independent WikiData SPARQL and `wbgetentities`
queries that those IDs genuinely lack P18. Positive controls (athletes with
photos on disk) all had P18. See `scripts/verify_no_p18_sample.py`.

## Third agent model substitution (Llama-4-Maverick → gpt-oss-120b)

**Decision date:** 2026-09-06

The original PersonaX / AthlePersona paper used **Llama-4-Maverick** as one of
the three independent LLM scorers. That model was **deprecated and retired on
Groq on 2026-03-09**. Groq’s deprecation notice recommends
**`openai/gpt-oss-120b`** as the replacement.

On the free Groq tier available for this project there is **no direct successor
in the same Llama model family**. FemAthletePersona therefore runs the third
agent as **`GroqAgent`** (`agents/groq_agent.py`) calling **`openai/gpt-oss-120b`**
via the same Groq API / `GROQ_API_KEY`.

This is a **documented, deliberate methodology adjustment**, not a silent swap.
When writing the thesis/paper methodology section, state explicitly:

1. PersonaX used Llama-4-Maverick;
2. that model was retired on Groq (March 2026) with no free-tier Llama successor;
3. FemAthletePersona follows Groq’s official recommended replacement
   (`openai/gpt-oss-120b`) for the third independent scorer.

Do not describe the third agent as “Llama” in results tables without this note.

## Prompt text: PersonaX Appendix A4, Prompt 1 (verbatim)

**Decision date:** 2026-09-06

`prompts/big_five_prompt.py` uses the **original PersonaX prompt** from
[arXiv 2509.11362](https://arxiv.org/abs/2509.11362) **Appendix A4, Prompt 1**,
adapted only for FemAthletePersona athlete fields:

- Name
- Gender (defaults to Female for this cohort)
- Description: `{league} player, from {country}` (country ← WikiData nationality)

An earlier fairness paraphrase that explicitly told models to use training
knowledge was **replaced** by this paper text. Prompt 1 already instructs models
to base the analysis on publicly available information (interviews, public
behavior, career patterns, biographical details), which is the paper’s own
wording for that principle.

**Output format (decision: keep paper format, not JSON-only):** Agents request
the full Analysis / Score / Justification structure plus a `Summary: O-C-E-A-N`
line. Numeric scores are parsed from `Summary:` (with per-trait `- Score:` and
legacy JSON as fallbacks). The full model text is stored on each agent’s
`last_raw_response` / smoke-test `raw_response` fields so a future dataset
release can mirror PersonaX Table A2 (`*_output` text alongside numeric scores).

Prompt B adds a short photo-attachment note after Individual Information; the
rest of Prompt 1 is unchanged.

## Gemini model pin, billing tier, and cost tracking

**Decision date:** 2026-11-05

**Exact model: `gemini-3.6-flash`** (`GEMINI_MODEL` in `config/config.py`).
The `gemini-flash-latest` alias is no longer used. It silently changed its
underlying model during the project (observed resolving to 3.6-flash, later
to 3.8-flash in 429 quota messages). The paper must report the exact model id;
an alias would make results irreproducible.

**Billing:** the Google project is on Tier 1 prepay. The old free-tier limit
(20 requests/day) no longer applies. Pacing now uses local caps
`GEMINI_RPM=300` / `GEMINI_RPD=10000`. Google publishes per-model Tier 1 limits
only in AI Studio; the public docs give a Tier 1 spend rate limit of
$10 per 10 minutes.

**Pricing used for cost estimates** (Standard paid tier, per 1M tokens;
source https://ai.google.dev/gemini-api/docs/pricing, checked 2026-11-05):
input $0.75, output $3.75, thinking tokens billed as output. Valid through
2026-12-31; both prices double from 2027-01-01, so any run after that date
needs the constants in `config/config.py` updated.

Each successful Gemini call stores its token usage (prompt / output / thinking)
and estimated cost in the result row. Failed calls have no usage and are not
counted. `scripts/run_gemini_full.py` stops cleanly at `GEMINI_MAX_COST_USD`
(default $4.00), counted against the cost already recorded in the checkpoint.

Gemini now returns the PersonaX plain-text Analysis/Score/Justification format.
The earlier JSON response mode was removed, matching the OpenAI and Groq agents.

## Shared scoring sample (stratified, 1,050 athletes)

**Decision date:** 2026-11-05

Scoring all 9,121 seed athletes with Gemini at default thinking was projected
at ~$66, well above budget. All agents now score one fixed shared sample built
by `scripts/make_sample.py` and saved to `data/processed/sample_manifest.json`:

- Source: the deduplicated WikiData seed (9,121 unique IDs; an athlete listed
  in two leagues counts once, see "Multi-league athletes" below).
- Stratified by league: up to 150 per league, random seed 42. Every league has
  more than 150 athletes, so the sample is 7 × 150 = 1,050.
- Order (revised 2026-11-05, before any run on the sample): athletes are
  shuffled within each league, then interleaved one per league in turn
  (sorted league order). Every block of 7 consecutive athletes (positions
  1-7, 8-14, ...) contains exactly one athlete per league, so a run stopped
  early is league-balanced to within one athlete. The first version shuffled
  the whole list, which left short prefixes unbalanced (first 21: 8 LPGA,
  no WNBA or Frauen-Bundesliga).
- Each entry records `league`, `wikidata_id`, `name` and `has_photo`;
  609 of 1,050 (58%) have a local photo (WTA 23% up to PWHL 83%).

`scripts/run_gemini_full.py` and `scripts/test_all_agents.py` take `--sample`
(default: the manifest) and score athletes in manifest order, so every agent
sees exactly the same athletes. Rebuilding the manifest reproduces the same order.

### Manifest hash

`make_sample.py` writes the SHA-256 of the manifest to
`data/processed/sample_manifest.sha256`. `load_sample_athletes()` (used by
every runner, including `run_gemini_full.py`, `test_all_agents.py` and any
future Groq/OpenAI full-run script) refuses to run if the manifest no longer
matches.

**Sample manifest SHA-256:**
`a95b9ad54644cabfcb44e07af9f21d9ec6488e06bdf8ef4c0836488568f55559`

### Unnamed athletes replaced

165 of the 9,121 seed athletes have no name in WikiData (the name is empty or
equal to the QID), so the prompt would show only an ID. 31 of them had been
drawn into the sample; none had been scored yet. Each was replaced with a
named athlete from the same league who was not in the sample, chosen with a
separate RNG seeded 42 (leagues in sorted order, unnamed IDs in sorted
order). All other athletes are unchanged. The list is also stored in the
manifest under `replacements`.

| League | Old (unnamed) | New | New name |
|---|---|---|---|
| Frauen-Bundesliga | Q14907787 | Q68339996 | Alexandra Crone |
| Frauen-Bundesliga | Q18219642 | Q14901471 | Ina Großmann |
| Frauen-Bundesliga | Q18907735 | Q1083135 | Christina Eckmann |
| LPGA | Q13562610 | Q22957636 | Sadena Parks |
| LPGA | Q13562919 | Q1876855 | Dewi Claire Schreefel |
| LPGA | Q16227914 | Q1792109 | Gwladys Nocera |
| LPGA | Q4568205 | Q127451205 | Lauren Hartlage |
| LPGA | Q4858543 | Q120296798 | Kokona Sakurai |
| LPGA | Q4951212 | Q95653 | Caroline Masson |
| LPGA | Q6385766 | Q6152605 | Jane Park |
| LPGA | Q6501697 | Q116947891 | Sarah Jane Smith |
| LPGA | Q6803488 | Q6707639 | Lydia Ko |
| LPGA | Q6836826 | Q4898772 | Betty Burfeindt |
| LPGA | Q6932014 | Q108055791 | Maria Torres |
| LPGA | Q7310158 | Q107820004 | Pajaree Anannarukarn |
| LPGA | Q7925399 | Q11958704 | Ariya Jutanugarn |
| NWSL | Q60256923 | Q16604163 | Mollie Pathman |
| NWSL | Q63258816 | Q17281070 | Abby Smith |
| NWSL | Q96775403 | Q29857641 | Madison Tiernan |
| NWSL | Q96776891 | Q460924 | Caroline Seger |
| PWHL | Q22096326 | Q104761615 | Emma Maltais |
| PWHL | Q28131276 | Q124220439 | Sarah Bujold |
| PWHL | Q64437530 | Q29531245 | Hayley Scamurra |
| WNBA | Q19561103 | Q2849402 | Angel Robinson |
| WNBA | Q24577071 | Q4739777 | Amanda Thompson |
| WNBA | Q43424212 | Q93927158 | Jaylyn Agnew |
| WTA | Q106450529 | Q19835400 | Bernice van de Velde |
| WTA | Q18010026 | Q104767538 | Olivia Gadecki |
| WTA | Q47088473 | Q12509 | Svetlana Parkhomenko |
| WTA | Q62109553 | Q4124897 | Varatchaya Wongteanchai |
| WTA | Q62273850 | Q259276 | Akiko Morigami |

### Multi-league athletes (first league wins)

147 seed athletes appear in more than one league (WSL+NWSL 53,
Frauen-Bundesliga+NWSL 49, WSL+Frauen-Bundesliga 38, all three 5,
WNBA+NWSL 1, WTA+Frauen-Bundesliga 1). The loader keeps each athlete once,
under the first league in seed file order: WNBA, WTA, LPGA, WSL,
Frauen-Bundesliga, NWSL, PWHL.

Consequence: NWSL is undercounted. Shared players are never labeled NWSL. In
the original sample 36 athletes were affected (26 labeled WSL, 10 labeled
Frauen-Bundesliga); after the unnamed-athlete replacement (Q18907735,
Frauen-Bundesliga + NWSL, was replaced) it is 35: 26 labeled WSL and 9
labeled Frauen-Bundesliga, 22 of whom also appear under NWSL in the seed. The
other 13 are WSL + Frauen-Bundesliga. League labels in this project are therefore a
single assigned label per athlete, not mutually exclusive memberships in
reality; league-level comparisons should be read with that in mind.

### Reusable pilot results (not imported)

Pilot rows do not store the prompt text, so an exact prompt-hash match is not
possible for them. Instead, today's prompt (SHA-256 per athlete) was
rebuilt and its Gemini token count (free `count_tokens`) compared with the
billed prompt tokens of each saved call. All 21 matched exactly, and the
prompt code (`prompts/big_five_prompt.py`) was last modified before these runs:

- Gemini gemini-3.6-flash, default thinking, Prompt A: the 20 pilot athletes
  ($0.1454) plus Sarah Bujold from the smoke test ($0.0082); $0.154 total.
- Groq openai/gpt-oss-120b, Prompt A: the 20 pilot athletes (free tier; saves
  20 requests and 30,262 tokens of daily quota).
- Not reusable: Gemini minimal-thinking rows, all qwen rows (different
  setting/model than the current run), and the September all-agents smoke test
  (older prompt code).

From now on, `GeminiAgent`, `GroqAgent` and `run_gemini_full.py` record a
`prompt_sha256` per call, so future reuse can be checked exactly.

## Gemini thinking level

gemini-3.6-flash thinks by default at level `medium`. Supported levels are
`minimal`, `low`, `medium` and `high`; thinking cannot be switched off fully.
It is set with `thinking_config.thinking_level`
(https://ai.google.dev/gemini-api/docs/thinking). `GEMINI_THINKING` in
`config/config.py` is unset by default, which keeps the model default.

`scripts/compare_thinking.py` scored the first 20 sample athletes (Prompt A)
at default and at `minimal` (2026-11-05, raw outputs in
`data/processed/thinking_comparison.json`):

| Trait | Exact match | Mean abs diff |
|---|---|---|
| Openness | 65% | 0.65 |
| Conscientiousness | 85% | 0.35 |
| Extraversion | 90% | 0.20 |
| Agreeableness | 50% | 0.60 |
| Neuroticism | 65% | 0.45 |
| All traits | 71% | 0.45 |

For comparison, two separate default-thinking runs on the first 18 of these
athletes agreed on 81% of scores (mean abs diff 0.26), so the default setting
itself is not fully repeatable at temperature 0.2. `minimal` used 0 thinking
tokens and cost $0.0020 per athlete vs $0.0073 at default (about $2.10 vs
$7.63 for the 1,050-athlete sample). Default gave all zeros (insufficient
information) for 3 of 20 athletes, all WTA; `minimal` gave at least one
nonzero score for each of them.

## Groq third-agent pilot: qwen/qwen3.8-27b vs openai/gpt-oss-120b

**Date:** 2026-11-05. **Status:** pilot only; `GROQ_MODEL` unchanged
(`openai/gpt-oss-120b`).

Why: `scripts/check_groq_auth.py` showed qwen/qwen3.8-27b is the only Groq
model on this key that accepts images, which Prompt B needs; gpt-oss-120b is
text-only. `scripts/compare_groq_models.py` scored the 20 athletes from the
thinking comparison (9 have photos). Gemini scores are the saved
default-thinking results. Raw results: `data/processed/groq_pilot_raw.jsonl`.

| Model / prompt | Calls | Summary parsed | All-zero | Zero-score share | Tokens/call (prompt / completion / reasoning) |
|---|---|---|---|---|---|
| qwen A | 20 | 100% | 25% | 74% | 659 / 384 / 0 |
| gpt-oss A | 20 | 100% | 0% | 32% | 679 / 834 / 537 |
| qwen B (photo) | 9 | 100% | 11% | 64% | 2,504 / 346 / 0 |
| Gemini default (reference) | 20 | — | 15% | 30% | — |

The photo adds about 1,845 prompt tokens per call.

| Agreement (all traits) | n | Exact match | Mean abs diff |
|---|---|---|---|
| qwen A vs gpt-oss A | 20 | 49% | 1.03 |
| qwen A vs Gemini default | 20 | 47% | 1.15 |
| gpt-oss A vs Gemini default | 20 | 52% | 0.70 |
| qwen B vs qwen A (photo) | 9 | 84% | 0.33 |

Finding: qwen parses reliably but answers 0 ("insufficient information")
for about three quarters of trait scores, mostly Openness, Extraversion,
Agreeableness and Neuroticism. gpt-oss and Gemini give 0 for about a third.
qwen's high B-vs-A agreement mainly reflects zeros matching zeros, so the
photo moved few scores. Assuming 200,000 tokens/day per model, the
1,050-athlete sample takes about 5.5 days for qwen A, 7.9 days for gpt-oss A,
and 14 days for qwen A + B (599 photo athletes) on one model budget.

### Still in scope

- Three LLM agents (Gemini, OpenAI, Groq/`openai/gpt-oss-120b`) with majority-vote fusion
- Prompt A and Prompt B scoring
- Gender / AthlePersona bias comparison
- Statistical independence tests across modality conditions A vs B

## Prompt B cost estimate and OpenAI model status

**Date:** 2026-12-16. **Status:** waiting for the supervisor's decision on scope.

Prompt B runs only for athletes with a photo (609 in the sample, 3,685 in the
full set); the rest get Prompt A. Per-call tokens for Prompt A are the pilot
means (Gemini: 632 prompt / 361 output / 1,451 thinking at default). Image
tokens: Gemini measured with free `count_tokens` on 5 real photos
(+~1,090 tokens per call, image plus the Prompt B note); OpenAI from the
official formula (gpt-4o high detail 765, gpt-5.1 630); qwen from the pilot
(+~1,845).

| Model | Sample (1,050) | Full (9,121) |
|---|---|---|
| Gemini default thinking, until 2026-12-31 | $12.56 | $96.10 |
| Gemini default thinking, from 2027-01-01 | $25.11 | $192.20 |
| Gemini minimal thinking, until 2026-12-31 | $3.82 | $28.63 |
| gpt-4o (high detail, ~400 output tokens assumed) | $10.42 | $78.51 |
| gpt-5.1 (~1,800 output tokens assumed, rough) | ~$31.65 | ~$243.53 |
| qwen3.8-27b on Groq free tier (200k tokens/day) | ~14 days | ~101 days |
| qwen3.8-27b on Groq paid (aggregator price, unverified) | ~$4.32 | ~$31.86 |

Batch API halves Gemini and OpenAI prices (results within 24 h).

**OpenAI model:** `chatgpt-4o-latest` (in `config/config.py`) was removed from
the API on 2026-02-17. `gpt-4o`, `gpt-4.1` and `gpt-4.1-mini` shut down on
2027-01-14 (OpenAI deprecations page, checked 2026-12-16). A replacement must
be chosen before any OpenAI run; no OpenAI key is configured yet.

Sources (checked 2026-12-16): https://aistudio.google.com/docs/pricing,
https://developers.openai.com/api/docs/pricing,
https://developers.openai.com/api/docs/deprecations,
https://developers.openai.com/api/docs/guides/images-vision.

## Prompt B options (image vs embedding)

**Date:** 2026-12-17. **Status:** open; the supervisor picks one option.

| Option | Third agent for B | Sample A+B, until 2026-12-31 / from 2027-01-01 | Full A+B, until / from |
|---|---|---|---|
| 1. Image sent directly | qwen3.8-27b | ~$23 / ~$36 | ~$206 / ~$303 |
| 2. Embedding (1,024-d) as text | gpt-oss-120b | ~$34 / ~$49 | ~$242 / ~$355 |
| 3. PCA-reduced embedding (~64-d) as text | gpt-oss-120b | ~$23 / ~$35 (estimate) | ~$177 / ~$271 (estimate) |
| 4. Embeddings only in the statistical analysis | none (no LLM calls for B) | ~$14 / ~$22 | ~$123 / ~$189 |

All rows: Gemini default thinking + gpt-4o + the Groq agent. Option 3 assumes
~450 Gemini / ~320 OpenAI tokens for the reduced vector (not measured).
Option 4 drops the LLM-level A vs B comparison.

### Embedding as text: measurements

Measured token cost of a serialized embedding (random unit vector,
comma-separated, 3 decimals): Gemini `count_tokens` 7,169 (1,024-d) / 3,585
(512-d); OpenAI `o200k_base` 5,120 / 2,560. This is more than the image
itself (~1,090 Gemini tokens, 765 for gpt-4o at high detail).

A+B cost with 1,024-d embeddings (output assumed equal to Prompt A):

| Model | Sample (1,050) | Full (9,121) |
|---|---|---|
| Gemini default thinking, until 2026-12-31 | $15.33 | $112.90 |
| Gemini default thinking, from 2027-01-01 | $30.67 | $225.80 |
| Gemini minimal thinking, until 2026-12-31 | $6.59 | $45.43 |
| gpt-4o | $17.05 | $118.63 |
| gpt-5.1 (~1,800 output tokens assumed) | ~$35.07 | ~$264.21 |
| gpt-oss-120b on Groq, paid (aggregator price) | ~$1.47 | ~$10.54 |
| gpt-oss-120b on Groq, free tier | ~34 days | ~229 days |

Three agents together (Gemini default + gpt-4o + gpt-oss paid): ~$34 sample /
~$242 full before 2027-01-01; ~$49 / ~$355 after.
