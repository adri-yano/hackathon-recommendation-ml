# CODE GUIDE — Structure, Functionality, and How Every Folder and File Works

This guide explains the project folder by folder and file by file: what each
part does, why it exists, how it is implemented, and how data flows through it.

Companion document: `docs/IMPLEMENTATION_REPORT.md` (implementation history,
final report, and test results).

---

## 1. Top-Level Structure

```
hackathon-recommendation-ml/
├── data/            Datasets, dataset generator, evaluation outputs, plots
├── notebooks/        Jupyter exploration notebook + its verification script
├── src/              Core ML implementation (preprocessing, recommender, evaluation)
├── app/              User-facing services (Streamlit UI, FastAPI REST service)
├── tests/            Automated pytest suite (290 tests)
├── docs/             This documentation (code guide + implementation report)
├── README.md         Main project documentation
├── ARCHITECTURE.md   Technical architecture document
├── requirements.txt  All dependencies pinned with purposes
└── .gitignore        Version-control exclusions
```

Reading order for someone new to the codebase:

1. `README.md` — overview and run commands.
2. This guide — what lives where and why.
3. `ARCHITECTURE.md` — algorithm details and evaluation methodology.
4. `src/preprocessing.py` → `src/recommender.py` → `src/evaluation.py` — the ML core, in data-flow order.

---

## 2. `src/` — The Machine Learning Core

Three modules, no UI code, no HTTP code. Everything else in the project is a
consumer of these files.

### 2.1 `src/__init__.py`

Marks `src` as a Python package so `from src.recommender import ...` works
from the project root (used by the apps, the tests, and the notebook).

### 2.2 `src/preprocessing.py`

**Purpose:** turn raw CSV rows into clean text "documents" that TF-IDF can
vectorize, plus all shared constants and level encodings.

**Key components and how they work:**

| Function / constant | What it does |
|---|---|
| `DEVELOPERS_CSV`, `HACKATHONS_CSV`, `DEVELOPER_COLS`, `HACKATHON_COLS` | Canonical paths and required column lists, used for validation everywhere |
| `EXPERIENCE_MAP`, `DIFFICULTY_MAP` | Ordinal 1–4 encodings of developer experience and hackathon difficulty |
| `load_developers()` / `load_hackathons()` | Load a CSV, assert required columns exist, coerce IDs to int, fill null text cells with `""` |
| `clean_text(text)` | Lowercase; replace `,` `/` \|` `+` `;` separators with spaces; keep letters, digits, dots (for `Node.js`); collapse whitespace |
| `create_developer_document(profile, weights)` | Concatenates cleaned profile fields, repeating each field according to `weights` (default skills×4, interests×3, technologies×2, categories×1). Repetition is a **field-boosting heuristic**: with `sublinear_tf=True` the TF-IDF stage applies `log(1+tf)`, so these counts order influence rather than define exact percentages. Experience-level strings are deliberately excluded because alignment is modelled separately by `experience_similarity()` |
| `create_hackathon_document(hackathon)` | Same idea for events: required_skills×4, categories×3, technologies×2, title×2, description×1 — difficulty strings are excluded for the same reason as developer levels |
| `prepare_hackathon_documents(df)` | Applies the document builder to every row, preserving row order |
| `filter_active_hackathons(df, reference_date)` | Drops rows whose `deadline` is before `reference_date` (default: today) and resets the index. Accepting a fixed date makes expiry logic deterministically testable |
| `encode_experience_level()` / `encode_difficulty_level()` | Map level strings to 1–4; unknown values fall back to 2 (Intermediate) so bad input degrades instead of crashing |
| `experience_similarity(dev, hack)` | `1 - abs(dev_num - hack_num)/3`, giving 1.0 for aligned levels down to 0.0 for maximum mismatch |
| `get_all_skills()` / `get_all_categories()` / `get_all_technologies()` | Unique sorted term lists used to populate Streamlit dropdowns |
| `load_all_data()` | One-call convenience loader returning both DataFrames |

**Self-test:** running `python src/preprocessing.py` executes a quick smoke
check (loads data, builds sample documents, prints similarity examples).

### 2.3 `src/recommender.py`

**Purpose:** the recommendation engine. One class, `HackathonRecommender`,
plus a factory function. Both the Streamlit app and the FastAPI service call
the **same** engine — no duplicated logic.

**Configuration (`DEFAULT_CONFIG`):**

- TF-IDF knobs: `max_features=500`, `ngram_range=(1,2)`, `min_df=1`,
  `max_df=0.85`, `sublinear_tf=True`.
- Scoring weights: `text_weight=0.85`, `experience_weight=0.15`
  (these must sum to 1.0 — enforced by `update_config`).
- Field boost counts: skills 4, interests 3, technologies 2, categories 1.
- Output knobs: `default_top_k=5`, `min_combined_score=0.05` (the
  combined-score relevance gate; `min_similarity_threshold` is retained only
  for configuration compatibility). Ranking also classifies each result's
  usable signal via `profile_signal` (`text+experience` |
  `experience_only` | `no_signal`) and a `recommendation_basis` sentence,
  with a never-silent fallback that returns explained results plus a
  `notice` when every candidate scores below the gate.

**Lifecycle methods:**

| Method | Working |
|---|---|
| `__init__(hackathons_df, config)` | Stores the full (unfiltered) catalogue in `_hackathons_raw` and merges user config over defaults. Nothing is fitted yet |
| `fit(reference_date)` | Validates required columns; filters expired events; builds documents for active events; **fits** `TfidfVectorizer` on them and stores the sparse matrix `_hack_matrix`. Raises `ValueError` when no active events remain |
| `recommend(profile, top_k, include_expired)` | Fills missing fields (`_fill_missing_fields`), builds the developer document, **transforms** it with the fitted vectorizer, computes cosine similarity against `_hack_matrix`, computes experience-alignment scores, blends `combined = 0.85·text + 0.15·experience`, filters scores below the threshold, sorts descending, and returns top-K dicts containing scores plus explanations |
| `get_similarity_scores(profile)` | Same pipeline but returns a DataFrame with all active events ranked, used by evaluation and the API `/scores` endpoint |
| `add_hackathon(hackathon_dict)` | Validates required keys, positive-integer ID, ID uniqueness, difficulty vocabulary, and `YYYY-MM-DD` deadline; appends one row to `_hackathons_raw`; calls `fit()` so the new event joins the catalogue and the TF-IDF matrix is rebuilt over the updated corpus. Additions are temporary and process-local — never persisted to CSV/database, lost on restart, and not shared with the Streamlit instance |
| `refit()` | Explicit rebuild hook: marks the engine unfitted and re-runs `fit()` from `_hackathons_raw` |
| `update_config(new_config)` | Validates `text_weight + experience_weight == 1.0` (1e-6 tolerance) and non-negative field boosts, then applies and refits — correct because field boosts affect document construction inside `fit()` |
| `get_vocabulary()` / `get_top_terms_for_hackathon(id)` | Introspection helpers exposing the fitted vocabulary and the highest TF-IDF terms of a given event |
| `describe_config()` | Prints the current configuration |

**Fit vs transform vs refit (the key distinction):**

- **Fit** happens only on the hackathon catalogue, so the vocabulary and IDF
  statistics describe the item space.
- **Transform** is used for every developer profile at query time; unknown
  skill tokens simply receive zero weight — they cannot enlarge the
  vocabulary or alter IDF.
- **Refit** happens only when the catalogue changes (via `add_hackathon`,
  `refit`, or `update_config`) because a new event may introduce vocabulary
  that the previous vocabulary could not represent. Refitting on every
  request would be wasteful and would let per-request text perturb IDF.

**Explanation generation (`_explain`):** builds lowercase token sets from the
profile and event fields and takes plain set intersections for matching
skills, matching interests/categories, and matching technologies, then labels
the experience gap. Every statement in an explanation is traceable to actual
field values — nothing is generated prose.

**Factory:** `build_recommender(path, config, reference_date)` loads
`data/hackathons.csv`, constructs, and fits the engine in one call; this is
the entry point both apps use.

**Self-test:** `python src/recommender.py` runs profile scenarios (ML, web,
blockchain, empty, unknown skills), weight variants, and vocabulary term
inspection.

### 2.4 `src/evaluation.py`

**Purpose:** metrics, manually reviewed ground truth, and experiments.

**Ground truth (`GROUND_TRUTH`):** six test profiles spanning beginner mobile,
ML/healthcare, full-stack web, blockchain, DevOps expert, and data science.
Each carries a relevance dict mapping hackathon IDs to graded judgments:

- `2` = highly relevant, `1` = somewhat relevant, `0` = explicitly irrelevant,
- IDs **absent** from the dict are *unjudged*, not irrelevant.

**Judged-and-retrievable evaluation at a pinned snapshot:** the helper

```python
filter_to_judged(ranked_ids, relevance)
```

removes unjudged IDs from a ranked list before any metric sees it. All
metrics therefore measure performance on the judged subset only, and the
random baseline shuffles only judged IDs so system and baseline share an
identical candidate population.

**Metrics and their denominators:**

| Metric | Definition | Denominator |
|---|---|---|
| `precision_at_k` | relevant items within judged top-K | K |
| `recall_at_k` | judged-relevant items found in judged top-K | total judged-relevant items |
| `dcg_at_k` | `sum rel_i / log2(rank+1)` over judged top-K | — |
| `ideal_dcg_at_k` | DCG of judged grades sorted descending | — |
| `ndcg_at_k` | judged DCG ÷ IDCG | IDCG |
| `average_precision` | mean of precision-at-hit over the judged list | total judged-relevant items |

Empty relevance or an empty judged list returns 0.0; K larger than the judged
list evaluates fewer positions without error; duplicate IDs cannot distort
results because membership, not multiplicity, drives every metric.

**Experiment runner (`run_all_experiments`):**

1. System vs judged-only random baseline (200 trials).
2. Feature ablation: skills-only, interests-only, technologies-only,
   experience-only, all-equal, default.
3. Text/experience weight sensitivity (1.0/0.0 … 0.5/0.5).
4. Vocabulary size sweep (100…1000).

Each experiment writes `data/experiment_<n>_*.csv`. Entry point:
`python src/evaluation.py`, which also prints per-profile detail reports and a
final summary table (console output is forced to UTF-8 so it runs on cp1252
Windows consoles).

---

## 3. `app/` — User-Facing Services

Both apps are thin layers over `src/`. Neither contains recommendation logic.

### 3.1 `app/api.py`

FastAPI service exposing eight endpoints:

| Method & path | Working |
|---|---|
| `GET /health` | Startup status: recommender readiness, active/total catalogue sizes, version, timestamp |
| `POST /recommendations` | Accepts a `DeveloperProfile` inside a `RecommendationRequest` (with `top_k` 1–20 and optional `config_overrides`); returns ranked items with `similarity_score`, `experience_alignment_score`, `combined_score`, `matching_details`, and the standing `score_disclaimer` |
| `GET /hackathons` | Lists events; supports `active_only` and `difficulty` filters, each validated with 422 on bad input |
| `POST /hackathons` | Adds a new event (`NewHackathonRequest`): validates title/description presence, positive ID, difficulty vocabulary, `YYYY-MM-DD` deadline; delegates to `recommender.add_hackathon`; syncs `_state["hackathons"]`; returns the new pool size plus `persisted: false` and a message stating the addition is temporary, lost on restart, and not shared with Streamlit. Duplicate or invalid events yield 422 |
| `GET /hackathons/{id}` | Full event details plus its top TF-IDF terms (empty list for expired events) |
| `GET /developers` | Paginated (`limit`, `offset`) listing with optional `experience_level` filter |
| `GET /developers/{id}` | One profile plus that developer's top recommendations |
| `GET /scores/{id}` | Full ranked score table for one developer |

Operational design:

- **Lifespan startup** builds the recommender once; requests reuse it —
  nothing refits per request.
- **Validation** is Pydantic-first: experience level, `top_k` bounds,
  difficulty, deadline format, and ID positivity are all rejected with 422
  before reaching the engine.
- **Error envelope:** custom 404/422 handlers return structured JSON
  (`status`/`message`/`details`) instead of bare tracebacks.
- **CORS:** `allow_origins=["*"]` is annotated as development-only, with the
  production alternative (explicit origin list) documented inline.
- Interactive docs are served at `/docs` (Swagger) and `/redoc`.

### 3.2 `app/streamlit_app.py`

Interactive UI with three tabs and a live configuration sidebar.

- **Session-state consistency:** displayed recommendations are recomputed from
  the currently selected profile under the currently selected sidebar
  configuration on every relevant change. Pure helpers (`profile_signature`,
  `config_signature`, `results_are_stale`, `clear_stored_recommendations`)
  identify when stored results no longer match the live profile or settings
  (`top_k`, text/experience weights, field boosts, vocabulary size); switching
  the profile-source radio clears all stored recommendation keys, and the
  comparison expander always compares against the live primary profile using
  the current engine and `top_k`. The Generate button remains as a manual
  refresh action only.

- **Get Recommendations tab:** select an existing developer (searchable,
  filterable by level) or build a custom profile from dataset-derived
  dropdowns plus a free-text skills field for terms not in the lists; results
  render as ranked cards with three score bars, colour-coded match tags for
  skills/interests/technologies, experience-gap labels, deadline urgency
  colouring, and an always-visible disclaimer that similarity scores are not
  acceptance probabilities.
- **Explore Dataset tab:** dataset metrics and distribution charts.
- **About tab:** plain-English algorithm walkthrough, score disclaimer, and
  synthetic-data notice.
- **Sidebar:** top-K slider, text/experience weight split (auto-complementary),
  per-field boost counts, and vocabulary size — any change rebuilds the
  recommender through a cache keyed on the config, giving instant
  experimentation.

Custom profiles never touch `developers.csv`; they go straight through the
same `recommend()` pipeline as dataset profiles.

### 3.3 `app/test_api.py`

Live HTTP test client (httpx) intended for use against a running uvicorn
server — the offline pytest suite covers the same endpoints in-process, so
this file is the optional "server is really up" check.

### 3.4 `app/verify_streamlit.py`

Headless verification of the Streamlit module: imports the app with a mocked
Streamlit, then exercises data loading, recommender construction,
recommendation shape/ordering, explanation fields, empty-profile behaviour,
and config variation without opening a browser.

---

## 4. `tests/` — Automated Test Suite

290 tests total (`python -m pytest tests/ -v`). Shared fixtures live in
`conftest.py`; per-module files map one-to-one onto source concerns.

| File | Count | Covers |
|---|---|---|
| `conftest.py` | — | Session-scoped DataFrames and fitted recommender; profile fixtures (ML/web/blockchain/DevOps/empty/minimal/unknown-skills); a tiny synthetic hackathon DataFrame with both active and expired rows for unit tests |
| `test_preprocessing.py` | 78 | Loading schemas, null/duplicate checks, `clean_text` edge cases, token-free document construction and boost behaviour, expiry filtering (including reference-date overrides), ordinal encoding, level-token exclusion, utilities |
| `test_recommender.py` | 61 | Fit lifecycle, matrix shape/sparsity, vocabulary contents, transform shape parity, cosine-score ranges and ordering, combined-score gating and signal labels, ranked output fields, expired exclusion, personalisation across profile types, config variants |
| `test_evaluation.py` | 47 | Metric correctness, judged-and-retrievable exclusion of expired judgments (reported via `excluded_judged_ids`), snapshot reference-date resolution and builder behaviour, system vs baseline |
| `test_generalization.py` | 21 | New profiles absent from the CSV (beginner Python, intermediate AI/ML, advanced cybersecurity, unfamiliar technologies) and the full `add_hackathon` contract: catalogue growth, duplicate/missing-field/invalid-difficulty/invalid-deadline/non-positive-ID rejection, expiry filtering of added events, recommendability of an added event, survival of pre-existing events, `refit()` |
| `test_robustness.py` | 13 | Whitespace-only and tab/newline profiles, weight-sum and negative-boost validation, missing-column `fit` failure, empty-after-filter failure, integer/None profile fields |
| `test_api_endpoints.py` | 70 | All eight endpoints in-process via `TestClient` with lifespan startup: response schemas, sorting, pagination, filters, 404/405/422 paths, empty-profile and unknown-skill requests, personalisation, eight POST `/hackathons` scenarios including duplicate-ID 422, and the temporary-add lifecycle (in-process visibility/recommendability, `persisted: false` declaration, and disappearance after a fresh application instance reloads the 46-event CSV catalogue) |

The API tests run the event-mutation cases last because they deliberately
enlarge the shared in-process catalogue.

---

## 5. `data/` — Datasets and Generated Artifacts

| File | Role |
|---|---|
| `developers.csv` | 80 synthetic developer profiles (7 columns); 60% Ethiopian names, graded skill counts by experience level |
| `hackathons.csv` | 46 synthetic events (10 columns); the active count is deadline-dependent (32 active / 14 expired as of 2026-12-29) and evaluation pins a reproducible 2026-12-02 catalogue snapshot via `EVAL_REFERENCE_DATE`; mix of Ethiopian, pan-African, and international locations |
| `generate_data.py` | Reproducible generator (seed 42): explicit skill/technology/interest pools, level-aware profile construction, hand-authored event templates, ~25% expired deadlines; validates schema, nulls, duplicates, level vocabularies, and date formats before writing |
| `check_data.py` | Independent post-generation quality report (shape, nulls, duplicates, location split, deadline range) |
| `experiment_1_baseline.csv` … `experiment_4_vocab.csv` | Raw outputs of the four evaluation experiments, regenerated whenever `python src/evaluation.py` runs |
| `plot_01…plot_12*.png` | Twelve figures produced by the notebook/verification script: level distributions, top skills, categories, geography, active-vs-expired, skills-per-level, interest/category overlap heatmap, IDF distribution, per-event TF-IDF terms, similarity distributions, experience-alignment matrix |

All rows are synthetic; names and events are fictional and labelled as such in
the UI, API responses, and README.

---

## 6. `notebooks/`

| File | Role |
|---|---|
| `recommendation_exploration.ipynb` | Eleven-section guided walkthrough: loading, structure/dtypes, null and duplicate audits, six EDA visualisation blocks, cleaning demonstrations, document construction with boost variants, TF-IDF fitting and IDF inspection, per-event top-term views, cosine-similarity demonstration with interpretation bands, experience-alignment heatmap, and a printed pipeline summary |
| `verify_notebook.py` | Executes every substantive notebook cell as plain Python (Agg backend), asserts the key invariants (cleaning transformations, sorted rankings, similarity bounds, alignment extremes), and regenerates the twelve plots — CI-friendly without a Jupyter kernel |

---

## 7. `docs/`

| File | Role |
|---|---|
| `CODE_GUIDE.md` | This document: per-folder, per-file functionality and implementation working |
| `IMPLEMENTATION_REPORT.md` | Implementation narrative, audit findings, final report, verified evaluation metrics, and full test results |

---

## 8. Root Files

| File | Role |
|---|---|
| `README.md` | Public-facing documentation: quick start, structure, algorithm summary, snapshot-pinned judged-and-retrievable evaluation results, API reference with a curl example, per-module test counts, stack table, run instructions |
| `ARCHITECTURE.md` | Architecture and algorithm specification: component diagram, TF-IDF/cosine mathematics, scoring formula, judged-subset methodology with actual results, validation matrix, `add_hackathon`/refit design |
| `requirements.txt` | Pinned dependencies, each annotated with its purpose (data stack, ML, visualization, notebook, UI, API, HTTP client, testing) |
| `.gitignore` | Excludes virtualenvs, bytecode caches, pytest/coverage artifacts, notebook checkpoints, secrets files (`.env`, `.streamlit/secrets.toml`), logs, temp files, and OS cruft |

---

## 9. End-to-End Data Flow

```
data/hackathons.csv
        │  load_hackathons()
        ▼
filter_active_hackathons()            (expired events removed)
        │  create_hackathon_document() per row (field boosting)
        ▼
TfidfVectorizer.fit_transform()       (vocabulary + IDF from catalogue only)
        │
        ├── stored: _hack_matrix (n_active × vocab sparse)

developer profile dict (from CSV, Streamlit form, or API JSON)
        │  _fill_missing_fields() → create_developer_document()
        ▼
vectorizer.transform()               (no refit; unknown tokens → zero weight)
        ▼
cosine_similarity(dev_vector, _hack_matrix)
        ▼
combined = 0.85·text_similarity + 0.15·experience_alignment
        ▼
sort desc → drop sub-threshold → top-K → attach set-intersection explanations
        ▼
Streamlit cards  |  FastAPI JSON (both consume the identical engine)
```

Evaluation attaches to the same engine output: full ranked ID lists are fed
through `filter_to_judged` and compared with graded manual judgments.

---

## 10. Common Tasks

| Task | Command |
|---|---|
| Run the UI | `streamlit run app/streamlit_app.py` |
| Run the API | `uvicorn app.api:app --reload --port 8000` |
| Reproduce all evaluation metrics and experiment CSVs | `python src/evaluation.py` |
| Run the full test suite | `python -m pytest tests/ -v` |
| Engine self-test | `python src/recommender.py` |
| Preprocessing self-test | `python src/preprocessing.py` |
| Regenerate datasets deterministically | `python data/generate_data.py` |
| Dataset quality report | `python data/check_data.py` |
| Verify notebook cells headlessly | `python notebooks/verify_notebook.py` |
