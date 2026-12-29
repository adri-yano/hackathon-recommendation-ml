# Hackathon Recommendation System

Personalized Hackathon and Software Development Challenge Recommendation System — an ML assignment component for a final-year university project.

> **Data notice:** All developer profiles and hackathon records in this project are entirely synthetic. No real people, real events, or real organizations are represented.

---

## Project Context

**Extended documentation** lives in `docs/`:

- `docs/CODE_GUIDE.md` — functionality, use, structure, and implementation working of every folder, file, and module, plus the end-to-end data flow diagram.
- `docs/IMPLEMENTATION_REPORT.md` — implementation narrative, audit findings and fixes, verified evaluation results, full test report, limitations, and reproduction commands.

**Platform:** "Design and Implementation of an Integrated Hackathon and Software Development Challenge Platform with Developer Achievement Tracking and Project Portfolios for Ethiopia."

**Assignment:** Introduction to Machine Learning — Individual Component

**Algorithm:** Content-Based Filtering using TF-IDF vectorization and cosine similarity

---

## Quick Start

```bash
# 1. Activate the virtual environment (Windows)
.\venv\Scripts\activate

# 2. Run the Streamlit UI
streamlit run app/streamlit_app.py

# 3. Run the FastAPI service (separate terminal)
uvicorn app.api:app --reload --port 8000

# 4. Run all tests
python -m pytest tests/ -v

# 5. Open API docs
# http://localhost:8000/docs
```

---

## Project Structure

```
hackathon-recommendation-ml/
│
├── data/
│   ├── developers.csv          # 80 synthetic developer profiles
│   ├── hackathons.csv          # 46 synthetic hackathon records
│   ├── generate_data.py        # Reproducible dataset generator (seed=42)
│   └── check_data.py           # Data quality validation script
│
├── notebooks/
│   ├── recommendation_exploration.ipynb   # Full EDA and preprocessing walkthrough
│   └── verify_notebook.py                 # Notebook cell verification script
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # Data loading, cleaning, feature preparation
│   ├── recommender.py          # TF-IDF + cosine similarity engine
│   └── evaluation.py           # Metrics, ground truth, experiments
│
├── app/
│   ├── streamlit_app.py        # Interactive Streamlit web UI
│   ├── api.py                  # FastAPI REST service
│   ├── verify_streamlit.py     # Streamlit logic tests (no browser needed)
│   └── test_api.py             # Live API test suite
│
├── tests/
│   ├── conftest.py             # Shared pytest fixtures
│   ├── test_preprocessing.py   # 60 unit tests for preprocessing
│   ├── test_recommender.py     # 56 unit/integration tests for the engine
│   ├── test_evaluation.py      # 23 metric correctness tests
│   └── test_api_endpoints.py   # 70 API endpoint tests (incl. temporary-add lifecycle)
│
├── ARCHITECTURE.md             # Full technical architecture document
├── README.md                   # This file
├── requirements.txt            # All dependencies with versions
└── .gitignore
```

---

## Algorithm

### Content-Based Filtering

The system does not require historical user interaction data. It recommends hackathons by comparing the textual content of a developer's profile against the textual content of hackathon descriptions.

### Step-by-Step

```
1. DOCUMENT CONSTRUCTION
   Developer profile fields are combined into a single text document
   using field boosting (repetition weighting):
     skills × 4  +  interests × 3  +  technologies × 2  +  categories × 1

   Each hackathon is similarly combined:
     required_skills × 4  +  categories × 3  +  technologies × 2  +  title × 2  +  description × 1

2. TF-IDF VECTORIZATION
   A TfidfVectorizer is fitted on the active hackathon documents only
(active count is deadline-dependent: 32 as of 2026-12-29; evaluation
reproducibility pins a 2026-12-02 catalogue snapshot).
   Vocabulary: 500 terms (unigrams + bigrams), max_df=0.85, sublinear_tf=True.
   Each document becomes a sparse 500-dimensional vector.

3. COSINE SIMILARITY
   The developer document is transformed using the same fitted vectorizer.
   Cosine similarity is computed between the developer vector and every
   hackathon vector:

     similarity(A, B) = (A · B) / (||A|| × ||B||)

   Range: 0.0 (no overlap) to 1.0 (identical features).

4. EXPERIENCE ALIGNMENT
   Developer experience level and hackathon difficulty level are both
   mapped to a 1–4 ordinal scale. Alignment score:

     alignment = 1 − |dev_level − hack_level| / 3

5. COMBINED SCORE
   combined = 0.85 × text_similarity + 0.15 × experience_alignment

Ranking gate: candidates are kept when their combined score clears
`min_combined_score` (0.05), so experience-only signals are never
discarded by a text-similarity floor. Every result carries a
`profile_signal` label (`text+experience`, `experience_only`,
`no_signal`) plus a `recommendation_basis` sentence, and a
never-silent fallback returns explained results when everything
falls below the gate. Experience/difficulty level strings are
intentionally excluded from TF-IDF documents because level alignment
is computed separately; including them previously caused accidental
similarity for `Intermediate` profiles and zero similarity for
`Expert`/`Beginner` profiles.

6. RANKING
   Hackathons are sorted by combined score. Expired hackathons are
   excluded. Top-K results are returned with explanations.
```

### Score Disclaimer

**Similarity scores are not probabilities.** A combined score of 0.75 means the developer's profile overlaps 75% directionally in TF-IDF space with the hackathon description. It does not predict:
- Probability of acceptance
- Likelihood of winning
- Suitability for the actual challenge

---

## Datasets

### developers.csv (80 rows)

| Column | Description |
|---|---|
| developer_id | Unique integer ID |
| name | Synthetic name (60% Ethiopian, 40% international) |
| technical_skills | Comma-separated skills |
| interests | Comma-separated domain interests |
| experience_level | Beginner / Intermediate / Advanced / Expert |
| preferred_technologies | Comma-separated technologies |
| preferred_categories | Comma-separated hackathon categories |

### hackathons.csv (46 rows; active count depends on today's date — 32 active / 14 expired as of 2026-12-29; evaluation pins a 2026-12-02 snapshot)

| Column | Description |
|---|---|
| hackathon_id | Unique integer ID |
| title | Event name |
| description | 2–4 sentence narrative |
| required_skills | Comma-separated required skills |
| categories | Comma-separated domain categories |
| technologies | Comma-separated technologies |
| difficulty_level | Entry-level / Intermediate / Advanced / Professional |
| eligibility | Target audience |
| location | City/country or "Online" |
| deadline | YYYY-MM-DD format |

Regenerate datasets with the same content at any time:
```bash
python data/generate_data.py   # always produces identical output (seed=42)
```

---

## Evaluation Results

Methodology: **judged-and-retrievable evaluation at a pinned snapshot**.
Only hackathon IDs present in each test profile's manually assigned relevance
dictionary contribute to the metrics; unjudged items are excluded rather than
treated as irrelevant, and judged IDs whose deadlines expired before the
evaluation reference date are additionally removed from metric denominators
and reported per profile (`excluded_judged_ids`). Evaluation is pinned to the
reproducible catalogue snapshot **2026-12-02** (33 active events at that
date), overridable via the `EVAL_REFERENCE_DATE` environment variable; live
services keep filtering against the real current date. These metrics measure
ranking quality against human-assigned graded judgments — they are not
classification accuracy and say nothing about hackathon acceptance or success
probability.

### System vs Random Baseline @ K=5 (reference date 2026-12-02, n_trials=200)

| Metric | TF-IDF System | Random Baseline | Improvement |
|---|---|---|---|
| Precision@5 | **0.8667** | 0.6323 | +37.1% |
| Recall@5 | **0.8770** | 0.6490 | +35.1% |
| NDCG@5 | **0.9476** | 0.6293 | +50.6% |
| Avg Precision | **1.0000** | 0.7262 | +37.7% |

Per-profile NDCG@5: TP1 0.862, TP2 1.000, TP3 1.000, TP4 0.927,
TP5 1.000, TP6 0.896. Judged IDs excluded as expired at the snapshot:
10 total (9 graded relevant), distributed as TP1 [22], TP2 [18],
TP4 [9, 20], TP5 [20, 25, 34], TP6 [8, 14, 22].

### Key Experiment Findings (same pinned snapshot)

- **Default combined config (skills×4, interests×3, tech×2, cats×1) performs best** (NDCG@5=0.948), narrowly ahead of equal boosts (0.946); skills alone reaches 0.929 and experience-only ranking is weakest (0.670).
- **Default weights (0.85/0.15 text/experience) are optimal or tied-optimal** (NDCG@5=0.948 at both 0.9/0.1 and 0.85/0.15); heavier experience weighting lowers it to 0.923–0.926.
- **Vocabulary plateau**: 100–200 terms score highest (NDCG@5=0.965), 300–1000 cluster at 0.948–0.949; 500 remains a reasonable, stable default rather than the measured optimum.

---

## Adding New Hackathons at Runtime

The recommender supports adding new events without restarting the current
process. **Additions are temporary by design:** they live only in the
process's in-memory recommender state, are never written to
`data/hackathons.csv` or any database, and therefore disappear when the API
restarts (a fresh instance reloads exactly the 46 synthetic CSV events).
Streamlit maintains its own separate recommender instance and does not
automatically receive events added through the API.

```python
from src.recommender import build_recommender

rec = build_recommender()
rec.add_hackathon({
    "hackathon_id":    99,
    "title":           "New AI Challenge",
    "description":     "...",
    "required_skills": "Python, Machine Learning",
    "categories":      "AI/ML",
    "technologies":    "TensorFlow, Pandas",
    "difficulty_level":"Intermediate",
    "eligibility":     "Open to All",
    "location":        "Online (Global)",
    "deadline":        "2027-12-31",
})
# TF-IDF is automatically rebuilt — the new event appears in recommendations
# for the lifetime of this process only (temporary; lost on restart).
```

Via the REST API:
```bash
curl -X POST http://localhost:8000/hackathons \
  -H "Content-Type: application/json" \
  -d '{
    "hackathon_id": 99,
    "title": "New AI Challenge",
    "description": "...",
    "required_skills": "Python, Machine Learning",
    "categories": "AI/ML",
    "technologies": "TensorFlow, Pandas",
    "difficulty_level": "Intermediate",
    "eligibility": "Open to All",
    "location": "Online (Global)",
    "deadline": "2027-12-31"
  }'
```

---

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Server and recommender status |
| POST | `/recommendations` | Generate ranked recommendations |
| GET | `/hackathons` | List all hackathons (filterable) |
| POST | `/hackathons` | Add a hackathon to the in-process catalogue (temporary, not persisted; lost on restart) |
| GET | `/hackathons/{id}` | Single hackathon + TF-IDF top terms |
| GET | `/developers` | List developers (paginated) |
| GET | `/developers/{id}` | Developer profile + their recommendations |
| GET | `/scores/{id}` | Full score table for one developer |

### Example Request

```bash
curl -X POST http://localhost:8000/recommendations \
  -H "Content-Type: application/json" \
  -d '{
    "developer_profile": {
      "technical_skills": "Python, Machine Learning, Data Analysis",
      "interests": "Artificial Intelligence, HealthTech",
      "experience_level": "Intermediate",
      "preferred_technologies": "TensorFlow, Pandas",
      "preferred_categories": "AI/ML, HealthTech"
    },
    "top_k": 5
  }'
```

---

## Tests

```bash
# Run all 290 tests
python -m pytest tests/ -v

# Run a specific module
python -m pytest tests/test_recommender.py -v
python -m pytest tests/test_evaluation.py -v
python -m pytest tests/test_generalization.py -v
python -m pytest tests/test_robustness.py -v

# Run with coverage (requires pytest-cov)
python -m pytest tests/ --cov=src --cov-report=term-missing
```

### Test Coverage by Module

| Module | Tests | What is covered |
|---|---|---|
| preprocessing.py | 78 | Loading, cleaning, token-free document construction, filtering, encoding |
| recommender.py | 61 | Fitting, TF-IDF, similarity, combined-score gating, signal labels, ranking, edge cases, personalisation |
| evaluation.py | 47 | Metric correctness, judged-and-retrievable filtering, snapshot reference date, system vs baseline |
| api.py | 70 | All 8 endpoints (incl. POST /hackathons), validation, errors, filters, pagination, temporary-add lifecycle incl. fresh-instance disappearance |
| test_generalization.py | 21 | New profiles, add_hackathon, duplicate/expired handling |
| test_robustness.py | 13 | Weight validation, column checks, whitespace profiles |

Verified totals (2026-12-29, final): **290 passed, 0 failed, 1 warning** (a Starlette/httpx deprecation warning from FastAPI's TestClient — third-party, unrelated to project code).

---

## Technology Stack

| Package | Version | Purpose |
|---|---|---|
| Python | 3.14.0 | Core language |
| pandas | 3.1.2 | Data manipulation |
| numpy | 2.5.5 | Numerical operations |
| scikit-learn | 1.9.1 | TF-IDF vectorizer, cosine similarity |
| matplotlib | 3.11.2 | Visualizations |
| seaborn | 0.13.2 | Statistical plots |
| streamlit | 1.68.0 | Interactive web UI |
| fastapi | 0.165.0 | REST API |
| uvicorn | 0.55.0 | ASGI server |
| pydantic | 2.14.4 | Input validation |
| pytest | 9.2.0 | Test framework |
| jupyterlab | 4.6.6 | Notebook environment |

---

## Running the Notebook

```bash
jupyter lab notebooks/recommendation_exploration.ipynb
```

The notebook covers:
1. Data loading and structure
2. Missing values and duplicate checks
3. Exploratory data analysis (12 visualizations)
4. Text cleaning demonstration
5. Document construction and field boosting
6. TF-IDF vectorization and IDF inspection
7. Cosine similarity computation and interpretation
8. Experience alignment matrix
9. Personalisation demonstration

---

## Academic Notes

This system demonstrates:
- **Unsupervised feature representation** (TF-IDF)
- **Similarity-based ranking** (cosine similarity)
- **Information retrieval evaluation** (Precision@K, Recall@K, NDCG@K)
- **Feature engineering** (field boosting, ordinal encoding)
- **Ablation study** (single feature vs combined)
- **Hyperparameter sensitivity analysis** (weight configs, vocabulary size)

The recommendation algorithm is entirely transparent — no black-box models, no external AI services. Every step can be traced from raw CSV text to a ranked list.
