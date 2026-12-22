# Hackathon Recommendation System

Personalized Hackathon and Software Development Challenge Recommendation System — an ML assignment component for a final-year university project.

> **Data notice:** All developer profiles and hackathon records in this project are entirely synthetic. No real people, real events, or real organizations are represented.

---

## Project Context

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
│   └── test_api_endpoints.py   # 58 API endpoint tests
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
   A TfidfVectorizer is fitted on all 33 active hackathon documents.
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

### hackathons.csv (46 rows, 33 active)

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

Metrics were computed against 6 manually reviewed test profiles using Precision@K, Recall@K, and NDCG@K.

### System vs Random Baseline @ K=5

| Metric | TF-IDF System | Random Baseline | Improvement |
|---|---|---|---|
| Precision@5 | **0.767** | 0.150 | +413% |
| Recall@5 | **0.583** | 0.113 | +416% |
| NDCG@5 | **0.804** | 0.132 | +511% |

### Key Experiment Findings

- **Skills are the strongest single feature** (NDCG@5 = 0.811 alone)
- **Default weights (0.85/0.15 text/experience) are optimal** — heavier experience weighting hurts quality
- **Vocabulary of 300–750 terms** produces equivalent results; 500 is a reasonable default
- **Combining all features** outperforms any single feature in isolation

---

## API Reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Server and recommender status |
| POST | `/recommendations` | Generate ranked recommendations |
| GET | `/hackathons` | List all hackathons (filterable) |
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
# Run all 214 tests
python -m pytest tests/ -v

# Run a specific module
python -m pytest tests/test_recommender.py -v
python -m pytest tests/test_evaluation.py -v

# Run with coverage (requires pytest-cov)
python -m pytest tests/ --cov=src --cov-report=term-missing
```

### Test Coverage by Module

| Module | Tests | What is covered |
|---|---|---|
| preprocessing.py | 60 | Loading, cleaning, document construction, filtering, encoding |
| recommender.py | 56 | Fitting, TF-IDF, similarity, ranking, edge cases, personalisation |
| evaluation.py | 23 | Metric correctness, system vs baseline |
| api.py | 58 | All 7 endpoints, validation, errors, filters, pagination |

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
