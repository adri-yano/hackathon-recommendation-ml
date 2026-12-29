# Hackathon Recommendation System - Technical Architecture

## Project Overview

**Title:** Personalized Hackathon and Software Development Challenge Recommendation System

**Purpose:** Develop a content-based filtering recommendation system using Machine Learning to match developers with relevant hackathon opportunities based on their technical skills, interests, experience level, and preferences.

**Academic Context:** This is an educational ML assignment component for a larger final-year university project. The system demonstrates practical application of information retrieval, feature engineering, and similarity-based recommendation techniques.

---

## 1. System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACES                           │
├──────────────────────────────┬──────────────────────────────────┤
│   Streamlit Web UI           │   FastAPI REST API               │
│   - Interactive profile      │   - JSON endpoints               │
│   - Real-time recommendations│   - Programmatic access          │
│   - Explanation visualization│   - Integration ready            │
└──────────────────┬───────────┴────────────┬─────────────────────┘
                   │                        │
                   └────────┬───────────────┘
                            │
                   ┌────────▼────────────────────────┐
                   │   RECOMMENDATION ENGINE         │
                   │   - Feature vectorization       │
                   │   - Similarity computation      │
                   │   - Ranking & explanation       │
                   └────────┬────────────────────────┘
                            │
                   ┌────────▼────────────────────────┐
                   │   DATA PREPROCESSING            │
                   │   - Text cleaning               │
                   │   - Feature extraction          │
                   │   - TF-IDF transformation       │
                   └────────┬────────────────────────┘
                            │
                   ┌────────▼────────────────────────┐
                   │   DATA LAYER                    │
                   │   - developers.csv              │
                   │   - hackathons.csv              │
                   └─────────────────────────────────┘
```

---

## 2. Recommendation Algorithm Design

### Algorithm Type: Content-Based Filtering

**Why Content-Based?**
- Does not require historical user interaction data
- Works well for new users (no cold-start problem for existing opportunities)
- Transparent and explainable recommendations
- Suitable for educational demonstration
- Directly maps user features to item features

### Core Algorithm: TF-IDF + Cosine Similarity

#### Step 1: Feature Representation

**Developer Profile Features:**
- `technical_skills`: List of programming languages, frameworks, tools (e.g., "Python, React, Docker")
- `interests`: Domain interests (e.g., "AI, Web Development, Mobile Apps")
- `experience_level`: Beginner, Intermediate, Advanced, Expert
- `preferred_technologies`: Specific tech preferences (e.g., "TensorFlow, PostgreSQL")
- `preferred_categories`: Hackathon types (e.g., "Healthcare, Education, FinTech")

**Hackathon Features:**
- `title`: Hackathon name
- `description`: Detailed description of the event
- `required_skills`: Expected technical skills
- `categories`: Hackathon domains/themes
- `technologies`: Recommended or required technologies
- `difficulty_level`: Entry-level, Intermediate, Advanced, Professional
- `eligibility`: Target audience (e.g., "University Students", "All Developers")

#### Step 2: Text Preprocessing

For both developers and hackathons, we combine relevant text features into a single document:

**Developer Document:**
```
"technical_skills interests preferred_technologies preferred_categories experience_level"
```

**Hackathon Document:**
```
"required_skills categories technologies difficulty_level title description"
```

**Preprocessing Steps:**
1. Convert to lowercase
2. Remove special characters (keep alphanumeric and spaces)
3. Remove extra whitespace
4. Tokenization (handled by TF-IDF vectorizer)
5. Stop word removal (optional - may keep domain-specific terms)

#### Step 3: TF-IDF Vectorization

**Term Frequency-Inverse Document Frequency (TF-IDF)** converts text into numerical vectors.

**TF (Term Frequency):**
```
TF(t, d) = (Number of times term t appears in document d) / (Total terms in document d)
```

**IDF (Inverse Document Frequency):**
```
IDF(t) = log(Total number of documents / Number of documents containing term t)
```

**TF-IDF Score:**
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

**Why TF-IDF?**
- Emphasizes important, distinctive terms
- Reduces weight of common terms (e.g., "developer", "event")
- Creates sparse, efficient vectors
- Well-suited for text-based feature matching

**Vectorizer Configuration:**
```python
TfidfVectorizer(
    max_features=500,        # Limit vocabulary size
    ngram_range=(1, 2),      # Unigrams and bigrams
    min_df=1,                # Minimum document frequency
    max_df=0.8,              # Maximum document frequency (remove very common terms)
    sublinear_tf=True        # Apply logarithmic scaling to term frequency
)
```

#### Step 4: Cosine Similarity Computation

**Cosine Similarity** measures the angle between two vectors in multi-dimensional space.

**Formula:**
```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
                       = Σ(A_i × B_i) / (√Σ(A_i²) × √Σ(B_i²))
```

**Range:** [-1, 1]
- 1 = Perfect match (identical direction)
- 0 = No similarity (orthogonal)
- -1 = Opposite (rarely occurs with TF-IDF)

**Interpretation in Our System:**
- Similarity score ≈ 0.7-1.0: Highly relevant
- Similarity score ≈ 0.4-0.7: Moderately relevant
- Similarity score < 0.4: Low relevance

**Important:** Similarity scores are NOT probabilities. They represent feature overlap and relevance, not the likelihood of being accepted or succeeding in a hackathon.

#### Step 5: Ranking and Filtering

**Filtering:**
1. Remove expired hackathons (deadline < current date)
2. Optionally filter by eligibility match
3. Remove opportunities with similarity score below threshold (e.g., 0.1)

**Ranking:**
1. Sort by similarity score (descending)
2. Return top K recommendations (default K=5)

#### Step 6: Explanation Generation

For each recommendation, extract:
- **Matching skills:** Intersection of developer skills and required skills
- **Matching interests:** Intersection of developer interests and hackathon categories
- **Matching technologies:** Intersection of preferred and recommended technologies
- **Experience alignment:** Compare developer experience level with difficulty level

---

## 3. Feature Engineering Strategy

### Feature Weights (Configurable)

Different features may have different importance. We can experiment with weighted combinations:

**Default Configuration:**
- Technical Skills: 40%
- Interests/Categories: 30%
- Technologies: 20%
- Experience Level: 10%

**Implementation Approach:**
Instead of a single combined document, we can create separate TF-IDF vectors for each feature category and compute weighted similarity:

```python
similarity = (
    w_skills × cosine_sim(dev_skills, hack_skills) +
    w_interests × cosine_sim(dev_interests, hack_categories) +
    w_tech × cosine_sim(dev_tech, hack_tech) +
    w_exp × experience_similarity(dev_exp, hack_difficulty)
)
```

This allows experimentation in the evaluation phase.

### Handling Categorical Features

**Experience Level Mapping:**
- Beginner → 1
- Intermediate → 2
- Advanced → 3
- Expert → 4

**Difficulty Level Mapping:**
- Entry-level → 1
- Intermediate → 2
- Advanced → 3
- Professional → 4

**Experience Similarity:**
```python
exp_similarity = 1 - (|dev_exp_level - hack_difficulty_level| / 3)
```

---

## 4. Data Architecture

### Developer Profile Schema

| Field                    | Type   | Description                                      | Example                                    |
|--------------------------|--------|--------------------------------------------------|--------------------------------------------|
| developer_id             | int    | Unique identifier                                | 1                                          |
| name                     | str    | Developer name                                   | "Abebe Kebede"                             |
| technical_skills         | str    | Comma-separated skills                           | "Python, JavaScript, React, SQL"           |
| interests                | str    | Comma-separated interests                        | "AI, Web Development, Healthcare"          |
| experience_level         | str    | Skill proficiency                                | "Intermediate"                             |
| preferred_technologies   | str    | Comma-separated technologies                     | "TensorFlow, Django, PostgreSQL"           |
| preferred_categories     | str    | Comma-separated categories                       | "Healthcare, Education, Social Impact"     |

### Hackathon Schema

| Field              | Type   | Description                                      | Example                                           |
|--------------------|--------|--------------------------------------------------|---------------------------------------------------|
| hackathon_id       | int    | Unique identifier                                | 1                                                 |
| title              | str    | Hackathon name                                   | "AI for Healthcare Challenge 2024"                |
| description        | str    | Detailed description                             | "Build AI solutions for Ethiopian healthcare..."  |
| required_skills    | str    | Comma-separated skills                           | "Python, Machine Learning, Data Analysis"         |
| categories         | str    | Comma-separated categories                       | "Healthcare, AI, Social Impact"                   |
| technologies       | str    | Comma-separated technologies                     | "Python, TensorFlow, Flask"                       |
| difficulty_level   | str    | Difficulty                                       | "Intermediate"                                    |
| eligibility        | str    | Target participants                              | "University Students, Professionals"              |
| location           | str    | Physical or online                               | "Addis Ababa, Ethiopia"                           |
| deadline           | str    | Registration deadline (YYYY-MM-DD)               | "2024-06-15"                                      |

### Synthetic Data Generation Strategy

**Diversity Requirements:**
- 50-100 developer profiles
- 30-50 hackathon opportunities
- Mix of Ethiopian and international events
- Various skill levels and domains
- Realistic skill combinations
- Varied deadlines (some expired for filtering demonstration)

**Data Consistency:**
- Use predefined skill pools (Python, Java, JavaScript, React, etc.)
- Use predefined interest categories (AI, Web Dev, Mobile, Blockchain, etc.)
- Ensure technology-skill alignment (e.g., TensorFlow with Python)
- Match difficulty with appropriate skills

**Reproducibility:**
- Use fixed random seed (e.g., `random.seed(42)`, `np.random.seed(42)`)
- Document generation logic in notebook
- Mark all data as synthetic

---

## 5. System Components

### Module: `src/preprocessing.py`

**Responsibilities:**
- Load CSV data
- Clean and validate data
- Handle missing values
- Combine text features into documents
- Provide data access utilities

**Key Functions:**
```python
def load_developers(filepath: str) -> pd.DataFrame
def load_hackathons(filepath: str) -> pd.DataFrame
def preprocess_text(text: str) -> str
def create_developer_document(profile: dict) -> str
def create_hackathon_document(hackathon: dict) -> str
def filter_active_hackathons(hackathons: pd.DataFrame) -> pd.DataFrame
```

### Module: `src/recommender.py`

**Responsibilities:**
- TF-IDF vectorization
- Similarity computation
- Ranking and recommendation generation
- Explanation generation

**Key Classes:**
```python
class HackathonRecommender:
    def __init__(self, hackathons_df: pd.DataFrame, config: dict)
    def fit(self)
    def recommend(self, developer_profile: dict, top_k: int) -> List[dict]
    def explain_recommendation(self, developer_profile: dict, hackathon: dict) -> dict
    def get_similarity_scores(self, developer_profile: dict) -> np.ndarray
```

### Module: `src/evaluation.py`

**Responsibilities:**
- Evaluation metrics implementation
- Baseline comparison
- Experiment management
- Results visualization

**Key Functions:**
```python
def precision_at_k(recommended: List, relevant: List, k: int) -> float
def recall_at_k(recommended: List, relevant: List, k: int) -> float
def ndcg_at_k(recommended: List, relevance_scores: dict, k: int) -> float
def evaluate_recommender(recommender, test_profiles, ground_truth) -> dict
def compare_configurations(recommender, configs, test_profiles) -> pd.DataFrame
```

### Application: `app/streamlit_app.py`

**Features:**
- Developer profile selection/creation
- Interactive skill/interest/technology selection
- Real-time recommendation generation
- Explanation visualization
- Similarity score display
- Configuration experimentation
- Session-state consistency: results always recomputed for the current
  profile and current sidebar configuration (profile/config signatures);
  switching profile source clears stored results; comparisons always use
  the live primary profile and current engine settings

### Application: `app/api.py`

**Endpoints:**
```python
GET  /health                     # Health check
POST /recommendations            # Generate recommendations
GET  /hackathons                 # List all hackathons (filters)
POST /hackathons                 # Add a hackathon (temporary, process-local;
                                 #  lost on restart; not shared with Streamlit)
GET  /hackathons/{id}            # Get specific hackathon (+ TF-IDF terms)
GET  /developers                 # List developers (paginated)
GET  /developers/{id}            # Developer profile + recommendations
GET  /scores/{developer_id}      # Full ranked score table
```

**Request Schema:**
```json
{
  "developer_profile": {
    "technical_skills": "Python, React, Docker",
    "interests": "AI, Web Development",
    "experience_level": "Intermediate",
    "preferred_technologies": "TensorFlow, Django",
    "preferred_categories": "Healthcare, Education"
  },
  "top_k": 5
}
```

**Response Schema:**
```json
{
  "recommendations": [
    {
      "hackathon_id": 1,
      "title": "AI for Healthcare Challenge",
      "similarity_score": 0.78,
      "matching_skills": ["Python", "Machine Learning"],
      "matching_interests": ["AI", "Healthcare"],
      "matching_technologies": ["TensorFlow"],
      "experience_alignment": "Good match",
      "deadline": "2024-06-15"
    }
  ]
}
```

### Notebook: `notebooks/recommendation_exploration.ipynb`

**Sections:**
1. Data Loading and Overview
2. Exploratory Data Analysis
3. Data Visualization (skill distributions, category popularity)
4. Text Preprocessing Demonstration
5. TF-IDF Vectorization Explanation
6. Similarity Computation Examples
7. Recommendation Examples
8. Feature Importance Analysis

---

## 6. Evaluation Methodology

### Evaluation Approach: Judged-And-Retrievable Subset, Pinned Snapshot

Metrics are computed only over hackathons that appear in each test profile's
relevance dictionary.  Unjudged items (IDs absent from the dict) are excluded
entirely rather than treated as irrelevant.  Judged IDs whose deadlines have
expired relative to the evaluation reference date are additionally removed
from metric denominators and reported per profile in `excluded_judged_ids`,
so a relevant-but-expired event can no longer structurally depress
Recall/NDCG/AP.

The helper `filter_to_judged(ranked_ids, relevance)` in `src/evaluation.py`
implements judged filtering before every metric call, and
`retrievable_relevance(entry, active_ids)` applies the retrievable restriction
for both the system and the random baseline.

**Reference date / reproducibility:** evaluation is pinned to
`DEFAULT_EVAL_REFERENCE_DATE = "2026-12-02"`, overridable through the
`EVAL_REFERENCE_DATE` environment variable (YYYY-MM-DD).  Every experiment
configuration is built through `_build_eval_recommender`, so all results are
reproducible against the identical catalogue snapshot regardless of wall-clock
drift.  Live services (Streamlit/FastAPI) continue filtering against the real
current date; only evaluation is pinned.

### Metrics

**Precision@K** — fraction of the judged-and-retrievable top-K that is relevant.

**Recall@K** — fraction of all judged-AND-retrievable relevant items found in
the judged top-K (expired judged events are excluded from the denominator and
listed in `excluded_judged_ids`).

**NDCG@K** — ranking quality; penalises relevant items ranked low.  Computed
on the judged-only ranked list, so rank positions reflect position among judged
items, not the full active pool.

**Average Precision** — area under the precision-recall curve (judged subset).

### Ground Truth

6 manually labelled test profiles (TP1–TP6) with relevance scores:

- 2 = Highly relevant (strong skill + interest + level match)
- 1 = Somewhat relevant (partial match)
- 0 = Not relevant

### Actual Results (judged-and-retrievable evaluation, reference date 2026-12-02, default config, n_trials=200)

Snapshot active catalogue: 33 events.  Judged IDs excluded as expired at the
snapshot: 10 total, of which 9 were graded relevant — these are reported per
profile via `excluded_judged_ids` and excluded from every denominator.

**System vs Random Baseline @ K=5:**

| Metric         | TF-IDF System | Random Baseline | Improvement |
|----------------|:-------------:|:---------------:|:-----------:|
| Precision@5    | 0.8667        | 0.6323          | +37.1%      |
| Recall@5       | 0.8770        | 0.6490          | +35.1%      |
| NDCG@5         | 0.9476        | 0.6293          | +50.6%      |
| Avg Precision  | 1.0000        | 0.7262          | +37.7%      |

Note: The random baseline shuffles only the judged-AND-retrievable IDs for
each profile, so system and baseline share an identical candidate population.

**Per-Profile NDCG@5:**

| Profile | Description                                   | NDCG@5 |
|---------|-----------------------------------------------|:------:|
| TP1     | Intermediate Python/ML developer              | 0.862  |
| TP2     | Advanced JS/React full-stack developer        | 1.000  |
| TP3     | Advanced blockchain/Web3 developer            | 1.000  |
| TP4     | Beginner Flutter/mobile developer             | 0.927  |
| TP5     | Expert DevOps/cloud engineer                  | 1.000  |
| TP6     | Intermediate data scientist                   | 0.896  |

### Baseline Comparison

**Random Baseline**: shuffles only the judged-AND-retrievable IDs for each
profile and averages over 200 trials.

### Experiments

1. **Single Feature vs Combined**: skills alone achieves NDCG@5=0.929 and
   interests alone 0.941; the default combined config achieves 0.948, with
   equal field boosts at 0.946 and experience-only ranking weakest at 0.670.
2. **Weight Sensitivity**: default (0.85/0.15) and 0.9/0.1 are tied-optimal
   (NDCG@5=0.948); heavier experience weighting lowers it to 0.923–0.926.
3. **Vocabulary Size**: 100–200 terms score highest (NDCG@5=0.965);
   300–1000 cluster at 0.948–0.949, so 500 is a stable default rather than
   the measured optimum.

### Post-Audit Update (2026-12-29) — gating, signal labels, token exclusion

- **Combined-score gate.** Candidate filtering now applies
  `min_combined_score` (0.05) to the combined score instead of a raw
  text-similarity floor.  Previously an Expert-only or Beginner-only profile
  received zero recommendations because its experience-alignment value
  (0.15 of the combined score) could never clear a text-similarity threshold.
- **Signal transparency.** Every recommendation now carries
  `profile_signal` (`text+experience` | `experience_only` | `no_signal`) and
  a `recommendation_basis` sentence.  A never-silent fallback returns the
  best available events with an explicit `notice` when everything scores
  below the gate, so an empty list is never returned without explanation.
- **Level/difficulty tokens removed from TF-IDF documents.** Experience
  alignment is computed separately by `experience_similarity`; embedding the
  level strings previously caused accidental similarity for `Intermediate`
  profiles (unknown-skill profiles received confident-looking matches purely
  from the token "intermediate") and zero text similarity for
  `Expert`/`Beginner` profiles.  Tokens are now excluded from both document
  builders, and tests assert level-only documents are empty and unknown-skill
  profiles score exactly 0.0 text similarity.
- **Measured effect of token removal (snapshot 2026-12-02, identical
  judged-and-retrievable protocol):** system P@5 0.8667, R@5 0.8770,
  NDCG@5 0.9476, AP 1.0000 both before and after the change; random baseline
  likewise unchanged.  Token removal therefore repairs gating and accidental
  similarity without altering judged-subset ranking quality — the field
  boosts dominate relative ordering among judged events.

---

## 7. add_hackathon / refit Capability

`HackathonRecommender.add_hackathon(hackathon_dict)` appends a new event and
immediately calls `fit()` to rebuild the TF-IDF matrix.

Persistence semantics: additions are **temporary and process-local**. They
mutate only the in-memory `_hackathons_raw`/active catalogue of the instance
that performed the addition; nothing is written to `data/hackathons.csv` or any
database, so a restart reloads exactly the 46 synthetic CSV events and the
addition disappears. The Streamlit interface constructs its own recommender
instance and does not automatically receive events added through the FastAPI
`POST /hackathons` endpoint; the two interfaces share the engine
implementation, not engine state.

Validations performed:
- All 10 required fields must be present.
- `hackathon_id` must be a positive integer with no duplicate.
- `difficulty_level` must be one of the 4 valid values.
- `deadline` must match `YYYY-MM-DD` format.

Expired events are accepted into `_hackathons_raw` but excluded from active
recommendations by `filter_active_hackathons()` during `fit()`.

`HackathonRecommender.refit()` rebuilds vectors from the current
`_hackathons_raw` without adding a new event — useful after external CSV
changes.

---

## 8. Validation Improvements

| Validation                               | Location                |
|------------------------------------------|-------------------------|
| Required columns check before fit()     | `recommender.fit()`     |
| text_weight + experience_weight == 1.0  | `update_config()`       |
| field_weights values >= 0               | `update_config()`       |
| deadline format YYYY-MM-DD              | `add_hackathon()`       |
| difficulty_level in allowed set         | `add_hackathon()`       |
| hackathon_id is positive integer        | `add_hackathon()`       |
| duplicate hackathon_id prevention       | `add_hackathon()`       |
| empty-profile warning (all text empty)  | `_fill_missing_fields()`|

---

## 7. Technology Stack Justification

| Technology       | Purpose                                      | Why This Choice?                                                   |
|------------------|----------------------------------------------|--------------------------------------------------------------------|
| Python 3.14      | Core language                                | Standard for ML, extensive libraries, educational clarity          |
| Pandas 3.1.2     | Data manipulation                            | Industry standard, intuitive DataFrame operations                  |
| NumPy 2.5.5      | Numerical operations                         | Efficient array operations, foundation for ML libraries            |
| Scikit-learn 1.9 | ML algorithms (TF-IDF, cosine similarity)    | Well-documented, educational focus, standard implementations       |
| Matplotlib 3.11  | Plotting and visualization                   | Flexible, publication-quality plots                                |
| Seaborn 0.13     | Statistical visualization                    | Beautiful defaults, high-level interface over Matplotlib           |
| Jupyter          | Interactive exploration                      | Standard for data science education and experimentation            |
| Streamlit        | Web UI                                       | Rapid prototyping, Python-native, no frontend expertise required   |
| FastAPI          | REST API                                     | Modern, fast, automatic API documentation, type validation         |
| Pytest           | Testing framework                            | Simple, powerful, widely adopted                                   |

---

## 8. Data Flow

### Training/Fitting Phase
```
1. Load hackathons.csv
2. Preprocess hackathon text features
3. Create hackathon documents
4. Fit TF-IDF vectorizer on hackathon documents
5. Transform hackathons into TF-IDF vectors
6. Store vectorizer and vectors in recommender
```

### Recommendation Phase
```
1. Receive developer profile
2. Preprocess developer text features
3. Create developer document
4. Transform developer document using fitted TF-IDF vectorizer
5. Compute cosine similarity with all hackathon vectors
6. Filter by deadline (remove expired)
7. Rank by similarity score
8. Select top K
9. Generate explanations
10. Return recommendations
```

---

## 9. Quality Assurance Strategy

### Testing Layers

1. **Unit Tests**: Individual functions (preprocessing, similarity computation)
2. **Integration Tests**: End-to-end recommendation pipeline
3. **Data Validation Tests**: Schema validation, missing values, data types
4. **API Tests**: Endpoint functionality, error handling

### Edge Cases to Handle

- Empty developer profile (no skills provided)
- Unknown skills (not in training vocabulary)
- All hackathons expired
- Developer experience much higher/lower than any hackathon
- Special characters in text fields
- Missing or null values in CSV

---

## 10. Implementation Phases

### Phase 1: Data Foundation
- Generate synthetic datasets
- Validate data quality
- Document data generation process

### Phase 2: Core Algorithm
- Implement preprocessing module
- Implement recommendation engine
- Verify similarity calculations

### Phase 3: Evaluation
- Create test profiles with ground truth
- Implement evaluation metrics
- Run experiments comparing configurations

### Phase 4: User Interfaces
- Build Streamlit interactive UI
- Build FastAPI service
- Ensure both use same engine

### Phase 5: Testing & Documentation
- Write comprehensive tests
- Create user documentation
- Document API usage
- Write README

---

## 11. Success Criteria

### Functional Requirements
✅ System accepts developer profile and returns ranked recommendations  
✅ Recommendations include similarity scores and explanations  
✅ Expired hackathons are filtered out  
✅ System handles incomplete profiles gracefully  
✅ Both UI and API work correctly  

### Technical Requirements
✅ TF-IDF vectorization correctly implemented  
✅ Cosine similarity computed accurately  
✅ Evaluation metrics produce meaningful results  
✅ All tests pass  
✅ Code is readable and well-documented  

### Educational Requirements
✅ Algorithm is transparent and explainable  
✅ Documentation explains ML concepts clearly  
✅ Experiments demonstrate algorithm behavior  
✅ System suitable for academic presentation  

---

## 12. Future Extensions (Out of Scope for Assignment)

- Collaborative filtering using user interaction history
- Hybrid recommendation (content + collaborative)
- Real-time learning from user feedback
- Integration with actual hackathon platform backend
- User authentication and profile persistence
- Team formation recommendations
- Skill gap analysis and learning recommendations

---

## Document Version
- **Version:** 1.0
- **Date:** December 2026
- **Author:** Software Engineering Student, ML Assignment
- **Status:** Architecture Approved, Ready for Implementation

