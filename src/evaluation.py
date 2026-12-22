"""
evaluation.py
=============
Evaluation metrics and experiment framework for the
Hackathon Recommendation System.

Metrics Implemented
-------------------
- Precision@K  : fraction of top-K results that are relevant
- Recall@K     : fraction of all relevant items captured in top-K
- NDCG@K       : ranking quality — penalises relevant items ranked low
- Mean metrics : averaged across multiple test profiles

Ground Truth
------------
Relevance judgments were created MANUALLY by examining each test
developer profile and each hackathon record side by side.  A hackathon
is marked relevant (score 1 or 2) when it genuinely matches the
developer's skills, interests, technologies and experience level.

This is the standard approach in information retrieval research when
no historical interaction data exists.  Results reflect real algorithmic
quality, not fabricated numbers.

Experiments
-----------
The module runs four experiments comparing how different configuration
choices affect recommendation quality:
  1. Baseline (random ranking) vs our system
  2. Single-feature vs combined features
  3. Feature weight sensitivity
  4. TF-IDF vocabulary size effect
"""

import os
import sys
import random
import numpy as np
import pandas as pd
from typing import List, Dict, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.recommender import build_recommender, HackathonRecommender, DEFAULT_CONFIG
from src.preprocessing import load_developers, load_hackathons

random.seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# Ground-Truth Relevance Judgments
# ---------------------------------------------------------------------------
# Format: each entry has a developer profile and a dict mapping
# hackathon_id → relevance score.
#
# Relevance scale:
#   2 = Highly relevant (strong skill + interest + level match)
#   1 = Somewhat relevant (partial match, e.g. right domain but different level)
#   0 = Not relevant
#
# Judgments were made by reading both the developer profile and the
# hackathon record and deciding whether a reasonable recruiter/organiser
# would consider it a good match.

GROUND_TRUTH = [
    # ── Test Profile 1: Python ML Developer, Intermediate ─────────────────
    {
        "profile_id": "TP1",
        "description": "Intermediate Python/ML developer focused on AI and healthcare",
        "profile": {
            "technical_skills":       "Python, Machine Learning, Data Analysis, SQL",
            "interests":               "Artificial Intelligence, HealthTech, Social Impact",
            "experience_level":        "Intermediate",
            "preferred_technologies":  "TensorFlow, Scikit-learn, Pandas",
            "preferred_categories":    "AI/ML, HealthTech, Social Impact",
        },
        "relevance": {
            # Highly relevant: direct skill + category match + right level
            1:  2,   # AI for Healthcare Ethiopia Challenge
            16: 2,   # Global AI for Good Hackathon
            13: 2,   # NLP Challenge: African Languages
            # Relevant: good skill match, slightly different focus
            10: 1,   # Africa AI Challenge (Advanced — one level up)
            22: 1,   # Data Science Bowl
            41: 1,   # Pan-African HealthTech Challenge
            33: 1,   # Healthcare AI and Data Hackathon (Advanced)
            35: 1,   # Machine Learning Olympics (Advanced)
            # Not relevant: entirely different domain
            17: 0,   # Web3 Buildathon
            24: 0,   # React Global Summit
            7:  0,   # Cybersecurity CTF
        },
    },

    # ── Test Profile 2: Full-Stack JavaScript Developer, Advanced ──────────
    {
        "profile_id": "TP2",
        "description": "Advanced JS/React full-stack developer, web and fintech",
        "profile": {
            "technical_skills":       "JavaScript, TypeScript, React, Node.js, SQL, REST API",
            "interests":               "Web Development, FinTech, E-Commerce",
            "experience_level":        "Advanced",
            "preferred_technologies":  "React, Node.js, PostgreSQL, Express.js, Next.js",
            "preferred_categories":    "Web Development, FinTech, E-Commerce",
        },
        "relevance": {
            # Highly relevant
            3:  2,   # Ethiopian FinTech Hackathon
            26: 2,   # Full-Stack Web Development Hackathon
            30: 2,   # E-Commerce Tech Hackathon
            24: 2,   # React Global Summit Hackathon
            45: 2,   # TypeScript and Node.js Challenge
            36: 2,   # API Design and Integration Hackathon
            # Somewhat relevant
            18: 1,   # Healthcare Innovation Sprint (uses React/Django)
            # Not relevant
            11: 0,   # African Blockchain Summit
            10: 0,   # Africa AI Challenge
            7:  0,   # Cybersecurity CTF
        },
    },

    # ── Test Profile 3: Blockchain Developer, Advanced ────────────────────
    {
        "profile_id": "TP3",
        "description": "Advanced blockchain/Web3 developer",
        "profile": {
            "technical_skills":       "Solidity, JavaScript, Web3.js, Smart Contracts, Ethereum",
            "interests":               "Blockchain, FinTech, Open Source",
            "experience_level":        "Advanced",
            "preferred_technologies":  "Ethereum, Hardhat, Web3.js, Solidity",
            "preferred_categories":    "Blockchain, FinTech",
        },
        "relevance": {
            # Highly relevant
            17: 2,   # Web3 Buildathon
            11: 2,   # African Blockchain Summit Hackathon
            # Somewhat relevant
            3:  1,   # Ethiopian FinTech Hackathon (fintech but no blockchain)
            19: 1,   # Open Source Contribution Marathon
            # Not relevant
            1:  0,   # AI for Healthcare Ethiopia
            10: 0,   # Africa AI Challenge
            7:  0,   # Cybersecurity CTF
        },
    },

    # ── Test Profile 4: Mobile Developer, Beginner ────────────────────────
    {
        "profile_id": "TP4",
        "description": "Beginner Flutter/mobile developer",
        "profile": {
            "technical_skills":       "Flutter, Dart, Firebase, Mobile Development",
            "interests":               "Mobile Development, EdTech, Social Impact",
            "experience_level":        "Beginner",
            "preferred_technologies":  "Flutter, Firebase, Dart",
            "preferred_categories":    "Mobile Development, EdTech, Social Impact",
        },
        "relevance": {
            # Highly relevant
            4:  2,   # EdTech for Ethiopia Build Challenge (Entry-level)
            5:  2,   # Addis Startup Weekend (Entry-level)
            28: 2,   # Student Developer Cup (Entry-level)
            21: 2,   # Mobile App Hackathon
            15: 2,   # Flutter Africa Hackathon
            # Somewhat relevant
            9:  1,   # Dire Dawa Innovation Challenge (Entry-level)
            41: 1,   # Pan-African HealthTech (mobile needed)
            40: 1,   # Addis Ababa University Hackathon (Entry-level)
            # Not relevant
            20: 0,   # Cloud Architecture Challenge (Professional)
            29: 0,   # DevOps and Cloud (Professional)
            35: 0,   # Machine Learning Olympics (Advanced)
        },
    },

    # ── Test Profile 5: DevOps/Cloud Engineer, Expert ─────────────────────
    {
        "profile_id": "TP5",
        "description": "Expert DevOps and cloud infrastructure engineer",
        "profile": {
            "technical_skills":       "Docker, Kubernetes, AWS, CI/CD, Linux, Terraform, Python",
            "interests":               "Cloud Computing, Cybersecurity, Open Source",
            "experience_level":        "Expert",
            "preferred_technologies":  "AWS, Docker, Kubernetes, Terraform, GitHub",
            "preferred_categories":    "Cloud Computing, Cybersecurity",
        },
        "relevance": {
            # Highly relevant
            20: 2,   # Cloud Architecture Challenge (Professional)
            29: 2,   # DevOps and Cloud Innovation Hackathon (Professional)
            39: 2,   # Microservices Architecture Challenge (Professional)
            # Somewhat relevant
            34: 1,   # Backend Engineering Challenge (Advanced, uses Docker)
            7:  1,   # Cybersecurity CTF (Python + Linux)
            25: 1,   # Cybersecurity Hackathon: Defend and Secure
            # Not relevant
            4:  0,   # EdTech for Ethiopia (Entry-level, mobile)
            15: 0,   # Flutter Africa Hackathon
            1:  0,   # AI for Healthcare Ethiopia
        },
    },

    # ── Test Profile 6: Data Scientist, Intermediate ──────────────────────
    {
        "profile_id": "TP6",
        "description": "Intermediate data scientist with Python and visualisation skills",
        "profile": {
            "technical_skills":       "Python, Data Analysis, Statistical Analysis, Data Visualization, SQL",
            "interests":               "Data Science, Social Impact, GreenTech",
            "experience_level":        "Intermediate",
            "preferred_technologies":  "Pandas, NumPy, Matplotlib, Seaborn, Jupyter",
            "preferred_categories":    "Data Science, Social Impact, GreenTech",
        },
        "relevance": {
            # Highly relevant
            22: 2,   # Data Science Bowl
            14: 2,   # Africa Open Data Hackathon
            46: 2,   # Addis Ababa Climate Tech Hackathon
            # Somewhat relevant
            16: 1,   # Global AI for Good (ML focus, overlapping)
            8:  1,   # GreenTech Addis Challenge (expired — check handled)
            35: 1,   # Machine Learning Olympics
            42: 1,   # Data Engineering Hackathon
            # Not relevant
            17: 0,   # Web3 Buildathon
            11: 0,   # African Blockchain Summit
            7:  0,   # Cybersecurity CTF
        },
    },
]


# ---------------------------------------------------------------------------
# Metric Functions
# ---------------------------------------------------------------------------

def precision_at_k(recommended_ids: List[int], relevance: Dict[int, int], k: int) -> float:
    """
    Precision@K = (relevant items in top-K) / K

    Measures what fraction of the K recommended items are relevant.
    An item is "relevant" if its relevance score > 0.

    Parameters
    ----------
    recommended_ids : list of int
        Hackathon IDs in ranked order (position 0 = rank 1).
    relevance : dict
        Maps hackathon_id → relevance score (0, 1, or 2).
        Items not in the dict are treated as relevance=0.
    k : int
        Cut-off rank.

    Returns
    -------
    float in [0.0, 1.0]

    Example
    -------
    >>> precision_at_k([1, 5, 3, 7, 2], {1: 2, 3: 1, 9: 2}, k=3)
    0.667  # items 1 and 3 are relevant out of top-3
    """
    top_k = recommended_ids[:k]
    hits  = sum(1 for item_id in top_k if relevance.get(item_id, 0) > 0)
    return hits / k if k > 0 else 0.0


def recall_at_k(recommended_ids: List[int], relevance: Dict[int, int], k: int) -> float:
    """
    Recall@K = (relevant items in top-K) / (total relevant items)

    Measures what fraction of ALL relevant items appear in the top-K.

    Parameters
    ----------
    recommended_ids : list of int
    relevance : dict
    k : int

    Returns
    -------
    float in [0.0, 1.0]

    Example
    -------
    >>> recall_at_k([1, 5, 3, 7, 2], {1: 2, 3: 1, 9: 2}, k=3)
    0.667  # 2 of 3 total relevant items found in top-3
    """
    total_relevant = sum(1 for v in relevance.values() if v > 0)
    if total_relevant == 0:
        return 0.0
    top_k = recommended_ids[:k]
    hits  = sum(1 for item_id in top_k if relevance.get(item_id, 0) > 0)
    return hits / total_relevant


def dcg_at_k(recommended_ids: List[int], relevance: Dict[int, int], k: int) -> float:
    """
    DCG@K (Discounted Cumulative Gain).

    Rewards finding highly relevant items AND rewards finding them early
    (higher ranks get more credit than lower ranks).

    Formula: DCG@K = sum_{i=1}^{K} rel_i / log2(i + 1)

    where rel_i is the relevance score of the item at rank i.
    The log2(i+1) discount penalises relevant items found late.

    Parameters
    ----------
    recommended_ids : list of int
    relevance : dict  (scores are typically 0, 1, or 2)
    k : int

    Returns
    -------
    float >= 0.0
    """
    dcg = 0.0
    for rank, item_id in enumerate(recommended_ids[:k], start=1):
        rel = relevance.get(item_id, 0)
        # log2(rank+1): rank 1 → log2(2)=1.0, rank 2 → 0.63, rank 5 → 0.39
        dcg += rel / np.log2(rank + 1)
    return dcg


def ideal_dcg_at_k(relevance: Dict[int, int], k: int) -> float:
    """
    IDCG@K (Ideal DCG) — the best possible DCG if all relevant items
    appeared at the top of the ranking, ordered by relevance score.

    Parameters
    ----------
    relevance : dict
    k : int

    Returns
    -------
    float >= 0.0
    """
    # Sort available relevance scores descending to get ideal ordering
    ideal_scores = sorted(relevance.values(), reverse=True)[:k]
    idcg = 0.0
    for rank, rel in enumerate(ideal_scores, start=1):
        idcg += rel / np.log2(rank + 1)
    return idcg


def ndcg_at_k(recommended_ids: List[int], relevance: Dict[int, int], k: int) -> float:
    """
    NDCG@K (Normalised Discounted Cumulative Gain).

    Normalises DCG by the ideal (best possible) DCG, so the result is
    always in [0.0, 1.0].  A score of 1.0 means the system returned
    all the right items in the right order.

    Formula: NDCG@K = DCG@K / IDCG@K

    Why NDCG?
    ---------
    Unlike Precision/Recall which treat all relevant items equally,
    NDCG rewards the system for:
      1. Finding highly relevant items (score 2 > score 1)
      2. Finding them early (rank 1 > rank 5)
    This makes it the most informative single metric for ranking systems.

    Parameters
    ----------
    recommended_ids : list of int
    relevance : dict
    k : int

    Returns
    -------
    float in [0.0, 1.0]
    """
    dcg  = dcg_at_k(recommended_ids,       relevance, k)
    idcg = ideal_dcg_at_k(relevance, k)
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(recommended_ids: List[int], relevance: Dict[int, int]) -> float:
    """
    Average Precision (AP) — area under the Precision-Recall curve.

    Computes precision at each rank position where a relevant item is found,
    then averages those values.  High AP means relevant items appear early.

    Parameters
    ----------
    recommended_ids : list of int  (full ranking, not just top-K)
    relevance : dict

    Returns
    -------
    float in [0.0, 1.0]
    """
    total_relevant = sum(1 for v in relevance.values() if v > 0)
    if total_relevant == 0:
        return 0.0

    hits       = 0
    sum_prec   = 0.0
    for rank, item_id in enumerate(recommended_ids, start=1):
        if relevance.get(item_id, 0) > 0:
            hits     += 1
            sum_prec += hits / rank
    return sum_prec / total_relevant


# ---------------------------------------------------------------------------
# Evaluation Runner
# ---------------------------------------------------------------------------

def evaluate_recommender(
    recommender: HackathonRecommender,
    ground_truth: List[dict],
    k_values: List[int] = None,
) -> pd.DataFrame:
    """
    Evaluate a fitted recommender against all ground-truth test profiles.

    For each profile, generates full recommendations (top-33 or all active),
    then computes metrics at each K.

    Parameters
    ----------
    recommender  : fitted HackathonRecommender
    ground_truth : list of dicts (from GROUND_TRUTH constant)
    k_values     : list of K cut-offs to evaluate at (default [3, 5, 10])

    Returns
    -------
    pd.DataFrame with one row per (profile, k) combination,
    plus a summary section of mean metrics.
    """
    if k_values is None:
        k_values = [3, 5, 10]

    rows = []
    for entry in ground_truth:
        profile   = entry["profile"]
        relevance = entry["relevance"]
        pid       = entry["profile_id"]

        # Get a full ranking (all active hackathons, not just top-5)
        # so Recall@10 has access to rank positions 6-10 as well.
        score_df = recommender.get_similarity_scores(profile)
        ranked_ids = score_df["hackathon_id"].tolist()

        for k in k_values:
            rows.append({
                "profile_id":   pid,
                "description":  entry["description"],
                "k":            k,
                "precision_at_k": round(precision_at_k(ranked_ids, relevance, k), 4),
                "recall_at_k":    round(recall_at_k(ranked_ids,    relevance, k), 4),
                "ndcg_at_k":      round(ndcg_at_k(ranked_ids,      relevance, k), 4),
                "avg_precision":  round(average_precision(ranked_ids, relevance),  4),
            })

    return pd.DataFrame(rows)


def random_baseline(
    hackathon_ids: List[int],
    ground_truth:  List[dict],
    k_values:      List[int] = None,
    n_trials:      int = 100,
) -> pd.DataFrame:
    """
    Random baseline: shuffle hackathon IDs randomly and measure metrics.

    Averaged over n_trials to reduce variance.  Any recommender that
    consistently beats this baseline provides real value over chance.

    Parameters
    ----------
    hackathon_ids : list of int  (IDs of all active hackathons)
    ground_truth  : list of dicts
    k_values      : list of K cut-offs
    n_trials      : number of random shuffles to average over

    Returns
    -------
    pd.DataFrame (same schema as evaluate_recommender output)
    """
    if k_values is None:
        k_values = [3, 5, 10]

    rows = []
    for entry in ground_truth:
        relevance = entry["relevance"]
        pid       = entry["profile_id"]

        for k in k_values:
            prec_scores = []
            rec_scores  = []
            ndcg_scores = []
            ap_scores   = []

            for _ in range(n_trials):
                shuffled = hackathon_ids.copy()
                random.shuffle(shuffled)
                prec_scores.append(precision_at_k(shuffled, relevance, k))
                rec_scores.append( recall_at_k(   shuffled, relevance, k))
                ndcg_scores.append(ndcg_at_k(     shuffled, relevance, k))
                ap_scores.append(  average_precision(shuffled, relevance))

            rows.append({
                "profile_id":     pid,
                "description":    entry["description"],
                "k":              k,
                "precision_at_k": round(np.mean(prec_scores),  4),
                "recall_at_k":    round(np.mean(rec_scores),   4),
                "ndcg_at_k":      round(np.mean(ndcg_scores),  4),
                "avg_precision":  round(np.mean(ap_scores),    4),
            })

    return pd.DataFrame(rows)


def summarise(results_df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """
    Compute mean metrics across all profiles for each K value.

    Parameters
    ----------
    results_df : pd.DataFrame  (output of evaluate_recommender)
    label      : str           (config name, printed in output)

    Returns
    -------
    pd.DataFrame indexed by k
    """
    summary = (
        results_df
        .groupby("k")[["precision_at_k", "recall_at_k", "ndcg_at_k", "avg_precision"]]
        .mean()
        .round(4)
    )
    if label:
        summary.insert(0, "config", label)
    return summary


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def run_all_experiments(output_dir: Optional[str] = None) -> dict:
    """
    Run all four experiments and return a dict of result DataFrames.

    Experiments
    -----------
    1. Baseline comparison (random vs our system)
    2. Single feature vs all features combined
    3. Feature weight sensitivity
    4. TF-IDF vocabulary size effect

    Parameters
    ----------
    output_dir : str, optional
        Directory to save CSV result files.  Defaults to data/.

    Returns
    -------
    dict mapping experiment name → pd.DataFrame of results
    """
    if output_dir is None:
        output_dir = os.path.join(_ROOT, "data")

    all_results = {}
    k_values    = [3, 5, 10]

    print("=" * 65)
    print("Running Evaluation Experiments")
    print("=" * 65)

    # ── Build default recommender once ───────────────────────────────────
    rec_default = build_recommender()
    hack_ids    = rec_default.hackathons["hackathon_id"].tolist()

    # ════════════════════════════════════════════════════════════════════
    # EXPERIMENT 1: Baseline Comparison
    # Compare our TF-IDF system against random recommendations.
    # This tells us whether the algorithm adds value over chance.
    # ════════════════════════════════════════════════════════════════════
    print("\n── Experiment 1: Baseline Comparison ──")

    system_results = evaluate_recommender(rec_default, GROUND_TRUTH, k_values)
    random_results = random_baseline(hack_ids, GROUND_TRUTH, k_values, n_trials=200)

    system_summary = summarise(system_results, "TF-IDF System")
    random_summary = summarise(random_results, "Random Baseline")

    combined_e1 = pd.concat([
        system_summary.assign(config="TF-IDF System"),
        random_summary.assign(config="Random Baseline"),
    ]).reset_index()

    all_results["experiment_1_baseline"] = combined_e1

    print("\n  TF-IDF System:")
    print(system_summary[["precision_at_k", "recall_at_k", "ndcg_at_k"]].to_string())
    print("\n  Random Baseline:")
    print(random_summary[["precision_at_k", "recall_at_k", "ndcg_at_k"]].to_string())

    # ════════════════════════════════════════════════════════════════════
    # EXPERIMENT 2: Single Feature vs All Features
    # Shows the contribution of each feature category to recommendation
    # quality.  If skills alone work as well as the full combination,
    # the other features are not helping.
    # ════════════════════════════════════════════════════════════════════
    print("\n── Experiment 2: Single Feature vs Combined ──")

    feature_configs = {
        "skills_only": {
            "field_weights": {"skills": 1, "interests": 0, "technologies": 0, "categories": 0},
            "text_weight": 1.0, "experience_weight": 0.0,
        },
        "interests_only": {
            "field_weights": {"skills": 0, "interests": 1, "technologies": 0, "categories": 0},
            "text_weight": 1.0, "experience_weight": 0.0,
        },
        "technologies_only": {
            "field_weights": {"skills": 0, "interests": 0, "technologies": 1, "categories": 0},
            "text_weight": 1.0, "experience_weight": 0.0,
        },
        "experience_only": {
            "field_weights": {"skills": 0, "interests": 0, "technologies": 0, "categories": 0},
            "text_weight": 0.0, "experience_weight": 1.0,
        },
        "all_equal": {
            "field_weights": {"skills": 1, "interests": 1, "technologies": 1, "categories": 1},
            "text_weight": 0.8, "experience_weight": 0.2,
        },
        "default": DEFAULT_CONFIG,
    }

    e2_rows = []
    for cfg_name, cfg in feature_configs.items():
        rec = build_recommender(config=cfg)
        df  = evaluate_recommender(rec, GROUND_TRUTH, k_values)
        s   = summarise(df, cfg_name)
        e2_rows.append(s.assign(config=cfg_name).reset_index())
        # Print summary at k=5
        k5 = df[df["k"] == 5]
        mean_p  = k5["precision_at_k"].mean()
        mean_r  = k5["recall_at_k"].mean()
        mean_nd = k5["ndcg_at_k"].mean()
        print(f"  {cfg_name:<20} P@5={mean_p:.3f}  R@5={mean_r:.3f}  NDCG@5={mean_nd:.3f}")

    all_results["experiment_2_features"] = pd.concat(e2_rows, ignore_index=True)

    # ════════════════════════════════════════════════════════════════════
    # EXPERIMENT 3: Feature Weight Sensitivity
    # Tests different text_weight / experience_weight splits to find the
    # best balance between content matching and difficulty alignment.
    # ════════════════════════════════════════════════════════════════════
    print("\n── Experiment 3: Weight Sensitivity ──")

    weight_configs = {
        "text=1.0_exp=0.0": {"text_weight": 1.00, "experience_weight": 0.00},
        "text=0.9_exp=0.1": {"text_weight": 0.90, "experience_weight": 0.10},
        "text=0.85_exp=0.15(default)": {"text_weight": 0.85, "experience_weight": 0.15},
        "text=0.75_exp=0.25": {"text_weight": 0.75, "experience_weight": 0.25},
        "text=0.6_exp=0.4":  {"text_weight": 0.60, "experience_weight": 0.40},
        "text=0.5_exp=0.5":  {"text_weight": 0.50, "experience_weight": 0.50},
    }

    e3_rows = []
    for cfg_name, cfg in weight_configs.items():
        rec = build_recommender(config=cfg)
        df  = evaluate_recommender(rec, GROUND_TRUTH, k_values)
        s   = summarise(df, cfg_name)
        e3_rows.append(s.assign(config=cfg_name).reset_index())
        k5 = df[df["k"] == 5]
        mean_nd = k5["ndcg_at_k"].mean()
        mean_p  = k5["precision_at_k"].mean()
        print(f"  {cfg_name:<35} P@5={mean_p:.3f}  NDCG@5={mean_nd:.3f}")

    all_results["experiment_3_weights"] = pd.concat(e3_rows, ignore_index=True)

    # ════════════════════════════════════════════════════════════════════
    # EXPERIMENT 4: Vocabulary Size Effect
    # TF-IDF's max_features parameter caps the vocabulary.  Too small
    # and distinctive terms are dropped; too large and noise increases.
    # ════════════════════════════════════════════════════════════════════
    print("\n── Experiment 4: Vocabulary Size Effect ──")

    vocab_configs = {
        "vocab=100":  {"tfidf_max_features": 100},
        "vocab=200":  {"tfidf_max_features": 200},
        "vocab=300":  {"tfidf_max_features": 300},
        "vocab=500(default)": {"tfidf_max_features": 500},
        "vocab=750":  {"tfidf_max_features": 750},
        "vocab=1000": {"tfidf_max_features": 1000},
    }

    e4_rows = []
    for cfg_name, cfg in vocab_configs.items():
        rec = build_recommender(config=cfg)
        df  = evaluate_recommender(rec, GROUND_TRUTH, k_values)
        s   = summarise(df, cfg_name)
        e4_rows.append(s.assign(config=cfg_name).reset_index())
        k5 = df[df["k"] == 5]
        mean_nd = k5["ndcg_at_k"].mean()
        mean_p  = k5["precision_at_k"].mean()
        print(f"  {cfg_name:<25} P@5={mean_p:.3f}  NDCG@5={mean_nd:.3f}")

    all_results["experiment_4_vocab"] = pd.concat(e4_rows, ignore_index=True)

    # ── Save results to CSV ───────────────────────────────────────────────
    for name, df in all_results.items():
        path = os.path.join(output_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"\n  Saved: {path}")

    return all_results


# ---------------------------------------------------------------------------
# Per-Profile Detail Report
# ---------------------------------------------------------------------------

def profile_detail_report(
    recommender: HackathonRecommender,
    test_entry:  dict,
    k:           int = 5,
) -> None:
    """
    Print a detailed breakdown for one test profile.

    Shows each recommended hackathon with its relevance label,
    score, and explanation.  Useful for qualitative review.
    """
    profile   = test_entry["profile"]
    relevance = test_entry["relevance"]
    pid       = test_entry["profile_id"]

    results    = recommender.recommend(profile, top_k=k)
    score_df   = recommender.get_similarity_scores(profile)
    ranked_ids = score_df["hackathon_id"].tolist()

    rel_label = {2: "HIGHLY RELEVANT", 1: "SOMEWHAT RELEVANT", 0: "NOT RELEVANT"}

    print(f"\n{'='*65}")
    print(f"Profile {pid}: {test_entry['description']}")
    print(f"  Skills:      {profile.get('technical_skills','')}")
    print(f"  Interests:   {profile.get('interests','')}")
    print(f"  Experience:  {profile.get('experience_level','')}")
    print(f"\n  Top-{k} Recommendations:")

    for r in results:
        hid  = r["hackathon_id"]
        rel  = relevance.get(hid, 0)
        flag = rel_label.get(rel, "UNRATED")
        print(f"\n  Rank {r['rank']}  [{flag}]")
        print(f"    Title:      {r['title']}")
        print(f"    Sim score:  {r['similarity_score']:.4f} | "
              f"Exp align: {r['experience_alignment_score']:.4f} | "
              f"Combined: {r['combined_score']:.4f}")
        print(f"    Skills:     {r['matching_skills']}")
        print(f"    Interests:  {r['matching_interests']}")
        print(f"    Tech:       {r['matching_technologies']}")
        print(f"    Exp match:  {r['experience_match_label']}")

    p_k    = precision_at_k(ranked_ids, relevance, k)
    r_k    = recall_at_k(ranked_ids,    relevance, k)
    n_k    = ndcg_at_k(ranked_ids,      relevance, k)
    ap     = average_precision(ranked_ids, relevance)
    print(f"\n  Metrics @ k={k}:")
    print(f"    Precision@{k} = {p_k:.4f}")
    print(f"    Recall@{k}    = {r_k:.4f}")
    print(f"    NDCG@{k}      = {n_k:.4f}")
    print(f"    Avg Precision = {ap:.4f}")


# ---------------------------------------------------------------------------
# Self-test (python src/evaluation.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    print("=" * 65)
    print("Evaluation Module — Full Run")
    print("=" * 65)

    rec = build_recommender()
    hack_ids = rec.hackathons["hackathon_id"].tolist()

    print(f"\nActive hackathons: {len(hack_ids)}")
    print(f"Test profiles:     {len(GROUND_TRUTH)}")

    # ── Metric unit tests ──────────────────────────────────────────────
    print("\n── Metric Unit Tests ──")

    # Perfect ranking
    p = precision_at_k([1, 2, 3, 4, 5], {1:2, 2:1, 3:2}, k=3)
    assert abs(p - 1.0) < 1e-9, f"Expected 1.0, got {p}"

    # Zero precision
    p = precision_at_k([6, 7, 8], {1:2, 2:1}, k=3)
    assert p == 0.0

    # Recall
    r = recall_at_k([1, 2, 3, 4, 5], {1:2, 2:1, 9:2}, k=3)
    assert abs(r - 2/3) < 1e-9, f"Expected 0.667, got {r}"

    # NDCG perfect
    n = ndcg_at_k([1, 2], {1:2, 2:1}, k=2)
    assert abs(n - 1.0) < 1e-9, f"Expected 1.0, got {n}"

    # NDCG reversed (worst ranking of relevant items)
    n_rev = ndcg_at_k([2, 1], {1:2, 2:1}, k=2)
    assert n_rev < 1.0, "Reversed ranking should score < 1.0"

    # NDCG with no relevance info for top item
    n2 = ndcg_at_k([99, 1], {1:2}, k=2)
    n3 = ndcg_at_k([1, 99], {1:2}, k=2)
    assert n3 > n2, "Relevant item at rank 1 should score higher than rank 2"

    print("  All metric unit tests PASSED")

    # ── Detail reports for all profiles ───────────────────────────────
    print("\n── Detailed Profile Reports ──")
    for entry in GROUND_TRUTH:
        profile_detail_report(rec, entry, k=5)

    # ── Full experiment suite ──────────────────────────────────────────
    print("\n\n── Running Full Experiment Suite ──")
    results = run_all_experiments()

    # ── Final summary table ────────────────────────────────────────────
    print("\n\n" + "=" * 65)
    print("FINAL RESULTS SUMMARY — Mean Metrics @ K=5")
    print("=" * 65)

    rec_default = build_recommender()
    final_df    = evaluate_recommender(rec_default, GROUND_TRUTH, [5])
    rand_df     = random_baseline(hack_ids, GROUND_TRUTH, [5], n_trials=200)

    print("\n  System vs Baseline @ K=5:")
    print(f"  {'Metric':<25} {'TF-IDF System':>15} {'Random Baseline':>18} {'Improvement':>14}")
    print("  " + "-" * 72)

    for metric in ["precision_at_k", "recall_at_k", "ndcg_at_k", "avg_precision"]:
        sys_val  = final_df[metric].mean()
        rand_val = rand_df[metric].mean()
        pct_imp  = ((sys_val - rand_val) / rand_val * 100) if rand_val > 0 else float("inf")
        print(f"  {metric:<25} {sys_val:>15.4f} {rand_val:>18.4f} {pct_imp:>+13.1f}%")

    print("\n  Per-Profile NDCG@5:")
    ndcg5 = final_df[final_df["k"]==5][["profile_id","description","ndcg_at_k"]]
    for _, row in ndcg5.iterrows():
        bar  = "█" * int(row["ndcg_at_k"] * 20)
        print(f"  {row['profile_id']}: {row['description'][:40]:<40} "
              f"{row['ndcg_at_k']:.3f} {bar}")

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETE — All experiments finished.")
    print("=" * 65)
