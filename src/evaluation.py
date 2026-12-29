"""
evaluation.py — Evaluation metrics and experiment framework.

Metric approach: judged-subset evaluation.
Only hackathon IDs that appear in the relevance dictionary are used
when computing Precision, Recall, NDCG, and AP.  Unjudged items
(IDs absent from the relevance dict) are excluded entirely rather
than treated as irrelevant.  This avoids penalising the system for
retrieving unlabelled items that may in fact be relevant.

Retrievability consistency: judged IDs that are not present in the
recommender's active catalogue (their deadlines expired before the
evaluation reference date) are additionally removed from metric
denominators and reported per profile in `excluded_judged_ids`.
Denominators therefore cover the judged-AND-retrievable subset, so a
relevant-but-expired event can no longer depress Recall/NDCG/AP in a
way no ranking improvement could fix.

Reproducibility: evaluation runs pin a reference date
(DEFAULT_EVAL_REFERENCE_DATE, overridable via the EVAL_REFERENCE_DATE
environment variable as YYYY-MM-DD) so the same catalogue snapshot and
the same metrics can be reproduced later regardless of wall-clock
drift. Runtime services (Streamlit/FastAPI) still filter against the
real current date; only evaluation is pinned.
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
# Evaluation reference date (reproducible catalogue snapshot)
# ---------------------------------------------------------------------------

DEFAULT_EVAL_REFERENCE_DATE = "2026-12-02"


def get_evaluation_reference_date() -> str:
    """
    Return the reference date used to freeze the evaluation catalogue.

    Resolution order:
      1. EVAL_REFERENCE_DATE environment variable (YYYY-MM-DD)
      2. DEFAULT_EVAL_REFERENCE_DATE module constant

    Only evaluation is pinned to this date; the live services keep
    filtering against the actual current date.
    """
    return os.environ.get("EVAL_REFERENCE_DATE", DEFAULT_EVAL_REFERENCE_DATE)


def _build_eval_recommender(config=None, reference_date=None):
    """
    Build the evaluation recommender on the pinned snapshot date so every
    experiment configuration is scored against the identical catalogue.
    """
    if reference_date is None:
        reference_date = get_evaluation_reference_date()
    return build_recommender(config=config, reference_date=reference_date)


def retrievable_relevance(entry: dict, active_ids) -> tuple:
    """
    Split one ground-truth entry's judgments into (retrievable, excluded).

    Parameters
    ----------
    entry      : dict with 'relevance' mapping hackathon_id -> grade
    active_ids : iterable of hackathon IDs present in the active catalogue

    Returns
    -------
    (relevance, excluded) where `relevance` keeps only judged IDs that the
    recommender can actually retrieve, and `excluded` lists the judged IDs
    dropped because their deadlines expired before the reference date.
    """
    active = set(active_ids)
    relevance = {k: v for k, v in entry["relevance"].items() if k in active}
    excluded = sorted(set(entry["relevance"]) - set(relevance))
    return relevance, excluded



GROUND_TRUTH = [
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
            1:  2,
            16: 2,
            13: 2,
            10: 1,
            22: 1,
            41: 1,
            33: 1,
            35: 1,
            17: 0,
            24: 0,
            7:  0,
        },
    },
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
            3:  2,
            26: 2,
            30: 2,
            24: 2,
            45: 2,
            36: 2,
            18: 1,
            11: 0,
            10: 0,
            7:  0,
        },
    },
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
            17: 2,
            11: 2,
            3:  1,
            19: 1,
            1:  0,
            10: 0,
            7:  0,
        },
    },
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
            4:  2,
            5:  2,
            28: 2,
            21: 2,
            15: 2,
            9:  1,
            41: 1,
            40: 1,
            20: 0,
            29: 0,
            35: 0,
        },
    },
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
            20: 2,
            29: 2,
            39: 2,
            34: 1,
            7:  1,
            25: 1,
            4:  0,
            15: 0,
            1:  0,
        },
    },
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
            22: 2,
            14: 2,
            46: 2,
            16: 1,
            8:  1,
            35: 1,
            42: 1,
            17: 0,
            11: 0,
            7:  0,
        },
    },
]


def filter_to_judged(ranked_ids: List[int], relevance: Dict[int, int]) -> List[int]:
    """
    Return only the IDs from ranked_ids that appear in the relevance dict.

    Unjudged items (IDs absent from relevance) are excluded so they do
    not count as false positives or false negatives in any metric.

    Parameters
    ----------
    ranked_ids : list of int
        Full ranked list of hackathon IDs.
    relevance : dict
        Maps hackathon_id -> relevance score.

    Returns
    -------
    list of int
        Ranked list restricted to judged IDs, preserving original order.
    """
    judged_set = set(relevance.keys())
    return [hid for hid in ranked_ids if hid in judged_set]


def precision_at_k(recommended_ids: List[int], relevance: Dict[int, int], k: int) -> float:
    """
    Precision@K on the judged subset.

    Only items present in the relevance dict are considered.
    Unjudged items are excluded before applying the K cutoff.

    Parameters
    ----------
    recommended_ids : list of int
        Full ranked list (may contain unjudged items).
    relevance : dict
        Maps hackathon_id -> relevance score (0, 1, or 2).
    k : int
        Cutoff rank applied to the judged-only list.

    Returns
    -------
    float in [0.0, 1.0]
    """
    judged = filter_to_judged(recommended_ids, relevance)
    top_k  = judged[:k]
    if k == 0 or len(top_k) == 0:
        return 0.0
    hits = sum(1 for hid in top_k if relevance.get(hid, 0) > 0)
    return hits / k


def recall_at_k(recommended_ids: List[int], relevance: Dict[int, int], k: int) -> float:
    """
    Recall@K on the judged subset.

    Only items present in the relevance dict are considered.

    Parameters
    ----------
    recommended_ids : list of int
    relevance : dict
    k : int

    Returns
    -------
    float in [0.0, 1.0]
    """
    total_relevant = sum(1 for v in relevance.values() if v > 0)
    if total_relevant == 0:
        return 0.0
    judged = filter_to_judged(recommended_ids, relevance)
    top_k  = judged[:k]
    hits   = sum(1 for hid in top_k if relevance.get(hid, 0) > 0)
    return hits / total_relevant


def dcg_at_k(recommended_ids: List[int], relevance: Dict[int, int], k: int) -> float:
    """
    DCG@K on the judged subset.

    Formula: DCG@K = sum_{i=1}^{K} rel_i / log2(i + 1)

    Only judged items contribute; unjudged items are removed before
    applying rank positions and the K cutoff.

    Parameters
    ----------
    recommended_ids : list of int
    relevance : dict
    k : int

    Returns
    -------
    float >= 0.0
    """
    judged = filter_to_judged(recommended_ids, relevance)
    dcg = 0.0
    for rank, hid in enumerate(judged[:k], start=1):
        rel  = relevance.get(hid, 0)
        dcg += rel / np.log2(rank + 1)
    return dcg


def ideal_dcg_at_k(relevance: Dict[int, int], k: int) -> float:
    """
    IDCG@K — best possible DCG if all judged items were returned in
    perfect relevance order.

    Parameters
    ----------
    relevance : dict
    k : int

    Returns
    -------
    float >= 0.0
    """
    ideal_scores = sorted(relevance.values(), reverse=True)[:k]
    idcg = 0.0
    for rank, rel in enumerate(ideal_scores, start=1):
        idcg += rel / np.log2(rank + 1)
    return idcg


def ndcg_at_k(recommended_ids: List[int], relevance: Dict[int, int], k: int) -> float:
    """
    NDCG@K on the judged subset.

    Normalises DCG by IDCG so the result is in [0.0, 1.0].
    Only judged items are used; unjudged items are excluded before
    computing rank positions.

    Parameters
    ----------
    recommended_ids : list of int
    relevance : dict
    k : int

    Returns
    -------
    float in [0.0, 1.0]
    """
    dcg  = dcg_at_k(recommended_ids, relevance, k)
    idcg = ideal_dcg_at_k(relevance, k)
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(recommended_ids: List[int], relevance: Dict[int, int]) -> float:
    """
    Average Precision on the judged subset.

    Computes precision at each rank (within the judged list) where a
    relevant item appears, then averages.

    Parameters
    ----------
    recommended_ids : list of int
    relevance : dict

    Returns
    -------
    float in [0.0, 1.0]
    """
    total_relevant = sum(1 for v in relevance.values() if v > 0)
    if total_relevant == 0:
        return 0.0

    judged     = filter_to_judged(recommended_ids, relevance)
    hits       = 0
    sum_prec   = 0.0
    for rank, hid in enumerate(judged, start=1):
        if relevance.get(hid, 0) > 0:
            hits     += 1
            sum_prec += hits / rank
    return sum_prec / total_relevant


def evaluate_recommender(
    recommender: HackathonRecommender,
    ground_truth: List[dict],
    k_values: List[int] = None,
) -> pd.DataFrame:
    """
    Evaluate a fitted recommender against ground-truth test profiles.

    Uses judged-subset evaluation restricted to retrievable items: judged
    IDs absent from the recommender's active catalogue are removed from
    metric denominators and reported in `excluded_judged_ids`, so expired
    judged events cannot structurally depress Recall/NDCG/AP.

    Parameters
    ----------
    recommender  : fitted HackathonRecommender
    ground_truth : list of dicts (from GROUND_TRUTH constant)
    k_values     : list of K cutoffs (default [3, 5, 10])

    Returns
    -------
    pd.DataFrame with one row per (profile, k) combination.
    """
    if k_values is None:
        k_values = [3, 5, 10]

    rows = []
    active_ids = set(recommender.hackathons["hackathon_id"].tolist())
    for entry in ground_truth:
        profile   = entry["profile"]
        relevance = entry["relevance"]
        pid       = entry["profile_id"]

        rel_retrievable, excluded_ids = retrievable_relevance(entry, active_ids)

        score_df   = recommender.get_similarity_scores(profile)
        ranked_ids = score_df["hackathon_id"].tolist()

        for k in k_values:
            rows.append({
                "profile_id":     pid,
                "description":    entry["description"],
                "k":              k,
                "excluded_judged_ids": excluded_ids,
                "precision_at_k": round(precision_at_k(ranked_ids, rel_retrievable, k), 4),
                "recall_at_k":    round(recall_at_k(ranked_ids,    rel_retrievable, k), 4),
                "ndcg_at_k":      round(ndcg_at_k(ranked_ids,      rel_retrievable, k), 4),
                "avg_precision":  round(average_precision(ranked_ids, rel_retrievable),  4),
            })

    return pd.DataFrame(rows)


def random_baseline(
    hackathon_ids: List[int],
    ground_truth:  List[dict],
    k_values:      List[int] = None,
    n_trials:      int = 100,
) -> pd.DataFrame:
    """
    Random baseline using judged-subset evaluation.

    For each profile, only the judged hackathon IDs that are also
    retrievable (present in `hackathon_ids`) are shuffled, so the baseline
    is evaluated on exactly the same judged-and-retrievable subset as the
    system being compared against it.

    Parameters
    ----------
    hackathon_ids : list of int  (IDs of all active hackathons)
    ground_truth  : list of dicts
    k_values      : list of K cutoffs
    n_trials      : number of random shuffles to average over

    Returns
    -------
    pd.DataFrame (same schema as evaluate_recommender output)
    """
    if k_values is None:
        k_values = [3, 5, 10]

    rows = []
    pool_ids = set(hackathon_ids)
    for entry in ground_truth:
        relevance = entry["relevance"]
        pid       = entry["profile_id"]

        judged_ids = [hid for hid in relevance.keys() if hid in pool_ids]
        rel_pool   = {hid: grade for hid, grade in relevance.items() if hid in pool_ids}

        for k in k_values:
            prec_scores = []
            rec_scores  = []
            ndcg_scores = []
            ap_scores   = []

            for _ in range(n_trials):
                shuffled = judged_ids.copy()
                random.shuffle(shuffled)
                prec_scores.append(precision_at_k(shuffled, rel_pool, k))
                rec_scores.append( recall_at_k(   shuffled, rel_pool, k))
                ndcg_scores.append(ndcg_at_k(     shuffled, rel_pool, k))
                ap_scores.append(  average_precision(shuffled, rel_pool))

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
    results_df : pd.DataFrame
    label      : str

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

    Returns
    -------
    dict mapping experiment name -> pd.DataFrame
    """
    if output_dir is None:
        output_dir = os.path.join(_ROOT, "data")

    all_results = {}
    k_values    = [3, 5, 10]

    print("=" * 65)
    print("Running Evaluation Experiments")
    print(f"Reference date (catalogue snapshot): {get_evaluation_reference_date()}")
    print("=" * 65)

    rec_default = _build_eval_recommender()
    hack_ids    = rec_default.hackathons["hackathon_id"].tolist()
    snap_active = set(hack_ids)
    excluded_summary = {
        entry["profile_id"]: sorted(
            hid for hid in entry["relevance"] if hid not in snap_active
        )
        for entry in GROUND_TRUTH
    }
    print("Judged IDs excluded as expired at the snapshot:",
          {p: e for p, e in excluded_summary.items() if e} or "none")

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
        rec = _build_eval_recommender(config=cfg)
        df  = evaluate_recommender(rec, GROUND_TRUTH, k_values)
        s   = summarise(df, cfg_name)
        e2_rows.append(s.assign(config=cfg_name).reset_index())
        k5 = df[df["k"] == 5]
        mean_p  = k5["precision_at_k"].mean()
        mean_r  = k5["recall_at_k"].mean()
        mean_nd = k5["ndcg_at_k"].mean()
        print(f"  {cfg_name:<20} P@5={mean_p:.3f}  R@5={mean_r:.3f}  NDCG@5={mean_nd:.3f}")

    all_results["experiment_2_features"] = pd.concat(e2_rows, ignore_index=True)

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
        rec = _build_eval_recommender(config=cfg)
        df  = evaluate_recommender(rec, GROUND_TRUTH, k_values)
        s   = summarise(df, cfg_name)
        e3_rows.append(s.assign(config=cfg_name).reset_index())
        k5 = df[df["k"] == 5]
        mean_nd = k5["ndcg_at_k"].mean()
        mean_p  = k5["precision_at_k"].mean()
        print(f"  {cfg_name:<35} P@5={mean_p:.3f}  NDCG@5={mean_nd:.3f}")

    all_results["experiment_3_weights"] = pd.concat(e3_rows, ignore_index=True)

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
        rec = _build_eval_recommender(config=cfg)
        df  = evaluate_recommender(rec, GROUND_TRUTH, k_values)
        s   = summarise(df, cfg_name)
        e4_rows.append(s.assign(config=cfg_name).reset_index())
        k5 = df[df["k"] == 5]
        mean_nd = k5["ndcg_at_k"].mean()
        mean_p  = k5["precision_at_k"].mean()
        print(f"  {cfg_name:<25} P@5={mean_p:.3f}  NDCG@5={mean_nd:.3f}")

    all_results["experiment_4_vocab"] = pd.concat(e4_rows, ignore_index=True)

    for name, df in all_results.items():
        path = os.path.join(output_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"\n  Saved: {path}")

    return all_results


def profile_detail_report(
    recommender: HackathonRecommender,
    test_entry:  dict,
    k:           int = 5,
) -> None:
    """Print a detailed breakdown for one test profile."""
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


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    # Windows consoles often default to cp1252, which cannot encode the
    # box-drawing characters used in report output.  Force UTF-8 with
    # replacement so the evaluation always runs and prints on any console.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("=" * 65)
    print("Evaluation Module — Full Run")
    print("=" * 65)

    rec = _build_eval_recommender()
    hack_ids = rec.hackathons["hackathon_id"].tolist()

    print(f"\nEvaluation reference date: {get_evaluation_reference_date()}")
    print(f"Active hackathons at snapshot: {len(hack_ids)}")
    print(f"Test profiles:     {len(GROUND_TRUTH)}")

    print("\n── Metric Unit Tests ──")

    p = precision_at_k([1, 2, 3, 4, 5], {1:2, 2:1, 3:2}, k=3)
    assert abs(p - 1.0) < 1e-9, f"Expected 1.0, got {p}"

    p = precision_at_k([6, 7, 8], {1:2, 2:1}, k=3)
    assert p == 0.0

    r = recall_at_k([1, 2, 3, 4, 5], {1:2, 2:1, 9:2}, k=3)
    assert abs(r - 2/3) < 1e-9, f"Expected 0.667, got {r}"

    n = ndcg_at_k([1, 2], {1:2, 2:1}, k=2)
    assert abs(n - 1.0) < 1e-9, f"Expected 1.0, got {n}"

    n_rev = ndcg_at_k([2, 1], {1:2, 2:1}, k=2)
    assert n_rev < 1.0, "Reversed ranking should score < 1.0"

    n2 = ndcg_at_k([1, 99], {1:2}, k=2)
    n3 = ndcg_at_k([1], {1:2}, k=1)
    assert n3 >= n2, "Perfect score at k=1 should be >= k=2"

    print("  All metric unit tests PASSED")

    print("\n── Detailed Profile Reports ──")
    for entry in GROUND_TRUTH:
        profile_detail_report(rec, entry, k=5)

    print("\n\n── Running Full Experiment Suite ──")
    results = run_all_experiments()

    print("\n\n" + "=" * 65)
    print("FINAL RESULTS SUMMARY — Mean Metrics @ K=5")
    print("=" * 65)

    rec_default = _build_eval_recommender()
    final_df    = evaluate_recommender(rec_default, GROUND_TRUTH, [5])
    rand_df     = random_baseline(hack_ids, GROUND_TRUTH, [5], n_trials=200)

    print(f"\n  Reference date: {get_evaluation_reference_date()}  |  "
          f"active at snapshot: {len(hack_ids)}")
    excluded_any = final_df[final_df["k"] == 5]["excluded_judged_ids"].apply(len).sum()
    print(f"  Judged IDs excluded as expired (all profiles): {excluded_any}")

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
