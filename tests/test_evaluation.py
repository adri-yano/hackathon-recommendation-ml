"""
test_evaluation.py
==================
Unit tests for src/evaluation.py

Tests cover:
- Metric correctness (Precision@K, Recall@K, NDCG@K, AP)
- Boundary conditions (empty relevance, all-zero, all-relevant)
- Metric ordering invariants (better ranking → better score)
- Baseline is worse than the system
"""

import os
import sys
import pytest
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.evaluation import (
    precision_at_k,
    recall_at_k,
    dcg_at_k,
    ideal_dcg_at_k,
    ndcg_at_k,
    average_precision,
    evaluate_recommender,
    random_baseline,
    GROUND_TRUTH,
)


# ---------------------------------------------------------------------------
# Precision@K
# ---------------------------------------------------------------------------

class TestPrecisionAtK:

    def test_all_relevant(self):
        ids = [1, 2, 3]
        rel = {1: 2, 2: 1, 3: 1}
        assert precision_at_k(ids, rel, k=3) == 1.0

    def test_none_relevant(self):
        ids = [4, 5, 6]
        rel = {1: 2, 2: 1}
        assert precision_at_k(ids, rel, k=3) == 0.0

    def test_half_relevant(self):
        ids = [1, 4, 2, 5, 3]
        rel = {1: 1, 2: 1, 3: 1}
        # top-4: [1, 4, 2, 5] → 2 relevant
        result = precision_at_k(ids, rel, k=4)
        assert abs(result - 2/4) < 1e-9

    def test_k_one(self):
        ids = [1, 2, 3]
        rel = {1: 2}
        assert precision_at_k(ids, rel, k=1) == 1.0

    def test_k_zero(self):
        assert precision_at_k([1, 2], {1: 1}, k=0) == 0.0

    def test_k_larger_than_list(self):
        ids = [1, 2]
        rel = {1: 1}
        # Only 2 items but k=5; should use len(ids[:5]) = 2
        result = precision_at_k(ids, rel, k=5)
        assert 0.0 <= result <= 1.0

    def test_binary_relevance(self):
        """Scores of 1 and 2 are both treated as relevant (> 0)."""
        ids = [1, 2, 3]
        rel = {1: 2, 2: 1, 3: 0}
        assert precision_at_k(ids, rel, k=3) == 2/3

    def test_empty_relevance(self):
        ids = [1, 2, 3]
        assert precision_at_k(ids, {}, k=3) == 0.0


# ---------------------------------------------------------------------------
# Recall@K
# ---------------------------------------------------------------------------

class TestRecallAtK:

    def test_perfect_recall(self):
        ids = [1, 2, 3, 4, 5]
        rel = {1: 1, 2: 1, 3: 1}
        assert recall_at_k(ids, rel, k=5) == 1.0

    def test_zero_recall(self):
        ids = [4, 5, 6]
        rel = {1: 1, 2: 1}
        assert recall_at_k(ids, rel, k=3) == 0.0

    def test_partial_recall(self):
        ids = [1, 4, 5, 6, 7]
        rel = {1: 1, 2: 1, 3: 1}
        # Only 1 of 3 relevant found in top-5
        assert abs(recall_at_k(ids, rel, k=5) - 1/3) < 1e-9

    def test_no_relevant_items(self):
        ids = [1, 2, 3]
        assert recall_at_k(ids, {}, k=3) == 0.0

    def test_recall_increases_with_k(self):
        ids = [1, 4, 2, 5, 3]
        rel = {1: 1, 2: 1, 3: 1}
        r3 = recall_at_k(ids, rel, k=3)
        r5 = recall_at_k(ids, rel, k=5)
        assert r5 >= r3


# ---------------------------------------------------------------------------
# NDCG@K
# ---------------------------------------------------------------------------

class TestNDCGAtK:

    def test_perfect_ndcg(self):
        ids = [1, 2]
        rel = {1: 2, 2: 1}
        assert abs(ndcg_at_k(ids, rel, k=2) - 1.0) < 1e-9

    def test_zero_ndcg(self):
        ids = [5, 6, 7]
        rel = {1: 2, 2: 1}
        assert ndcg_at_k(ids, rel, k=3) == 0.0

    def test_ndcg_in_range(self):
        ids = [2, 1, 3]
        rel = {1: 2, 2: 1}
        score = ndcg_at_k(ids, rel, k=3)
        assert 0.0 <= score <= 1.0

    def test_better_ranking_higher_ndcg(self):
        """Putting the highest-relevance item first should score better."""
        rel    = {1: 2, 2: 1, 3: 0}
        good   = [1, 2, 3]   # best first
        bad    = [2, 1, 3]   # second-best first
        assert ndcg_at_k(good, rel, k=3) > ndcg_at_k(bad, rel, k=3)

    def test_no_relevant_in_top_k(self):
        ids = [5, 6, 7, 1, 2]
        rel = {1: 2, 2: 1}
        # Relevant items are at positions 4 and 5 — not in top-3
        assert ndcg_at_k(ids, rel, k=3) == 0.0

    def test_empty_relevance(self):
        ids = [1, 2, 3]
        assert ndcg_at_k(ids, {}, k=3) == 0.0

    def test_dcg_at_k_manual(self):
        """Manually verify DCG formula: rel_i / log2(rank+1)."""
        ids = [1, 2]
        rel = {1: 2, 2: 1}
        expected = 2 / np.log2(2) + 1 / np.log2(3)
        assert abs(dcg_at_k(ids, rel, k=2) - expected) < 1e-9

    def test_ideal_dcg_is_max(self):
        """IDCG should equal DCG when items are in perfect relevance order."""
        rel    = {1: 2, 2: 1}
        ids    = [1, 2]  # perfect order
        dcg    = dcg_at_k(ids, rel, k=2)
        idcg   = ideal_dcg_at_k(rel, k=2)
        assert abs(dcg - idcg) < 1e-9

    def test_ndcg_k1_vs_k5(self):
        """With a single highly relevant item at rank 1, NDCG@1 should be 1.0."""
        ids = [1, 2, 3, 4, 5]
        rel = {1: 2}
        assert ndcg_at_k(ids, rel, k=1) == 1.0


# ---------------------------------------------------------------------------
# Average Precision
# ---------------------------------------------------------------------------

class TestAveragePrecision:

    def test_perfect_ap(self):
        ids = [1, 2, 3]
        rel = {1: 1, 2: 1, 3: 1}
        assert abs(average_precision(ids, rel) - 1.0) < 1e-9

    def test_zero_ap(self):
        ids = [4, 5, 6]
        rel = {1: 1, 2: 1}
        assert average_precision(ids, rel) == 0.0

    def test_ap_rewards_early_hits(self):
        rel  = {1: 1, 2: 1, 3: 1}
        good = [1, 2, 3, 4, 5]  # all hits first
        bad  = [4, 5, 1, 2, 3]  # misses then hits
        assert average_precision(good, rel) > average_precision(bad, rel)

    def test_no_relevant(self):
        ids = [1, 2, 3]
        assert average_precision(ids, {}) == 0.0


# ---------------------------------------------------------------------------
# System vs Baseline
# ---------------------------------------------------------------------------

class TestSystemVsBaseline:

    def test_system_beats_random_ndcg(self, recommender):
        """
        The TF-IDF recommender must achieve higher mean NDCG@5 than
        a random baseline over all test profiles.
        """
        import random
        random.seed(42)

        hack_ids = recommender.hackathons["hackathon_id"].tolist()
        sys_df   = evaluate_recommender(recommender, GROUND_TRUTH, [5])
        rand_df  = random_baseline(hack_ids, GROUND_TRUTH, [5], n_trials=100)

        sys_ndcg  = sys_df[ sys_df["k"] == 5]["ndcg_at_k"].mean()
        rand_ndcg = rand_df[rand_df["k"] == 5]["ndcg_at_k"].mean()

        assert sys_ndcg > rand_ndcg, (
            f"System NDCG@5 ({sys_ndcg:.4f}) should exceed "
            f"random baseline ({rand_ndcg:.4f})"
        )

    def test_system_beats_random_precision(self, recommender):
        import random
        random.seed(42)
        hack_ids = recommender.hackathons["hackathon_id"].tolist()
        sys_df   = evaluate_recommender(recommender, GROUND_TRUTH, [5])
        rand_df  = random_baseline(hack_ids, GROUND_TRUTH, [5], n_trials=100)

        sys_prec  = sys_df[ sys_df["k"] == 5]["precision_at_k"].mean()
        rand_prec = rand_df[rand_df["k"] == 5]["precision_at_k"].mean()
        assert sys_prec > rand_prec

    def test_evaluate_recommender_returns_dataframe(self, recommender):
        df = evaluate_recommender(recommender, GROUND_TRUTH[:2], [3, 5])
        assert isinstance(df, pd.DataFrame)
        assert "precision_at_k" in df.columns
        assert "recall_at_k"    in df.columns
        assert "ndcg_at_k"      in df.columns

    def test_evaluate_all_profiles(self, recommender):
        df = evaluate_recommender(recommender, GROUND_TRUTH, [5])
        assert len(df) == len(GROUND_TRUTH)   # one row per profile per K

    def test_all_metrics_in_range(self, recommender):
        df = evaluate_recommender(recommender, GROUND_TRUTH, [3, 5, 10])
        for col in ["precision_at_k", "recall_at_k", "ndcg_at_k"]:
            assert df[col].between(0, 1).all(), f"{col} out of [0,1] range"


import pandas as pd  # needed for isinstance check in test_evaluate_recommender_returns_dataframe
