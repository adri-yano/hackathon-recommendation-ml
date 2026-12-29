"""
test_evaluation.py
==================
Unit tests for src/evaluation.py

Tests cover:
- Metric correctness (Precision@K, Recall@K, NDCG@K, AP)
- Judged-subset behaviour (unjudged items excluded from metrics)
- Boundary conditions (empty relevance, all-zero, all-relevant)
- Metric ordering invariants (better ranking -> better score)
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
    filter_to_judged,
    GROUND_TRUTH,
)


class TestFilterToJudged:

    def test_removes_unjudged(self):
        ids = [1, 2, 99, 3, 100]
        rel = {1: 2, 2: 1, 3: 1}
        assert filter_to_judged(ids, rel) == [1, 2, 3]

    def test_preserves_order(self):
        ids = [3, 1, 2]
        rel = {1: 1, 2: 1, 3: 2}
        assert filter_to_judged(ids, rel) == [3, 1, 2]

    def test_empty_relevance(self):
        assert filter_to_judged([1, 2, 3], {}) == []

    def test_all_judged(self):
        ids = [1, 2, 3]
        rel = {1: 2, 2: 1, 3: 0}
        assert filter_to_judged(ids, rel) == [1, 2, 3]

    def test_none_judged(self):
        ids = [4, 5, 6]
        rel = {1: 1, 2: 1}
        assert filter_to_judged(ids, rel) == []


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
        rel = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0}
        result = precision_at_k(ids, rel, k=4)
        assert abs(result - 2/4) < 1e-9

    def test_k_one(self):
        ids = [1, 2, 3]
        rel = {1: 2}
        assert precision_at_k(ids, rel, k=1) == 1.0

    def test_k_zero(self):
        assert precision_at_k([1, 2], {1: 1}, k=0) == 0.0

    def test_k_larger_than_judged(self):
        ids = [1, 2, 99, 100]
        rel = {1: 1, 2: 0}
        result = precision_at_k(ids, rel, k=5)
        assert 0.0 <= result <= 1.0

    def test_binary_relevance(self):
        ids = [1, 2, 3]
        rel = {1: 2, 2: 1, 3: 0}
        assert precision_at_k(ids, rel, k=3) == 2/3

    def test_empty_relevance(self):
        ids = [1, 2, 3]
        assert precision_at_k(ids, {}, k=3) == 0.0

    def test_unjudged_excluded(self):
        ids = [99, 1, 2]
        rel = {1: 1, 2: 1}
        result = precision_at_k(ids, rel, k=2)
        assert result == 1.0

    def test_unjudged_not_false_positive(self):
        ids = [99, 100, 1]
        rel = {1: 2}
        result = precision_at_k(ids, rel, k=1)
        assert result == 1.0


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
        rel = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0}
        assert abs(recall_at_k(ids, rel, k=5) - 1/3) < 1e-9

    def test_no_relevant_items(self):
        ids = [1, 2, 3]
        assert recall_at_k(ids, {}, k=3) == 0.0

    def test_recall_increases_with_k(self):
        ids = [1, 4, 2, 5, 3]
        rel = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0}
        r3 = recall_at_k(ids, rel, k=3)
        r5 = recall_at_k(ids, rel, k=5)
        assert r5 >= r3

    def test_unjudged_excluded(self):
        ids = [99, 1, 100, 2]
        rel = {1: 1, 2: 1}
        result = recall_at_k(ids, rel, k=2)
        assert result == 1.0


class TestNDCGAtK:

    def test_perfect_ndcg(self):
        ids = [1, 2]
        rel = {1: 2, 2: 1}
        assert abs(ndcg_at_k(ids, rel, k=2) - 1.0) < 1e-9

    def test_zero_ndcg(self):
        ids = [5, 6, 7]
        rel = {1: 2, 2: 1, 5: 0, 6: 0, 7: 0}
        assert ndcg_at_k(ids, rel, k=3) == 0.0

    def test_ndcg_in_range(self):
        ids = [2, 1, 3]
        rel = {1: 2, 2: 1, 3: 0}
        score = ndcg_at_k(ids, rel, k=3)
        assert 0.0 <= score <= 1.0

    def test_better_ranking_higher_ndcg(self):
        rel    = {1: 2, 2: 1, 3: 0}
        good   = [1, 2, 3]
        bad    = [2, 1, 3]
        assert ndcg_at_k(good, rel, k=3) > ndcg_at_k(bad, rel, k=3)

    def test_no_relevant_in_judged_top_k(self):
        ids = [5, 6, 1, 2]
        rel = {1: 2, 2: 1, 5: 0, 6: 0}
        assert ndcg_at_k(ids, rel, k=2) == 0.0

    def test_empty_relevance(self):
        ids = [1, 2, 3]
        assert ndcg_at_k(ids, {}, k=3) == 0.0

    def test_dcg_at_k_manual(self):
        ids = [1, 2]
        rel = {1: 2, 2: 1}
        expected = 2 / np.log2(2) + 1 / np.log2(3)
        assert abs(dcg_at_k(ids, rel, k=2) - expected) < 1e-9

    def test_ideal_dcg_is_max(self):
        rel    = {1: 2, 2: 1}
        ids    = [1, 2]
        dcg    = dcg_at_k(ids, rel, k=2)
        idcg   = ideal_dcg_at_k(rel, k=2)
        assert abs(dcg - idcg) < 1e-9

    def test_ndcg_k1_vs_k5(self):
        ids = [1, 2, 3, 4, 5]
        rel = {1: 2, 2: 0, 3: 0, 4: 0, 5: 0}
        assert ndcg_at_k(ids, rel, k=1) == 1.0

    def test_unjudged_excluded_from_ndcg(self):
        ids = [99, 1, 2]
        rel = {1: 2, 2: 1}
        result = ndcg_at_k(ids, rel, k=2)
        assert abs(result - 1.0) < 1e-9

    def test_empty_judged_list_returns_zero(self):
        ids = [99, 100, 101]
        rel = {1: 2, 2: 1}
        assert ndcg_at_k(ids, rel, k=3) == 0.0


class TestAveragePrecision:

    def test_perfect_ap(self):
        ids = [1, 2, 3]
        rel = {1: 1, 2: 1, 3: 1}
        assert abs(average_precision(ids, rel) - 1.0) < 1e-9

    def test_zero_ap(self):
        ids = [4, 5, 6]
        rel = {1: 1, 2: 1, 4: 0, 5: 0, 6: 0}
        assert average_precision(ids, rel) == 0.0

    def test_ap_rewards_early_hits(self):
        rel  = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0}
        good = [1, 2, 3, 4, 5]
        bad  = [4, 5, 1, 2, 3]
        assert average_precision(good, rel) > average_precision(bad, rel)

    def test_no_relevant(self):
        ids = [1, 2, 3]
        assert average_precision(ids, {}) == 0.0

    def test_unjudged_excluded_from_ap(self):
        ids = [99, 1, 100, 2]
        rel = {1: 1, 2: 1}
        result = average_precision(ids, rel)
        assert abs(result - 1.0) < 1e-9


class TestSystemVsBaseline:

    def test_system_beats_random_ndcg(self, recommender):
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
        assert len(df) == len(GROUND_TRUTH)

    def test_all_metrics_in_range(self, recommender):
        df = evaluate_recommender(recommender, GROUND_TRUTH, [3, 5, 10])
        for col in ["precision_at_k", "recall_at_k", "ndcg_at_k"]:
            assert df[col].between(0, 1).all(), f"{col} out of [0,1] range"


import pandas as pd


class TestRetrievableJudgmentsAndSnapshot:

    def test_excluded_judged_ids_reported_per_profile(self, recommender):
        entry = next(e for e in GROUND_TRUTH if e["profile_id"] == "TP6")
        df = evaluate_recommender(recommender, [entry], [5])
        assert "excluded_judged_ids" in df.columns
        active = set(recommender.hackathons["hackathon_id"].tolist())
        expected_excluded = sorted(
            hid for hid in entry["relevance"] if hid not in active
        )
        assert df.iloc[0]["excluded_judged_ids"] == expected_excluded
        assert expected_excluded, (
            "Fixture catalogue should contain at least one expired judged ID"
        )

    def test_expired_judged_id_leaves_recall_denominator(self, recommender):
        entry = next(e for e in GROUND_TRUTH if e["profile_id"] == "TP6")
        active = set(recommender.hackathons["hackathon_id"].tolist())
        rel = {k: v for k, v in entry["relevance"].items() if k in active}
        expired_relevant = [
            hid for hid, v in entry["relevance"].items()
            if hid not in active and v > 0
        ]
        assert expired_relevant, "TP6 must own at least one expired relevant ID"

        ranked = recommender.get_similarity_scores(
            entry["profile"]
        )["hackathon_id"].tolist()
        df = evaluate_recommender(recommender, [entry], [5])
        assert df.iloc[0]["recall_at_k"] == recall_at_k(ranked, rel, 5)

    def test_random_baseline_uses_retrievable_pool_only(self, recommender):
        import random as _random
        _random.seed(42)
        entry = next(e for e in GROUND_TRUTH if e["profile_id"] == "TP6")
        active_ids = recommender.hackathons["hackathon_id"].tolist()
        rb = random_baseline(active_ids, [entry], [5], n_trials=20)
        mean_recall = rb[rb["k"] == 5]["recall_at_k"].mean()
        rel_active = sum(
            1 for hid, v in entry["relevance"].items()
            if hid in set(active_ids) and v > 0
        )
        rel_expired = sum(
            1 for hid, v in entry["relevance"].items()
            if hid not in set(active_ids) and v > 0
        )
        assert rel_active >= 1 and rel_expired >= 1
        assert mean_recall < 1.0, (
            "With one relevant judged event unretrievable, no permutation of "
            "the retrievable pool can achieve perfect recall"
        )

    def test_reference_date_resolution_order(self, monkeypatch):
        from src.evaluation import (
            get_evaluation_reference_date,
            DEFAULT_EVAL_REFERENCE_DATE,
            _build_eval_recommender,
        )
        assert get_evaluation_reference_date() == DEFAULT_EVAL_REFERENCE_DATE
        monkeypatch.setenv("EVAL_REFERENCE_DATE", "2099-01-01")
        assert get_evaluation_reference_date() == "2099-01-01"

    def test_snapshot_builder_respects_reference_date(self):
        from src.evaluation import _build_eval_recommender
        from src.preprocessing import load_hackathons, filter_active_hackathons
        hacks = load_hackathons()

        past = _build_eval_recommender(reference_date="2000-01-01")
        assert len(past.hackathons) == len(filter_active_hackathons(hacks, "2000-01-01"))

        with pytest.raises(ValueError, match="No active hackathons"):
            _build_eval_recommender(reference_date="2099-01-01")
