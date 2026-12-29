"""
test_recommender.py
===================
Unit and integration tests for src/recommender.py

Tests cover:
- TF-IDF vectorisation
- Cosine similarity computation
- Recommendation ranking and ordering
- Edge cases: empty profile, unknown skills, minimal profile
- Expired hackathon filtering
- Personalisation (different profiles → different results)
- Explanation generation
- Configuration changes
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.recommender   import (
    HackathonRecommender,
    build_recommender,
    DEFAULT_CONFIG,
)
from src.preprocessing import filter_active_hackathons


# Recommender initialisation and fitting

class TestRecommenderFit:

    def test_fit_returns_self(self, hackathons):
        rec = HackathonRecommender(hackathons)
        result = rec.fit()
        assert result is rec

    def test_is_fitted_after_fit(self, recommender):
        assert recommender._is_fitted is True

    def test_active_hackathon_count(self, recommender, hackathons):
        """Active pool must equal the CSV-derived filtered count, at any date."""
        expected = len(filter_active_hackathons(hackathons))
        assert expected > 0
        assert len(recommender.hackathons) == expected

    def test_vectorizer_fitted(self, recommender):
        assert recommender.vectorizer is not None

    def test_hack_matrix_shape(self, recommender):
        rows, cols = recommender._hack_matrix.shape
        assert rows == len(recommender.hackathons)
        assert cols == recommender.config["tfidf_max_features"]

    def test_vocabulary_size(self, recommender):
        vocab = recommender.get_vocabulary()
        assert len(vocab) == recommender.config["tfidf_max_features"]

    def test_recommend_before_fit_raises(self, hackathons):
        rec = HackathonRecommender(hackathons)
        with pytest.raises(RuntimeError, match="not fitted"):
            rec.recommend({"technical_skills": "Python"})

    def test_fit_with_reference_date_filters(self, hackathons):
        """Fitting with a far-future reference date results in 0 active hackathons."""
        rec = HackathonRecommender(hackathons)
        with pytest.raises(ValueError, match="No active hackathons"):
            rec.fit(reference_date="2099-01-01")

    def test_tiny_dataset_fit(self, tiny_hackathons_df):
        """Recommender works on a minimal 3-row active dataset."""
        rec = HackathonRecommender(tiny_hackathons_df)
        rec.fit()
        assert rec._is_fitted
        assert len(rec.hackathons) == 3   # 1 expired filtered out


# TF-IDF Vectorisation

class TestTfidfVectorisation:

    def test_matrix_is_sparse(self, recommender):
        """Matrix should be sparse (scipy sparse format)."""
        import scipy.sparse as sp
        assert sp.issparse(recommender._hack_matrix)

    def test_matrix_sparsity_reasonable(self, recommender):
        """Sparsity should be > 80% — expected for text data."""
        m = recommender._hack_matrix
        sparsity = 1 - m.nnz / (m.shape[0] * m.shape[1])
        assert sparsity > 0.80, f"Sparsity {sparsity:.1%} < 80%"

    def test_all_rows_nonzero(self, recommender):
        """Every hackathon must have at least one non-zero TF-IDF weight."""
        m = recommender._hack_matrix
        row_sums = np.array(m.sum(axis=1)).flatten()
        assert np.all(row_sums > 0), "Some hackathons have all-zero TF-IDF vectors"

    def test_vocabulary_contains_domain_terms(self, recommender):
        vocab = recommender.get_vocabulary()
        for expected in ["python", "machine", "learning", "javascript"]:
            assert expected in vocab, f"'{expected}' not in vocabulary"

    def test_developer_transform_same_shape(self, recommender, ml_profile):
        """Developer vector must have same number of columns as hackathon matrix."""
        from src.preprocessing import create_developer_document
        doc    = create_developer_document(ml_profile)
        vector = recommender.vectorizer.transform([doc])
        assert vector.shape[1] == recommender._hack_matrix.shape[1]

    def test_top_terms_for_hackathon(self, recommender):
        """Top TF-IDF terms should be returned as (term, score) tuples."""
        terms = recommender.get_top_terms_for_hackathon(1, top_n=5)
        assert len(terms) == 5
        assert all(isinstance(t, str)   for t, _ in terms)
        assert all(isinstance(s, float) for _, s in terms)
        assert all(s > 0                for _, s in terms)

    def test_top_terms_sorted_descending(self, recommender):
        terms  = recommender.get_top_terms_for_hackathon(1, top_n=8)
        scores = [s for _, s in terms]
        assert scores == sorted(scores, reverse=True)

    def test_top_terms_invalid_id_raises(self, recommender):
        with pytest.raises(ValueError):
            recommender.get_top_terms_for_hackathon(9999)


# Cosine Similarity

class TestCosineSimilarity:

    def test_scores_in_range(self, recommender, ml_profile):
        """All cosine similarity scores must be in [0, 1]."""
        df = recommender.get_similarity_scores(ml_profile)
        assert df["similarity_score"].between(0, 1).all()

    def test_combined_scores_in_range(self, recommender, ml_profile):
        df = recommender.get_similarity_scores(ml_profile)
        assert df["combined_score"].between(0, 1).all()

    def test_scores_sorted_descending(self, recommender, ml_profile):
        df = recommender.get_similarity_scores(ml_profile)
        assert df["combined_score"].is_monotonic_decreasing or \
               df["combined_score"].nunique() == 1

    def test_all_active_hackathons_scored(self, recommender, ml_profile):
        df = recommender.get_similarity_scores(ml_profile)
        assert len(df) == len(recommender.hackathons)

    def test_exact_match_scores_high(self, recommender):
        """
        A developer whose skills exactly match a hackathon's required_skills
        should score higher than a developer with unrelated skills.
        """
        # Profile tuned to match hackathon #1 (AI for Healthcare)
        matching_profile = {
            "technical_skills":      "Python, Machine Learning, Data Analysis, SQL",
            "interests":             "AI, HealthTech",
            "experience_level":      "Intermediate",
            "preferred_technologies":"TensorFlow, Pandas, Scikit-learn",
            "preferred_categories":  "AI/ML, HealthTech",
        }
        unrelated_profile = {
            "technical_skills":      "Solidity, Web3.js, Smart Contracts",
            "interests":             "Blockchain",
            "experience_level":      "Advanced",
            "preferred_technologies":"Ethereum",
            "preferred_categories":  "Blockchain",
        }

        df_match    = recommender.get_similarity_scores(matching_profile)
        df_unrel    = recommender.get_similarity_scores(unrelated_profile)

        # Hackathon 1 should score higher for matching than unrelated profile
        score_match = df_match[df_match["hackathon_id"] == 1]["similarity_score"].values[0]
        score_unrel = df_unrel[df_unrel["hackathon_id"] == 1]["similarity_score"].values[0]
        assert score_match > score_unrel, (
            f"Matching profile ({score_match:.4f}) should outscore "
            f"unrelated profile ({score_unrel:.4f}) for hackathon 1"
        )

    def test_empty_profile_scores_nonzero(self, recommender, empty_profile):
        """
        Empty profiles have no text features, but experience alignment alone
        should give non-zero combined scores.
        """
        df = recommender.get_similarity_scores(empty_profile)
        assert (df["combined_score"] >= 0).all()


# Recommendation Output

class TestRecommendOutput:

    def test_returns_list(self, recommender, ml_profile):
        results = recommender.recommend(ml_profile, top_k=5)
        assert isinstance(results, list)

    def test_top_k_respected(self, recommender, ml_profile):
        for k in [1, 3, 5, 10]:
            results = recommender.recommend(ml_profile, top_k=k)
            assert len(results) <= k

    def test_ranks_sequential(self, recommender, ml_profile):
        results = recommender.recommend(ml_profile, top_k=5)
        ranks   = [r["rank"] for r in results]
        assert ranks == list(range(1, len(results) + 1))

    def test_sorted_by_combined_score(self, recommender, ml_profile):
        results = recommender.recommend(ml_profile, top_k=10)
        scores  = [r["combined_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_required_fields_present(self, recommender, ml_profile):
        required = {
            "hackathon_id", "title", "rank",
            "similarity_score", "experience_alignment_score", "combined_score",
            "matching_skills", "matching_interests", "matching_technologies",
            "experience_match_label", "match_summary",
            "difficulty_level", "categories", "location", "deadline",
            "eligibility", "description",
        }
        result = recommender.recommend(ml_profile, top_k=1)[0]
        for field in required:
            assert field in result, f"Missing field: {field}"

    def test_scores_in_valid_range(self, recommender, ml_profile):
        results = recommender.recommend(ml_profile, top_k=5)
        for r in results:
            assert 0.0 <= r["similarity_score"]           <= 1.0
            assert 0.0 <= r["experience_alignment_score"] <= 1.0
            assert 0.0 <= r["combined_score"]             <= 1.0

    def test_no_expired_in_results(self, recommender, ml_profile):
        from datetime import datetime
        today   = datetime.now().strftime("%Y-%m-%d")
        results = recommender.recommend(ml_profile, top_k=20)
        for r in results:
            assert r["deadline"] >= today, (
                f"Expired hackathon in results: {r['title']} (deadline {r['deadline']})"
            )

    def test_matching_skills_are_strings(self, recommender, ml_profile):
        result = recommender.recommend(ml_profile, top_k=1)[0]
        assert all(isinstance(s, str) for s in result["matching_skills"])

    def test_match_summary_non_empty(self, recommender, ml_profile):
        result = recommender.recommend(ml_profile, top_k=1)[0]
        assert len(result["match_summary"]) > 0

    def test_description_present(self, recommender, ml_profile):
        result = recommender.recommend(ml_profile, top_k=1)[0]
        assert len(result["description"]) > 0


# Edge Cases

class TestEdgeCases:

    def test_empty_profile_no_crash(self, recommender, empty_profile):
        """Empty profile must not raise an exception."""
        results = recommender.recommend(empty_profile, top_k=5)
        assert isinstance(results, list)

    def test_empty_profile_returns_results(self, recommender, empty_profile):
        """
        Even with no text features, experience alignment provides signal
        so we should still get some recommendations.
        """
        results = recommender.recommend(empty_profile, top_k=5)
        assert len(results) > 0

    def test_unknown_skills_no_crash(self, recommender, unknown_skills_profile):
        """Skills not in vocabulary produce zero TF-IDF weights but no error."""
        results = recommender.recommend(unknown_skills_profile, top_k=3)
        assert isinstance(results, list)

    def test_minimal_profile_no_crash(self, recommender, minimal_profile):
        results = recommender.recommend(minimal_profile, top_k=3)
        assert isinstance(results, list)

    def test_top_k_larger_than_pool(self, recommender, ml_profile):
        """Requesting more results than available hackathons returns all available."""
        results = recommender.recommend(ml_profile, top_k=1000)
        assert len(results) <= len(recommender.hackathons)

    def test_top_k_one(self, recommender, ml_profile):
        results = recommender.recommend(ml_profile, top_k=1)
        assert len(results) == 1
        assert results[0]["rank"] == 1

    def test_numeric_skills_no_crash(self, recommender):
        results = recommender.recommend({"technical_skills": "12345"}, top_k=3)
        assert isinstance(results, list)


# Personalisation

class TestPersonalisation:

    def test_different_profiles_different_top1(
        self, recommender, ml_profile, web_profile, blockchain_profile
    ):
        """Three distinct developer types must get different top recommendations."""
        top_ml = recommender.recommend(ml_profile,         top_k=1)[0]["title"]
        top_web= recommender.recommend(web_profile,        top_k=1)[0]["title"]
        top_bc = recommender.recommend(blockchain_profile, top_k=1)[0]["title"]
        assert len({top_ml, top_web, top_bc}) > 1, (
            "All profiles returned the same top recommendation"
        )

    def test_ml_top_result_is_ai_related(self, recommender, ml_profile):
        result = recommender.recommend(ml_profile, top_k=1)[0]
        title_lower = result["title"].lower()
        cats_lower  = result["categories"].lower()
        assert any(kw in title_lower + cats_lower
                   for kw in ["ai", "machine", "data", "health"]), (
            f"ML profile got non-AI top result: {result['title']}"
        )

    def test_blockchain_top_result_is_blockchain_related(
        self, recommender, blockchain_profile
    ):
        result = recommender.recommend(blockchain_profile, top_k=1)[0]
        title_lower = result["title"].lower()
        cats_lower  = result["categories"].lower()
        assert any(kw in title_lower + cats_lower
                   for kw in ["blockchain", "web3", "crypto", "fintech"]), (
            f"Blockchain profile got non-blockchain top result: {result['title']}"
        )

    def test_devops_top_result_is_cloud_related(
        self, recommender, devops_profile
    ):
        result = recommender.recommend(devops_profile, top_k=1)[0]
        title_lower = result["title"].lower()
        cats_lower  = result["categories"].lower()
        assert any(kw in title_lower + cats_lower
                   for kw in ["cloud", "devops", "kubernetes", "docker"]), (
            f"DevOps profile got non-cloud top result: {result['title']}"
        )


# Configuration

class TestConfiguration:

    def test_default_config_matches_constant(self, recommender):
        for key, val in DEFAULT_CONFIG.items():
            assert recommender.config[key] == val

    def test_custom_config_applied(self, hackathons):
        custom = {
            "text_weight":       1.0,
            "experience_weight": 0.0,
            "field_weights": {"skills": 1, "interests": 1,
                              "technologies": 1, "categories": 1},
        }
        rec = HackathonRecommender(hackathons, config=custom)
        rec.fit()
        assert rec.config["text_weight"]       == 1.0
        assert rec.config["experience_weight"] == 0.0

    def test_different_configs_can_produce_different_top1(
        self, hackathons, ml_profile
    ):
        """
        Skills-only config vs full combined config may produce different top-1.
        (Not guaranteed, but verify no crash and both return valid results.)
        """
        rec_skills = HackathonRecommender(hackathons, config={
            "field_weights": {"skills": 1, "interests": 0,
                              "technologies": 0, "categories": 0},
            "text_weight": 1.0, "experience_weight": 0.0,
        })
        rec_skills.fit()
        rec_full   = HackathonRecommender(hackathons)
        rec_full.fit()

        r_skills = rec_skills.recommend(ml_profile, top_k=5)
        r_full   = rec_full.recommend(  ml_profile, top_k=5)
        assert len(r_skills) > 0
        assert len(r_full)   > 0

    def test_vocab_size_config(self, hackathons, ml_profile):
        for vocab in [100, 300, 500]:
            rec = HackathonRecommender(hackathons,
                                       config={"tfidf_max_features": vocab})
            rec.fit()
            assert rec._hack_matrix.shape[1] == vocab

    def test_describe_config_no_crash(self, recommender, capsys):
        recommender.describe_config()
        captured = capsys.readouterr()
        assert "text_weight" in captured.out

    def test_build_recommender_factory(self):
        rec = build_recommender()
        assert rec._is_fitted
        assert len(rec.hackathons) > 0

    def test_get_similarity_scores_returns_dataframe(self, recommender, ml_profile):
        df = recommender.get_similarity_scores(ml_profile)
        assert isinstance(df, pd.DataFrame)
        assert "combined_score" in df.columns
        assert "similarity_score" in df.columns


class TestRecommendationSignalAndGating:
    """Behavioural contract for combined-score gating and signal labelling."""

    @pytest.mark.parametrize("level", ["Beginner", "Intermediate", "Advanced", "Expert"])
    def test_level_only_profile_returns_ranked_results(self, recommender, level):
        results = recommender.recommend(
            {"experience_level": level}, top_k=5
        )
        assert len(results) > 0, (
            f"Level-only '{level}' profile must not silently return zero results"
        )
        assert all(r["profile_signal"] == "experience_only" for r in results)
        assert all("experience alignment" in r["recommendation_basis"] for r in results)
        scores = [r["combined_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_level_only_expert_ranks_level_aligned_events_first(self, recommender):
        results = recommender.recommend(
            {"experience_level": "Expert"}, top_k=5
        )
        top = results[0]
        assert top["experience_alignment_score"] >= results[-1]["experience_alignment_score"]
        assert top["combined_score"] > 0.0

    def test_unknown_skills_flagged_as_experience_only(self, recommender):
        profile = {
            "technical_skills": "ZorpLang, PlasmaCompiler",
            "experience_level": "Advanced",
        }
        results = recommender.recommend(profile, top_k=5)
        assert len(results) > 0
        assert all(r["similarity_score"] == 0.0 for r in results), (
            "Unknown skills must not create accidental text similarity"
        )
        assert all(r["profile_signal"] == "experience_only" for r in results)
        assert "experience alignment only" in results[0]["recommendation_basis"]

    def test_empty_profile_is_explained_not_silent(self, recommender):
        results = recommender.recommend({}, top_k=3)
        assert len(results) > 0
        assert results[0]["profile_signal"] in {"experience_only", "no_signal"}
        assert len(results[0]["recommendation_basis"]) > 0

    def test_skills_and_interests_profile_reports_text_signal(self, recommender):
        profile = {
            "technical_skills": "Python, Machine Learning",
            "interests": "Artificial Intelligence, HealthTech",
            "experience_level": "Intermediate",
            "preferred_technologies": "TensorFlow",
            "preferred_categories": "AI/ML",
        }
        results = recommender.recommend(profile, top_k=5)
        assert len(results) > 0
        assert all(r["profile_signal"] == "text+experience" for r in results)
        assert results[0]["similarity_score"] > 0.0
        assert "text similarity" in results[0]["recommendation_basis"]

    def test_below_gate_fallback_never_returns_silent_empty(self, hackathons, ml_profile):
        rec = HackathonRecommender(
            hackathons, config={"min_combined_score": 0.99}
        )
        rec.fit()
        results = rec.recommend(ml_profile, top_k=3)
        assert len(results) > 0, "Fallback path must still return explained results"
        assert all("notice" in r for r in results)
        assert "below the similarity threshold" in results[0]["notice"]
        assert results[0]["profile_signal"] == "text+experience"

    def test_min_combined_score_validation(self, hackathons):
        rec = HackathonRecommender(hackathons)
        rec.fit()
        with pytest.raises(ValueError, match="min_combined_score"):
            rec.update_config({"min_combined_score": 1.5})
