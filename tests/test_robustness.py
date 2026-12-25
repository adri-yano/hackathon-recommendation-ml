"""
test_robustness.py
==================
Tests for validation, edge-case handling, and robustness of the
recommender and preprocessing modules.
"""

import os
import sys
import pytest
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.recommender   import HackathonRecommender, build_recommender, DEFAULT_CONFIG
from src.preprocessing import load_hackathons


@pytest.fixture
def fresh_recommender():
    hacks = load_hackathons()
    rec   = HackathonRecommender(hacks)
    rec.fit()
    return rec


class TestWhitespaceProfile:

    def test_whitespace_only_skills_returns_results(self, fresh_recommender):
        profile = {
            "technical_skills":       "   ",
            "interests":               "   ",
            "experience_level":        "Intermediate",
            "preferred_technologies":  "   ",
            "preferred_categories":    "   ",
        }
        results = fresh_recommender.recommend(profile, top_k=5)
        assert len(results) > 0

    def test_whitespace_profile_scores_in_range(self, fresh_recommender):
        profile = {
            "technical_skills": "   ",
            "experience_level": "Advanced",
        }
        results = fresh_recommender.recommend(profile, top_k=5)
        for r in results:
            assert 0.0 <= r["combined_score"] <= 1.0

    def test_tabs_and_newlines_no_crash(self, fresh_recommender):
        profile = {
            "technical_skills": "\t\n ",
            "experience_level": "Beginner",
        }
        results = fresh_recommender.recommend(profile, top_k=3)
        assert isinstance(results, list)


class TestWeightValidation:

    def test_weights_not_summing_to_one_raises(self, fresh_recommender):
        with pytest.raises(ValueError, match="sum to 1.0"):
            fresh_recommender.update_config({
                "text_weight": 0.6,
                "experience_weight": 0.6,
            })

    def test_weights_zero_sum_raises(self, fresh_recommender):
        with pytest.raises(ValueError, match="sum to 1.0"):
            fresh_recommender.update_config({
                "text_weight": 0.0,
                "experience_weight": 0.0,
            })

    def test_valid_weights_accepted(self, fresh_recommender):
        fresh_recommender.update_config({
            "text_weight": 0.9,
            "experience_weight": 0.1,
        })
        assert abs(fresh_recommender.config["text_weight"] - 0.9) < 1e-9

    def test_negative_field_weight_raises(self, fresh_recommender):
        with pytest.raises(ValueError, match="field_weights"):
            fresh_recommender.update_config({
                "field_weights": {
                    "skills": -1,
                    "interests": 3,
                    "technologies": 2,
                    "categories": 1,
                },
            })

    def test_zero_field_weight_accepted(self, fresh_recommender):
        fresh_recommender.update_config({
            "field_weights": {
                "skills": 4,
                "interests": 0,
                "technologies": 2,
                "categories": 1,
            },
            "text_weight": 0.85,
            "experience_weight": 0.15,
        })
        assert fresh_recommender._is_fitted

    def test_exact_sum_accepted(self, fresh_recommender):
        fresh_recommender.update_config({
            "text_weight": 0.7,
            "experience_weight": 0.3,
        })
        assert abs(
            fresh_recommender.config["text_weight"] +
            fresh_recommender.config["experience_weight"] - 1.0
        ) < 1e-6


class TestFitColumnValidation:

    def test_missing_columns_raises_on_fit(self):
        bad_df = pd.DataFrame([{
            "hackathon_id": 1,
            "title": "Test",
        }])
        rec = HackathonRecommender(bad_df)
        with pytest.raises(ValueError, match="missing required columns"):
            rec.fit()

    def test_empty_dataframe_after_filtering_raises(self):
        import pandas as pd
        hacks = load_hackathons()
        rec = HackathonRecommender(hacks)
        with pytest.raises(ValueError, match="No active hackathons"):
            rec.fit(reference_date="2099-01-01")


class TestIntegerSkills:

    def test_integer_skills_cast_to_string(self, fresh_recommender):
        profile = {"technical_skills": 12345, "experience_level": "Intermediate"}
        results = fresh_recommender.recommend(profile, top_k=3)
        assert isinstance(results, list)

    def test_none_field_no_crash(self, fresh_recommender):
        profile = {
            "technical_skills": None,
            "experience_level":  "Beginner",
        }
        results = fresh_recommender.recommend(profile, top_k=3)
        assert isinstance(results, list)
