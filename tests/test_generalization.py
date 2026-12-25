"""
test_generalization.py
======================
Tests proving the recommender works for new developer profiles and
new hackathon events not present in the original datasets.
"""

import os
import sys
import pytest
import pandas as pd
from datetime import datetime, timedelta

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.recommender import HackathonRecommender, build_recommender
from src.preprocessing import load_hackathons


# Part A: New developer profiles

class TestNewDeveloperProfiles:

    def test_beginner_python_profile(self, recommender):
        profile = {
            "technical_skills":       "Python, HTML, CSS",
            "interests":               "Web Development, Social Impact",
            "experience_level":        "Beginner",
            "preferred_technologies":  "Django, Bootstrap",
            "preferred_categories":    "Web Development",
        }
        results = recommender.recommend(profile, top_k=5)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_beginner_python_scores_valid(self, recommender):
        profile = {
            "technical_skills":       "Python, HTML, CSS",
            "interests":               "Web Development",
            "experience_level":        "Beginner",
            "preferred_technologies":  "Django",
            "preferred_categories":    "Web Development",
        }
        results = recommender.recommend(profile, top_k=5)
        for r in results:
            assert 0.0 <= r["combined_score"] <= 1.0

    def test_intermediate_aiml_profile(self, recommender):
        profile = {
            "technical_skills":       "Python, TensorFlow, NumPy, Data Analysis",
            "interests":               "Artificial Intelligence, Computer Vision",
            "experience_level":        "Intermediate",
            "preferred_technologies":  "TensorFlow, Keras, OpenCV",
            "preferred_categories":    "AI/ML",
        }
        results = recommender.recommend(profile, top_k=5)
        assert len(results) > 0
        cats_lower = " ".join(r["categories"].lower() for r in results)
        titles_lower = " ".join(r["title"].lower() for r in results)
        assert any(kw in cats_lower + titles_lower for kw in ["ai", "machine", "data"])

    def test_advanced_cybersecurity_profile(self, recommender):
        profile = {
            "technical_skills":       "Penetration Testing, Ethical Hacking, Python, Linux, Wireshark",
            "interests":               "Cybersecurity, Open Source",
            "experience_level":        "Advanced",
            "preferred_technologies":  "Metasploit, Nmap, Burp Suite",
            "preferred_categories":    "Cybersecurity",
        }
        results = recommender.recommend(profile, top_k=5)
        assert len(results) > 0

    def test_unfamiliar_technologies_no_crash(self, recommender):
        profile = {
            "technical_skills":       "QuantumLang, HoloBridge, NeuralScript",
            "interests":               "Futuristic Computing",
            "experience_level":        "Intermediate",
            "preferred_technologies":  "QuantumVM, HoloOS",
            "preferred_categories":    "Experimental",
        }
        results = recommender.recommend(profile, top_k=3)
        assert isinstance(results, list)

    def test_unfamiliar_technologies_returns_results(self, recommender):
        profile = {
            "technical_skills":       "QuantumLang, HoloBridge",
            "experience_level":        "Advanced",
        }
        results = recommender.recommend(profile, top_k=5)
        assert len(results) > 0

    def test_new_profile_not_from_csv_scores(self, recommender):
        profile = {
            "technical_skills":       "Rust, WebAssembly, C++",
            "interests":               "Systems Programming, Open Source",
            "experience_level":        "Expert",
            "preferred_technologies":  "LLVM, Cargo",
            "preferred_categories":    "Systems, Open Source",
        }
        df = recommender.get_similarity_scores(profile)
        assert len(df) == len(recommender.hackathons)

    def test_all_new_profiles_return_different_top1(self, recommender):
        ml_profile = {
            "technical_skills":       "Python, TensorFlow, Machine Learning",
            "experience_level":        "Intermediate",
        }
        web_profile = {
            "technical_skills":       "JavaScript, React, Node.js",
            "experience_level":        "Advanced",
        }
        bc_profile = {
            "technical_skills":       "Solidity, Ethereum, Web3.js",
            "experience_level":        "Advanced",
        }
        t1 = recommender.recommend(ml_profile,  top_k=1)[0]["title"]
        t2 = recommender.recommend(web_profile, top_k=1)[0]["title"]
        t3 = recommender.recommend(bc_profile,  top_k=1)[0]["title"]
        assert len({t1, t2, t3}) > 1


# Part B: add_hackathon

FUTURE = (datetime.now() + timedelta(days=180)).strftime("%Y-%m-%d")
PAST   = (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d")

NEW_HACKATHON = {
    "hackathon_id":    999,
    "title":           "Test Rust Systems Hackathon",
    "description":     "A hackathon focused on Rust and WebAssembly systems programming.",
    "required_skills": "Rust, WebAssembly, C++, Systems Programming",
    "categories":      "Systems Programming, Open Source",
    "technologies":    "Rust, LLVM, WebAssembly",
    "difficulty_level":"Advanced",
    "eligibility":     "Open to All",
    "location":        "Online (Global)",
    "deadline":        FUTURE,
}


@pytest.fixture
def fresh_recommender():
    hacks = load_hackathons()
    rec   = HackathonRecommender(hacks)
    rec.fit()
    return rec


class TestAddHackathon:

    def test_new_hackathon_can_be_added(self, fresh_recommender):
        before = len(fresh_recommender._hackathons_raw)
        fresh_recommender.add_hackathon(NEW_HACKATHON)
        after  = len(fresh_recommender._hackathons_raw)
        assert after == before + 1

    def test_catalogue_size_increases(self, fresh_recommender):
        before_active = len(fresh_recommender.hackathons)
        fresh_recommender.add_hackathon(NEW_HACKATHON)
        after_active  = len(fresh_recommender.hackathons)
        assert after_active == before_active + 1

    def test_duplicate_id_raises(self, fresh_recommender):
        fresh_recommender.add_hackathon(NEW_HACKATHON)
        with pytest.raises(ValueError, match="already exists"):
            fresh_recommender.add_hackathon(NEW_HACKATHON)

    def test_missing_required_field_raises(self, fresh_recommender):
        incomplete = {k: v for k, v in NEW_HACKATHON.items() if k != "title"}
        with pytest.raises(ValueError, match="missing required field"):
            fresh_recommender.add_hackathon(incomplete)

    def test_invalid_difficulty_raises(self, fresh_recommender):
        bad = {**NEW_HACKATHON, "hackathon_id": 998, "difficulty_level": "Godlike"}
        with pytest.raises(ValueError, match="difficulty_level"):
            fresh_recommender.add_hackathon(bad)

    def test_invalid_deadline_format_raises(self, fresh_recommender):
        bad = {**NEW_HACKATHON, "hackathon_id": 997, "deadline": "17/06/2027"}
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            fresh_recommender.add_hackathon(bad)

    def test_negative_id_raises(self, fresh_recommender):
        bad = {**NEW_HACKATHON, "hackathon_id": -1}
        with pytest.raises(ValueError, match="positive integer"):
            fresh_recommender.add_hackathon(bad)

    def test_expired_new_hackathon_filtered(self, fresh_recommender):
        expired = {**NEW_HACKATHON, "hackathon_id": 996, "deadline": PAST}
        before_active = len(fresh_recommender.hackathons)
        fresh_recommender.add_hackathon(expired)
        after_active = len(fresh_recommender.hackathons)
        assert after_active == before_active

    def test_active_new_hackathon_appears_in_recommendations(self, fresh_recommender):
        fresh_recommender.add_hackathon(NEW_HACKATHON)
        rust_profile = {
            "technical_skills":       "Rust, WebAssembly, C++, Systems Programming",
            "interests":               "Systems Programming",
            "experience_level":        "Advanced",
            "preferred_technologies":  "Rust, LLVM",
            "preferred_categories":    "Systems Programming",
        }
        results = fresh_recommender.recommend(rust_profile, top_k=33)
        ids = [r["hackathon_id"] for r in results]
        assert 999 in ids

    def test_new_hackathon_unknown_vocab_no_crash(self, fresh_recommender):
        exotic = {**NEW_HACKATHON,
                  "hackathon_id": 995,
                  "required_skills": "ZephyrScript, PlasmaCoding",
                  "categories":      "ExoticTech",
                  "technologies":    "ZephyrVM, PlasmaOS"}
        fresh_recommender.add_hackathon(exotic)
        results = fresh_recommender.recommend(
            {"technical_skills": "Python"}, top_k=5
        )
        assert isinstance(results, list)

    def test_existing_hackathons_still_present(self, fresh_recommender):
        ids_before = set(fresh_recommender.hackathons["hackathon_id"].tolist())
        fresh_recommender.add_hackathon(NEW_HACKATHON)
        ids_after  = set(fresh_recommender.hackathons["hackathon_id"].tolist())
        assert ids_before.issubset(ids_after)

    def test_refit_method(self, fresh_recommender):
        fresh_recommender.refit()
        assert fresh_recommender._is_fitted

    def test_still_fitted_after_add(self, fresh_recommender):
        fresh_recommender.add_hackathon(NEW_HACKATHON)
        assert fresh_recommender._is_fitted
