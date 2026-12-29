"""
test_api_endpoints.py
=====================
FastAPI endpoint tests using FastAPI's built-in TestClient.

These tests do NOT require a running server — TestClient runs the app
in-process, making them fast and suitable for CI.

Tests cover:
- All 7 endpoints
- Input validation (422 responses)
- Error handling (404 responses)
- Response schema correctness
- Filtering and pagination
"""

import os
import sys
import pytest
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from fastapi.testclient import TestClient
from app.api import app
from src.preprocessing import load_hackathons, filter_active_hackathons


def expected_active_count() -> int:
    """CSV-derived active-event count for today — never a hardcoded literal."""
    return len(filter_active_hackathons(load_hackathons()))

# Single module-scoped client that triggers the full lifespan (startup).
# Using `with TestClient(app)` ensures __aenter__ fires, which runs the
# lifespan context manager and populates _state.
@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# GET /health

class TestHealthEndpoint:

    def test_status_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_recommender_ready(self, client):
        body = client.get("/health").json()
        assert body["recommender_ready"] is True

    def test_active_hackathons_count(self, client):
        body = client.get("/health").json()
        assert body["active_hackathons"] == expected_active_count()
        assert body["active_hackathons"] > 0
        assert body["active_hackathons"] < body["total_hackathons"]

    def test_total_developers(self, client):
        body = client.get("/health").json()
        assert body["total_developers"] == 80

    def test_version_field(self, client):
        body = client.get("/health").json()
        assert "version" in body

    def test_timestamp_field(self, client):
        body = client.get("/health").json()
        assert "timestamp" in body


# POST /recommendations

class TestRecommendationsEndpoint:

    ML_PAYLOAD = {
        "developer_profile": {
            "technical_skills":       "Python, Machine Learning, Data Analysis",
            "interests":               "Artificial Intelligence, HealthTech",
            "experience_level":        "Intermediate",
            "preferred_technologies":  "TensorFlow, Pandas",
            "preferred_categories":    "AI/ML, HealthTech",
        },
        "top_k": 5,
    }

    def test_status_200(self, client):
        r = client.post("/recommendations", json=self.ML_PAYLOAD)
        assert r.status_code == 200, r.text

    def test_response_status_success(self, client):
        body = client.post("/recommendations", json=self.ML_PAYLOAD).json()
        assert body["status"] == "success"

    def test_correct_number_returned(self, client):
        body = client.post("/recommendations", json=self.ML_PAYLOAD).json()
        assert len(body["recommendations"]) == 5

    def test_score_disclaimer_present(self, client):
        body = client.post("/recommendations", json=self.ML_PAYLOAD).json()
        assert "score_disclaimer" in body
        assert len(body["score_disclaimer"]) > 0

    def test_recommendations_sorted(self, client):
        body   = client.post("/recommendations", json=self.ML_PAYLOAD).json()
        scores = [r["combined_score"] for r in body["recommendations"]]
        assert scores == sorted(scores, reverse=True)

    def test_rank_field_sequential(self, client):
        body  = client.post("/recommendations", json=self.ML_PAYLOAD).json()
        ranks = [r["rank"] for r in body["recommendations"]]
        assert ranks == list(range(1, len(ranks) + 1))

    def test_matching_details_present(self, client):
        body   = client.post("/recommendations", json=self.ML_PAYLOAD).json()
        result = body["recommendations"][0]
        assert "matching_details" in result
        md = result["matching_details"]
        assert "matching_skills"        in md
        assert "matching_interests"     in md
        assert "matching_technologies"  in md
        assert "experience_match_label" in md
        assert "match_summary"          in md

    def test_scores_in_range(self, client):
        body = client.post("/recommendations", json=self.ML_PAYLOAD).json()
        for r in body["recommendations"]:
            assert 0 <= r["similarity_score"]           <= 1
            assert 0 <= r["experience_alignment_score"] <= 1
            assert 0 <= r["combined_score"]             <= 1

    def test_no_expired_hackathons(self, client):
        from datetime import datetime
        today = datetime.now().strftime("%Y-%m-%d")
        body  = client.post("/recommendations", json=self.ML_PAYLOAD).json()
        for r in body["recommendations"]:
            assert r["deadline"] >= today

    def test_empty_profile_no_crash(self, client):
        r = client.post("/recommendations", json={"developer_profile": {}})
        assert r.status_code == 200
        assert len(r.json()["recommendations"]) > 0

    def test_unknown_skills_no_crash(self, client):
        payload = {
            "developer_profile": {"technical_skills": "QuantumFizzBuzz"},
            "top_k": 3,
        }
        r = client.post("/recommendations", json=payload)
        assert r.status_code == 200

    def test_personalisation_ml_vs_blockchain(self, client):
        bc_payload = {
            "developer_profile": {
                "technical_skills":      "Solidity, Web3.js, Smart Contracts",
                "experience_level":      "Advanced",
                "interests":             "Blockchain",
                "preferred_technologies":"Ethereum, Hardhat",
                "preferred_categories":  "Blockchain",
            },
            "top_k": 1,
        }
        top_ml = client.post("/recommendations", json=self.ML_PAYLOAD).json()
        top_bc = client.post("/recommendations", json=bc_payload).json()
        title_ml = top_ml["recommendations"][0]["title"]
        title_bc = top_bc["recommendations"][0]["title"]
        assert title_ml != title_bc

    def test_config_overrides_accepted(self, client):
        payload = {**self.ML_PAYLOAD, "config_overrides": {
            "text_weight": 1.0, "experience_weight": 0.0,
        }}
        r = client.post("/recommendations", json=payload)
        assert r.status_code == 200

    # ── Input validation ────────────────────────────────────────────────────

    def test_invalid_experience_level_422(self, client):
        payload = {
            "developer_profile": {"experience_level": "Grandmaster"},
        }
        r = client.post("/recommendations", json=payload)
        assert r.status_code == 422

    def test_top_k_too_large_422(self, client):
        r = client.post("/recommendations", json={
            "developer_profile": {}, "top_k": 999,
        })
        assert r.status_code == 422

    def test_top_k_zero_422(self, client):
        r = client.post("/recommendations", json={
            "developer_profile": {}, "top_k": 0,
        })
        assert r.status_code == 422

    def test_case_insensitive_experience_level(self, client):
        """'intermediate' (lowercase) should be normalised to 'Intermediate'."""
        payload = {
            "developer_profile": {
                "technical_skills":  "Python",
                "experience_level":  "intermediate",
            },
        }
        r = client.post("/recommendations", json=payload)
        assert r.status_code == 200


# GET /hackathons

class TestHackathonsEndpoint:

    def test_all_hackathons_returned(self, client):
        body = client.get("/hackathons").json()
        assert body["count"] == 46

    def test_active_only_filter(self, client):
        all_body    = client.get("/hackathons").json()
        active_body = client.get("/hackathons?active_only=true").json()
        assert active_body["count"] == expected_active_count()
        assert active_body["count"] < all_body["count"]
        assert active_body["count"] == all_body["count"] - sum(
            1 for h in all_body["data"] if not h["is_active"]
        )

    def test_active_only_all_active(self, client):
        from datetime import datetime
        today = datetime.now().strftime("%Y-%m-%d")
        body  = client.get("/hackathons?active_only=true").json()
        for h in body["data"]:
            assert h["deadline"] >= today

    def test_difficulty_filter(self, client):
        body = client.get("/hackathons?difficulty=Advanced").json()
        assert all(h["difficulty_level"] == "Advanced" for h in body["data"])

    def test_difficulty_filter_case_insensitive(self, client):
        r = client.get("/hackathons?difficulty=advanced")
        assert r.status_code == 200

    def test_invalid_difficulty_422(self, client):
        r = client.get("/hackathons?difficulty=Godlike")
        assert r.status_code == 422

    def test_is_active_field_present(self, client):
        body = client.get("/hackathons").json()
        assert "is_active" in body["data"][0]

    def test_response_has_count(self, client):
        body = client.get("/hackathons").json()
        assert "count" in body
        assert body["count"] == len(body["data"])


# GET /hackathons/{id}

class TestHackathonByIdEndpoint:

    def test_valid_id_200(self, client):
        assert client.get("/hackathons/1").status_code == 200

    def test_correct_hackathon_returned(self, client):
        body = client.get("/hackathons/1").json()
        assert body["data"]["hackathon_id"] == 1

    def test_title_present(self, client):
        body = client.get("/hackathons/1").json()
        assert len(body["data"]["title"]) > 0

    def test_tfidf_terms_present(self, client):
        body  = client.get("/hackathons/1").json()
        terms = body["data"]["top_tfidf_terms"]
        assert isinstance(terms, list)
        assert len(terms) > 0

    def test_tfidf_terms_have_score(self, client):
        body  = client.get("/hackathons/1").json()
        terms = body["data"]["top_tfidf_terms"]
        for t in terms:
            assert "term"        in t
            assert "tfidf_score" in t
            assert t["tfidf_score"] > 0

    def test_404_for_unknown_id(self, client):
        assert client.get("/hackathons/9999").status_code == 404

    def test_is_active_field(self, client):
        body = client.get("/hackathons/1").json()
        assert "is_active" in body["data"]


# GET /developers

class TestDevelopersEndpoint:

    def test_default_returns_20(self, client):
        body = client.get("/developers").json()
        assert len(body["data"]) == 20

    def test_total_is_80(self, client):
        body = client.get("/developers").json()
        assert body["total"] == 80

    def test_pagination_limit(self, client):
        body = client.get("/developers?limit=5").json()
        assert len(body["data"]) == 5

    def test_pagination_offset(self, client):
        body = client.get("/developers?limit=5&offset=10").json()
        assert body["data"][0]["developer_id"] == 11

    def test_level_filter(self, client):
        body = client.get("/developers?experience_level=Expert").json()
        assert all(d["experience_level"] == "Expert" for d in body["data"])

    def test_level_filter_case_insensitive(self, client):
        r = client.get("/developers?experience_level=expert")
        assert r.status_code == 200

    def test_invalid_level_422(self, client):
        r = client.get("/developers?experience_level=Ninja")
        assert r.status_code == 422

    def test_required_fields(self, client):
        body = client.get("/developers?limit=1").json()
        d    = body["data"][0]
        for field in ["developer_id", "name", "experience_level", "technical_skills"]:
            assert field in d


# GET /developers/{id}

class TestDeveloperByIdEndpoint:

    def test_valid_id_200(self, client):
        assert client.get("/developers/1").status_code == 200

    def test_correct_developer_returned(self, client):
        body = client.get("/developers/1").json()
        assert body["developer"]["developer_id"] == 1

    def test_recommendations_present(self, client):
        body = client.get("/developers/1?top_k=5").json()
        assert len(body["recommendations"]) == 5

    def test_score_disclaimer_present(self, client):
        body = client.get("/developers/1").json()
        assert "score_disclaimer" in body

    def test_404_for_unknown_id(self, client):
        assert client.get("/developers/9999").status_code == 404


# GET /scores/{developer_id}

class TestScoresEndpoint:

    def test_valid_id_200(self, client):
        assert client.get("/scores/1").status_code == 200

    def test_all_active_hackathons_scored(self, client):
        body = client.get("/scores/1").json()
        assert len(body["scores"]) == expected_active_count()
        health_active = client.get("/health").json()["active_hackathons"]
        assert len(body["scores"]) == health_active

    def test_scores_sorted(self, client):
        body   = client.get("/scores/1").json()
        scores = [s["combined_score"] for s in body["scores"]]
        assert scores == sorted(scores, reverse=True)

    def test_disclaimer_present(self, client):
        body = client.get("/scores/1").json()
        assert "score_disclaimer" in body

    def test_404_for_unknown_id(self, client):
        assert client.get("/scores/9999").status_code == 404


# 404 for unknown routes

class TestUnknownRoutes:

    def test_unknown_path_404(self, client):
        assert client.get("/nonexistent").status_code == 404

    def test_wrong_method_405(self, client):
        r = client.get("/recommendations")
        assert r.status_code == 405


# POST /hackathons — adding new events through the API
# NOTE: these tests intentionally run last because they mutate the shared
# module-scoped recommender state (they add new catalogue events).

from datetime import datetime, timedelta

FUTURE_DEADLINE = (datetime.now() + timedelta(days=120)).strftime("%Y-%m-%d")

NEW_EVENT_PAYLOAD = {
    "hackathon_id":    990,
    "title":           "API-added Rust Systems Challenge",
    "description":     "A systems programming challenge for Rust and WebAssembly developers.",
    "required_skills": "Rust, WebAssembly, Systems Programming",
    "categories":      "Systems Programming, Open Source",
    "technologies":    "Rust, LLVM, WebAssembly",
    "difficulty_level":"Advanced",
    "eligibility":     "Open to All",
    "location":        "Online (Global)",
    "deadline":        FUTURE_DEADLINE,
}


class TestAddHackathonEndpoint:

    def test_add_new_event_returns_success(self, client):
        r = client.post("/hackathons", json=NEW_EVENT_PAYLOAD)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "success"
        assert body["hackathon_id"] == 990
        assert body["is_active"] is True

    def test_added_event_is_listed(self, client):
        body = client.get(f"/hackathons/{NEW_EVENT_PAYLOAD['hackathon_id']}").json()
        assert body["data"]["title"] == NEW_EVENT_PAYLOAD["title"]

    def test_added_event_appears_in_recommendations(self, client):
        payload = {
            "developer_profile": {
                "technical_skills":      "Rust, WebAssembly, Systems Programming",
                "experience_level":      "Advanced",
                "interests":             "Systems Programming",
                "preferred_technologies":"Rust, LLVM",
                "preferred_categories":  "Systems Programming",
            },
            "top_k": 20,
        }
        body = client.post("/recommendations", json=payload).json()
        ids = [rec["hackathon_id"] for rec in body["recommendations"]]
        assert NEW_EVENT_PAYLOAD["hackathon_id"] in ids

    def test_duplicate_id_returns_422(self, client):
        r = client.post("/hackathons", json=NEW_EVENT_PAYLOAD)
        assert r.status_code == 422
        body_text = str(r.json())
        assert "already exists" in body_text

    def test_invalid_difficulty_returns_422(self, client):
        bad = {**NEW_EVENT_PAYLOAD,
               "hackathon_id": 989, "difficulty_level": "Godlike"}
        r = client.post("/hackathons", json=bad)
        assert r.status_code == 422

    def test_invalid_deadline_returns_422(self, client):
        bad = {**NEW_EVENT_PAYLOAD,
               "hackathon_id": 988, "deadline": "17/06/2027"}
        r = client.post("/hackathons", json=bad)
        assert r.status_code == 422

    def test_missing_title_returns_422(self, client):
        bad = {k: v for k, v in NEW_EVENT_PAYLOAD.items() if k != "title"}
        bad["hackathon_id"] = 987
        r = client.post("/hackathons", json=bad)
        assert r.status_code == 422

    def test_nonpositive_id_returns_422(self, client):
        bad = {**NEW_EVENT_PAYLOAD, "hackathon_id": -5}
        r = client.post("/hackathons", json=bad)
        assert r.status_code == 422


class TestAddedHackathonTemporaryLifecycle:
    """
    Documents the deliberate temporary semantics of POST /hackathons:
    additions live only in the current API process's in-memory state and
    disappear once a fresh application instance is created.
    """

    def test_added_event_declares_itself_not_persisted(self, client):
        payload = {**NEW_EVENT_PAYLOAD, "hackathon_id": 991}
        body = client.post("/hackathons", json=payload).json()
        assert body["persisted"] is False
        assert "not persisted" in body["message"]
        assert "lost on restart" in body["message"]
        assert body["hackathon_id"] == 991

    def test_added_event_visible_within_current_process(self, client):
        r = client.get(f"/hackathons/{NEW_EVENT_PAYLOAD['hackathon_id']}")
        assert r.status_code == 200

    def test_added_event_recommendable_within_current_process(self, client):
        payload = {
            "developer_profile": {
                "technical_skills":      "Rust, WebAssembly",
                "experience_level":      "Advanced",
            },
            "top_k": 20,
        }
        ids = [
            rec["hackathon_id"]
            for rec in client.post("/recommendations", json=payload).json()["recommendations"]
        ]
        assert NEW_EVENT_PAYLOAD["hackathon_id"] in ids

    def test_added_event_absent_after_fresh_instance(self, client):
        with TestClient(app) as fresh:
            total = fresh.get("/hackathons").json()["count"]
            assert total == 46, (
                "A fresh application instance must reload exactly the CSV "
                "catalogue (46 synthetic events) — runtime additions must "
                "not persist"
            )
            r = fresh.get(f"/hackathons/{NEW_EVENT_PAYLOAD['hackathon_id']}")
            assert r.status_code == 404
            payload = {
                "developer_profile": {
                    "technical_skills":      "Rust, WebAssembly",
                    "experience_level":      "Advanced",
                },
                "top_k": 20,
            }
            ids = [
                rec["hackathon_id"]
                for rec in fresh.post("/recommendations", json=payload).json()["recommendations"]
            ]
            assert NEW_EVENT_PAYLOAD["hackathon_id"] not in ids
