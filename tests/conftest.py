"""
conftest.py
===========
Shared pytest fixtures used across all test modules.

Fixtures defined here are automatically available to every test file
without needing an explicit import.
"""

import os
import sys
import pytest
import pandas as pd
from datetime import datetime, timedelta

# Make sure the project root is on the Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import load_developers, load_hackathons, filter_active_hackathons
from src.recommender   import build_recommender, HackathonRecommender


# ---------------------------------------------------------------------------
# Data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def developers():
    """Full developer DataFrame loaded once per test session."""
    return load_developers()


@pytest.fixture(scope="session")
def hackathons():
    """Full hackathon DataFrame (including expired) loaded once per session."""
    return load_hackathons()


@pytest.fixture(scope="session")
def active_hackathons(hackathons):
    """Active-only hackathon DataFrame."""
    return filter_active_hackathons(hackathons)


# ---------------------------------------------------------------------------
# Recommender fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def recommender(hackathons):
    """
    A fitted HackathonRecommender built once and shared across all tests.
    Session scope avoids rebuilding the TF-IDF matrix for every test.
    """
    rec = HackathonRecommender(hackathons)
    rec.fit()
    return rec


# ---------------------------------------------------------------------------
# Profile fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def ml_profile():
    return {
        "technical_skills":       "Python, Machine Learning, Data Analysis, SQL",
        "interests":               "Artificial Intelligence, HealthTech, Social Impact",
        "experience_level":        "Intermediate",
        "preferred_technologies":  "TensorFlow, Scikit-learn, Pandas",
        "preferred_categories":    "AI/ML, HealthTech, Social Impact",
    }


@pytest.fixture
def web_profile():
    return {
        "technical_skills":       "JavaScript, React, Node.js, CSS, SQL, REST API",
        "interests":               "Web Development, FinTech, E-Commerce",
        "experience_level":        "Advanced",
        "preferred_technologies":  "React, Node.js, PostgreSQL, Express.js",
        "preferred_categories":    "Web Development, FinTech",
    }


@pytest.fixture
def blockchain_profile():
    return {
        "technical_skills":       "Solidity, JavaScript, Web3.js, Smart Contracts, Ethereum",
        "interests":               "Blockchain, FinTech",
        "experience_level":        "Advanced",
        "preferred_technologies":  "Ethereum, Hardhat, Web3.js",
        "preferred_categories":    "Blockchain",
    }


@pytest.fixture
def devops_profile():
    return {
        "technical_skills":       "Docker, Kubernetes, AWS, CI/CD, Linux, Terraform, Python",
        "interests":               "Cloud Computing, Cybersecurity, Open Source",
        "experience_level":        "Expert",
        "preferred_technologies":  "AWS, Docker, Kubernetes, Terraform",
        "preferred_categories":    "Cloud Computing, Cybersecurity",
    }


@pytest.fixture
def empty_profile():
    return {}


@pytest.fixture
def unknown_skills_profile():
    return {
        "technical_skills":  "QuantumFizzBuzz, HoloScript3000",
        "experience_level":  "Intermediate",
    }


@pytest.fixture
def minimal_profile():
    """Profile with only experience level — no text features."""
    return {"experience_level": "Beginner"}


# ---------------------------------------------------------------------------
# Small synthetic DataFrames for unit tests (independent of CSV files)
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_hackathons_df():
    """
    Minimal hackathon DataFrame with 4 rows for unit testing.
    Two are active, two are expired.
    """
    today   = datetime.now()
    future  = (today + timedelta(days=90)).strftime("%Y-%m-%d")
    past    = (today - timedelta(days=30)).strftime("%Y-%m-%d")

    return pd.DataFrame([
        {
            "hackathon_id":    1,
            "title":           "AI Health Hackathon",
            "description":     "Build AI solutions for healthcare using Python and TensorFlow.",
            "required_skills": "Python, Machine Learning, Data Analysis",
            "categories":      "AI/ML, HealthTech",
            "technologies":    "TensorFlow, Pandas, Scikit-learn",
            "difficulty_level":"Intermediate",
            "eligibility":     "Open to All",
            "location":        "Addis Ababa, Ethiopia",
            "deadline":        future,
        },
        {
            "hackathon_id":    2,
            "title":           "Web Dev Sprint",
            "description":     "Full-stack web development hackathon using React and Node.js.",
            "required_skills": "JavaScript, React, Node.js, CSS",
            "categories":      "Web Development",
            "technologies":    "React, Node.js, PostgreSQL",
            "difficulty_level":"Intermediate",
            "eligibility":     "Open to All",
            "location":        "Online (Global)",
            "deadline":        future,
        },
        {
            "hackathon_id":    3,
            "title":           "Blockchain Summit (EXPIRED)",
            "description":     "Blockchain hackathon that has already passed its deadline.",
            "required_skills": "Solidity, JavaScript, Web3.js",
            "categories":      "Blockchain",
            "technologies":    "Ethereum, Solidity",
            "difficulty_level":"Advanced",
            "eligibility":     "All Developers",
            "location":        "Online (Global)",
            "deadline":        past,
        },
        {
            "hackathon_id":    4,
            "title":           "Cloud DevOps Pro",
            "description":     "Professional-level cloud and DevOps challenge.",
            "required_skills": "Docker, Kubernetes, AWS, CI/CD",
            "categories":      "Cloud Computing",
            "technologies":    "Docker, Kubernetes, AWS, Terraform",
            "difficulty_level":"Professional",
            "eligibility":     "Professional Developers",
            "location":        "Online (Global)",
            "deadline":        future,
        },
    ])
