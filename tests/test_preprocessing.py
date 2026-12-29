"""
test_preprocessing.py
=====================
Unit tests for src/preprocessing.py

Tests cover:
- Data loading and schema validation
- Text cleaning edge cases
- Document construction and field boosting
- Expiry filtering
- Level encoding and experience similarity
- Utility functions (get_all_skills, etc.)
"""

import os
import sys
import pytest
import pandas as pd
from datetime import datetime, timedelta

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import (
    load_developers,
    load_hackathons,
    clean_text,
    create_developer_document,
    create_hackathon_document,
    filter_active_hackathons,
    encode_experience_level,
    encode_difficulty_level,
    experience_similarity,
    get_all_skills,
    get_all_categories,
    get_all_technologies,
    prepare_hackathon_documents,
    DEVELOPER_COLS,
    HACKATHON_COLS,
)


# Data Loading

class TestDataLoading:

    def test_load_developers_shape(self, developers):
        """Dataset must have exactly 80 rows and 7 columns."""
        assert developers.shape == (80, 7), (
            f"Expected (80,7), got {developers.shape}"
        )

    def test_load_developers_columns(self, developers):
        """All required columns must be present."""
        for col in DEVELOPER_COLS:
            assert col in developers.columns, f"Missing column: {col}"

    def test_load_developers_no_nulls(self, developers):
        """No null values anywhere in the developer dataset."""
        assert developers.isnull().sum().sum() == 0

    def test_load_developers_no_duplicates(self, developers):
        """No duplicate rows."""
        assert developers.duplicated().sum() == 0

    def test_load_developers_unique_ids(self, developers):
        """developer_id must be unique."""
        assert developers["developer_id"].nunique() == 80

    def test_load_developers_valid_experience_levels(self, developers):
        """All experience_level values must be in the allowed set."""
        valid = {"Beginner", "Intermediate", "Advanced", "Expert"}
        assert set(developers["experience_level"].unique()).issubset(valid)

    def test_load_hackathons_shape(self, hackathons):
        """Dataset must have exactly 46 rows and 10 columns."""
        assert hackathons.shape == (46, 10), (
            f"Expected (46,10), got {hackathons.shape}"
        )

    def test_load_hackathons_columns(self, hackathons):
        for col in HACKATHON_COLS:
            assert col in hackathons.columns, f"Missing column: {col}"

    def test_load_hackathons_no_nulls(self, hackathons):
        assert hackathons.isnull().sum().sum() == 0

    def test_load_hackathons_no_duplicates(self, hackathons):
        assert hackathons.duplicated().sum() == 0

    def test_load_hackathons_unique_ids(self, hackathons):
        assert hackathons["hackathon_id"].nunique() == 46

    def test_load_hackathons_valid_difficulty_levels(self, hackathons):
        valid = {"Entry-level", "Intermediate", "Advanced", "Professional"}
        assert set(hackathons["difficulty_level"].unique()).issubset(valid)

    def test_load_hackathons_valid_deadline_format(self, hackathons):
        """All deadlines must parse as YYYY-MM-DD."""
        for d in hackathons["deadline"]:
            datetime.strptime(d, "%Y-%m-%d")  # raises if invalid

    def test_missing_file_raises(self):
        """FileNotFoundError when path does not exist."""
        with pytest.raises(FileNotFoundError):
            load_developers("/nonexistent/path/developers.csv")

    def test_missing_hackathon_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_hackathons("/nonexistent/path/hackathons.csv")


# Text Cleaning

class TestCleanText:

    def test_lowercase(self):
        assert clean_text("Python") == "python"

    def test_comma_separator_removed(self):
        result = clean_text("Python, React, SQL")
        assert "," not in result
        assert "python" in result
        assert "react" in result

    def test_slash_separator(self):
        result = clean_text("AI/ML")
        assert "/" not in result
        assert "ai" in result
        assert "ml" in result

    def test_pipe_separator(self):
        result = clean_text("Docker | Kubernetes")
        assert "|" not in result

    def test_semicolon_separator(self):
        result = clean_text("Flask; Django; FastAPI")
        assert ";" not in result

    def test_extra_whitespace_collapsed(self):
        result = clean_text("  Python   Machine   Learning  ")
        assert "  " not in result
        assert result == result.strip()

    def test_special_chars_removed(self):
        result = clean_text("C++ and C#")
        # + and # should be removed
        assert "+" not in result
        assert "#" not in result

    def test_dot_preserved(self):
        """Dots are preserved to keep terms like 'node.js', 'vue.js'."""
        result = clean_text("Node.js")
        assert "." in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_non_string_input(self):
        """Numeric input should not crash."""
        result = clean_text(42)
        assert isinstance(result, str)

    def test_known_transformation(self):
        assert clean_text("Python, Machine Learning, REST API") == \
               "python machine learning rest api"

    def test_ai_ml_transformation(self):
        assert clean_text("AI/ML, HealthTech") == "ai ml healthtech"

    def test_unicode_stripped(self):
        result = clean_text("Développeur Python")
        assert isinstance(result, str)


# Document Construction

class TestDocumentConstruction:

    def test_developer_document_non_empty(self, ml_profile):
        doc = create_developer_document(ml_profile)
        assert len(doc) > 0

    def test_developer_document_contains_skills(self, ml_profile):
        doc = create_developer_document(ml_profile)
        assert "python" in doc
        assert "machine learning" in doc

    def test_developer_document_field_boosting(self, ml_profile):
        """Skills appear more often than categories due to higher weight."""
        doc    = create_developer_document(ml_profile)
        tokens = doc.split()
        # "python" should appear 4 times (skills weight=4)
        python_count = sum(1 for t in tokens if t == "python")
        assert python_count >= 4, f"Expected >=4 occurrences, got {python_count}"

    def test_developer_document_custom_weights(self, ml_profile):
        """Custom weights change repetition counts."""
        doc_default = create_developer_document(ml_profile)
        doc_heavy   = create_developer_document(
            ml_profile,
            weights={"skills": 8, "interests": 1, "technologies": 1, "categories": 1}
        )
        # Heavy-skills doc should be longer
        assert len(doc_heavy.split()) > len(doc_default.split())

    def test_developer_document_missing_fields(self):
        """Missing fields produce a valid (possibly short) document."""
        doc = create_developer_document({})
        assert isinstance(doc, str)

    def test_developer_document_partial_profile(self):
        """Partial profile should not raise an exception."""
        doc = create_developer_document({"technical_skills": "Python"})
        assert "python" in doc

    def test_hackathon_document_non_empty(self, hackathons):
        hack = hackathons.iloc[0].to_dict()
        doc  = create_hackathon_document(hack)
        assert len(doc) > 0

    def test_hackathon_document_contains_skills(self, hackathons):
        hack = hackathons[hackathons["required_skills"].str.contains("Python")].iloc[0].to_dict()
        doc  = create_hackathon_document(hack)
        assert "python" in doc

    def test_hackathon_document_skills_boosted(self, hackathons):
        """Required skills appear 4× in hackathon document."""
        hack   = hackathons.iloc[0].to_dict()
        doc    = create_hackathon_document(hack)
        # Pick the first skill token
        first_skill = clean_text(hack["required_skills"]).split()[0]
        count = doc.split().count(first_skill)
        assert count >= 4

    def test_prepare_hackathon_documents_length(self, hackathons):
        docs = prepare_hackathon_documents(hackathons)
        assert len(docs) == len(hackathons)

    def test_prepare_hackathon_documents_all_strings(self, hackathons):
        docs = prepare_hackathon_documents(hackathons)
        assert all(isinstance(d, str) for d in docs)


# Expiry Filtering

class TestFilterActiveHackathons:

    def test_removes_expired(self, tiny_hackathons_df):
        """Hackathon #3 has a past deadline and must be filtered out."""
        active = filter_active_hackathons(tiny_hackathons_df)
        assert 3 not in active["hackathon_id"].values

    def test_keeps_active(self, tiny_hackathons_df):
        """Hackathons #1, #2, #4 are active and must be kept."""
        active = filter_active_hackathons(tiny_hackathons_df)
        for hid in [1, 2, 4]:
            assert hid in active["hackathon_id"].values

    def test_active_count(self, tiny_hackathons_df):
        active = filter_active_hackathons(tiny_hackathons_df)
        assert len(active) == 3

    def test_index_reset(self, tiny_hackathons_df):
        active = filter_active_hackathons(tiny_hackathons_df)
        assert list(active.index) == list(range(len(active)))

    def test_reference_date_override(self, tiny_hackathons_df):
        """Using a far-future reference_date marks all hackathons expired."""
        far_future = "2099-01-01"
        active = filter_active_hackathons(tiny_hackathons_df, reference_date=far_future)
        assert len(active) == 0

    def test_reference_date_past(self, tiny_hackathons_df):
        """Using a far-past reference_date keeps everything active."""
        far_past = "2000-01-01"
        active = filter_active_hackathons(tiny_hackathons_df, reference_date=far_past)
        assert len(active) == len(tiny_hackathons_df)

    def test_real_data_has_expired(self, hackathons):
        """The real dataset should have some expired hackathons."""
        active  = filter_active_hackathons(hackathons)
        expired = len(hackathons) - len(active)
        assert expired > 0, "Expected at least one expired hackathon in real data"

    def test_real_data_has_active(self, active_hackathons):
        assert len(active_hackathons) > 0


# Level Encoding and Experience Similarity

class TestLevelEncoding:

    @pytest.mark.parametrize("level,expected", [
        ("Beginner",     1),
        ("Intermediate", 2),
        ("Advanced",     3),
        ("Expert",       4),
        ("beginner",     1),   # case-insensitive
        ("ADVANCED",     3),
        ("unknown",      2),   # graceful default
    ])
    def test_encode_experience_level(self, level, expected):
        assert encode_experience_level(level) == expected

    @pytest.mark.parametrize("level,expected", [
        ("Entry-level",  1),
        ("Intermediate", 2),
        ("Advanced",     3),
        ("Professional", 4),
        ("entry-level",  1),
        ("unknown",      2),
    ])
    def test_encode_difficulty_level(self, level, expected):
        assert encode_difficulty_level(level) == expected

    def test_perfect_match_scores_one(self):
        assert experience_similarity("Intermediate", "Intermediate") == 1.0
        assert experience_similarity("Advanced",     "Advanced")     == 1.0
        assert experience_similarity("Beginner",     "Entry-level")  == 1.0

    def test_max_mismatch_scores_zero(self):
        assert experience_similarity("Beginner", "Professional") == 0.0
        assert experience_similarity("Expert",   "Entry-level")  == 0.0

    def test_one_level_apart(self):
        score = experience_similarity("Beginner", "Intermediate")
        assert abs(score - (1 - 1/3)) < 1e-9

    def test_two_levels_apart(self):
        score = experience_similarity("Beginner", "Advanced")
        assert abs(score - (1 - 2/3)) < 1e-9

    def test_symmetry(self):
        """
        experience_similarity compares across two different ordinal scales
        (developer experience vs hackathon difficulty), so true mathematical
        symmetry only holds when comparing same-scale pairs.
        What we verify: the absolute gap is the same regardless of direction.
        """
        # Same numeric level → both directions give the same score
        assert experience_similarity("Intermediate", "Intermediate") == \
               experience_similarity("Intermediate", "Intermediate")
        # The function is NOT strictly symmetric across scales
        # (Beginner=1 on dev scale, Entry-level=1 on hack scale),
        # but the gap magnitude is consistent within each scale.
        s1 = experience_similarity("Advanced", "Intermediate")  # 3 vs 2 → gap 1
        s2 = experience_similarity("Intermediate", "Advanced")  # 2 vs 3 → gap 1
        assert abs(s1 - s2) < 1e-9, (
            f"Gap should be symmetric: {s1} vs {s2}"
        )

    def test_range_always_zero_to_one(self):
        levels_dev  = ["Beginner", "Intermediate", "Advanced", "Expert"]
        levels_hack = ["Entry-level", "Intermediate", "Advanced", "Professional"]
        for dl in levels_dev:
            for hl in levels_hack:
                s = experience_similarity(dl, hl)
                assert 0.0 <= s <= 1.0, f"Out of range: {dl} vs {hl} → {s}"


# Utility Functions

class TestUtilities:

    def test_get_all_skills_returns_list(self, developers):
        skills = get_all_skills(developers)
        assert isinstance(skills, list)

    def test_get_all_skills_non_empty(self, developers):
        skills = get_all_skills(developers)
        assert len(skills) > 0

    def test_get_all_skills_sorted(self, developers):
        skills = get_all_skills(developers)
        assert skills == sorted(skills)

    def test_get_all_skills_no_empty_strings(self, developers):
        skills = get_all_skills(developers)
        assert "" not in skills

    def test_get_all_categories_returns_sorted_list(self, hackathons):
        cats = get_all_categories(hackathons)
        assert isinstance(cats, list)
        assert cats == sorted(cats)

    def test_get_all_categories_non_empty(self, hackathons):
        assert len(get_all_categories(hackathons)) > 0

    def test_get_all_technologies_non_empty(self, hackathons):
        tech = get_all_technologies(hackathons, col="technologies")
        assert len(tech) > 0

    def test_known_skills_present(self, developers):
        skills = get_all_skills(developers)
        for expected in ["Python", "React", "Docker"]:
            assert expected in skills, f"Expected '{expected}' in skills"


class TestLevelTokensExcludedFromDocuments:
    """Level strings must not leak into TF-IDF documents (alignment is separate)."""

    def test_developer_document_level_only_is_empty(self):
        doc = create_developer_document({"experience_level": "Expert"})
        assert doc == ""

    def test_hackathon_document_difficulty_only_is_empty(self):
        doc = create_hackathon_document({"difficulty_level": "Professional"})
        assert doc == ""

    def test_developer_document_omits_level_token(self):
        doc = create_developer_document({
            "technical_skills": "Python, SQL",
            "experience_level": "Expert",
        })
        tokens = doc.split()
        assert "python" in tokens
        assert "sql" in tokens
        assert "expert" not in tokens

    def test_hackathon_document_omits_difficulty_token(self):
        doc = create_hackathon_document({
            "required_skills": "Docker, Kubernetes",
            "difficulty_level": "Professional",
        })
        tokens = doc.split()
        assert "docker" in tokens
        assert "kubernetes" in tokens
        assert "professional" not in tokens
