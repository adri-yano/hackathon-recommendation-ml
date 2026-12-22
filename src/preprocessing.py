"""
preprocessing.py
================
Data loading, cleaning, and feature preparation for the
Hackathon Recommendation System.

This module is the foundation that every other component depends on.
It handles:
  - Loading developer and hackathon CSV files
  - Cleaning and normalising text
  - Combining multiple columns into a single text "document"
    (which TF-IDF can then vectorise)
  - Filtering out expired hackathons
  - Mapping categorical levels (experience / difficulty) to numbers
  - Validating that loaded data has the expected shape

Design principle
----------------
Keep every function small, focused, and independently testable.
No ML happens here — this module is purely about turning raw CSV
data into clean, ready-to-use inputs for the recommender.
"""

import re
import os
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Root of the project (one level above this src/ file)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")

DEVELOPERS_CSV  = os.path.join(DATA_DIR, "developers.csv")
HACKATHONS_CSV  = os.path.join(DATA_DIR, "hackathons.csv")

# Required columns for each dataset — used for validation
DEVELOPER_COLS = [
    "developer_id",
    "name",
    "technical_skills",
    "interests",
    "experience_level",
    "preferred_technologies",
    "preferred_categories",
]

HACKATHON_COLS = [
    "hackathon_id",
    "title",
    "description",
    "required_skills",
    "categories",
    "technologies",
    "difficulty_level",
    "eligibility",
    "location",
    "deadline",
]

# Consistent 4-point ordinal scale used by both datasets.
# Experience level (developer) ↔ Difficulty level (hackathon)
EXPERIENCE_MAP = {
    "beginner":     1,
    "intermediate": 2,
    "advanced":     3,
    "expert":       4,
}

DIFFICULTY_MAP = {
    "entry-level":  1,
    "intermediate": 2,
    "advanced":     3,
    "professional": 4,
}

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_developers(filepath: str = DEVELOPERS_CSV) -> pd.DataFrame:
    """
    Load the developers CSV file and validate its structure.

    Parameters
    ----------
    filepath : str
        Path to developers.csv.  Defaults to the project data directory.

    Returns
    -------
    pd.DataFrame
        Raw developer data, unchanged except for type coercion on
        developer_id (ensured int).

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist at the given path.
    ValueError
        If required columns are missing.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"developers.csv not found at: {filepath}\n"
            "Run data/generate_data.py first."
        )

    df = pd.read_csv(filepath)
    _validate_columns(df, DEVELOPER_COLS, "developers.csv")

    # Ensure IDs are integers (can become float if CSV has mixed content)
    df["developer_id"] = df["developer_id"].astype(int)

    # Fill any NaN in text columns with empty string so downstream
    # text operations never crash on missing values.
    text_cols = [c for c in DEVELOPER_COLS if c not in ("developer_id",)]
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str)

    return df


def load_hackathons(filepath: str = HACKATHONS_CSV) -> pd.DataFrame:
    """
    Load the hackathons CSV file and validate its structure.

    Parameters
    ----------
    filepath : str
        Path to hackathons.csv.

    Returns
    -------
    pd.DataFrame
        Raw hackathon data with hackathon_id as int and text columns
        guaranteed non-null.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"hackathons.csv not found at: {filepath}\n"
            "Run data/generate_data.py first."
        )

    df = pd.read_csv(filepath)
    _validate_columns(df, HACKATHON_COLS, "hackathons.csv")

    df["hackathon_id"] = df["hackathon_id"].astype(int)

    text_cols = [c for c in HACKATHON_COLS if c not in ("hackathon_id",)]
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str)

    return df


# ---------------------------------------------------------------------------
# Text Cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Normalise a raw text string for TF-IDF input.

    Steps
    -----
    1. Convert to lowercase.
    2. Replace common separators (comma, slash, pipe, plus, semicolon)
       with a space so "Python,React" becomes "python react".
    3. Remove any character that is not a letter, digit, dot, or space.
       (Dots are kept for terms like "Vue.js", "Node.js".)
    4. Collapse multiple whitespace characters into a single space.
    5. Strip leading/trailing whitespace.

    Why not remove stop words?
    --------------------------
    Domain-specific terms like "web", "mobile", "open" carry meaning in
    this context, so we keep them rather than applying a generic English
    stop-word list.  TF-IDF's IDF component naturally down-weights words
    that appear across most documents (e.g. "development").

    Parameters
    ----------
    text : str
        Raw text value from a CSV cell.

    Returns
    -------
    str
        Cleaned, lowercase, space-separated token string.

    Examples
    --------
    >>> clean_text("Python, Machine Learning, REST API")
    'python machine learning rest api'
    >>> clean_text("AI/ML, HealthTech")
    'ai ml healthtech'
    """
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()

    # Replace separators with space
    text = re.sub(r"[,/|+;]+", " ", text)

    # Keep only letters, digits, dots, and spaces
    text = re.sub(r"[^a-z0-9.\s]", " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ---------------------------------------------------------------------------
# Document Construction
# ---------------------------------------------------------------------------

def create_developer_document(profile: dict, weights: Optional[dict] = None) -> str:
    """
    Combine a developer's features into a single text document.

    The document is what TF-IDF vectorises.  By repeating high-importance
    fields we give them higher term frequency — a simple and transparent
    way to implement feature weighting without changing the vectoriser.

    Default repetition counts (approximate weight proportions):
      - technical_skills      × 4  → ~40 % influence
      - interests             × 3  → ~30 %
      - preferred_technologies× 2  → ~20 %
      - preferred_categories  × 1  → ~10 %
      - experience_level      × 1  (categorical context)

    Parameters
    ----------
    profile : dict
        Dictionary with keys matching DEVELOPER_COLS.
        Missing keys are treated as empty strings.
    weights : dict, optional
        Custom repetition counts.  Keys: 'skills', 'interests',
        'technologies', 'categories'.  Values: positive integers.
        Example: {'skills': 2, 'interests': 2, 'technologies': 1, 'categories': 1}

    Returns
    -------
    str
        A single cleaned string ready for TF-IDF.

    Notes
    -----
    Repetition-based weighting is a well-known technique in information
    retrieval called "field boosting".  It is simple to audit: you can
    literally read the document and see which terms appear more.
    """
    if weights is None:
        weights = {
            "skills":       4,
            "interests":    3,
            "technologies": 2,
            "categories":   1,
        }

    skills       = clean_text(str(profile.get("technical_skills",       "")))
    interests    = clean_text(str(profile.get("interests",              "")))
    technologies = clean_text(str(profile.get("preferred_technologies", "")))
    categories   = clean_text(str(profile.get("preferred_categories",   "")))
    exp_level    = clean_text(str(profile.get("experience_level",       "")))

    parts = (
        (skills       + " ") * weights["skills"] +
        (interests    + " ") * weights["interests"] +
        (technologies + " ") * weights["technologies"] +
        (categories   + " ") * weights["categories"] +
        exp_level
    )

    # Final clean pass to remove any doubled spaces introduced by repetition
    return re.sub(r"\s+", " ", parts).strip()


def create_hackathon_document(hackathon: dict) -> str:
    """
    Combine a hackathon's features into a single text document.

    Repetition counts mirror the developer side so both vectors live
    in a comparable feature space:
      - required_skills × 4
      - categories      × 3
      - technologies    × 2
      - title           × 2  (title words are strong signals)
      - description     × 1
      - difficulty_level× 1

    Parameters
    ----------
    hackathon : dict
        Dictionary with keys matching HACKATHON_COLS.

    Returns
    -------
    str
        A single cleaned string ready for TF-IDF.
    """
    skills       = clean_text(str(hackathon.get("required_skills", "")))
    categories   = clean_text(str(hackathon.get("categories",      "")))
    technologies = clean_text(str(hackathon.get("technologies",    "")))
    title        = clean_text(str(hackathon.get("title",           "")))
    description  = clean_text(str(hackathon.get("description",     "")))
    difficulty   = clean_text(str(hackathon.get("difficulty_level","" )))

    parts = (
        (skills       + " ") * 4 +
        (categories   + " ") * 3 +
        (technologies + " ") * 2 +
        (title        + " ") * 2 +
        description   + " " +
        difficulty
    )

    return re.sub(r"\s+", " ", parts).strip()


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def filter_active_hackathons(
    hackathons: pd.DataFrame,
    reference_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Remove hackathons whose registration deadline has already passed.

    Parameters
    ----------
    hackathons : pd.DataFrame
        Full hackathon dataset.
    reference_date : str, optional
        Date string in YYYY-MM-DD format.  Defaults to today.
        Useful for reproducible testing (pass a fixed date in tests).

    Returns
    -------
    pd.DataFrame
        Subset containing only hackathons with deadline >= reference_date.
        Index is reset.

    Example
    -------
    >>> active = filter_active_hackathons(hackathons_df)
    >>> print(f"{len(active)} active hackathons available")
    """
    if reference_date is None:
        reference_date = datetime.now().strftime("%Y-%m-%d")

    # Convert to datetime for a reliable comparison
    deadlines = pd.to_datetime(hackathons["deadline"], format="%Y-%m-%d")
    ref       = pd.to_datetime(reference_date,         format="%Y-%m-%d")

    active = hackathons[deadlines >= ref].copy()
    active = active.reset_index(drop=True)
    return active


# ---------------------------------------------------------------------------
# Level Encoding
# ---------------------------------------------------------------------------

def encode_experience_level(level: str) -> int:
    """
    Map a developer's experience level to an integer (1–4).

    Returns 2 (Intermediate) for any unrecognised value so the
    system degrades gracefully rather than crashing.

    Parameters
    ----------
    level : str
        One of: Beginner, Intermediate, Advanced, Expert (case-insensitive).

    Returns
    -------
    int
        1 = Beginner, 2 = Intermediate, 3 = Advanced, 4 = Expert.
    """
    return EXPERIENCE_MAP.get(level.lower().strip(), 2)


def encode_difficulty_level(level: str) -> int:
    """
    Map a hackathon's difficulty level to an integer (1–4).

    Returns 2 (Intermediate) for any unrecognised value.

    Parameters
    ----------
    level : str
        One of: Entry-level, Intermediate, Advanced, Professional
        (case-insensitive).

    Returns
    -------
    int
        1 = Entry-level, 2 = Intermediate, 3 = Advanced, 4 = Professional.
    """
    return DIFFICULTY_MAP.get(level.lower().strip(), 2)


def experience_similarity(dev_level: str, hack_level: str) -> float:
    """
    Compute a 0–1 similarity score between a developer's experience
    level and a hackathon's difficulty level.

    Formula
    -------
    similarity = 1 - |dev_num - hack_num| / max_distance

    where max_distance = 3  (the largest possible gap on a 1–4 scale).

    Interpretation
    --------------
    1.0 → perfect alignment (e.g. Advanced dev, Advanced hackathon)
    0.67 → one level apart (e.g. Beginner dev, Intermediate hackathon)
    0.33 → two levels apart
    0.0  → maximum mismatch (e.g. Beginner dev, Professional hackathon)

    Parameters
    ----------
    dev_level  : str  Developer experience level string.
    hack_level : str  Hackathon difficulty level string.

    Returns
    -------
    float  Value in [0.0, 1.0].
    """
    dev_num  = encode_experience_level(dev_level)
    hack_num = encode_difficulty_level(hack_level)
    max_dist = 3  # scale runs 1–4, so max gap = 3
    return 1.0 - abs(dev_num - hack_num) / max_dist


# ---------------------------------------------------------------------------
# Batch Document Preparation
# ---------------------------------------------------------------------------

def prepare_hackathon_documents(hackathons: pd.DataFrame) -> list:
    """
    Convert each row of the hackathon DataFrame into a text document.

    Parameters
    ----------
    hackathons : pd.DataFrame

    Returns
    -------
    list of str
        One document per hackathon row, in the same row order.
    """
    return [
        create_hackathon_document(row.to_dict())
        for _, row in hackathons.iterrows()
    ]


def prepare_developer_document(
    profile: dict,
    weights: Optional[dict] = None,
) -> str:
    """
    Convert a single developer profile dict into a text document.

    This is a thin wrapper around create_developer_document that
    also handles the case where the profile is a pandas Series.

    Parameters
    ----------
    profile : dict or pd.Series
    weights : dict, optional

    Returns
    -------
    str
    """
    if hasattr(profile, "to_dict"):
        profile = profile.to_dict()
    return create_developer_document(profile, weights=weights)


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------

def _validate_columns(df: pd.DataFrame, required: list, name: str) -> None:
    """Raise ValueError if any required column is missing."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )


def get_all_skills(developers: pd.DataFrame) -> list:
    """
    Return a sorted list of every unique skill term across all developers.

    Useful for populating UI dropdowns and for analysis.

    Parameters
    ----------
    developers : pd.DataFrame

    Returns
    -------
    list of str
    """
    all_skills = set()
    for skills_str in developers["technical_skills"]:
        for skill in skills_str.split(","):
            skill = skill.strip()
            if skill:
                all_skills.add(skill)
    return sorted(all_skills)


def get_all_categories(hackathons: pd.DataFrame) -> list:
    """
    Return a sorted list of every unique category across all hackathons.

    Parameters
    ----------
    hackathons : pd.DataFrame

    Returns
    -------
    list of str
    """
    all_cats = set()
    for cats_str in hackathons["categories"]:
        for cat in cats_str.split(","):
            cat = cat.strip()
            if cat:
                all_cats.add(cat)
    return sorted(all_cats)


def get_all_technologies(df: pd.DataFrame, col: str = "technologies") -> list:
    """
    Return a sorted list of every unique technology term in a DataFrame column.

    Parameters
    ----------
    df  : pd.DataFrame
    col : str  Column name containing comma-separated technology strings.

    Returns
    -------
    list of str
    """
    all_tech = set()
    for tech_str in df[col]:
        for tech in tech_str.split(","):
            tech = tech.strip()
            if tech:
                all_tech.add(tech)
    return sorted(all_tech)


# ---------------------------------------------------------------------------
# Convenience Loader
# ---------------------------------------------------------------------------

def load_all_data(
    developers_path: str = DEVELOPERS_CSV,
    hackathons_path: str = HACKATHONS_CSV,
    filter_expired: bool = True,
) -> tuple:
    """
    Load both datasets in one call.

    Parameters
    ----------
    developers_path : str
    hackathons_path : str
    filter_expired  : bool
        If True, remove hackathons past their deadline before returning.

    Returns
    -------
    (developers_df, hackathons_df) : tuple of pd.DataFrame
    """
    developers = load_developers(developers_path)
    hackathons = load_hackathons(hackathons_path)

    if filter_expired:
        hackathons = filter_active_hackathons(hackathons)

    return developers, hackathons


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running preprocessing.py self-test ...\n")

    devs, hacks = load_all_data()
    print(f"Developers loaded : {len(devs)} rows")
    print(f"Hackathons loaded : {len(hacks)} rows (active only)")

    sample_dev = devs.iloc[0].to_dict()
    doc = create_developer_document(sample_dev)
    print(f"\nSample developer  : {sample_dev['name']}")
    print(f"Document (first 120 chars): {doc[:120]} ...")

    sample_hack = hacks.iloc[0].to_dict()
    hack_doc = create_hackathon_document(sample_hack)
    print(f"\nSample hackathon  : {sample_hack['title']}")
    print(f"Document (first 120 chars): {hack_doc[:120]} ...")

    exp_sim = experience_similarity("Intermediate", "Intermediate")
    exp_mis = experience_similarity("Beginner", "Professional")
    print(f"\nExperience similarity (Intermediate vs Intermediate) : {exp_sim:.2f}")
    print(f"Experience similarity (Beginner vs Professional)     : {exp_mis:.2f}")

    all_skills = get_all_skills(devs)
    print(f"\nUnique skills in dataset : {len(all_skills)}")
    print(f"Sample skills            : {all_skills[:10]}")

    print("\nSelf-test PASSED.")
