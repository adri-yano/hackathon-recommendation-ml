"""
recommender.py
==============
Content-Based Filtering recommendation engine for the
Hackathon Recommendation System.

Algorithm Summary
-----------------
1. At initialisation, load and filter the hackathon dataset.
2. At fit(), build TF-IDF vectors for every active hackathon document.
3. At recommend(), transform the developer profile into a vector using
   the same fitted vectoriser, then compute cosine similarity against
   every hackathon vector.
4. Optionally mix in an experience-alignment score (configurable weight).
5. Sort by final score, return the top-K results with explanations.

Important terminology
---------------------
- "Similarity score" (0.0–1.0): how much a developer's textual features
  overlap with a hackathon's textual features.  This is NOT a probability
  of acceptance, winning, or suitability in any real-world sense.
- "Combined score": weighted average of TF-IDF cosine similarity and the
  experience-level alignment score.

Design principles
-----------------
- The recommender is stateful after fit() is called; call fit() once,
  then call recommend() many times cheaply.
- All configuration lives in a single dict (self.config) so experiments
  can swap weights without touching the class logic.
- Explanation generation is deterministic and grounded only in the data —
  it shows the actual overlapping tokens, not marketing language.
"""

import re
import os
import sys
import numpy as np
import pandas as pd
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Allow running this file directly (python src/recommender.py)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.preprocessing import (
    load_hackathons,
    filter_active_hackathons,
    create_developer_document,
    create_hackathon_document,
    prepare_hackathon_documents,
    experience_similarity,
    clean_text,
)

# Default configuration

DEFAULT_CONFIG = {
    # ── TF-IDF vectoriser parameters ───────────────────────────────────────
    "tfidf_max_features": 500,
    "tfidf_ngram_range":  (1, 2),
    "tfidf_min_df":       1,
    "tfidf_max_df":       0.85,
    "tfidf_sublinear_tf": True,

    # ── Scoring weights ────────────────────────────────────────────────────
    # text_weight + experience_weight must sum to 1.0.
    "text_weight":       0.85,
    "experience_weight": 0.15,

    # ── Field-boosting repetition counts ──────────────────────────────────
    "field_weights": {
        "skills":       4,
        "interests":    3,
        "technologies": 2,
        "categories":   1,
    },

    # ── Recommendation output ──────────────────────────────────────────────
    "default_top_k":          5,
    # Primary relevance gate: applied to the combined score, so events whose
    # value comes from experience alignment alone are not discarded the way
    # the old text-similarity-only floor discarded them.
    "min_combined_score":     0.05,
    # Retained for configuration compatibility; no longer the primary gate.
    "min_similarity_threshold": 0.05,
}


# HackathonRecommender

class HackathonRecommender:
    """
    Content-based filtering recommender for hackathon opportunities.

    Workflow
    --------
    >>> from src.preprocessing import load_hackathons
    >>> recommender = HackathonRecommender(load_hackathons())
    >>> recommender.fit()
    >>> profile = {
    ...     "technical_skills": "Python, Machine Learning",
    ...     "interests": "AI, HealthTech",
    ...     "experience_level": "Intermediate",
    ...     "preferred_technologies": "TensorFlow, Scikit-learn",
    ...     "preferred_categories": "AI/ML, Social Impact",
    ... }
    >>> results = recommender.recommend(profile, top_k=5)
    >>> for r in results:
    ...     print(r["title"], r["similarity_score"])

    Parameters
    ----------
    hackathons_df : pd.DataFrame
        Raw hackathon data (may include expired rows — they are filtered
        automatically in fit()).
    config : dict, optional
        Override any key in DEFAULT_CONFIG.
    """

    def __init__(
        self,
        hackathons_df: pd.DataFrame,
        config: Optional[dict] = None,
    ):
        # Merge caller config on top of defaults
        self.config = {**DEFAULT_CONFIG, **(config or {})}

        # Store the full dataset; filtering happens in fit()
        self._hackathons_raw = hackathons_df.copy()

        # These are set by fit()
        self.hackathons: Optional[pd.DataFrame]  = None  # active hackathons
        self.vectorizer: Optional[TfidfVectorizer] = None
        self._hack_matrix = None   # sparse TF-IDF matrix (n_hacks × vocab)
        self._is_fitted   = False

    # ── fit ─────────────────────────────────────────────────────────────────

    def fit(self, reference_date: Optional[str] = None) -> "HackathonRecommender":
        """
        Build TF-IDF vectors for all active hackathons.

        This must be called before recommend().  Call it again any time
        the hackathon data changes (e.g. new deadlines).

        Parameters
        ----------
        reference_date : str, optional
            YYYY-MM-DD string used as "today" for expiry filtering.
            Defaults to the actual current date.

        Returns
        -------
        self  (allows method chaining: recommender.fit().recommend(...))
        """
        from src.preprocessing import HACKATHON_COLS
        missing = [c for c in HACKATHON_COLS if c not in self._hackathons_raw.columns]
        if missing:
            raise ValueError(
                f"fit: hackathons DataFrame is missing required columns: {missing}"
            )

        # 1. Filter out expired hackathons
        self.hackathons = filter_active_hackathons(
            self._hackathons_raw,
            reference_date=reference_date,
        )

        if len(self.hackathons) == 0:
            raise ValueError(
                "No active hackathons found after filtering. "
                "Check hackathons.csv deadlines or the reference_date argument."
            )

        # 2. Build text documents for every hackathon
        field_weights = self.config["field_weights"]
        hack_documents = prepare_hackathon_documents(self.hackathons)

        # 3. Fit TF-IDF vectoriser on the hackathon corpus
        #
        # Why fit on hackathons only (not developers)?
        # The vocabulary should represent the "item space" — the terms
        # that describe hackathons.  Developer profiles are then projected
        # into this same space at query time using transform().
        self.vectorizer = TfidfVectorizer(
            max_features=self.config["tfidf_max_features"],
            ngram_range=self.config["tfidf_ngram_range"],
            min_df=self.config["tfidf_min_df"],
            max_df=self.config["tfidf_max_df"],
            sublinear_tf=self.config["tfidf_sublinear_tf"],
        )
        self._hack_matrix = self.vectorizer.fit_transform(hack_documents)
        self._is_fitted   = True

        return self

    # ── recommend ────────────────────────────────────────────────────────────

    def recommend(
        self,
        developer_profile: dict,
        top_k: Optional[int] = None,
        include_expired: bool = False,
    ) -> list:
        """
        Generate ranked hackathon recommendations for a developer profile.

        Parameters
        ----------
        developer_profile : dict
            Keys: technical_skills, interests, experience_level,
                  preferred_technologies, preferred_categories.
            Missing keys are treated as empty strings — the system
            degrades gracefully rather than raising an error.
        top_k : int, optional
            Number of recommendations to return.  Defaults to
            config["default_top_k"] (5).
        include_expired : bool
            If True, score all hackathons including expired ones.
            Normally False; useful for analysis/testing only.

        Returns
        -------
        list of dict
            Each dict contains:
            - hackathon_id
            - title
            - profile_signal ("text+experience" | "experience_only" | "no_signal")
            - recommendation_basis (why the ranking is meaningful)
            - notice (present only on the below-threshold fallback path)
            - similarity_score   (TF-IDF cosine similarity, 0–1)
            - combined_score     (weighted avg with experience alignment)
            - experience_alignment_score
            - matching_skills
            - matching_interests
            - matching_technologies
            - experience_match_label
            - difficulty_level
            - categories
            - location
            - deadline
            - eligibility
            - description (truncated)

        Notes
        -----
        similarity_score is NOT a probability.  It measures textual
        feature overlap between the developer profile and the hackathon
        description.  A score of 0.75 means 75% directional similarity
        in TF-IDF space, not "75% chance of acceptance".
        """
        self._require_fitted()

        if top_k is None:
            top_k = self.config["default_top_k"]

        hackathons = self._hackathons_raw if include_expired else self.hackathons

        # ── Step 1: Build developer document ──────────────────────────────
        # Handle incomplete profiles gracefully by filling missing keys.
        # If the developer document turns out to be entirely whitespace,
        # we do NOT raise an error — the experience alignment score still
        # provides meaningful ranking signal, so results are returned
        # based on that component alone.
        safe_profile = self._fill_missing_fields(developer_profile)

        dev_document = create_developer_document(
            safe_profile,
            weights=self.config["field_weights"],
        )

        # ── Step 2: Transform developer document into TF-IDF vector ───────
        #
        # We use transform() NOT fit_transform().
        # The vectoriser was fitted on hackathons; using the same vocabulary
        # here ensures developer and hackathon vectors live in the same space.
        # Unknown terms (skills not seen in any hackathon) produce zero weights
        # automatically — no errors, no crashes.
        dev_vector = self.vectorizer.transform([dev_document])

        # ── Step 3: Compute cosine similarity ─────────────────────────────
        #
        # cosine_similarity returns shape (1, n_hackathons)
        # We flatten to a 1-D array for easier indexing.
        #
        # Cosine similarity formula:
        #   sim(A, B) = (A · B) / (||A|| * ||B||)
        #
        # Result range: 0.0 (no overlap) to 1.0 (identical direction)
        if include_expired:
            # Recompute matrix for all hackathons if including expired
            all_docs   = prepare_hackathon_documents(hackathons)
            all_matrix = self.vectorizer.transform(all_docs)
            text_sims  = cosine_similarity(dev_vector, all_matrix).flatten()
        else:
            text_sims = cosine_similarity(dev_vector, self._hack_matrix).flatten()

        # ── Step 4: Compute experience alignment scores ────────────────────
        dev_exp   = safe_profile.get("experience_level", "Intermediate")
        exp_scores = np.array([
            experience_similarity(dev_exp, row["difficulty_level"])
            for _, row in hackathons.iterrows()
        ])

        # ── Step 5: Compute combined score ─────────────────────────────────
        #
        # Combined score = w_text * text_similarity + w_exp * exp_alignment
        #
        # This blends content matching with difficulty alignment.
        # Both components are on a 0–1 scale so the weighted sum is also 0–1.
        w_text = self.config["text_weight"]
        w_exp  = self.config["experience_weight"]
        combined_scores = w_text * text_sims + w_exp * exp_scores

        # ── Step 6: Gate on the combined score, and classify the profile's
        # usable signal so callers can never mistake an experience-only
        # ranking for a skills match.
        #
        # has_text_signal: the profile shared at least one vocabulary term
        # with the catalogue (some cosine similarity strictly above zero).
        # experience-only: no shared terms, but a level was supplied, so the
        # ranking still carries meaning via experience alignment.
        has_text_signal = bool(np.any(text_sims > 1e-12))
        exp_level_provided = bool(safe_profile.get("experience_level", "").strip())
        if has_text_signal:
            profile_signal = "text+experience"
            recommendation_basis = (
                "TF-IDF text similarity plus experience alignment"
            )
        elif exp_level_provided:
            profile_signal = "experience_only"
            recommendation_basis = (
                "experience alignment only — no skills, interests, or "
                "technologies overlapped the catalogue vocabulary"
            )
        else:
            profile_signal = "no_signal"
            recommendation_basis = (
                "no usable profile signal; ranking reflects catalogue order"
            )

        gate = combined_scores >= self.config["min_combined_score"]

        # ── Step 7: Rank by combined score ────────────────────────────────
        ranked_indices = np.argsort(combined_scores)[::-1]

        # ── Step 8: Build result list ──────────────────────────────────────
        results = []
        fallback_used = False
        for idx in ranked_indices:
            if not gate[idx]:
                continue
            if len(results) >= top_k:
                break

            hack_row = hackathons.iloc[idx]
            explanation = self._explain(safe_profile, hack_row.to_dict())

            result = {
                # Identification
                "hackathon_id":   int(hack_row["hackathon_id"]),
                "title":          hack_row["title"],
                "rank":           len(results) + 1,

                # Signal transparency
                "profile_signal":       profile_signal,
                "recommendation_basis": recommendation_basis,

                # Scores
                "similarity_score":          round(float(text_sims[idx]),     4),
                "experience_alignment_score":round(float(exp_scores[idx]),    4),
                "combined_score":            round(float(combined_scores[idx]),4),

                # Explanation
                "matching_skills":       explanation["matching_skills"],
                "matching_interests":    explanation["matching_interests"],
                "matching_technologies": explanation["matching_technologies"],
                "experience_match_label":explanation["experience_match_label"],
                "match_summary":         explanation["match_summary"],

                # Hackathon details
                "difficulty_level": hack_row["difficulty_level"],
                "categories":       hack_row["categories"],
                "technologies":     hack_row["technologies"],
                "location":         hack_row["location"],
                "deadline":         hack_row["deadline"],
                "eligibility":      hack_row["eligibility"],
                "description":      hack_row["description"][:300] + "..."
                                    if len(hack_row["description"]) > 300
                                    else hack_row["description"],
            }
            results.append(result)

        # Never return a silently empty list: if every candidate fell below
        # the combined-score gate, return the best available events ranked by
        # combined score, each carrying an explicit notice explaining why.
        if not results and len(ranked_indices) > 0:
            fallback_used = True
            for idx in ranked_indices[:top_k]:
                hack_row = hackathons.iloc[idx]
                explanation = self._explain(safe_profile, hack_row.to_dict())
                results.append({
                    "hackathon_id":   int(hack_row["hackathon_id"]),
                    "title":          hack_row["title"],
                    "rank":           len(results) + 1,
                    "profile_signal":       profile_signal,
                    "recommendation_basis": recommendation_basis,
                    "notice": (
                        "All hackathons scored below the similarity "
                        "threshold; showing the best available events "
                        "by combined score."
                    ),
                    "similarity_score":          round(float(text_sims[idx]),     4),
                    "experience_alignment_score":round(float(exp_scores[idx]),    4),
                    "combined_score":            round(float(combined_scores[idx]),4),
                    "matching_skills":       explanation["matching_skills"],
                    "matching_interests":    explanation["matching_interests"],
                    "matching_technologies": explanation["matching_technologies"],
                    "experience_match_label":explanation["experience_match_label"],
                    "match_summary":         explanation["match_summary"],
                    "difficulty_level": hack_row["difficulty_level"],
                    "categories":       hack_row["categories"],
                    "technologies":     hack_row["technologies"],
                    "location":         hack_row["location"],
                    "deadline":         hack_row["deadline"],
                    "eligibility":      hack_row["eligibility"],
                    "description":      hack_row["description"][:300] + "..."
                                        if len(hack_row["description"]) > 300
                                        else hack_row["description"],
                })

        return results

    # ── get_similarity_scores ─────────────────────────────────────────────

    def get_similarity_scores(self, developer_profile: dict) -> pd.DataFrame:
        """
        Return a full DataFrame of similarity scores for every active hackathon.

        Useful for analysis, evaluation, and visualisation — returns ALL
        hackathons ranked, not just the top K.

        Parameters
        ----------
        developer_profile : dict

        Returns
        -------
        pd.DataFrame with columns:
            hackathon_id, title, similarity_score, experience_alignment_score,
            combined_score, difficulty_level, categories, deadline
        """
        self._require_fitted()
        safe_profile = self._fill_missing_fields(developer_profile)

        dev_doc    = create_developer_document(safe_profile, weights=self.config["field_weights"])
        dev_vector = self.vectorizer.transform([dev_doc])
        text_sims  = cosine_similarity(dev_vector, self._hack_matrix).flatten()

        dev_exp    = safe_profile.get("experience_level", "Intermediate")
        exp_scores = np.array([
            experience_similarity(dev_exp, row["difficulty_level"])
            for _, row in self.hackathons.iterrows()
        ])

        w_text = self.config["text_weight"]
        w_exp  = self.config["experience_weight"]
        combined = w_text * text_sims + w_exp * exp_scores

        df = self.hackathons[["hackathon_id", "title", "difficulty_level",
                               "categories", "deadline"]].copy()
        df["similarity_score"]           = text_sims.round(4)
        df["experience_alignment_score"] = exp_scores.round(4)
        df["combined_score"]             = combined.round(4)
        df = df.sort_values("combined_score", ascending=False).reset_index(drop=True)
        df.index = df.index + 1  # 1-based ranking
        return df

    # ── Explanation generation ────────────────────────────────────────────

    def _explain(self, profile: dict, hackathon: dict) -> dict:
        """
        Generate a human-readable explanation for one recommendation.

        The explanation is built by comparing the actual token sets from
        the developer profile and the hackathon record — no AI-generated
        text, no fabricated reasons.

        Parameters
        ----------
        profile   : dict  (safe, filled profile)
        hackathon : dict  (single hackathon row)

        Returns
        -------
        dict with keys:
            matching_skills, matching_interests, matching_technologies,
            experience_match_label, match_summary
        """
        # Tokenise comma-separated fields into lowercase sets
        def to_set(text: str) -> set:
            return {t.strip().lower() for t in text.split(",") if t.strip()}

        dev_skills  = to_set(profile.get("technical_skills",       ""))
        dev_ints    = to_set(profile.get("interests",               ""))
        dev_tech    = to_set(profile.get("preferred_technologies",  ""))
        dev_cats    = to_set(profile.get("preferred_categories",    ""))

        hack_skills = to_set(hackathon.get("required_skills", ""))
        hack_cats   = to_set(hackathon.get("categories",       ""))
        hack_tech   = to_set(hackathon.get("technologies",     ""))

        # Direct intersection for each field
        matching_skills  = sorted(dev_skills & hack_skills,  key=str.lower)
        matching_ints    = sorted((dev_ints | dev_cats) & hack_cats, key=str.lower)
        matching_tech    = sorted(dev_tech & hack_tech,              key=str.lower)

        # Capitalise for display
        def cap_list(lst):
            return [t.title() for t in lst]

        matching_skills  = cap_list(matching_skills)
        matching_ints    = cap_list(matching_ints)
        matching_tech    = cap_list(matching_tech)

        # Experience match label
        dev_level  = profile.get("experience_level",          "Intermediate")
        hack_level = hackathon.get("difficulty_level",         "Intermediate")
        exp_sim    = experience_similarity(dev_level, hack_level)

        if   exp_sim == 1.0:
            exp_label = f"Perfect level match ({dev_level} ↔ {hack_level})"
        elif exp_sim >= 0.67:
            exp_label = f"Good level match ({dev_level} ↔ {hack_level})"
        elif exp_sim >= 0.33:
            exp_label = f"Moderate level gap ({dev_level} ↔ {hack_level})"
        else:
            exp_label = f"Large level gap ({dev_level} ↔ {hack_level})"

        # Build a brief plain-English summary
        parts = []
        if matching_skills:
            parts.append(f"shared skills: {', '.join(matching_skills[:3])}"
                         + (" ..." if len(matching_skills) > 3 else ""))
        if matching_ints:
            parts.append(f"aligned interests: {', '.join(matching_ints[:3])}"
                         + (" ..." if len(matching_ints) > 3 else ""))
        if matching_tech:
            parts.append(f"common technologies: {', '.join(matching_tech[:3])}"
                         + (" ..." if len(matching_tech) > 3 else ""))
        if not parts:
            parts.append("general thematic overlap in TF-IDF space")

        summary = "; ".join(parts) + f". {exp_label}."

        return {
            "matching_skills":        matching_skills,
            "matching_interests":     matching_ints,
            "matching_technologies":  matching_tech,
            "experience_match_label": exp_label,
            "match_summary":          summary,
        }

    # ── Vocabulary inspection ─────────────────────────────────────────────

    def get_vocabulary(self) -> list:
        """Return the fitted TF-IDF vocabulary as a sorted list."""
        self._require_fitted()
        return sorted(self.vectorizer.vocabulary_.keys())

    def get_top_terms_for_hackathon(
        self, hackathon_id: int, top_n: int = 10
    ) -> list:
        """
        Return the top N TF-IDF terms for a specific hackathon.

        Useful for understanding how the vectoriser represents each event.

        Parameters
        ----------
        hackathon_id : int
        top_n : int

        Returns
        -------
        list of (term, score) tuples, sorted by score descending.
        """
        self._require_fitted()
        idx = self.hackathons.index[
            self.hackathons["hackathon_id"] == hackathon_id
        ]
        if len(idx) == 0:
            raise ValueError(f"hackathon_id {hackathon_id} not found in active hackathons.")

        row_idx  = self.hackathons.index.get_loc(idx[0])
        row      = self._hack_matrix[row_idx].toarray()[0]
        features = self.vectorizer.get_feature_names_out()
        top_idx  = row.argsort()[::-1][:top_n]
        return [(features[i], round(float(row[i]), 4)) for i in top_idx if row[i] > 0]

    # ── Config helpers ────────────────────────────────────────────────────

    def add_hackathon(self, hackathon_dict: dict) -> "HackathonRecommender":
        """
        Add a single new hackathon to the catalogue and refit.

        Validates required fields, prevents duplicate IDs, respects
        deadline filtering, then rebuilds the TF-IDF vectors.

        Parameters
        ----------
        hackathon_dict : dict
            Must contain: hackathon_id, title, description, required_skills,
            categories, technologies, difficulty_level, eligibility,
            location, deadline (YYYY-MM-DD format).

        Returns
        -------
        self
        """
        from src.preprocessing import HACKATHON_COLS
        import re as _re

        required_fields = [
            "hackathon_id", "title", "description", "required_skills",
            "categories", "technologies", "difficulty_level", "eligibility",
            "location", "deadline",
        ]
        for field in required_fields:
            if field not in hackathon_dict:
                raise ValueError(
                    f"add_hackathon: missing required field '{field}'."
                )

        hid = hackathon_dict["hackathon_id"]
        if not isinstance(hid, int) or hid <= 0:
            raise ValueError(
                f"add_hackathon: hackathon_id must be a positive integer, got {hid!r}."
            )

        if hid in self._hackathons_raw["hackathon_id"].values:
            raise ValueError(
                f"add_hackathon: hackathon_id {hid} already exists in the catalogue."
            )

        valid_difficulties = {"Entry-level", "Intermediate", "Advanced", "Professional"}
        dl = hackathon_dict["difficulty_level"]
        if dl not in valid_difficulties:
            raise ValueError(
                f"add_hackathon: difficulty_level '{dl}' is not valid. "
                f"Choose from {sorted(valid_difficulties)}."
            )

        deadline = hackathon_dict["deadline"]
        if not _re.match(r"^\d{4}-\d{2}-\d{2}$", str(deadline)):
            raise ValueError(
                f"add_hackathon: deadline '{deadline}' must be in YYYY-MM-DD format."
            )

        new_row = {col: hackathon_dict.get(col, "") for col in HACKATHON_COLS}
        new_row["hackathon_id"] = int(new_row["hackathon_id"])

        new_df = pd.DataFrame([new_row])
        self._hackathons_raw = pd.concat(
            [self._hackathons_raw, new_df], ignore_index=True
        )
        self.fit()
        return self

    def refit(self) -> "HackathonRecommender":
        """Rebuild TF-IDF vectors from current _hackathons_raw."""
        self._is_fitted = False
        self.fit()
        return self

    def update_config(self, new_config: dict) -> "HackathonRecommender":
        """
        Update configuration values and re-fit the vectoriser.

        Note: config changes to field_weights affect document construction
        inside fit(), so calling self.fit() here is correct — it rebuilds
        both the documents and the TF-IDF matrix with the new settings.

        Parameters
        ----------
        new_config : dict  Keys/values to update in self.config.

        Returns
        -------
        self
        """
        # Validate weight sum if both are provided
        merged = {**self.config, **new_config}
        t_w = merged.get("text_weight", self.config["text_weight"])
        e_w = merged.get("experience_weight", self.config["experience_weight"])
        if abs(t_w + e_w - 1.0) > 1e-6:
            raise ValueError(
                f"update_config: text_weight ({t_w}) + experience_weight ({e_w}) "
                f"must sum to 1.0, got {t_w + e_w}."
            )
        fw = merged.get("field_weights", self.config["field_weights"])
        for fname, fval in fw.items():
            if fval < 0:
                raise ValueError(
                    f"update_config: field_weights['{fname}'] must be >= 0, got {fval}."
                )
        mc = merged.get("min_combined_score", self.config["min_combined_score"])
        if not (0.0 <= mc <= 1.0):
            raise ValueError(
                f"update_config: min_combined_score must be within [0, 1], got {mc}."
            )
        self.config.update(new_config)
        self._is_fitted = False
        self.fit()
        return self

    def describe_config(self) -> None:
        """Print a human-readable summary of current configuration."""
        print("HackathonRecommender — Current Configuration")
        print("-" * 50)
        for key, val in self.config.items():
            print(f"  {key:<35} {val}")

    # ── Internal helpers ──────────────────────────────────────────────────

    def _require_fitted(self) -> None:
        """Raise an informative error if fit() has not been called."""
        if not self._is_fitted:
            raise RuntimeError(
                "Recommender is not fitted yet. Call recommender.fit() first."
            )

    @staticmethod
    def _fill_missing_fields(profile: dict) -> dict:
        """
        Return a copy of profile with all required keys present.

        Any missing key is filled with an empty string so text operations
        downstream never encounter None or KeyError.

        If ALL text fields are empty after filling, a warning is logged
        but the system still returns results (experience alignment alone
        provides ranking signal).
        """
        defaults = {
            "technical_skills":       "",
            "interests":              "",
            "experience_level":       "Intermediate",
            "preferred_technologies": "",
            "preferred_categories":   "",
        }
        filled = {**defaults, **profile}

        for k in defaults:
            filled[k] = str(filled[k]).strip()

        text_fields = [
            filled["technical_skills"],
            filled["interests"],
            filled["preferred_technologies"],
            filled["preferred_categories"],
        ]
        if all(not v for v in text_fields):
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "All text fields are empty in the developer profile. "
                "Recommendations will be based on experience alignment only."
            )

        return filled


# Convenience factory function

def build_recommender(
    hackathons_path: Optional[str] = None,
    config: Optional[dict] = None,
    reference_date: Optional[str] = None,
) -> HackathonRecommender:
    """
    Build and fit a HackathonRecommender in one call.

    This is the recommended entry point for the Streamlit app and
    the FastAPI service.

    Parameters
    ----------
    hackathons_path : str, optional
        Path to hackathons.csv.  Defaults to data/hackathons.csv.
    config : dict, optional
        Override any DEFAULT_CONFIG keys.
    reference_date : str, optional
        Override "today" for expiry filtering (YYYY-MM-DD).

    Returns
    -------
    HackathonRecommender  (already fitted)
    """
    if hackathons_path is None:
        hackathons_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "hackathons.csv",
        )

    hacks = load_hackathons(hackathons_path)
    rec   = HackathonRecommender(hacks, config=config)
    rec.fit(reference_date=reference_date)
    return rec


# Self-test (python src/recommender.py)

if __name__ == "__main__":
    import json
    from src.preprocessing import load_developers

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("=" * 65)
    print("HackathonRecommender — Self-Test")
    print("=" * 65)

    # Build recommender
    rec = build_recommender()
    print(f"\nFitted on {len(rec.hackathons)} active hackathons")
    print(f"Vocabulary size: {len(rec.get_vocabulary())} terms")

    # ── Test 1: ML developer ──────────────────────────────────────────────
    ml_profile = {
        "technical_skills":       "Python, Machine Learning, Deep Learning, Data Analysis",
        "interests":               "Artificial Intelligence, HealthTech, Social Impact",
        "experience_level":        "Intermediate",
        "preferred_technologies":  "TensorFlow, Scikit-learn, Pandas",
        "preferred_categories":    "AI/ML, HealthTech, Social Impact",
    }
    print("\n── Test 1: ML Developer ──")
    print(f"Skills: {ml_profile['technical_skills']}")
    print(f"Interests: {ml_profile['interests']}")
    results = rec.recommend(ml_profile, top_k=5)
    for r in results:
        print(f"\n  Rank {r['rank']}: {r['title']}")
        print(f"    Similarity:   {r['similarity_score']:.4f}")
        print(f"    Experience:   {r['experience_alignment_score']:.4f}")
        print(f"    Combined:     {r['combined_score']:.4f}")
        print(f"    Skills match: {r['matching_skills']}")
        print(f"    Tech match:   {r['matching_technologies']}")
        print(f"    Summary:      {r['match_summary'][:100]}...")

    # ── Test 2: Web developer ─────────────────────────────────────────────
    web_profile = {
        "technical_skills":       "JavaScript, React, Node.js, CSS, HTML, SQL",
        "interests":               "Web Development, FinTech, E-Commerce",
        "experience_level":        "Advanced",
        "preferred_technologies":  "React, Node.js, PostgreSQL, Express.js",
        "preferred_categories":    "Web Development, FinTech",
    }
    print("\n── Test 2: Web Developer ──")
    print(f"Skills: {web_profile['technical_skills']}")
    results2 = rec.recommend(web_profile, top_k=3)
    for r in results2:
        print(f"  Rank {r['rank']}: {r['title']} | combined={r['combined_score']:.4f}")

    # ── Test 3: Empty profile (graceful degradation) ──────────────────────
    print("\n── Test 3: Empty Profile (edge case) ──")
    empty_results = rec.recommend({}, top_k=3)
    print(f"  Returns {len(empty_results)} results for empty profile (should be > 0)")
    for r in empty_results:
        print(f"  Rank {r['rank']}: {r['title']} | combined={r['combined_score']:.4f}")

    # ── Test 4: Blockchain developer ──────────────────────────────────────
    blockchain_profile = {
        "technical_skills":       "Solidity, JavaScript, Web3.js, Smart Contracts, Ethereum",
        "interests":               "Blockchain, FinTech",
        "experience_level":        "Advanced",
        "preferred_technologies":  "Ethereum, Hardhat, Web3.js",
        "preferred_categories":    "Blockchain",
    }
    print("\n── Test 4: Blockchain Developer ──")
    results4 = rec.recommend(blockchain_profile, top_k=3)
    for r in results4:
        print(f"  Rank {r['rank']}: {r['title']} | combined={r['combined_score']:.4f}")

    # ── Test 5: Score dataframe ───────────────────────────────────────────
    print("\n── Test 5: Full Score DataFrame ──")
    score_df = rec.get_similarity_scores(ml_profile)
    print(score_df[["title", "similarity_score", "combined_score"]].head(5).to_string())

    # ── Test 6: Different weight configs ─────────────────────────────────
    print("\n── Test 6: Custom Weights (skills-only vs balanced) ──")
    skills_only_config = {
        "field_weights":    {"skills": 1, "interests": 0, "technologies": 0, "categories": 0},
        "text_weight":      1.0,
        "experience_weight":0.0,
    }
    balanced_config = {
        "field_weights":    {"skills": 2, "interests": 2, "technologies": 2, "categories": 2},
        "text_weight":      0.7,
        "experience_weight":0.3,
    }
    for label, cfg in [("skills-only", skills_only_config), ("balanced", balanced_config)]:
        rec_exp = build_recommender(config=cfg)
        r = rec_exp.recommend(ml_profile, top_k=1)[0]
        print(f"  [{label:<12}] top-1: {r['title'][:45]:<45} score={r['combined_score']:.4f}")

    # ── Test 7: Top terms for a hackathon ─────────────────────────────────
    print("\n── Test 7: TF-IDF Top Terms ──")
    terms = rec.get_top_terms_for_hackathon(1, top_n=8)
    hack_title = rec.hackathons[rec.hackathons["hackathon_id"] == 1]["title"].values[0]
    print(f"  Hackathon: {hack_title}")
    for term, score in terms:
        print(f"    {term:<35} {score:.4f}")

    # ── Verify recommendation ordering ───────────────────────────────────
    all_scores = rec.get_similarity_scores(ml_profile)
    assert all_scores["combined_score"].is_monotonic_decreasing or \
           all_scores["combined_score"].nunique() == 1, \
           "Scores are not sorted descending!"
    print("\n[PASS] Score ordering verified")

    # ── Verify different profiles get different results ───────────────────
    top1_ml  = rec.recommend(ml_profile,       top_k=1)[0]["title"]
    top1_web = rec.recommend(web_profile,       top_k=1)[0]["title"]
    top1_bc  = rec.recommend(blockchain_profile,top_k=1)[0]["title"]
    assert not (top1_ml == top1_web == top1_bc), \
           "All profiles returned the same top recommendation — no personalisation!"
    print(f"[PASS] Personalisation verified: ML→'{top1_ml[:30]}', "
          f"Web→'{top1_web[:30]}', Blockchain→'{top1_bc[:30]}'")

    print("\n" + "=" * 65)
    print("ALL SELF-TESTS PASSED")
    print("=" * 65)
