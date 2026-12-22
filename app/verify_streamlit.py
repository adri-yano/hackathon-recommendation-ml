"""
verify_streamlit.py
===================
Verifies that all non-UI logic in streamlit_app.py works correctly
without launching a browser.  Tests every helper function.
"""

import sys, os, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Mock streamlit before importing the app ───────────────────────────────────
# This lets us test all the helper functions without a running Streamlit server.
from unittest.mock import MagicMock, patch
import types

# Build a minimal mock of the streamlit module
st_mock = types.ModuleType("streamlit")
for attr in [
    "set_page_config", "markdown", "sidebar", "columns", "tabs",
    "text_input", "selectbox", "multiselect", "number_input",
    "select_slider", "slider", "radio", "button", "expander",
    "container", "spinner", "info", "warning", "success",
    "caption", "dataframe", "metric", "pyplot", "cache_data",
    "cache_resource", "session_state",
]:
    setattr(st_mock, attr, MagicMock(return_value=MagicMock()))

# cache decorators must return the original function unchanged
st_mock.cache_data     = lambda f: f
st_mock.cache_resource = lambda f: f
st_mock.session_state  = {}

sys.modules["streamlit"] = st_mock

# Now import functions from the app
import importlib.util
app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "streamlit_app.py")
spec = importlib.util.spec_from_file_location("streamlit_app", app_path)
app  = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

print("=" * 60)
print("Streamlit App — Logic Verification")
print("=" * 60)

# ── Test 1: score_color and score_label ───────────────────────────────────────
assert app.score_color(0.80) == "score-high"
assert app.score_color(0.40) == "score-medium"
assert app.score_color(0.10) == "score-low"
assert "Strong"   in app.score_label(0.80)
assert "Moderate" in app.score_label(0.40)
assert "Weak"     in app.score_label(0.10)
print("[PASS] score_color and score_label")

# ── Test 2: render_tags ───────────────────────────────────────────────────────
html = app.render_tags(["Python", "React"], "tag-green")
assert "Python" in html and "React" in html
assert "tag-green" in html

empty_html = app.render_tags([], "tag")
assert "none" in empty_html.lower()
print("[PASS] render_tags")

# ── Test 3: load_data ─────────────────────────────────────────────────────────
devs, hacks = app.load_data()
assert len(devs)  == 80, f"Expected 80 developers, got {len(devs)}"
assert len(hacks) == 46, f"Expected 46 hackathons, got {len(hacks)}"
print(f"[PASS] load_data  — {len(devs)} developers, {len(hacks)} hackathons")

# ── Test 4: get_recommender ───────────────────────────────────────────────────
rec = app.get_recommender(0.85, 0.15, 4, 3, 2, 1, 500)
assert rec._is_fitted, "Recommender not fitted"
assert len(rec.hackathons) == 33, f"Expected 33 active, got {len(rec.hackathons)}"
print(f"[PASS] get_recommender — fitted on {len(rec.hackathons)} active hackathons")

# ── Test 5: recommend via recommender ─────────────────────────────────────────
test_profile = {
    "technical_skills":       "Python, Machine Learning",
    "interests":               "AI, HealthTech",
    "experience_level":        "Intermediate",
    "preferred_technologies":  "TensorFlow, Pandas",
    "preferred_categories":    "AI/ML, HealthTech",
}
results = rec.recommend(test_profile, top_k=5)
assert len(results) == 5
assert all(0 <= r["combined_score"] <= 1 for r in results)
scores = [r["combined_score"] for r in results]
assert scores == sorted(scores, reverse=True), "Results not sorted"
print(f"[PASS] recommend — top-5 results, sorted by combined score")
print(f"       Top result: {results[0]['title'][:50]}  "
      f"(score={results[0]['combined_score']:.4f})")

# ── Test 6: full ranking ──────────────────────────────────────────────────────
score_df = rec.get_similarity_scores(test_profile)
assert len(score_df) == 33
assert "combined_score" in score_df.columns
print(f"[PASS] get_similarity_scores — {len(score_df)} rows returned")

# ── Test 7: explanation fields ────────────────────────────────────────────────
r = results[0]
assert isinstance(r["matching_skills"],       list)
assert isinstance(r["matching_interests"],    list)
assert isinstance(r["matching_technologies"], list)
assert isinstance(r["experience_match_label"],str)
assert isinstance(r["match_summary"],         str)
print(f"[PASS] explanation fields present")
print(f"       Matching skills:  {r['matching_skills']}")
print(f"       Matching tech:    {r['matching_technologies']}")
print(f"       Experience:       {r['experience_match_label']}")

# ── Test 8: empty profile ─────────────────────────────────────────────────────
empty_results = rec.recommend({}, top_k=3)
assert len(empty_results) > 0
print(f"[PASS] empty profile returns {len(empty_results)} results (graceful)")

# ── Test 9: config variations ─────────────────────────────────────────────────
rec_skills_only = app.get_recommender(1.0, 0.0, 4, 0, 0, 0, 500)
rec_balanced    = app.get_recommender(0.6, 0.4, 2, 2, 2, 2, 300)
r1 = rec_skills_only.recommend(test_profile, top_k=1)[0]["title"]
r2 = rec_balanced.recommend(test_profile,    top_k=1)[0]["title"]
print(f"[PASS] config variations — skills_only top-1: '{r1[:35]}', "
      f"balanced top-1: '{r2[:35]}'")

# ── Test 10: score chart data integrity ───────────────────────────────────────
# Verify the data structure render_score_chart expects is present
for r in results:
    assert "similarity_score"           in r
    assert "experience_alignment_score" in r
    assert "combined_score"             in r
    assert "title"                      in r
    assert "deadline"                   in r
print("[PASS] all required result fields present for chart rendering")

print()
print("=" * 60)
print("ALL STREAMLIT LOGIC TESTS PASSED")
print("=" * 60)
