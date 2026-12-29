"""
verify_streamlit.py
===================
Verifies that all non-UI logic in streamlit_app.py works correctly
without launching a browser.  Tests every helper function.
"""

import sys, os, warnings
warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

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
from src.preprocessing import filter_active_hackathons

expected_active = len(filter_active_hackathons(hacks))
assert len(rec.hackathons) == expected_active, (
    f"Recommender active pool ({len(rec.hackathons)}) must match the "
    f"CSV-derived active count ({expected_active})"
)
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
assert len(score_df) == expected_active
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

# ── Test 11: widget-key regression guard ──────────────────────────────────────
# Streamlit derives element IDs from label+type when no explicit key is given.
# Any widget that can mount more than once in one run (custom-profile form is
# mounted for the main form AND the comparison form) must carry a distinct
# explicit key, otherwise Streamlit raises StreamlitDuplicateElementId.
import re as _re

with open(app_path, encoding="utf-8") as fh:
    ui_src = fh.read()

widget_pat = (
    r"st\.(?:sidebar\.)?(?:text_input|selectbox|multiselect|slider|"
    r"number_input|select_slider|radio|button|checkbox|text_area)\("
)
src_lines = ui_src.splitlines()
missing_key = []
for idx, line in enumerate(src_lines):
    if _re.search(widget_pat, line):
        window = "\n".join(src_lines[idx: idx + 10])
        if "key" not in window:
            missing_key.append((idx + 1, line.strip()))
assert not missing_key, (
    "Interactive Streamlit widgets without an explicit key= "
    "(duplicate-ID risk): " + str(missing_key)
)
print(f"[PASS] every interactive widget declares an explicit key= "
      f"({len([l for l in src_lines if _re.search(widget_pat, l)])} widget calls checked)")

# Both mount points of the custom-profile form must pass distinct prefixes.
custom_calls = [
    l for l in src_lines if "tab_custom_profile(" in l and "def tab_custom_profile" not in l
]
assert len(custom_calls) >= 2, "Expected at least two tab_custom_profile call sites"
prefixes = [
    _re.search(r'key_prefix="([^"]+)"', "\n".join(src_lines[max(0, i): i + 3])).group(1)
    for i, l in enumerate(src_lines) if "tab_custom_profile(" in l and "def " not in l
]
assert len(set(prefixes)) == len(prefixes) >= 2, (
    f"tab_custom_profile call sites must use distinct key_prefix values, got {prefixes}"
)
print(f"[PASS] custom-profile form mounted with distinct key prefixes: {prefixes}")

# The per-recommendation expander is rendered once per card inside a loop, so
# its element key must vary with rank.
assert any(
    'rec_why_expander_' in l for l in src_lines
), "Card expander must use a rank-scoped key to avoid duplicate element IDs"
print("[PASS] per-card explanation expander uses rank-scoped keys")

# ── Test 12: session-state staleness contract ────────────────────────────────
# Displayed recommendations must always correspond to the currently selected
# profile and sidebar configuration.

base_profile = {
    "technical_skills":       "Python, Machine Learning",
    "interests":               "AI, HealthTech",
    "experience_level":        "Intermediate",
    "preferred_technologies":  "TensorFlow",
    "preferred_categories":    "AI/ML",
}
base_cfg = {
    "top_k": 5, "text_w": 0.85, "exp_w": 0.15,
    "skills_w": 4, "interests_w": 3, "tech_w": 2, "cats_w": 1, "vocab": 500,
}

sig = app.profile_signature(base_profile)
assert app.profile_signature(dict(base_profile)) == sig
assert app.profile_signature({**base_profile, "name": "Someone Else"}) == sig, (
    "Display-only fields such as name must not affect result identity"
)
edited_profile = {**base_profile, "technical_skills": "Python, Machine Learning, SQL"}
assert app.profile_signature(edited_profile) != sig

cfg_sig = app.config_signature(base_cfg)
assert app.config_signature(dict(base_cfg)) == cfg_sig
assert app.config_signature({**base_cfg, "top_k": 10}) != cfg_sig
assert app.config_signature({**base_cfg, "vocab": 300}) != cfg_sig
assert app.config_signature({**base_cfg, "skills_w": 2}) != cfg_sig
print("[PASS] profile/config signatures detect edits and ignore display-only fields")

session = {
    "last_profile_sig": sig,
    "last_config_sig":  cfg_sig,
    "profile": base_profile,
    "results": ["placeholder"],
}
assert app.results_are_stale(session, base_profile, base_cfg) is False
assert app.results_are_stale(session, edited_profile, base_cfg) is True
assert app.results_are_stale(session, base_profile, {**base_cfg, "top_k": 3}) is True
assert app.results_are_stale({}, base_profile, base_cfg) is True
print("[PASS] staleness detection covers profile, top_k, weights, boosts, vocab")

app.clear_stored_recommendations(session)
assert session == {}, "Clearing must remove all cached recommendation state"
print("[PASS] mode-change clearing removes every stored recommendation key")

for required in (
    "results_are_stale(st.session_state, profile, cfg)",
    "clear_stored_recommendations(st.session_state)",
    "rec.recommend(profile, top_k=cfg[\"top_k\"])",
    "render_comparison(rec, profile, profile_b, cfg[\"top_k\"])",
):
    assert required in ui_src, (
        f"main() must keep results tied to the current profile/config: missing {required}"
    )
assert 'st.session_state["results"]' in ui_src and (
    'st.session_state.get("results")' not in ui_src
), "Rendering must consume freshly computed results, not a possibly stale copy"
assert "active_about" in ui_src, (
    "About tab must derive the active-hackathon count dynamically instead of "
    "hardcoding a catalogue size"
)
print("[PASS] main() recomputes per current profile/config; About count is dynamic")

print()
print("=" * 60)
print("ALL STREAMLIT LOGIC TESTS PASSED")
print("=" * 60)
