"""
integration_check.py
====================
End-to-end integration check: load real CSV data, run recommendations
for 5 different developer profiles, and assert quality properties.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import load_developers, load_hackathons, filter_active_hackathons
from src.recommender   import build_recommender

print("=" * 65)
print("Integration Check — End-to-End")
print("=" * 65)

developers = load_developers()
hackathons = load_hackathons()
active     = filter_active_hackathons(hackathons)

print(f"\nDataset: {len(developers)} developers | "
      f"{len(hackathons)} hackathons ({len(active)} active)")

rec = build_recommender()
print(f"Recommender fitted on {len(rec.hackathons)} active hackathons\n")

# Test on 5 real developers from CSV
test_ids = [1, 10, 25, 50, 75]
for dev_id in test_ids:
    row     = developers[developers["developer_id"] == dev_id].iloc[0]
    profile = row.to_dict()
    results = rec.recommend(profile, top_k=5)

    print(f"Developer {dev_id:2d}: {row['name']:<25} "
          f"({row['experience_level']:<14}) | "
          f"Skills: {row['technical_skills'][:55]}...")
    print(f"  Top recommendations:")
    for r in results[:3]:
        print(f"    [{r['rank']}] {r['title']:<50} "
              f"combined={r['combined_score']:.3f}  "
              f"skills_match={r['matching_skills'][:2]}")

    # Quality assertions per developer
    assert len(results) > 0,                    "No results returned"
    assert len(results) <= 5,                   "Too many results"
    scores = [r["combined_score"] for r in results]
    assert scores == sorted(scores, reverse=True), "Scores not sorted"
    for r in results:
        assert 0.0 <= r["similarity_score"] <= 1.0, "Similarity out of range"
        assert 0.0 <= r["combined_score"]   <= 1.0, "Combined score out of range"
    print()

# Verify personalisation across all 5
top1_titles = set()
for dev_id in test_ids:
    row     = developers[developers["developer_id"] == dev_id].iloc[0]
    results = rec.recommend(row.to_dict(), top_k=1)
    if results:
        top1_titles.add(results[0]["title"])

assert len(top1_titles) > 1, "All 5 developers got the same top recommendation!"
print(f"[PASS] Personalisation: {len(top1_titles)} distinct top-1 titles across 5 developers")

# Verify expiry filter
all_deadlines = [r["deadline"] for r in rec.recommend(
    developers.iloc[0].to_dict(), top_k=100)]
from datetime import datetime
today = datetime.now().strftime("%Y-%m-%d")
expired = [d for d in all_deadlines if d < today]
assert len(expired) == 0, f"Expired hackathons in results: {expired}"
print(f"[PASS] Expiry filter: 0 expired hackathons in any result")

# Verify empty profile still returns results (graceful degradation)
empty_results = rec.recommend({}, top_k=5)
assert len(empty_results) > 0, "Empty profile returned no results"
print(f"[PASS] Empty profile returns {len(empty_results)} results (graceful)")

# Verify unknown skill does not crash
unknown_results = rec.recommend(
    {"technical_skills": "QuantumFizzBuzz, HoloScript"},
    top_k=3
)
assert isinstance(unknown_results, list), "Unknown skills caused a crash"
print(f"[PASS] Unknown skills handled gracefully ({len(unknown_results)} results)")

print("\n" + "=" * 65)
print("ALL INTEGRATION CHECKS PASSED")
print("=" * 65)
