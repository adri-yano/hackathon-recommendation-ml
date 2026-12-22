"""
verify_notebook.py
==================
Runs every substantive cell from recommendation_exploration.ipynb
as plain Python so we can confirm correctness without needing Jupyter execute.

This is NOT a replacement for the notebook — it only verifies the logic.
"""

import sys
import os
import warnings
warnings.filterwarnings("ignore")

# Add project root so src.preprocessing is importable
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

from src.preprocessing import (
    load_developers,
    load_hackathons,
    filter_active_hackathons,
    clean_text,
    create_developer_document,
    create_hackathon_document,
    prepare_hackathon_documents,
    experience_similarity,
    get_all_skills,
    get_all_categories,
)

sns.set_theme(style="whitegrid", palette="muted")
PLOT_DIR = os.path.join(project_root, "data")

def save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  Saved: {name}")

print("=" * 60)
print("Notebook Verification Script")
print("=" * 60)

# ── Load data ──────────────────────────────────────────────────────────────
developers = load_developers()
hackathons = load_hackathons()
print(f"\n[LOAD] Developers: {len(developers)} rows | Hackathons: {len(hackathons)} rows")

# ── Missing values / duplicates ───────────────────────────────────────────
assert developers.isnull().sum().sum() == 0, "Developers has null values!"
assert hackathons.isnull().sum().sum() == 0, "Hackathons has null values!"
assert developers.duplicated().sum()   == 0, "Developers has duplicates!"
assert hackathons.duplicated().sum()   == 0, "Hackathons has duplicates!"
print("[CHECK] No null values, no duplicate rows — OK")

# ── Plot 1: Experience levels ─────────────────────────────────────────────
level_order  = ["Beginner", "Intermediate", "Advanced", "Expert"]
level_counts = developers["experience_level"].value_counts().reindex(level_order)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(level_order, level_counts.values, color=sns.color_palette("Blues_d", 4))
axes[0].set_title("Developer Experience Level Distribution")
axes[1].pie(level_counts.values, labels=level_counts.index, autopct="%1.0f%%",
            colors=sns.color_palette("Blues_d", 4))
axes[1].set_title("Experience Level Proportions")
plt.tight_layout()
save(fig, "plot_01_experience_levels.png")

# ── Plot 2: Difficulty levels ──────────────────────────────────────────────
diff_order  = ["Entry-level", "Intermediate", "Advanced", "Professional"]
diff_counts = hackathons["difficulty_level"].value_counts().reindex(diff_order)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(diff_order, diff_counts.values, color=sns.color_palette("Oranges_d", 4))
axes[0].set_title("Hackathon Difficulty Level Distribution")
axes[1].pie(diff_counts.values, labels=diff_counts.index, autopct="%1.0f%%",
            colors=sns.color_palette("Oranges_d", 4))
axes[1].set_title("Difficulty Level Proportions")
plt.tight_layout()
save(fig, "plot_02_difficulty_levels.png")

# ── Plot 3: Top skills ─────────────────────────────────────────────────────
all_skills_flat = []
for s in developers["technical_skills"]:
    all_skills_flat.extend([x.strip() for x in s.split(",") if x.strip()])
skill_counts = Counter(all_skills_flat)
top20 = pd.DataFrame(skill_counts.most_common(20), columns=["skill", "count"])
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top20["skill"][::-1], top20["count"][::-1],
        color=sns.color_palette("viridis", 20))
ax.set_title("Top 20 Technical Skills Across All Developers", fontweight="bold")
plt.tight_layout()
save(fig, "plot_03_top_skills.png")
print(f"[EDA]  Unique skills in dataset: {len(skill_counts)}")

# ── Plot 4: Hackathon categories ───────────────────────────────────────────
all_cats_flat = []
for c in hackathons["categories"]:
    all_cats_flat.extend([x.strip() for x in c.split(",") if x.strip()])
cat_counts = Counter(all_cats_flat)
top15 = pd.DataFrame(cat_counts.most_common(15), columns=["category", "count"])
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(top15["category"][::-1], top15["count"][::-1],
        color=sns.color_palette("Set2", 15))
ax.set_title("Most Common Hackathon Categories", fontweight="bold")
plt.tight_layout()
save(fig, "plot_04_categories.png")

# ── Plot 5: Geographic distribution ───────────────────────────────────────
is_eth = hackathons["location"].str.contains("Ethiopia")
loc_summary = pd.Series({"Ethiopian": is_eth.sum(), "International": (~is_eth).sum()})
loc_counts  = hackathons["location"].value_counts().head(10)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].pie(loc_summary.values, labels=loc_summary.index, autopct="%1.0f%%",
            colors=["#2ecc71", "#3498db"])
axes[0].set_title("Ethiopian vs International")
axes[1].barh(loc_counts.index[::-1], loc_counts.values[::-1],
             color=sns.color_palette("Paired", 10))
axes[1].set_title("Top 10 Locations")
plt.tight_layout()
save(fig, "plot_05_locations.png")

# ── Plot 6: Active vs expired ──────────────────────────────────────────────
today = datetime.now().strftime("%Y-%m-%d")
hackathons["is_active"] = hackathons["deadline"] >= today
status = hackathons["is_active"].map({True: "Active", False: "Expired"}).value_counts()
active_count  = status.get("Active",  0)
expired_count = status.get("Expired", 0)
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Active", "Expired"], [active_count, expired_count],
       color=["#2ecc71", "#e74c3c"])
ax.set_title("Active vs Expired Hackathons", fontweight="bold")
plt.tight_layout()
save(fig, "plot_06_active_expired.png")
print(f"[EDA]  Active: {active_count} | Expired: {expired_count}")

# ── Plot 7: Skills per developer by level ─────────────────────────────────
developers["skill_count"] = developers["technical_skills"].apply(
    lambda s: len([x.strip() for x in s.split(",") if x.strip()])
)
fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(data=developers, x="experience_level", y="skill_count",
            order=level_order, palette="Blues", ax=ax)
ax.set_title("Number of Skills per Developer by Experience Level", fontweight="bold")
plt.tight_layout()
save(fig, "plot_07_skills_per_level.png")
print("[EDA]  Skill count per experience level:")
print(developers.groupby("experience_level")["skill_count"].describe()
      .reindex(level_order).round(1)[["mean","min","max"]].to_string())

# ── Clean text demo ────────────────────────────────────────────────────────
test_cases = [
    ("Python, Machine Learning, REST API", "python machine learning rest api"),
    ("AI/ML, HealthTech",                  "ai ml healthtech"),
    ("Docker; Kubernetes | AWS",           "docker kubernetes aws"),
]
for raw, expected in test_cases:
    result = clean_text(raw)
    assert result == expected, f"clean_text failed: '{raw}' → '{result}' (expected '{expected}')"
print("\n[CLEAN] All clean_text assertions passed")

# ── Document construction ──────────────────────────────────────────────────
sample_dev  = developers.iloc[0].to_dict()
dev_doc     = create_developer_document(sample_dev)
sample_hack = hackathons.iloc[0].to_dict()
hack_doc    = create_hackathon_document(sample_hack)
assert len(dev_doc)  > 50, "Developer document too short"
assert len(hack_doc) > 50, "Hackathon document too short"
print(f"[DOC]  Developer document tokens: {len(dev_doc.split())}")
print(f"[DOC]  Hackathon  document tokens: {len(hack_doc.split())}")

# ── TF-IDF ─────────────────────────────────────────────────────────────────
active_hacks  = filter_active_hackathons(hackathons.drop(columns=["is_active"]))
hack_docs     = prepare_hackathon_documents(active_hacks)
vectorizer    = TfidfVectorizer(
    max_features=500, ngram_range=(1, 2),
    min_df=1, max_df=0.85, sublinear_tf=True,
)
hack_matrix   = vectorizer.fit_transform(hack_docs)
vocab         = vectorizer.get_feature_names_out()
idf_values    = vectorizer.idf_

print(f"\n[TFIDF] Matrix shape     : {hack_matrix.shape}")
print(f"[TFIDF] Vocabulary size  : {len(vocab)}")
print(f"[TFIDF] Non-zero entries : {hack_matrix.nnz}")
print(f"[TFIDF] Sparsity         : {1 - hack_matrix.nnz/(hack_matrix.shape[0]*hack_matrix.shape[1]):.1%}")

# ── Plot 9: IDF distribution ───────────────────────────────────────────────
idf_df = pd.DataFrame({"term": vocab, "idf": idf_values})
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(idf_values, bins=30, color="steelblue", edgecolor="white")
axes[0].axvline(np.median(idf_values), color="red", linestyle="--")
axes[0].set_title("Distribution of IDF Values", fontweight="bold")
top_idf = idf_df.nlargest(20, "idf")
axes[1].barh(top_idf["term"][::-1], top_idf["idf"][::-1], color="steelblue")
axes[1].set_title("Top 20 Most Distinctive Terms", fontweight="bold")
plt.tight_layout()
save(fig, "plot_09_idf_distribution.png")

# ── Plot 10: TF-IDF terms per hackathon ───────────────────────────────────
def top_terms(idx, matrix, features, n=10):
    row = matrix[idx].toarray()[0]
    top_idx = row.argsort()[::-1][:n]
    return [(features[i], row[i]) for i in top_idx if row[i] > 0]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes = axes.flatten()
samples = [0, 2, 7, min(15, len(active_hacks)-1)]
for ax, idx in zip(axes, samples):
    terms = top_terms(idx, hack_matrix, vocab)
    if terms:
        words  = [t[0] for t in terms[::-1]]
        scores = [t[1] for t in terms[::-1]]
        ax.barh(words, scores, color="steelblue")
        ax.set_title(active_hacks.iloc[idx]["title"][:40], fontsize=9, fontweight="bold")
plt.suptitle("Top TF-IDF Terms per Hackathon", fontsize=12, fontweight="bold")
plt.tight_layout()
save(fig, "plot_10_tfidf_terms.png")

# ── Cosine similarity ──────────────────────────────────────────────────────
ml_dev  = developers[developers["interests"].str.contains("Machine Learning", case=False)
                     ].iloc[0].to_dict()
ml_doc  = create_developer_document(ml_dev)
ml_vec  = vectorizer.transform([ml_doc])
sims    = cosine_similarity(ml_vec, hack_matrix).flatten()
results = active_hacks[["hackathon_id","title","difficulty_level","categories"]].copy()
results["similarity_score"] = sims
results = results.sort_values("similarity_score", ascending=False).reset_index(drop=True)

print(f"\n[SIM]  Developer: {ml_dev['name']}")
print(f"[SIM]  Top recommendation: {results.iloc[0]['title']} "
      f"(score: {results.iloc[0]['similarity_score']:.4f})")

assert results.iloc[0]["similarity_score"] > results.iloc[-1]["similarity_score"], \
    "Ranking order is wrong!"

# Plot 11
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(sims, bins=20, color="steelblue", edgecolor="white")
axes[0].set_title("Distribution of Similarity Scores")
top10 = results.head(10)
short = [t[:30]+"..." if len(t)>30 else t for t in top10["title"]]
axes[1].barh(short[::-1], top10["similarity_score"][::-1], color="steelblue")
axes[1].set_xlabel("Similarity Score")
axes[1].set_title(f"Top 10 Recommendations")
plt.tight_layout()
save(fig, "plot_11_similarity_scores.png")

# ── Experience alignment matrix ────────────────────────────────────────────
dev_lvls  = ["Beginner", "Intermediate", "Advanced", "Expert"]
hack_lvls = ["Entry-level", "Intermediate", "Advanced", "Professional"]
mat = np.zeros((4, 4))
for i, dl in enumerate(dev_lvls):
    for j, hl in enumerate(hack_lvls):
        mat[i][j] = experience_similarity(dl, hl)

sim_df = pd.DataFrame(mat, index=dev_lvls, columns=hack_lvls)
fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(sim_df, annot=True, fmt=".2f", cmap="RdYlGn",
            vmin=0, vmax=1, linewidths=0.5, ax=ax)
ax.set_title("Experience ↔ Difficulty Alignment Score", fontweight="bold")
plt.tight_layout()
save(fig, "plot_12_experience_alignment.png")

# Assertions on experience similarity
assert experience_similarity("Intermediate", "Intermediate") == 1.0
assert experience_similarity("Beginner",     "Professional") == 0.0
assert experience_similarity("Advanced",     "Advanced")     == 1.0
print("\n[EXP]  All experience similarity assertions passed")

# ── Plot 8: Interest × category heatmap ───────────────────────────────────
dev_int_counts = Counter()
for row in developers["interests"]:
    for item in row.split(","):
        item = item.strip()
        if item:
            dev_int_counts[item] += 1

hack_cat_counts = Counter()
for row in hackathons["categories"]:
    for item in row.split(","):
        item = item.strip()
        if item:
            hack_cat_counts[item] += 1

top_di  = [x[0] for x in dev_int_counts.most_common(10)]
top_hc  = [x[0] for x in hack_cat_counts.most_common(10)]
mat_hm  = np.zeros((len(top_di), len(top_hc)))
for i, interest in enumerate(top_di):
    for j, category in enumerate(top_hc):
        ic = interest.lower().replace("/", " ").replace("-", " ")
        cc = category.lower().replace("/", " ").replace("-", " ")
        if any(w in cc for w in ic.split()) or any(w in ic for w in cc.split()):
            mat_hm[i][j] = dev_int_counts[interest] * hack_cat_counts[category]

overlap_df = pd.DataFrame(mat_hm, index=top_di, columns=top_hc)
fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(overlap_df, annot=True, fmt=".0f", cmap="YlOrRd",
            linewidths=0.5, ax=ax)
ax.set_title("Developer Interests vs Hackathon Categories — Overlap Score",
             fontweight="bold")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
save(fig, "plot_08_interest_heatmap.png")

# ── Final summary ──────────────────────────────────────────────────────────
print()
print("=" * 60)
print("ALL NOTEBOOK CELLS VERIFIED SUCCESSFULLY")
plots_saved = [f for f in os.listdir(PLOT_DIR) if f.startswith("plot_")]
print(f"Plots generated: {len(plots_saved)}")
for p in sorted(plots_saved):
    print(f"  {p}")
print("=" * 60)
