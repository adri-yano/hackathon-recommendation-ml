"""
streamlit_app.py
================
Interactive web interface for the Hackathon Recommendation System.

Run with:
    streamlit run app/streamlit_app.py

The app shares the same recommendation engine as the FastAPI service —
no business logic lives here, only UI code.
"""

import sys
import os


_APP_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st
from datetime import datetime

from src.preprocessing import (
    load_developers,
    load_hackathons,
    get_all_skills,
    get_all_categories,
    get_all_technologies,
)
from src.recommender import build_recommender, DEFAULT_CONFIG


st.set_page_config(
    page_title="Hackathon Recommender",
        layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>
    .score-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 0.85rem;
        margin-right: 6px;
    }
    .score-high   { background:#d4edda; color:#155724; }
    .score-medium { background:#fff3cd; color:#856404; }
    .score-low    { background:#f8d7da; color:#721c24; }


    .rec-card {
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
        background: #ffffff;
    }
    .rec-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #212529;
        margin-bottom: 4px;
    }
    .tag {
        display: inline-block;
        background: #e9ecef;
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 0.78rem;
        margin: 2px 2px 2px 0;
        color: #495057;
    }
    .tag-green  { background:#d4edda; color:#155724; }
    .tag-blue   { background:#cce5ff; color:#004085; }
    .tag-orange { background:#ffeeba; color:#856404; }


    .disclaimer {
        background: #fff8e1;
        border-left: 4px solid #ffc107;
        padding: 10px 14px;
        border-radius: 4px;
        font-size: 0.85rem;
        color: #5d4037;
        margin-bottom: 12px;
    }


    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #343a40;
        border-bottom: 2px solid #dee2e6;
        padding-bottom: 4px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load both CSV files once and cache the result."""
    devs  = load_developers()
    hacks = load_hackathons()
    return devs, hacks


@st.cache_resource
def get_recommender(text_w, exp_w, skills_w, interests_w, tech_w, cats_w, vocab):
    """
    Build and cache the recommender for a given config.
    Streamlit recreates this only when the config changes.
    """
    cfg = {
        "text_weight":        text_w,
        "experience_weight":  exp_w,
        "field_weights": {
            "skills":       skills_w,
            "interests":    interests_w,
            "technologies": tech_w,
            "categories":   cats_w,
        },
        "tfidf_max_features": vocab,
    }
    return build_recommender(config=cfg)


PROFILE_FIELDS = (
    "technical_skills",
    "interests",
    "experience_level",
    "preferred_technologies",
    "preferred_categories",
)

CONFIG_FIELDS = (
    "top_k",
    "text_w",
    "exp_w",
    "skills_w",
    "interests_w",
    "tech_w",
    "cats_w",
    "vocab",
)


def profile_signature(profile: dict) -> tuple:
    """Identity of the recommendation-relevant profile content."""
    return tuple(str(profile.get(field, "")).strip() for field in PROFILE_FIELDS)


def config_signature(cfg: dict) -> tuple:
    """Identity of the sidebar settings that affect recommendation output."""
    return tuple(cfg[field] for field in CONFIG_FIELDS)


def results_are_stale(session: dict, profile: dict, cfg: dict) -> bool:
    """True when stored results were produced under a different profile/config."""
    return (
        session.get("last_profile_sig") != profile_signature(profile)
        or session.get("last_config_sig") != config_signature(cfg)
    )


def clear_stored_recommendations(session: dict) -> None:
    """Drop cached recommendation state (used when the profile source changes)."""
    for key in ("profile", "results", "last_profile_sig", "last_config_sig"):
        session.pop(key, None)


def score_color(score: float) -> str:
    if score >= 0.55:
        return "score-high"
    elif score >= 0.30:
        return "score-medium"
    return "score-low"


def score_label(score: float) -> str:
    if score >= 0.55:
        return "Strong match"
    elif score >= 0.30:
        return "Moderate match"
    return "Weak match"


def render_score_bar(score: float, label: str = "", width: int = 300):
    """Render a coloured horizontal bar for a similarity score."""
    pct  = int(score * 100)
    if score >= 0.55:
        colour = "#28a745"
    elif score >= 0.30:
        colour = "#ffc107"
    else:
        colour = "#dc3545"

    st.markdown(
        f"""
        <div style="margin-bottom:4px;">
          <span style="font-size:0.8rem;color:#666;">{label}</span>
          <div style="background:#e9ecef;border-radius:4px;height:10px;
                      width:{width}px;display:inline-block;margin-left:6px;
                      vertical-align:middle;">
            <div style="background:{colour};border-radius:4px;height:10px;
                        width:{min(pct,100)}%;"></div>
          </div>
          <span style="font-size:0.82rem;font-weight:600;margin-left:6px;">
            {score:.3f}
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tags(items: list, css_class: str = "tag"):
    """Render a list of items as inline tags."""
    if not items:
        return "<em style='color:#aaa;font-size:0.8rem;'>none detected</em>"
    return " ".join(f'<span class="{css_class}">{t}</span>' for t in items)


def build_sidebar(developers: pd.DataFrame) -> dict:
    """
    Render the sidebar and return the user's configuration choices.

    Returns
    -------
    dict with keys: mode, top_k, weight config, profile data
    """
    st.sidebar.markdown("## :material/tune: Settings")


    top_k = st.sidebar.slider(
        "Number of recommendations",
        min_value=1, max_value=15, value=5, step=1,
        help="How many hackathons to recommend.",
        key="sb_top_k",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### :material/psychology: Algorithm Configuration")
    st.sidebar.markdown(
        "<small>These control how much each signal contributes to the "
        "combined score. Experiment to see how results change.</small>",
        unsafe_allow_html=True,
    )

    text_w = st.sidebar.slider(
        "Text similarity weight",
        0.0, 1.0, 0.85, 0.05,
        help="Weight of TF-IDF cosine similarity in the combined score.",
        key="sb_text_weight",
    )
    exp_w = round(1.0 - text_w, 2)
    st.sidebar.markdown(
        f"<small>Experience alignment weight: **{exp_w}** "
        f"(auto = 1 − text weight)</small>",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("#### Field boost repetitions")
    st.sidebar.markdown(
        "<small>Higher = that field influences TF-IDF more.</small>",
        unsafe_allow_html=True,
    )
    skills_w    = st.sidebar.number_input("Skills",       1, 8, 4, key="sb_boost_skills")
    interests_w = st.sidebar.number_input("Interests",    0, 8, 3, key="sb_boost_interests")
    tech_w      = st.sidebar.number_input("Technologies", 0, 8, 2, key="sb_boost_tech")
    cats_w      = st.sidebar.number_input("Categories",   0, 8, 1, key="sb_boost_cats")

    vocab = st.sidebar.select_slider(
        "TF-IDF vocabulary size",
        options=[100, 200, 300, 500, 750, 1000],
        value=500,
        key="sb_vocab_size",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### :material/info: System Information")
    st.sidebar.markdown(
        "**Algorithm:** Content-Based Filtering  \n"
        "**Vectorisation:** TF-IDF  \n"
        "**Similarity:** Cosine similarity  \n"
        "**Dataset:** Synthetic (academic demo)  \n"
        "**Python:** 3.14 · scikit-learn 1.9"
    )

    return {
        "top_k":      top_k,
        "text_w":     text_w,
        "exp_w":      exp_w,
        "skills_w":   skills_w,
        "interests_w":interests_w,
        "tech_w":     tech_w,
        "cats_w":     cats_w,
        "vocab":      vocab,
    }


def tab_select_profile(developers: pd.DataFrame) -> dict:
    """Let the user pick an existing developer profile."""
    st.markdown("#### Select a developer from the dataset")


    col_search, col_filter = st.columns([2, 1])
    with col_search:
        search = st.text_input("Search by name", placeholder="e.g. Abebe",
                               key="sel_search_name")
    with col_filter:
        level_filter = st.selectbox(
            "Filter by level",
            ["All", "Beginner", "Intermediate", "Advanced", "Expert"],
            key="sel_filter_level",
        )

    filtered = developers.copy()
    if search.strip():
        filtered = filtered[
            filtered["name"].str.contains(search.strip(), case=False)
        ]
    if level_filter != "All":
        filtered = filtered[filtered["experience_level"] == level_filter]

    if filtered.empty:
        st.warning("No developers match your search.")
        return {}


    display_names = [
        f"[{row.developer_id:02d}] {row.name}  —  {row.experience_level}"
        for _, row in filtered.iterrows()
    ]
    choice = st.selectbox("Developer", display_names, key="sel_developer_choice")
    dev_id = int(choice.split("]")[0].strip("["))
    row    = developers[developers["developer_id"] == dev_id].iloc[0]


    st.markdown("##### Profile preview")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Name:** {row['name']}")
        st.markdown(f"**Experience:** {row['experience_level']}")
        st.markdown(f"**Skills:** {row['technical_skills']}")
    with c2:
        st.markdown(f"**Interests:** {row['interests']}")
        st.markdown(f"**Technologies:** {row['preferred_technologies']}")
        st.markdown(f"**Categories:** {row['preferred_categories']}")

    return row.to_dict()


def tab_custom_profile(
    developers: pd.DataFrame,
    hackathons: pd.DataFrame,
    key_prefix: str = "main",
) -> dict:
    """Let the user build a custom developer profile.

    Every widget receives an explicit, prefix-scoped `key` so that this form
    can safely be mounted more than once in the same script run (main form
    and the profile-comparison form). Without distinct keys, Streamlit derives
    identical automatic element IDs for both mounts and raises
    StreamlitDuplicateElementId on the next interaction.
    """
    st.markdown("#### Build a custom profile")

    all_skills = get_all_skills(developers)
    all_cats   = get_all_categories(hackathons)
    all_tech   = sorted(set(
        t.strip()
        for ts in hackathons["technologies"]
        for t  in ts.split(",")
        if t.strip()
    ))

    col1, col2 = st.columns(2)

    with col1:
        name = st.text_input("Name (optional)", placeholder="Your name",
                             key=f"{key_prefix}_name")
        exp_level = st.selectbox(
            "Experience level",
            ["Beginner", "Intermediate", "Advanced", "Expert"],
            index=1,
            key=f"{key_prefix}_experience_level",
        )
        selected_skills = st.multiselect(
            "Technical skills",
            options=all_skills,
            default=["Python", "Machine Learning"]
                    if "Python" in all_skills else all_skills[:2],
            help="Select all skills you have.",
            key=f"{key_prefix}_skills",
        )
        custom_skills = st.text_input(
            "Or type skills not in the list (comma-separated)",
            placeholder="e.g. Rust, WebAssembly",
            key=f"{key_prefix}_skills_freetext",
        )

    with col2:
        selected_interests = st.multiselect(
            "Interests",
            options=sorted(set(
                i.strip()
                for row in developers["interests"]
                for i   in row.split(",")
                if i.strip()
            )),
            default=["Artificial Intelligence", "Social Impact"],
            key=f"{key_prefix}_interests",
        )
        selected_tech = st.multiselect(
            "Preferred technologies",
            options=all_tech,
            default=["TensorFlow", "Pandas"]
                    if "TensorFlow" in all_tech else all_tech[:2],
            key=f"{key_prefix}_preferred_tech",
        )
        selected_cats = st.multiselect(
            "Preferred categories",
            options=all_cats,
            default=["AI/ML", "HealthTech"]
                    if "AI/ML" in all_cats else all_cats[:2],
            key=f"{key_prefix}_preferred_categories",
        )


    all_chosen_skills = list(selected_skills)
    if custom_skills.strip():
        all_chosen_skills += [s.strip() for s in custom_skills.split(",") if s.strip()]

    if not all_chosen_skills:
        st.info("Select at least one skill to get personalised recommendations.")

    profile = {
        "name":                   name or "Custom Profile",
        "technical_skills":       ", ".join(all_chosen_skills),
        "interests":               ", ".join(selected_interests),
        "experience_level":        exp_level,
        "preferred_technologies":  ", ".join(selected_tech),
        "preferred_categories":    ", ".join(selected_cats),
    }
    return profile


def render_disclaimer():
    st.markdown(
        """
        <div class="disclaimer">
        <strong>Score interpretation:</strong> Similarity scores (0–1) measure
        <em>feature overlap</em> between your profile and a hackathon's description.
        A high score means your skills, interests, and technologies align well —
        it does <strong>not</strong> predict acceptance, success, or any real-world outcome.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation_card(r: dict, rank: int):
    """Render a single recommendation as a styled card."""
    score = r["combined_score"]
    css   = score_color(score)
    label = score_label(score)


    today = datetime.now().strftime("%Y-%m-%d")
    days_left = (
        datetime.strptime(r["deadline"], "%Y-%m-%d") - datetime.now()
    ).days
    if days_left <= 14:
        deadline_html = (
            f'<span style="color:#dc3545;font-weight:600;">'
            f'{r["deadline"]} ({days_left}d left)</span>'
        )
    elif days_left <= 60:
        deadline_html = (
            f'<span style="color:#856404;">'
            f'{r["deadline"]} ({days_left}d left)</span>'
        )
    else:
        deadline_html = f'<span style="color:#155724;">{r["deadline"]}</span>'

    with st.container():
        st.markdown(f"#### #{rank} &nbsp; {r['title']}")

        col_scores, col_meta = st.columns([1, 1])

        with col_scores:
            render_score_bar(r["similarity_score"],           "Similarity score  ")
            render_score_bar(r["experience_alignment_score"], "Experience align  ")
            render_score_bar(r["combined_score"],             "Combined score    ")
            st.markdown(
                f'<span class="score-badge {css}">{label}</span>'
                f'<span class="score-badge" style="background:#e9ecef;color:#333;">'
                f'{r["difficulty_level"]}</span>',
                unsafe_allow_html=True,
            )

        with col_meta:
            st.markdown(
                f"{r['location']}  \n"
                f"{deadline_html}  \n"
                f"{r['eligibility']}",
                unsafe_allow_html=True,
            )


        with st.expander("Why was this recommended?",
                         expanded=(rank == 1),
                         key=f"rec_why_expander_{rank}"):
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                st.markdown("**Matching skills**")
                st.markdown(
                    render_tags(r["matching_skills"], "tag tag-green"),
                    unsafe_allow_html=True,
                )
            with ec2:
                st.markdown("**Matching interests**")
                st.markdown(
                    render_tags(r["matching_interests"], "tag tag-blue"),
                    unsafe_allow_html=True,
                )
            with ec3:
                st.markdown("**Matching technologies**")
                st.markdown(
                    render_tags(r["matching_technologies"], "tag tag-orange"),
                    unsafe_allow_html=True,
                )
            st.markdown(
                f"<div style='margin-top:8px;font-size:0.85rem;color:#555;'>"
                f"{r['experience_match_label']}</div>",
                unsafe_allow_html=True,
            )
            st.caption(r["description"])

        st.markdown(
            f"**Categories:** "
            + render_tags(
                [c.strip() for c in r["categories"].split(",")], "tag"
            ),
            unsafe_allow_html=True,
        )
        st.markdown("---")


def render_score_chart(results: list):
    """Bar chart of combined scores for all recommendations."""
    if not results:
        return

    titles = [
        (r["title"][:35] + "…" if len(r["title"]) > 35 else r["title"])
        for r in results
    ]
    sim_scores  = [r["similarity_score"]           for r in results]
    exp_scores  = [r["experience_alignment_score"]  for r in results]
    comb_scores = [r["combined_score"]              for r in results]

    fig, ax = plt.subplots(figsize=(9, max(3, len(results) * 0.55)))
    y_pos = np.arange(len(results))


    bars_sim = ax.barh(y_pos, sim_scores,  label="Text similarity",
                       color="#4A90D9", height=0.5)
    bars_exp = ax.barh(y_pos, exp_scores,  left=sim_scores,
                       label="Exp alignment (stacked)",
                       color="#A8D5A2", height=0.5, alpha=0.7)


    for i, cs in enumerate(comb_scores):
        ax.plot([cs, cs], [i - 0.3, i + 0.3], color="#E05C5C",
                linewidth=2.5, label="Combined score" if i == 0 else "")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(titles[::-1][::-1], fontsize=9)
    ax.set_xlabel("Score (0 = no overlap, 1 = perfect match)")
    ax.set_title("Recommendation Scores", fontweight="bold", fontsize=11)
    ax.set_xlim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0.55, color="green",  linestyle=":", alpha=0.4, linewidth=1)
    ax.axvline(0.30, color="orange", linestyle=":", alpha=0.4, linewidth=1)
    sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Green dotted line = strong-match threshold (0.55). "
        "Orange = moderate-match threshold (0.30). "
        "Scores measure feature overlap, NOT probability of acceptance."
    )


def render_full_ranking_table(recommender, profile: dict):
    """Show all active hackathons ranked by combined score."""
    score_df = recommender.get_similarity_scores(profile)
    score_df = score_df.rename(columns={
        "similarity_score":           "Text sim",
        "experience_alignment_score": "Exp align",
        "combined_score":             "Combined",
    })
    score_df.index.name = "Rank"

    today = datetime.now().strftime("%Y-%m-%d")
    score_df["Status"] = score_df["deadline"].apply(
        lambda d: "Active" if d >= today else "Expired"
    )

    st.dataframe(
        score_df[["title", "Text sim", "Exp align", "Combined",
                  "difficulty_level", "Status", "deadline"]],
        use_container_width=True,
        height=400,
    )


def render_comparison(recommender, profile_a: dict, profile_b: dict, top_k: int):
    """Side-by-side comparison of two profile configurations."""
    st.markdown("### Profile Comparison")
    st.markdown(
        "Change a setting on either side and see how recommendations differ."
    )

    col_a, col_b = st.columns(2)

    res_a = recommender.recommend(profile_a, top_k=top_k)
    res_b = recommender.recommend(profile_b, top_k=top_k)

    with col_a:
        st.markdown("#### Profile A — Current")
        for r in res_a:
            st.markdown(
                f"**{r['rank']}.** {r['title']}  \n"
                f"Combined: `{r['combined_score']:.3f}`"
            )

    with col_b:
        st.markdown("#### Profile B — Adjusted")
        for r in res_b:
            st.markdown(
                f"**{r['rank']}.** {r['title']}  \n"
                f"Combined: `{r['combined_score']:.3f}`"
            )


    titles_a = {r["title"] for r in res_a}
    titles_b = {r["title"] for r in res_b}
    new_in_b   = titles_b - titles_a
    dropped_b  = titles_a - titles_b
    shared     = titles_a & titles_b

    st.markdown("#### What changed?")
    if new_in_b:
        st.success(f"New in Profile B: {', '.join(sorted(new_in_b))}")
    if dropped_b:
        st.warning(f"Dropped from B: {', '.join(sorted(dropped_b))}")
    if not new_in_b and not dropped_b:
        st.info("Both profiles returned the same set of hackathons.")


def render_eda(developers: pd.DataFrame, hackathons: pd.DataFrame):
    """Dataset overview and exploratory analysis."""
    st.markdown("### :material/monitoring: Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Developers",    len(developers))
    col2.metric("Hackathons",    len(hackathons))
    today = datetime.now().strftime("%Y-%m-%d")
    active = (hackathons["deadline"] >= today).sum()
    col3.metric("Active hackathons", int(active))
    col4.metric("Expired hackathons", int(len(hackathons) - active))

    st.markdown("---")


    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Developer experience levels")
        level_order  = ["Beginner", "Intermediate", "Advanced", "Expert"]
        level_counts = (
            developers["experience_level"]
            .value_counts()
            .reindex(level_order)
            .fillna(0)
        )
        fig, ax = plt.subplots(figsize=(5, 3))
        bars = ax.bar(
            level_order, level_counts.values,
            color=sns.color_palette("Blues_d", 4),
            edgecolor="white",
        )
        for bar, v in zip(bars, level_counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                str(int(v)), ha="center", fontsize=9, fontweight="bold",
            )
        ax.set_ylabel("Count")
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with chart_col2:
        st.markdown("#### Hackathon difficulty levels")
        diff_order  = ["Entry-level", "Intermediate", "Advanced", "Professional"]
        diff_counts = (
            hackathons["difficulty_level"]
            .value_counts()
            .reindex(diff_order)
            .fillna(0)
        )
        fig, ax = plt.subplots(figsize=(5, 3))
        bars = ax.bar(
            diff_order, diff_counts.values,
            color=sns.color_palette("Oranges_d", 4),
            edgecolor="white",
        )
        for bar, v in zip(bars, diff_counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(int(v)), ha="center", fontsize=9, fontweight="bold",
            )
        ax.set_ylabel("Count")
        plt.xticks(rotation=15, ha="right", fontsize=8)
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


    st.markdown("#### Top 15 skills across all developers")
    from collections import Counter
    flat = [
        s.strip()
        for row in developers["technical_skills"]
        for s   in row.split(",")
        if s.strip()
    ]
    top15 = pd.DataFrame(
        Counter(flat).most_common(15), columns=["skill", "count"]
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(
        top15["skill"][::-1], top15["count"][::-1],
        color=sns.color_palette("viridis", 15),
    )
    ax.set_xlabel("Number of developers")
    sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


    st.markdown("#### All hackathons")
    display_hacks = hackathons[["hackathon_id", "title", "difficulty_level",
                                 "location", "deadline", "eligibility"]].copy()
    display_hacks["Status"] = display_hacks["deadline"].apply(
        lambda d: "Active" if d >= today else "Expired"
    )
    st.dataframe(display_hacks, use_container_width=True, height=380)

def main():
    st.markdown(   """
        <div style="background:linear-gradient(135deg,#1a1a2e 0%,#16213e 50%,#0f3460 100%);
                    padding:28px 32px;border-radius:10px;margin-bottom:20px;">
          <h1 style="color:#e0e0e0;margin:0;font-size:1.9rem;">
            Hackathon Recommendation System
          </h1>
          <p style="color:#a0aec0;margin:6px 0 0 0;font-size:0.95rem;">
            Personalized hackathon discovery using TF-IDF and cosine similarity &nbsp;|&nbsp;
            <em>All data is synthetic — educational demo only</em>
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


    with st.spinner("Loading data …"):
        developers, hackathons = load_data()


    cfg = build_sidebar(developers)


    with st.spinner("Preparing recommendation engine …"):
        rec = get_recommender(
            cfg["text_w"], cfg["exp_w"],
            cfg["skills_w"], cfg["interests_w"],
            cfg["tech_w"], cfg["cats_w"],
            cfg["vocab"],
        )


    tab_recommend, tab_explore, tab_about = st.tabs([
    ":material/auto_awesome: Discover Hackathons",
    ":material/analytics: Explore Dataset",
    ":material/info: About",
])


    with tab_recommend:


        mode = st.radio(
            "Profile source",
            ["Select existing developer", "Build custom profile"],
            horizontal=True,
            key="ui_profile_source",
        )


        if st.session_state.get("prev_mode") != mode:
            clear_stored_recommendations(st.session_state)
            st.session_state["prev_mode"] = mode

        if mode == "Select existing developer":
            profile = tab_select_profile(developers)
        else:
            profile = tab_custom_profile(developers, hackathons,
                                          key_prefix="main")

        st.markdown("---")

        if not profile:
            st.info("Choose a developer profile above to generate recommendations.")
            return


        if st.button(
    ":material/auto_awesome: Generate Recommendations",
    type="primary",
    use_container_width=True,
    key="ui_generate_button"
):
            pass


        was_stale = results_are_stale(st.session_state, profile, cfg)
        results = rec.recommend(profile, top_k=cfg["top_k"])
        st.session_state["profile"]        = profile
        st.session_state["results"]        = results
        st.session_state["last_profile_sig"] = profile_signature(profile)
        st.session_state["last_config_sig"]  = config_signature(cfg)

        if results:
            render_disclaimer()

            if was_stale:
                st.caption(
                    "Recommendations refreshed to match your current profile "
                    "and sidebar settings."
                )


            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Recommendations",    len(results))
            m2.metric("Top combined score", f"{results[0]['combined_score']:.3f}")
            m3.metric("Active pool",        len(rec.hackathons))
            avg_sim = sum(r["similarity_score"] for r in results) / len(results)
            m4.metric("Avg similarity",     f"{avg_sim:.3f}")


            with st.expander("Score Visualisation", expanded=True):
                render_score_chart(results)


            st.markdown("### Ranked Recommendations")
            for r in results:
                render_recommendation_card(r, r["rank"])


            with st.expander("Full Ranking (All Active Hackathons)"):
                render_full_ranking_table(rec, profile)


            with st.expander("Compare Profiles Side by Side"):
                st.markdown(
                    "Build a second profile to compare results. "
                    "Useful for seeing how adding a skill changes recommendations."
                )
                profile_b = tab_custom_profile(developers, hackathons,
                                                key_prefix="cmp")
                if st.button("Compare →", key="ui_compare_button"):
                    render_comparison(rec, profile, profile_b, cfg["top_k"])


    with tab_explore:
        render_eda(developers, hackathons)


    with tab_about:
        active_about = int(
            (hackathons["deadline"] >= datetime.now().strftime("%Y-%m-%d")).sum()
        )
        st.markdown(f"""
## About This System

### What it does
This application recommends hackathons and software development challenges
to developers based on their technical skills, interests, experience level,
and preferred technologies using **Content-Based Filtering**.

### Algorithm

```
1. Each hackathon is converted into a text document combining its
   required_skills, categories, technologies, title, and description.
   Level and difficulty strings are intentionally excluded because
   experience alignment is computed separately.

2. A TF-IDF vectoriser is fitted on the active hackathon documents only
   ({active_about} active today; the active count changes as deadlines
   pass, and evaluation pins a reproducible 2026-12-02 catalogue snapshot).
   TF-IDF assigns higher weights to terms that are distinctive to a
   specific hackathon (e.g. "solidity" appears in few hackathons, so
   it gets a high IDF weight).

3. When you submit a profile, it is converted into a document using
   the same vocabulary, then transformed into a vector.

4. Cosine similarity is computed between the developer vector and
   every hackathon vector.  This measures directional alignment in
   TF-IDF space — how much the two documents share the same important terms.

5. An experience alignment score (0–1) measures how well the developer's
   level matches the hackathon's difficulty.

6. Final combined score = 0.85 × text_similarity + 0.15 × experience_alignment
   (configurable via the sidebar). Candidates are kept when their
   combined score clears the relevance gate, so experience-only profiles
   still receive explained rankings instead of zero results. Each result
   also reports its profile signal (text+experience, experience_only, or
   no_signal) and why the ranking is meaningful.

7. Hackathons are ranked by combined score.  Top-K are returned.
```

### Score Disclaimer
> Similarity scores represent **feature overlap**, not any real-world outcome.
> A score of 0.75 means the developer's profile and the hackathon description
> share 75% directional similarity in TF-IDF space.  It does **not** mean:
> - 75% probability of acceptance
> - 75% likelihood of winning
> - Any assessment of the developer's ability

### Data Notice
> All developer profiles and hackathon records are **entirely synthetic**.
> They were generated programmatically for this academic demonstration.
> No real people, real events, or real organisations are represented.

### Project Context
This system is a component of a final-year university project:
*"Design and Implementation of an Integrated Hackathon and Software
Development Challenge Platform with Developer Achievement Tracking
and Project Portfolios for Ethiopia."*

**Tech Stack:** Python 3.14 · pandas · numpy · scikit-learn ·
matplotlib · seaborn · Streamlit · FastAPI
        """)


if __name__ == "__main__":
    main()