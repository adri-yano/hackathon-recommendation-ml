"""
api.py
======
FastAPI REST service for the Hackathon Recommendation System.

Run with:
    uvicorn app.api:app --reload --port 8000

Interactive docs:
    http://localhost:8000/docs      (Swagger UI)
    http://localhost:8000/redoc     (ReDoc)

Design principles
-----------------
- The API is a thin HTTP wrapper around the same HackathonRecommender
  class used by the Streamlit app.  No recommendation logic lives here.
- All inputs are validated by Pydantic before reaching the engine.
- Every endpoint returns a structured JSON response with a consistent
  envelope: { "status", "data", "message" }.
- Errors return the same envelope with status="error" and an HTTP 4xx/5xx.
- The recommender is built once at startup and reused across requests
  (FastAPI lifespan pattern).
"""

import sys
import os
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, List

# ── Path setup ────────────────────────────────────────────────────────────────
_API_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_API_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.recommender   import build_recommender, HackathonRecommender, DEFAULT_CONFIG
from src.preprocessing import load_developers, load_hackathons, filter_active_hackathons

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Application state ─────────────────────────────────────────────────────────
# Stored in a plain dict rather than global variables so it is easy
# to swap out in tests.
_state: dict = {
    "recommender": None,
    "developers":  None,
    "hackathons":  None,
}


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Build the recommender once when the server starts.
    This avoids rebuilding it on every request (expensive).
    """
    log.info("Starting up — loading data and building recommender …")
    try:
        _state["developers"] = load_developers()
        _state["hackathons"] = load_hackathons()
        _state["recommender"] = build_recommender()
        active_count = len(_state["recommender"].hackathons)
        log.info(
            "Recommender ready — %d developers | %d hackathons (%d active)",
            len(_state["developers"]),
            len(_state["hackathons"]),
            active_count,
        )
    except Exception as exc:
        log.error("Startup failed: %s", exc)
        raise

    yield  # ← server is running

    log.info("Shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Hackathon Recommendation API",
    description=(
        "Content-based filtering recommendation system for hackathons "
        "and software development challenges.\n\n"
        "**Algorithm:** TF-IDF vectorisation + cosine similarity\n\n"
        "**Important:** Similarity scores (0–1) measure *feature overlap* "
        "between a developer profile and a hackathon description. "
        "They are **not** probabilities of acceptance or success.\n\n"
        "**Data:** All developer and hackathon records are entirely synthetic "
        "and were generated for academic demonstration purposes."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow all origins for development (tighten in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # DEVELOPMENT ONLY: allow_origins=["*"] is permissive.
    # For production, replace with specific origins:
    # allow_origins=["https://your-frontend.com"]
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ───────────────────────────────────────────────────────────

class DeveloperProfile(BaseModel):
    """
    A developer profile submitted for recommendation.

    All fields are optional — the system degrades gracefully when
    information is missing.  Providing more fields improves recommendation
    quality.
    """
    technical_skills: str = Field(
        default="",
        description="Comma-separated list of technical skills.",
        examples=["Python, Machine Learning, SQL, REST API"],
    )
    interests: str = Field(
        default="",
        description="Comma-separated list of interests / domains.",
        examples=["Artificial Intelligence, HealthTech, Social Impact"],
    )
    experience_level: str = Field(
        default="Intermediate",
        description="One of: Beginner, Intermediate, Advanced, Expert.",
        examples=["Intermediate"],
    )
    preferred_technologies: str = Field(
        default="",
        description="Comma-separated preferred technologies / frameworks.",
        examples=["TensorFlow, Scikit-learn, Pandas"],
    )
    preferred_categories: str = Field(
        default="",
        description="Comma-separated preferred hackathon categories.",
        examples=["AI/ML, HealthTech, Social Impact"],
    )

    @field_validator("experience_level")
    @classmethod
    def validate_experience_level(cls, v: str) -> str:
        valid = {"Beginner", "Intermediate", "Advanced", "Expert"}
        # Case-insensitive normalisation
        normalised = v.strip().title()
        if normalised not in valid:
            raise ValueError(
                f"experience_level must be one of {sorted(valid)}. "
                f"Got: '{v}'"
            )
        return normalised

    @field_validator("technical_skills", "interests",
                     "preferred_technologies", "preferred_categories")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


class RecommendationRequest(BaseModel):
    """Request body for POST /recommendations."""
    developer_profile: DeveloperProfile = Field(
        description="The developer profile to generate recommendations for."
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of recommendations to return (1–20).",
    )
    config_overrides: Optional[dict] = Field(
        default=None,
        description=(
            "Optional algorithm configuration overrides. "
            "Supported keys: text_weight (0–1), experience_weight (0–1), "
            "field_weights (dict with keys skills/interests/technologies/categories)."
        ),
    )


class MatchingDetails(BaseModel):
    """Explanation of why a hackathon was recommended."""
    matching_skills:        List[str]
    matching_interests:     List[str]
    matching_technologies:  List[str]
    experience_match_label: str
    match_summary:          str


class RecommendationItem(BaseModel):
    """A single hackathon recommendation with scores and explanation."""
    rank:                       int
    hackathon_id:               int
    title:                      str
    similarity_score:           float = Field(
        description=(
            "TF-IDF cosine similarity (0–1). Measures feature overlap. "
            "NOT a probability of acceptance."
        )
    )
    experience_alignment_score: float
    combined_score:             float
    difficulty_level:           str
    categories:                 str
    technologies:               str
    location:                   str
    deadline:                   str
    eligibility:                str
    description:                str
    matching_details:           MatchingDetails


class RecommendationResponse(BaseModel):
    """Response envelope for POST /recommendations."""
    status:              str
    message:             str
    profile_summary:     dict
    recommendations:     List[RecommendationItem]
    active_pool_size:    int
    score_disclaimer:    str
    generated_at:        str


class DeveloperListItem(BaseModel):
    """Brief developer record for GET /developers."""
    developer_id:    int
    name:            str
    experience_level:str
    technical_skills:str


class HackathonListItem(BaseModel):
    """Brief hackathon record for GET /hackathons."""
    hackathon_id:    int
    title:           str
    difficulty_level:str
    categories:      str
    location:        str
    deadline:        str
    is_active:       bool


class NewHackathonRequest(BaseModel):
    """Request body for POST /hackathons — adds a new event to the catalogue."""
    hackathon_id:    int    = Field(gt=0, description="Unique positive integer ID.")
    title:           str    = Field(min_length=1)
    description:     str    = Field(min_length=1)
    required_skills: str    = Field(default="")
    categories:      str    = Field(default="")
    technologies:    str    = Field(default="")
    difficulty_level:str    = Field(description="Entry-level | Intermediate | Advanced | Professional")
    eligibility:     str    = Field(default="Open to All")
    location:        str    = Field(default="Online (Global)")
    deadline:        str    = Field(description="YYYY-MM-DD format")

    @field_validator("difficulty_level")
    @classmethod
    def validate_difficulty(cls, v: str) -> str:
        valid = {"Entry-level", "Intermediate", "Advanced", "Professional"}
        if v not in valid:
            raise ValueError(f"difficulty_level must be one of {sorted(valid)}. Got: '{v}'")
        return v

    @field_validator("deadline")
    @classmethod
    def validate_deadline(cls, v: str) -> str:
        import re
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", v):
            raise ValueError(f"deadline must be in YYYY-MM-DD format. Got: '{v}'")
        return v


# ── Helper ────────────────────────────────────────────────────────────────────

def _get_recommender() -> HackathonRecommender:
    """Return the shared recommender, raising 503 if not ready."""
    rec = _state.get("recommender")
    if rec is None:
        raise HTTPException(
            status_code=503,
            detail="Recommender not initialised. The server may still be starting.",
        )
    return rec


SCORE_DISCLAIMER = (
    "Similarity scores (0–1) measure feature overlap between the developer "
    "profile and hackathon descriptions using TF-IDF cosine similarity. "
    "They are NOT probabilities of acceptance, success, or suitability. "
    "A score of 0.75 means 75% directional similarity in TF-IDF space."
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    summary="Health check",
    tags=["System"],
    response_description="Server and recommender status",
)
def health_check():
    """
    Returns the current server status.

    Use this endpoint to verify the API is running and the recommender
    has been successfully initialised.
    """
    rec  = _state.get("recommender")
    devs = _state.get("developers")
    hacks= _state.get("hackathons")

    is_ready = rec is not None and rec._is_fitted

    return {
        "status":            "ok" if is_ready else "starting",
        "recommender_ready": is_ready,
        "active_hackathons": len(rec.hackathons) if is_ready else 0,
        "total_hackathons":  len(hacks)          if hacks is not None else 0,
        "total_developers":  len(devs)           if devs  is not None else 0,
        "timestamp":         datetime.now().isoformat(),
        "version":           app.version,
    }


@app.post(
    "/recommendations",
    response_model=RecommendationResponse,
    summary="Generate personalised recommendations",
    tags=["Recommendations"],
)
def get_recommendations(request: RecommendationRequest):
    """
    Generate ranked hackathon recommendations for a developer profile.

    ## How it works
    1. The developer profile is converted into a TF-IDF text document.
    2. Cosine similarity is computed against all active hackathon vectors.
    3. An experience alignment score is blended in.
    4. Results are ranked by combined score and returned with explanations.

    ## Score note
    `similarity_score` is a cosine similarity value (0–1), **not** a
    probability of acceptance. See `score_disclaimer` in the response.

    ## Partial profiles
    Missing fields are treated as empty strings — the system returns
    results even for incomplete profiles, though quality improves with
    more information.
    """
    rec = _get_recommender()

    # Apply any config overrides for this request
    if request.config_overrides:
        try:
            rec_local = build_recommender(config={
                **DEFAULT_CONFIG,
                **request.config_overrides,
            })
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid config_overrides: {exc}",
            )
    else:
        rec_local = rec

    profile_dict = request.developer_profile.model_dump()

    try:
        raw_results = rec_local.recommend(profile_dict, top_k=request.top_k)
    except Exception as exc:
        log.error("Recommendation error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {exc}")

    # Build structured response items
    items = []
    for r in raw_results:
        items.append(RecommendationItem(
            rank=                       r["rank"],
            hackathon_id=               r["hackathon_id"],
            title=                      r["title"],
            similarity_score=           r["similarity_score"],
            experience_alignment_score= r["experience_alignment_score"],
            combined_score=             r["combined_score"],
            difficulty_level=           r["difficulty_level"],
            categories=                 r["categories"],
            technologies=               r["technologies"],
            location=                   r["location"],
            deadline=                   r["deadline"],
            eligibility=                r["eligibility"],
            description=                r["description"],
            matching_details=           MatchingDetails(
                matching_skills=        r["matching_skills"],
                matching_interests=     r["matching_interests"],
                matching_technologies=  r["matching_technologies"],
                experience_match_label= r["experience_match_label"],
                match_summary=          r["match_summary"],
            ),
        ))

    # Build profile summary (safe truncation for display)
    def _trunc(s: str, n: int = 80) -> str:
        return s[:n] + "…" if len(s) > n else s

    profile_summary = {
        "technical_skills":       _trunc(profile_dict["technical_skills"]),
        "interests":               _trunc(profile_dict["interests"]),
        "experience_level":        profile_dict["experience_level"],
        "preferred_technologies":  _trunc(profile_dict["preferred_technologies"]),
        "preferred_categories":    _trunc(profile_dict["preferred_categories"]),
    }

    return RecommendationResponse(
        status=           "success",
        message=          f"Generated {len(items)} recommendation(s).",
        profile_summary=  profile_summary,
        recommendations=  items,
        active_pool_size= len(rec_local.hackathons),
        score_disclaimer= SCORE_DISCLAIMER,
        generated_at=     datetime.now().isoformat(),
    )


@app.get(
    "/hackathons",
    summary="List all hackathons",
    tags=["Data"],
    response_description="All hackathons with active/expired status",
)
def list_hackathons(
    active_only: bool = Query(
        default=False,
        description="If true, return only hackathons with a future deadline.",
    ),
    difficulty: Optional[str] = Query(
        default=None,
        description="Filter by difficulty level: Entry-level | Intermediate | Advanced | Professional",
    ),
):
    """
    Return all hackathons in the dataset.

    Use `active_only=true` to filter out expired events.
    Use `difficulty` to filter by difficulty level.
    """
    hacks = _state.get("hackathons")
    if hacks is None:
        raise HTTPException(status_code=503, detail="Data not loaded.")

    today = datetime.now().strftime("%Y-%m-%d")
    result = []

    for _, row in hacks.iterrows():
        is_active = row["deadline"] >= today

        if active_only and not is_active:
            continue

        valid_difficulties = {
            "entry-level", "intermediate", "advanced", "professional"
        }
        if difficulty:
            if difficulty.lower() not in valid_difficulties:
                raise HTTPException(
                    status_code=422,
                    detail=f"difficulty must be one of: "
                           f"Entry-level, Intermediate, Advanced, Professional",
                )
            if row["difficulty_level"].lower() != difficulty.lower():
                continue

        result.append(HackathonListItem(
            hackathon_id=    int(row["hackathon_id"]),
            title=           row["title"],
            difficulty_level=row["difficulty_level"],
            categories=      row["categories"],
            location=        row["location"],
            deadline=        row["deadline"],
            is_active=       is_active,
        ))

    return {
        "status":  "success",
        "count":   len(result),
        "filters": {"active_only": active_only, "difficulty": difficulty},
        "data":    [item.model_dump() for item in result],
    }


@app.post(
    "/hackathons",
    summary="Add a new hackathon",
    tags=["Data"],
)
def add_hackathon(hackathon: NewHackathonRequest):
    """
    Add a new hackathon to the recommendation catalogue and refit the engine.

    The recommender is rebuilt after the new event is inserted, so subsequent
    calls to POST /recommendations will include the new hackathon.

    Persistence: the addition is TEMPORARY and process-local. It lives only in
    this API process's in-memory recommender state; nothing is written to
    data/hackathons.csv or any database, so the event disappears when the
    service restarts. The Streamlit interface maintains its own separate
    recommender instance and does not automatically receive events added
    through this endpoint.
    """
    rec = _get_recommender()
    hacks = _state.get("hackathons")
    if hacks is None:
        raise HTTPException(status_code=503, detail="Data not loaded.")

    try:
        rec.add_hackathon(hackathon.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    new_row_df = rec._hackathons_raw[
        rec._hackathons_raw["hackathon_id"] == hackathon.hackathon_id
    ]
    if not new_row_df.empty:
        import pandas as pd
        _state["hackathons"] = pd.concat(
            [hacks, new_row_df], ignore_index=True
        )

    today = datetime.now().strftime("%Y-%m-%d")
    is_active = hackathon.deadline >= today

    return {
        "status":      "success",
        "message":     (
            f"Hackathon '{hackathon.title}' added and recommender refitted "
            f"(temporary for this process — not persisted; lost on restart; "
            f"not shared with the Streamlit instance)."
        ),
        "hackathon_id":hackathon.hackathon_id,
        "is_active":   is_active,
        "active_pool_size": len(rec.hackathons),
        "persisted":   False,
    }


@app.get(
    "/hackathons/{hackathon_id}",
    summary="Get a specific hackathon",
    tags=["Data"],
)
def get_hackathon(hackathon_id: int):
    """
    Return full details for a single hackathon by ID.

    Also returns the top 10 TF-IDF terms that characterise this hackathon,
    which helps explain why it appears in certain recommendations.
    """
    hacks = _state.get("hackathons")
    if hacks is None:
        raise HTTPException(status_code=503, detail="Data not loaded.")

    row = hacks[hacks["hackathon_id"] == hackathon_id]
    if row.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Hackathon with id {hackathon_id} not found.",
        )

    rec   = _get_recommender()
    today = datetime.now().strftime("%Y-%m-%d")
    data  = row.iloc[0].to_dict()

    # Try to get TF-IDF top terms (only works if hackathon is active)
    top_terms = []
    try:
        top_terms = rec.get_top_terms_for_hackathon(hackathon_id, top_n=10)
        top_terms = [{"term": t, "tfidf_score": s} for t, s in top_terms]
    except ValueError:
        top_terms = []  # hackathon is expired — not in active matrix

    return {
        "status":   "success",
        "data": {
            "hackathon_id":    int(data["hackathon_id"]),
            "title":           data["title"],
            "description":     data["description"],
            "required_skills": data["required_skills"],
            "categories":      data["categories"],
            "technologies":    data["technologies"],
            "difficulty_level":data["difficulty_level"],
            "eligibility":     data["eligibility"],
            "location":        data["location"],
            "deadline":        data["deadline"],
            "is_active":       data["deadline"] >= today,
            "top_tfidf_terms": top_terms,
        },
    }


@app.get(
    "/developers",
    summary="List all developers",
    tags=["Data"],
)
def list_developers(
    experience_level: Optional[str] = Query(
        default=None,
        description="Filter by level: Beginner | Intermediate | Advanced | Expert",
    ),
    limit: int = Query(default=20, ge=1, le=80),
    offset: int = Query(default=0,  ge=0),
):
    """
    Return developer profiles from the synthetic dataset.

    Supports pagination via `limit` and `offset`.
    """
    devs = _state.get("developers")
    if devs is None:
        raise HTTPException(status_code=503, detail="Data not loaded.")

    filtered = devs.copy()
    if experience_level:
        valid = {"Beginner", "Intermediate", "Advanced", "Expert"}
        normalised = experience_level.strip().title()
        if normalised not in valid:
            raise HTTPException(
                status_code=422,
                detail=f"experience_level must be one of {sorted(valid)}.",
            )
        filtered = filtered[filtered["experience_level"] == normalised]

    total  = len(filtered)
    paged  = filtered.iloc[offset : offset + limit]

    items = [
        DeveloperListItem(
            developer_id=    int(row["developer_id"]),
            name=            row["name"],
            experience_level=row["experience_level"],
            technical_skills=row["technical_skills"],
        )
        for _, row in paged.iterrows()
    ]

    return {
        "status": "success",
        "total":  total,
        "limit":  limit,
        "offset": offset,
        "data":   [item.model_dump() for item in items],
    }


@app.get(
    "/developers/{developer_id}",
    summary="Get a developer and their recommendations",
    tags=["Data"],
)
def get_developer(
    developer_id: int,
    top_k: int = Query(default=5, ge=1, le=20),
):
    """
    Return a developer profile and generate recommendations for them.

    Combines the GET /developers/{id} and POST /recommendations flows
    into a single convenient call.
    """
    devs = _state.get("developers")
    if devs is None:
        raise HTTPException(status_code=503, detail="Data not loaded.")

    row = devs[devs["developer_id"] == developer_id]
    if row.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Developer with id {developer_id} not found.",
        )

    profile  = row.iloc[0].to_dict()
    rec      = _get_recommender()
    results  = rec.recommend(profile, top_k=top_k)

    return {
        "status": "success",
        "developer": {
            "developer_id":          int(profile["developer_id"]),
            "name":                  profile["name"],
            "technical_skills":      profile["technical_skills"],
            "interests":             profile["interests"],
            "experience_level":      profile["experience_level"],
            "preferred_technologies":profile["preferred_technologies"],
            "preferred_categories":  profile["preferred_categories"],
        },
        "recommendations": [
            {
                "rank":           r["rank"],
                "hackathon_id":   r["hackathon_id"],
                "title":          r["title"],
                "combined_score": r["combined_score"],
                "similarity_score":r["similarity_score"],
                "matching_skills":r["matching_skills"],
                "deadline":       r["deadline"],
                "location":       r["location"],
            }
            for r in results
        ],
        "score_disclaimer": SCORE_DISCLAIMER,
    }


@app.get(
    "/scores/{developer_id}",
    summary="Full score table for a developer",
    tags=["Recommendations"],
)
def get_full_scores(developer_id: int):
    """
    Return similarity scores for ALL active hackathons for one developer.

    Useful for analysis and understanding the full ranking, not just top-K.
    """
    devs = _state.get("developers")
    if devs is None:
        raise HTTPException(status_code=503, detail="Data not loaded.")

    row = devs[devs["developer_id"] == developer_id]
    if row.empty:
        raise HTTPException(status_code=404,
                            detail=f"Developer {developer_id} not found.")

    rec      = _get_recommender()
    profile  = row.iloc[0].to_dict()
    score_df = rec.get_similarity_scores(profile)

    return {
        "status":       "success",
        "developer_id": developer_id,
        "name":         profile["name"],
        "scores": score_df[
            ["hackathon_id", "title", "similarity_score",
             "experience_alignment_score", "combined_score",
             "difficulty_level", "deadline"]
        ].to_dict(orient="records"),
        "score_disclaimer": SCORE_DISCLAIMER,
    }


# ── Custom 404 / 422 handlers ─────────────────────────────────────────────────

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"status": "error", "message": str(exc.detail)},
    )


@app.exception_handler(422)
async def validation_error_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "status":  "error",
            "message": "Validation error — check your request body.",
            "details": exc.errors() if hasattr(exc, "errors") else str(exc),
        },
    )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
