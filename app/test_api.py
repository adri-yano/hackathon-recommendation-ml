"""
test_api.py
===========
Live API test suite — runs against a running uvicorn server on port 8000.

Usage:
    python app/test_api.py

All tests use httpx (synchronous client).  Each test prints PASS/FAIL
and the relevant response data so results can be read in the console.
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx

BASE = "http://localhost:8000"
client = httpx.Client(base_url=BASE, timeout=15)

passed = 0
failed = 0

def check(label: str, condition: bool, detail: str = ""):
    global passed, failed
    if condition:
        print(f"  [PASS] {label}")
        passed += 1
    else:
        print(f"  [FAIL] {label}  —  {detail}")
        failed += 1

def section(title: str):
    print(f"\n── {title} ──")

# ═══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("FastAPI Endpoint Test Suite")
print(f"Target: {BASE}")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
section("GET /health")
r = client.get("/health")
check("Status 200",             r.status_code == 200)
body = r.json()
check("recommender_ready=true", body["recommender_ready"] is True)
check("active_hackathons > 0",  body["active_hackathons"] > 0,
      str(body.get("active_hackathons")))
check("total_developers == 80", body["total_developers"] == 80,
      str(body.get("total_developers")))
check("version field present",  "version" in body)
print(f"  → active={body['active_hackathons']}, "
      f"total={body['total_hackathons']}, "
      f"devs={body['total_developers']}")

# ═══════════════════════════════════════════════════════════════════════
section("POST /recommendations — ML developer")
ml_payload = {
    "developer_profile": {
        "technical_skills":       "Python, Machine Learning, Data Analysis, SQL",
        "interests":               "Artificial Intelligence, HealthTech, Social Impact",
        "experience_level":        "Intermediate",
        "preferred_technologies":  "TensorFlow, Scikit-learn, Pandas",
        "preferred_categories":    "AI/ML, HealthTech",
    },
    "top_k": 5,
}
r = client.post("/recommendations", json=ml_payload)
check("Status 200",             r.status_code == 200,
      f"got {r.status_code}: {r.text[:200]}")
body = r.json()
check("status == success",      body["status"] == "success")
check("5 recommendations",      len(body["recommendations"]) == 5,
      str(len(body.get("recommendations", []))))
check("score_disclaimer present",   "score_disclaimer" in body)
check("active_pool_size > 0",       body["active_pool_size"] > 0)

recs = body["recommendations"]
check("rank field present",         recs[0]["rank"] == 1)
check("similarity_score in [0,1]",  0 <= recs[0]["similarity_score"] <= 1)
check("combined_score in [0,1]",    0 <= recs[0]["combined_score"]    <= 1)
check("matching_details present",   "matching_details" in recs[0])
check("match_summary present",      len(recs[0]["matching_details"]["match_summary"]) > 0)
check("results sorted descending",  all(
    recs[i]["combined_score"] >= recs[i+1]["combined_score"]
    for i in range(len(recs)-1)
))
print(f"  → top-1: '{recs[0]['title'][:50]}'  score={recs[0]['combined_score']:.4f}")
print(f"  → skills match: {recs[0]['matching_details']['matching_skills']}")

# ═══════════════════════════════════════════════════════════════════════
section("POST /recommendations — Web developer")
web_payload = {
    "developer_profile": {
        "technical_skills":       "JavaScript, React, Node.js, CSS, SQL",
        "interests":               "Web Development, FinTech, E-Commerce",
        "experience_level":        "Advanced",
        "preferred_technologies":  "React, Node.js, PostgreSQL",
        "preferred_categories":    "Web Development, FinTech",
    },
    "top_k": 3,
}
r = client.post("/recommendations", json=web_payload)
check("Status 200", r.status_code == 200)
body = r.json()
check("3 recommendations",    len(body["recommendations"]) == 3)
top_web = body["recommendations"][0]["title"]
# Web developer should not get blockchain or ML as top-1
check("Top result is web-related",
      any(kw in top_web.lower()
          for kw in ["web", "fintech", "ecommerce", "e-commerce", "stack"]),
      f"Top result: '{top_web}'")
print(f"  → top-1: '{top_web}'")

# ═══════════════════════════════════════════════════════════════════════
section("POST /recommendations — Blockchain developer")
bc_payload = {
    "developer_profile": {
        "technical_skills":       "Solidity, JavaScript, Web3.js, Smart Contracts",
        "interests":               "Blockchain, FinTech",
        "experience_level":        "Advanced",
        "preferred_technologies":  "Ethereum, Hardhat, Web3.js",
        "preferred_categories":    "Blockchain",
    },
    "top_k": 3,
}
r = client.post("/recommendations", json=bc_payload)
check("Status 200", r.status_code == 200)
bc_recs = r.json()["recommendations"]
top_bc  = bc_recs[0]["title"]
check("Top result is blockchain-related",
      "blockchain" in top_bc.lower() or "web3" in top_bc.lower(),
      f"Top result: '{top_bc}'")
print(f"  → top-1: '{top_bc}'  score={bc_recs[0]['combined_score']:.4f}")

# ═══════════════════════════════════════════════════════════════════════
section("POST /recommendations — Empty profile (graceful degradation)")
r = client.post("/recommendations", json={
    "developer_profile": {},
    "top_k": 3,
})
check("Status 200",        r.status_code == 200,
      f"got {r.status_code}: {r.text[:200]}")
body = r.json()
check("Returns results",   len(body["recommendations"]) > 0,
      str(len(body.get("recommendations", []))))
print(f"  → returns {len(body['recommendations'])} results for empty profile")

# ═══════════════════════════════════════════════════════════════════════
section("POST /recommendations — Unknown skills (graceful degradation)")
r = client.post("/recommendations", json={
    "developer_profile": {
        "technical_skills": "QuantumFizzBuzz, HoloScript3000",
        "experience_level": "Intermediate",
    },
    "top_k": 3,
})
check("Status 200 (no crash)",  r.status_code == 200,
      f"got {r.status_code}: {r.text[:200]}")
print(f"  → unknown skills handled gracefully")

# ═══════════════════════════════════════════════════════════════════════
section("POST /recommendations — Personalisation check")
r_ml = client.post("/recommendations", json=ml_payload).json()
r_bc = client.post("/recommendations", json=bc_payload).json()
top_ml = r_ml["recommendations"][0]["title"]
top_bc = r_bc["recommendations"][0]["title"]
check("ML and blockchain get different top results",
      top_ml != top_bc,
      f"Both got '{top_ml}'")
print(f"  → ML top-1:         '{top_ml}'")
print(f"  → Blockchain top-1: '{top_bc}'")

# ═══════════════════════════════════════════════════════════════════════
section("POST /recommendations — Config overrides")
r = client.post("/recommendations", json={
    "developer_profile": ml_payload["developer_profile"],
    "top_k": 3,
    "config_overrides": {
        "text_weight": 1.0,
        "experience_weight": 0.0,
    },
})
check("Status 200 with config overrides", r.status_code == 200,
      f"got {r.status_code}: {r.text[:200]}")
print(f"  → config overrides accepted")

# ═══════════════════════════════════════════════════════════════════════
section("POST /recommendations — Input validation")

# Invalid experience_level
r = client.post("/recommendations", json={
    "developer_profile": {"experience_level": "Grandmaster"},
})
check("422 for invalid experience_level",
      r.status_code == 422,
      f"got {r.status_code}")

# top_k out of range
r = client.post("/recommendations", json={
    "developer_profile": {},
    "top_k": 999,
})
check("422 for top_k > 20",
      r.status_code == 422,
      f"got {r.status_code}")

r = client.post("/recommendations", json={
    "developer_profile": {},
    "top_k": 0,
})
check("422 for top_k < 1",
      r.status_code == 422,
      f"got {r.status_code}")

# ═══════════════════════════════════════════════════════════════════════
section("GET /hackathons")
r = client.get("/hackathons")
check("Status 200", r.status_code == 200)
body = r.json()
check("count == 46",         body["count"] == 46, str(body.get("count")))
check("data list present",   isinstance(body["data"], list))
check("is_active field",     "is_active" in body["data"][0])
print(f"  → {body['count']} total hackathons returned")

# active_only filter
r = client.get("/hackathons?active_only=true")
check("Status 200 (active_only)", r.status_code == 200)
active_body = r.json()
check("active_only filters correctly",
      active_body["count"] < body["count"],
      f"active={active_body['count']}, total={body['count']}")
check("all returned are active",
      all(h["is_active"] for h in active_body["data"]))
print(f"  → {active_body['count']} active hackathons returned")

# difficulty filter
r = client.get("/hackathons?difficulty=Advanced")
check("Status 200 (difficulty filter)", r.status_code == 200)
adv_body = r.json()
check("all returned are Advanced",
      all(h["difficulty_level"] == "Advanced" for h in adv_body["data"]),
      str([h["difficulty_level"] for h in adv_body["data"]]))
print(f"  → {adv_body['count']} Advanced hackathons returned")

# invalid difficulty
r = client.get("/hackathons?difficulty=Godlike")
check("422 for invalid difficulty", r.status_code == 422)

# ═══════════════════════════════════════════════════════════════════════
section("GET /hackathons/{id}")
r = client.get("/hackathons/1")
check("Status 200", r.status_code == 200)
body = r.json()
check("hackathon_id == 1",        body["data"]["hackathon_id"] == 1)
check("title present",            len(body["data"]["title"]) > 0)
check("top_tfidf_terms present",  isinstance(body["data"]["top_tfidf_terms"], list))
print(f"  → '{body['data']['title']}'")
print(f"  → top TF-IDF terms: "
      f"{[t['term'] for t in body['data']['top_tfidf_terms'][:5]]}")

# 404
r = client.get("/hackathons/9999")
check("404 for unknown hackathon_id", r.status_code == 404)

# ═══════════════════════════════════════════════════════════════════════
section("GET /developers")
r = client.get("/developers")
check("Status 200", r.status_code == 200)
body = r.json()
check("total == 80",          body["total"] == 80, str(body.get("total")))
check("default limit == 20",  len(body["data"]) == 20,
      str(len(body.get("data", []))))

# Pagination
r = client.get("/developers?limit=5&offset=10")
check("Status 200 (paginated)", r.status_code == 200)
pg_body = r.json()
check("5 results returned",   len(pg_body["data"]) == 5)
check("offset applied",       pg_body["data"][0]["developer_id"] == 11,
      str(pg_body["data"][0].get("developer_id")))

# Level filter
r = client.get("/developers?experience_level=Expert")
check("Status 200 (level filter)", r.status_code == 200)
exp_body = r.json()
check("all Expert",
      all(d["experience_level"] == "Expert" for d in exp_body["data"]))
print(f"  → {exp_body['total']} Expert developers")

# invalid level
r = client.get("/developers?experience_level=Ninja")
check("422 for invalid level", r.status_code == 422)

# ═══════════════════════════════════════════════════════════════════════
section("GET /developers/{id}")
r = client.get("/developers/1?top_k=5")
check("Status 200", r.status_code == 200)
body = r.json()
check("developer_id == 1",         body["developer"]["developer_id"] == 1)
check("5 recommendations returned", len(body["recommendations"]) == 5)
check("score_disclaimer present",   "score_disclaimer" in body)
print(f"  → Developer: {body['developer']['name']}")
print(f"  → Top rec:   {body['recommendations'][0]['title'][:50]}")

r = client.get("/developers/9999")
check("404 for unknown developer_id", r.status_code == 404)

# ═══════════════════════════════════════════════════════════════════════
section("GET /scores/{developer_id}")
r = client.get("/scores/1")
check("Status 200", r.status_code == 200)
body = r.json()
check("33 score rows",             len(body["scores"]) == 33,
      str(len(body.get("scores", []))))
check("combined_score present",    "combined_score" in body["scores"][0])
check("score_disclaimer present",  "score_disclaimer" in body)
scores = [s["combined_score"] for s in body["scores"]]
check("scores sorted descending",
      scores == sorted(scores, reverse=True))
print(f"  → {len(body['scores'])} scores returned, "
      f"top: {body['scores'][0]['title'][:45]}  "
      f"({body['scores'][0]['combined_score']:.4f})")

# ═══════════════════════════════════════════════════════════════════════
section("404 for unknown route")
r = client.get("/nonexistent")
check("404 status", r.status_code == 404)

# ═══════════════════════════════════════════════════════════════════════
print()
print("=" * 60)
total = passed + failed
print(f"Results: {passed}/{total} passed  |  {failed} failed")
if failed == 0:
    print("ALL API TESTS PASSED ✓")
else:
    print("SOME TESTS FAILED — see [FAIL] lines above")
print("=" * 60)

client.close()
sys.exit(0 if failed == 0 else 1)
