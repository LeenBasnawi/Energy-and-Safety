"""
Runtime validation script — venv\ (Python 3.12)
Exercises TestClient against api.main:app without starting a live server.
"""
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app, raise_server_exceptions=True)

# ---------------------------------------------------------------------------
# NORMAL
# ---------------------------------------------------------------------------
demo_r = client.get("/api/demo/normal")
assert demo_r.status_code == 200, f"demo/normal: {demo_r.status_code}"
r = client.post("/api/analyse", json=demo_r.json())
assert r.status_code == 200, f"analyse NORMAL: {r.status_code} {r.text}"
n = r.json()
print("=== NORMAL ===")
print(f"  model_prediction          = {n['model_prediction']}")
print(f"  risk_probability          = {n['risk_probability']}")
print(f"  risk_level                = {n['risk_level']}")
print(f"  incident_status           = {n['incident_status']}")
print(f"  human_review_required     = {n['human_review_required']}")
print(f"  autonomous_action_allowed = {n['autonomous_action_allowed']}")
print(f"  model_version             = {n['model_version']}")

# ---------------------------------------------------------------------------
# MEDIUM
# ---------------------------------------------------------------------------
demo_r = client.get("/api/demo/review_required")
assert demo_r.status_code == 200, f"demo/review_required: {demo_r.status_code}"
r = client.post("/api/analyse", json=demo_r.json())
assert r.status_code == 200, f"analyse MEDIUM: {r.status_code} {r.text}"
m = r.json()
print("\n=== MEDIUM ===")
print(f"  model_prediction          = {m['model_prediction']}")
print(f"  risk_probability          = {m['risk_probability']}")
print(f"  risk_level                = {m['risk_level']}")
print(f"  incident_status           = {m['incident_status']}")
print(f"  human_review_required     = {m['human_review_required']}")
print(f"  autonomous_action_allowed = {m['autonomous_action_allowed']}")

# ---------------------------------------------------------------------------
# HIGH
# ---------------------------------------------------------------------------
demo_r = client.get("/api/demo/high_risk_stress_test")
assert demo_r.status_code == 200, f"demo/high_risk_stress_test: {demo_r.status_code}"
r = client.post("/api/analyse", json=demo_r.json())
assert r.status_code == 200, f"analyse HIGH: {r.status_code} {r.text}"
h = r.json()
print("\n=== HIGH ===")
print(f"  model_prediction          = {h['model_prediction']}")
print(f"  risk_probability          = {h['risk_probability']}")
print(f"  risk_level                = {h['risk_level']}")
print(f"  incident_status           = {h['incident_status']}")
print(f"  human_review_required     = {h['human_review_required']}")
print(f"  autonomous_action_allowed = {h['autonomous_action_allowed']}")

# ---------------------------------------------------------------------------
# Safety invariant
# ---------------------------------------------------------------------------
assert n["autonomous_action_allowed"] is False, "NORMAL: autonomous_action_allowed must be False"
assert m["autonomous_action_allowed"] is False, "MEDIUM: autonomous_action_allowed must be False"
assert h["autonomous_action_allowed"] is False, "HIGH: autonomous_action_allowed must be False"
print("\nautonomous_action_allowed=False confirmed in all three analyses")

# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------
r = client.get("/api/incidents")
assert r.status_code == 200, f"GET /api/incidents: {r.status_code}"
body = r.json()
total = body.get("total", -1)
incidents = body.get("incidents", [])
print(f"\n=== GET /api/incidents ===")
print(f"  HTTP 200 OK")
print(f"  total={total}  incidents_returned={len(incidents)}")

# ---------------------------------------------------------------------------
# JSON export — first incident in list (read-only, no mutation)
# ---------------------------------------------------------------------------
if incidents:
    iid = incidents[0]["incident_id"]
    r2 = client.get(f"/api/incidents/{iid}/export?format=json")
    assert r2.status_code == 200, f"export {iid}: {r2.status_code}"
    exported = r2.json()
    print(f"\n=== JSON export ===")
    print(f"  incident_id  = {exported.get('incident_id')}")
    print(f"  risk_level   = {exported.get('risk_level')}")
    print(f"  model_version= {exported.get('model_version')}")
    print(f"  HTTP 200 OK")
else:
    print("\n=== JSON export ===")
    print("  No incidents in store — skipped (expected on a fresh run)")

print("\nAll assertions passed.")
