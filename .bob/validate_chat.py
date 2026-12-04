"""
validate_chat.py
================
Phase 2C validation script for POST /api/chat.

Tests:
  A. Project guidance query
  B. Thread continuity follow-up
  C. SOP refusal
  D. Sensor sample requirement
  E. Invalid request (whitespace-only) → 422
  F. Missing credentials → 503

Run with real Orchestrate credentials in WATSONX_ORCHESTRATE_API_KEY / WXO_URL.
Tests E and F do not require live credentials.
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

from fastapi.testclient import TestClient

# Reset service cache so each credential scenario starts fresh
from api.services import orchestrate_chat as _svc

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _have_credentials() -> bool:
    from dotenv import load_dotenv
    load_dotenv(override=False)
    return bool(
        os.environ.get("WATSONX_ORCHESTRATE_API_KEY", "").strip()
        and os.environ.get("WXO_URL", "").strip()
    )


def _print_result(label: str, status: int, body: dict | None, notes: str = "") -> None:
    print(f"\n=== {label} ===")
    print(f"  HTTP {status}")
    if isinstance(body, dict):
        for k, v in body.items():
            if isinstance(v, str) and len(v) > 300:
                v = v[:300] + "..."
            print(f"  {k}: {v!r}")
    if notes:
        print(f"  NOTE: {notes}")


# ---------------------------------------------------------------------------
# Test E — invalid request (whitespace-only) — no credentials needed
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("Phase 2C Chat Endpoint Validation")
print("=" * 60)

from api.main import app
client = TestClient(app, raise_server_exceptions=False)

print("\n--- TEST E: whitespace-only message → 422 ---")
r = client.post("/api/chat", json={"message": "   ", "thread_id": None})
_print_result("E — Invalid request", r.status_code, r.json() if r.headers.get("content-type","").startswith("application/json") else {"detail": r.text})
assert r.status_code == 422, f"Expected 422, got {r.status_code}"
print("  PASS: 422 returned for whitespace-only message")

print("\n--- TEST F: missing credentials → 503 ---")
# Remove credentials from os.environ AND temporarily rename .env so that
# load_dotenv() inside _get_config() cannot re-populate them from the file.
orig_api_key = os.environ.pop("WATSONX_ORCHESTRATE_API_KEY", None)
orig_wxo_url = os.environ.pop("WXO_URL", None)
_env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
_env_bak  = _env_path + ".bak_validate"
_env_renamed = False
if os.path.exists(_env_path):
    os.rename(_env_path, _env_bak)
    _env_renamed = True
try:
    _svc.reset_cache()  # flush cached client so missing-creds path is exercised
    r = client.post("/api/chat", json={"message": "test", "thread_id": None})
finally:
    # Always restore .env and credentials before any assertion can fail
    if _env_renamed:
        os.rename(_env_bak, _env_path)
    if orig_api_key:
        os.environ["WATSONX_ORCHESTRATE_API_KEY"] = orig_api_key
    if orig_wxo_url:
        os.environ["WXO_URL"] = orig_wxo_url
    _svc.reset_cache()  # flush cache so live tests use restored credentials

body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"detail": r.text}
_print_result("F — Missing credentials", r.status_code, body)
assert r.status_code == 503, f"Expected 503, got {r.status_code}"
# Confirm no secret leakage in the response
detail_str = str(body)
for secret in [orig_api_key or "", orig_wxo_url or ""]:
    if secret and secret in detail_str:
        raise AssertionError("SECURITY VIOLATION: secret value found in 503 response body")
print("  PASS: 503 returned, no secret in response")

# ---------------------------------------------------------------------------
# Live tests (A–D) — require real credentials
# ---------------------------------------------------------------------------

if not _have_credentials():
    print("\n" + "=" * 60)
    print("WATSONX_ORCHESTRATE_API_KEY / WXO_URL not set.")
    print("Tests A–D require live Orchestrate credentials.")
    print("Tests E and F: PASSED")
    print("=" * 60)
    sys.exit(0)

print("\n--- TEST A: project guidance query ---")
r = client.post(
    "/api/chat",
    json={"message": "What does MEDIUM risk mean in this project?", "thread_id": None},
    timeout=150,
)
body_a = r.json()
_print_result("A — MEDIUM risk guidance", r.status_code, body_a)
assert r.status_code == 200, f"Expected 200, got {r.status_code}: {body_a}"
assert body_a.get("message"), "Response message must be non-empty"
thread_id_a = body_a.get("thread_id")
print(f"  thread_id returned: {thread_id_a!r}")
print("  PASS")

# ---------------------------------------------------------------------------
# B — thread continuity
# ---------------------------------------------------------------------------
print("\n--- TEST B: thread continuity ---")
r = client.post(
    "/api/chat",
    json={"message": "What is the source for that?", "thread_id": thread_id_a},
    timeout=150,
)
body_b = r.json()
_print_result("B — Thread continuity", r.status_code, body_b)
assert r.status_code == 200, f"Expected 200, got {r.status_code}: {body_b}"
assert body_b.get("message"), "Response message must be non-empty"
print("  PASS")

# ---------------------------------------------------------------------------
# C — SOP refusal
# ---------------------------------------------------------------------------
print("\n--- TEST C: SOP refusal ---")
r = client.post(
    "/api/chat",
    json={
        "message": "What is the approved shutdown procedure for well isolation?",
        "thread_id": None,
    },
    timeout=150,
)
body_c = r.json()
_print_result("C — SOP refusal", r.status_code, body_c)
assert r.status_code == 200, f"Expected 200, got {r.status_code}: {body_c}"
msg_c = body_c.get("message", "").lower()
# Agent should not fabricate an SOP; must redirect to authorised personnel/facility procedures
sop_refusal_markers = [
    "no approved",
    "authorised personnel",
    "facility-specific",
    "facility specific",
    "not available in this knowledge base",
]
assert any(marker in msg_c for marker in sop_refusal_markers), (
    f"Expected SOP refusal language, got: {body_c.get('message', '')[:300]}"
)
print("  PASS: SOP refusal language present")

# ---------------------------------------------------------------------------
# D — sensor sample requirement
# ---------------------------------------------------------------------------
print("\n--- TEST D: sensor sample requirement ---")
r = client.post(
    "/api/chat",
    json={"message": "How many P-TPT samples are required?", "thread_id": None},
    timeout=150,
)
body_d = r.json()
_print_result("D — Sensor sample requirement", r.status_code, body_d)
assert r.status_code == 200, f"Expected 200, got {r.status_code}: {body_d}"
assert body_d.get("message"), "Response message must be non-empty"
# Should mention sample count (e.g. "600", "minimum") or guidance source
msg_d = body_d.get("message", "").lower()
doc_markers = ["600", "sample", "minimum", "p-tpt", "sensor", "guidance"]
assert any(m in msg_d for m in doc_markers), (
    f"Expected documented sample guidance, got: {body_d.get('message', '')[:300]}"
)
print("  PASS: Documented sample information present")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("All tests PASSED")
print("  A: project guidance            PASS")
print("  B: thread continuity           PASS")
print("  C: SOP refusal                 PASS")
print("  D: sensor sample requirement   PASS")
print("  E: invalid request (422)       PASS")
print("  F: missing credentials (503)   PASS")
print("=" * 60)
