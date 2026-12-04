"""
demo.py
=======
FastAPI router for the Phase 1G demo scenario endpoint.

Route
-----
  GET /demo/{scenario_id}

Returns a pre-computed AnalyseRequest payload for use in hackathon
demonstrations.  The caller is expected to submit the returned payload to
POST /api/analyse via the normal analysis path — this endpoint does NOT
run inference, save incidents, or perform any other mutation.

Safety note
-----------
This endpoint only returns input payloads for the analysis form.
It does not call the model, run the incident agent, persist data, acknowledge
reviews, or issue any industrial control command.
autonomous_action_allowed is not involved here — it is enforced at the
POST /api/analyse boundary.

Error mapping
-------------
  Unknown scenario_id → HTTP 404  "Demo scenario not found."
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.demo.scenarios import SCENARIOS
from api.models.request import AnalyseRequest

router = APIRouter()


@router.get(
    "/demo/{scenario_id}",
    response_model=AnalyseRequest,
    summary="Retrieve a demo scenario payload",
    description=(
        "Returns a pre-computed deterministic AnalyseRequest payload for the "
        "named demo scenario.  Submit the returned payload to POST /api/analyse "
        "via the normal analysis path.  "
        "This endpoint does not run inference, save incidents, or perform any "
        "mutation.  "
        "Available scenario IDs: normal, review_required, high_risk_stress_test."
    ),
)
def get_demo_scenario(scenario_id: str) -> AnalyseRequest:
    payload = SCENARIOS.get(scenario_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Demo scenario not found.")
    return payload
