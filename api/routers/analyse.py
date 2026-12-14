"""
analyse.py
==========
FastAPI router for POST /api/analyse.

Calls src.agent.incident_agent.analyse(payload) directly — no duplication of
inference or agent logic. The existing safety contract is fully preserved:
  - autonomous_action_allowed is always False in every response
  - no autonomous equipment commands, shutdown, isolation, or parameter changes

Error mapping
-------------
  AgentInputError       → HTTP 400  (bad payload structure)
  InferenceInputError   → HTTP 400  (bad sensor data: NaN, Inf, too few samples)
  FileNotFoundError     → HTTP 500  (model artefact missing)
  Pydantic validation   → HTTP 422  (FastAPI default — field type / min_length)
  IncidentStoreError    → HTTP 500  (persistence failure after successful analysis)
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.agent.incident_agent import AgentInputError, analyse
from src.inference.v6_inference import InferenceInputError

import logging

from pydantic import ValidationError
from api.services.diagnostic_context import build_diagnostic_context
from api.models.request import AnalyseRequest
from api.models.response import AnalyseResponse
from api.services.incident_store import IncidentStoreError, save as store_save

router = APIRouter()


@router.post(
    "/analyse",
    response_model=AnalyseResponse,
    response_model_exclude_unset=True,
    summary="Analyse a P-TPT sensor window for Flow Instability risk",
    description=(
        "Accepts a 10-minute P-TPT sensor window and optional operational context. "
        "Returns a risk classification (LOW/MEDIUM/HIGH), model prediction, "
        "evidence list, and human-only recommended actions. "
        "autonomous_action_allowed is always False. "
        "This is a decision-support prototype — not a certified safety system."
    ),
)
def post_analyse(request: AnalyseRequest) -> AnalyseResponse:
    payload = {
        "p_tpt_samples":       request.p_tpt_samples,
        "well_id":             request.well_id,
        "recent_alarm":        request.recent_alarm,
        "maintenance_context": request.maintenance_context,
        "operator_note":       request.operator_note,
    }

    if request.diagnostic_scenario_id:
        try:
            context = build_diagnostic_context(request)
            if context is not None:
                payload["diagnostic_context"] = context
        except Exception:
            logging.getLogger(__name__).exception("Could not prepare optional demo context")

    try:
        result = analyse(payload)
    except (AgentInputError, InferenceInputError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Model artefact not found. "
                "Ensure models/3w_v6_compact_final.joblib is present at the "
                f"repository root. Detail: {exc}"
            ),
        ) from exc

    try:
        response = AnalyseResponse(**result)
    except ValidationError as exc:
        if not all(err["loc"][:1] == ("diagnostic_evidence",) for err in exc.errors()):
            raise
        logging.getLogger(__name__).error("Rejected invalid diagnostic evidence")
        response = AnalyseResponse(**{k: v for k, v in result.items() if k != "diagnostic_evidence"})

    try:
        store_save(request, response)
    except IncidentStoreError:
        raise HTTPException(
            status_code=500,
            detail=(
                "Incident analysis completed, but the incident record could not be saved."
            ),
        )

    return response
