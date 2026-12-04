"""
incident.py
===========
Pydantic models for the Incident History API.

IncidentRecord mirrors one row in the SQLite `incidents` table.
IncidentListResponse is the shape returned by GET /api/incidents.

Safety note
-----------
autonomous_action_allowed is declared as Literal[False].  Any stored row that
supplies a truthy value will cause Pydantic construction to fail — the safety
invariant is enforced at the model boundary, not just at write time.

Review acknowledgement fields (review_acknowledged, reviewed_by, reviewed_at)
are audit metadata only.  They record that an authorised human reviewed the
AI-generated assessment.  They do NOT represent operational authorisation,
action approval, or permission to execute any OT/ICS command.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class IncidentRecord(BaseModel):
    incident_id: str
    timestamp: str = Field(
        ...,
        description="ISO 8601 UTC timestamp of when the analysis was performed.",
    )
    well_id: Optional[str] = None
    recent_alarm: Optional[str] = None
    maintenance_context: Optional[str] = None
    operator_note: Optional[str] = None
    model_prediction: str
    risk_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Predicted probability of FLOW_INSTABILITY (0.0–1.0).",
    )
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    incident_status: Literal[
        "NORMAL", "REVIEW_REQUIRED", "POTENTIAL_FLOW_INSTABILITY"
    ]
    summary: str
    evidence: List[str]
    recommended_actions: List[str]
    human_review_required: bool
    autonomous_action_allowed: Literal[False] = Field(
        False,
        description=(
            "Always False. This system never issues autonomous safety commands. "
            "A stored non-zero value indicates a data-integrity violation."
        ),
    )
    model_version: str
    sample_count: int = Field(..., ge=1)
    sample_min: float
    sample_max: float
    sample_mean: float
    sample_std: float = Field(
        ...,
        description=(
            "Population standard deviation of the submitted P-TPT window. "
            "0.0 for a constant signal."
        ),
    )
    # ------------------------------------------------------------------
    # Review acknowledgement — audit metadata only.
    # These fields record that a human reviewed the AI assessment.
    # They do NOT authorise operational actions or OT/ICS commands.
    # ------------------------------------------------------------------
    review_acknowledged: bool = Field(
        False,
        description=(
            "True when an authorised human has reviewed and acknowledged this "
            "incident assessment.  Audit metadata only — not operational "
            "authorisation."
        ),
    )
    reviewed_by: Optional[str] = Field(
        None,
        description="Name of the reviewer.  Null until acknowledged.",
    )
    reviewed_at: Optional[str] = Field(
        None,
        description=(
            "ISO 8601 UTC timestamp of when the review was recorded.  "
            "Null until acknowledged."
        ),
    )


class IncidentListResponse(BaseModel):
    incidents: List[IncidentRecord]
    total: int
