"""
response.py
===========
Pydantic response model for POST /api/analyse.

Field names and types mirror the analyse() return dict contract exactly:
  src.agent.incident_agent.analyse(payload) — see that module for the
  authoritative contract.

autonomous_action_allowed is declared as Literal[False] so that any future
code change that returns a non-False value is caught as a validation error at
the API boundary rather than silently forwarded to callers.
"""
from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class DiagnosticModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SensorSummary(DiagnosticModel):
    mean: FiniteFloat | None
    std: FiniteFloat | None
    range: FiniteFloat | None
    iqr: FiniteFloat | None
    slope: FiniteFloat | None
    first_diff_mean: FiniteFloat | None
    first_diff_std: FiniteFloat | None


class SensorDiagnostic(DiagnosticModel):
    available: bool
    valid_ratio: FiniteFloat = Field(ge=0, le=1)
    quality_state: Literal["varying", "constant", "unavailable"]
    current_summary: SensorSummary
    historical_available: bool
    historical_median: FiniteFloat | None
    mean_delta_from_history: FiniteFloat | None


class Interval(DiagnosticModel):
    start: str
    end_exclusive: str


Sensor = Literal["P-TPT", "P-PDG", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]


class DiagnosticProvenance(DiagnosticModel):
    input_id: str
    window: Interval
    history: Interval | None
    sensors_evaluated: list[Sensor]


class DiagnosticEvidence(DiagnosticModel):
    model2_type: Literal["diagnostic_evidence"]
    predictive_classification: Literal[False]
    autonomous_action_allowed: Literal[False]
    evidence_level: Literal["sufficient", "limited", "insufficient", "unavailable"]
    evidence_reasons: list[str]
    cross_sensor_consistency: Literal["consistent", "mixed", "insufficient_evidence"]
    compared_directions: dict[Sensor, Literal["up", "down"]]
    sensor_diagnostics: dict[Sensor, SensorDiagnostic]
    limitations: list[str]
    provenance: DiagnosticProvenance | None


class AnalyseResponse(BaseModel):
    diagnostic_evidence: DiagnosticEvidence | None = None
    model_prediction: str = Field(
        ...,
        description="V6 Compact model classification: 'NORMAL' or 'FLOW_INSTABILITY'.",
    )
    risk_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Predicted probability of FLOW_INSTABILITY (0.0–1.0).",
    )
    risk_level: str = Field(
        ...,
        description="Contextual risk level: 'LOW', 'MEDIUM', or 'HIGH'.",
    )
    incident_status: str = Field(
        ...,
        description=(
            "Incident classification: 'NORMAL', 'REVIEW_REQUIRED', "
            "or 'POTENTIAL_FLOW_INSTABILITY'."
        ),
    )
    summary: str = Field(
        ...,
        description="Plain-language explanation of the assessment.",
    )
    evidence: List[str] = Field(
        ...,
        description="Structured evidence items (ML findings first, then contextual).",
    )
    recommended_actions: List[str] = Field(
        ...,
        description="Human-only recommended actions appropriate to the risk level.",
    )
    human_review_required: bool = Field(
        ...,
        description="True when risk_level is MEDIUM or HIGH.",
    )
    autonomous_action_allowed: Literal[False] = Field(
        False,
        description=(
            "Always False. This system never issues autonomous safety commands. "
            "All consequential decisions require authorised human approval."
        ),
    )
    model_version: str = Field(
        ...,
        description="Model identifier — always 'V6 Compact'.",
    )
