"""
incidents.py
============
FastAPI router for incident history, incident export, and review acknowledgement.

Routes
------
  GET  /incidents                           — read-only history, newest-first
  GET  /incidents/{id}/export               — download one incident as JSON or Markdown
  POST /incidents/{id}/acknowledge-review   — record human review of an incident

Safety note
-----------
All routes are strictly read-only except acknowledge-review, which writes
audit metadata only (reviewer name and timestamp).  No mutation routes for
risk/model fields exist.  No autonomous-control actions are exposed.

Review acknowledgement records that an authorised human reviewed the AI-generated
incident assessment.  It does NOT authorise operational actions or OT/ICS commands.

Error mapping
-------------
  IncidentNotFoundError        → HTTP 404  (unknown incident_id)
  IncidentAlreadyReviewedError → HTTP 409  (incident already reviewed)
  IncidentStoreError           → HTTP 500  (database failure or integrity violation)
"""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator

from api.models.incident import IncidentListResponse, IncidentRecord
from api.services.incident_store import (
    IncidentAlreadyReviewedError,
    IncidentNotFoundError,
    IncidentReviewNotRequiredError,
    IncidentStoreError,
    acknowledge_one,
    load_all,
    load_one,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Request model for POST /incidents/{id}/acknowledge-review
# ---------------------------------------------------------------------------

class AcknowledgeReviewRequest(BaseModel):
    """
    Minimal request body for recording a human review acknowledgement.

    Contains only the reviewer's name — no approval, action-authorisation,
    or operational command fields.
    """

    reviewed_by: str = Field(
        ...,
        min_length=1,
        description=(
            "Name of the authorised human reviewer.  "
            "Must be non-empty after trimming whitespace."
        ),
    )

    @field_validator("reviewed_by")
    @classmethod
    def strip_and_check_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError(
                "reviewed_by must not be blank or whitespace-only."
            )
        return v


# ---------------------------------------------------------------------------
# Markdown formatting helpers
# ---------------------------------------------------------------------------

def _md_cell(value: object) -> str:
    """
    Render a value safely inside a Markdown table cell.

    - None / empty string → em-dash
    - Newlines replaced with a space (keep cell on one line)
    - Pipe characters escaped so they do not break the table
    """
    if value is None or value == "":
        return "\u2014"           # em-dash
    text = str(value)
    text = text.replace("\n", " ").replace("\r", "")
    text = text.replace("|", r"\|")
    return text


def _build_markdown(rec: IncidentRecord) -> str:
    """Return a human-readable Markdown incident report string."""
    evidence_lines = "\n".join(f"- {item}" for item in rec.evidence)
    action_lines   = "\n".join(f"- {item}" for item in rec.recommended_actions)

    review_acknowledged_label = "Yes" if rec.review_acknowledged else "No"

    return f"""\
# Incident Report

> **Decision-support only. No autonomous industrial control actions are permitted.**

---

## Identification

| Field         | Value                              |
|---------------|------------------------------------|
| Incident ID   | {_md_cell(rec.incident_id)}        |
| Timestamp     | {_md_cell(rec.timestamp)}          |
| Well ID       | {_md_cell(rec.well_id)}            |
| Model Version | {_md_cell(rec.model_version)}      |

## Assessment

| Field                     | Value                              |
|---------------------------|------------------------------------|
| Model Prediction          | {_md_cell(rec.model_prediction)}   |
| Risk Probability          | {rec.risk_probability:.4f}         |
| Risk Level                | {_md_cell(rec.risk_level)}         |
| Incident Status           | {_md_cell(rec.incident_status)}    |
| Human Review Required     | {"Yes" if rec.human_review_required else "No"} |
| Autonomous Action Allowed | No                                 |

## Sensor Window Statistics

| Field        | Value                              |
|--------------|------------------------------------|
| Sample Count | {rec.sample_count}                 |
| Minimum      | {rec.sample_min}                   |
| Maximum      | {rec.sample_max}                   |
| Mean         | {rec.sample_mean}                  |
| Std Dev      | {rec.sample_std}                   |

## Operational Context

| Field               | Value                              |
|---------------------|------------------------------------|
| Recent Alarm        | {_md_cell(rec.recent_alarm)}       |
| Maintenance Context | {_md_cell(rec.maintenance_context)}|
| Operator Note       | {_md_cell(rec.operator_note)}      |

## Review Acknowledgement

| Field                | Value                              |
|----------------------|------------------------------------|
| Review Acknowledged  | {review_acknowledged_label}        |
| Reviewed By          | {_md_cell(rec.reviewed_by)}        |
| Reviewed At          | {_md_cell(rec.reviewed_at)}        |

## Summary

{rec.summary}

## Evidence

{evidence_lines}

## Recommended Actions

{action_lines}

---

*Generated by AI-Powered Predictive Maintenance & OT Incident Analyst.*  
*Decision-support only. No autonomous industrial control actions are permitted.*
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get(
    "/incidents",
    response_model=IncidentListResponse,
    summary="Retrieve incident history",
    description=(
        "Returns all saved incident analyses ordered newest-first. "
        "Read-only — no mutations, no autonomous-control actions. "
        "Returns an empty list when no incidents have been recorded."
    ),
)
def get_incidents() -> IncidentListResponse:
    try:
        records = load_all()
    except IncidentStoreError:
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve incident history.",
        )
    return IncidentListResponse(incidents=records, total=len(records))


@router.get(
    "/incidents/{incident_id}/export",
    summary="Export one incident",
    description=(
        "Download a single saved incident as JSON or Markdown. "
        "Read-only — no mutations, no autonomous-control actions. "
        "format=json returns the canonical IncidentRecord. "
        "format=md returns a human-readable Markdown report."
    ),
)
def export_incident(
    incident_id: str,
    format: Annotated[Literal["json", "md"], Query(description="Export format: json or md")],
) -> Response:
    try:
        record = load_one(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status_code=404, detail="Incident not found.")
    except IncidentStoreError:
        raise HTTPException(status_code=500, detail="Could not retrieve incident.")

    if format == "json":
        body = record.model_dump_json(indent=2)
        filename = f"incident_{incident_id}.json"
        return Response(
            content=body,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # format == "md"
    body_md = _build_markdown(record)
    filename_md = f"incident_{incident_id}.md"
    return Response(
        content=body_md.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename_md}"'},
    )


@router.post(
    "/incidents/{incident_id}/acknowledge-review",
    response_model=IncidentRecord,
    summary="Record human review acknowledgement",
    description=(
        "Record that an authorised human has reviewed and acknowledged the "
        "AI-generated incident assessment.  Audit metadata only — does not "
        "authorise operational actions or OT/ICS commands.  "
        "Returns the updated IncidentRecord.  "
        "Returns 409 if the incident has already been acknowledged."
    ),
)
def acknowledge_review(
    incident_id: str,
    body: AcknowledgeReviewRequest,
) -> IncidentRecord:
    try:
        return acknowledge_one(incident_id, body.reviewed_by)
    except IncidentNotFoundError:
        raise HTTPException(status_code=404, detail="Incident not found.")
    except IncidentReviewNotRequiredError:
        raise HTTPException(
            status_code=409, detail="Incident does not require human review."
        )
    except IncidentAlreadyReviewedError:
        raise HTTPException(
            status_code=409, detail="Incident has already been reviewed."
        )
    except IncidentStoreError:
        raise HTTPException(
            status_code=500, detail="Could not acknowledge review."
        )
