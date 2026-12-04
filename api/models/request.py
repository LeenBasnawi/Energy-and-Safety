"""
request.py
==========
Pydantic request model for POST /api/analyse.

Field names and types mirror the analyse() payload contract exactly:
  src.agent.incident_agent.analyse(payload) — see that module for the
  authoritative contract.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class AnalyseRequest(BaseModel):
    p_tpt_samples: List[float] = Field(
        ...,
        min_length=60,
        description=(
            "Raw 1-Hz P-TPT pressure readings for a single 10-minute window. "
            "Must contain at least 60 finite, non-NaN values (ideally 600). "
            "No imputation is performed."
        ),
    )
    well_id: Optional[str] = Field(
        None,
        description="Well identifier (e.g. 'WELL-00003'). Optional.",
    )
    recent_alarm: Optional[str] = Field(
        None,
        description="Most recent alarm text from the control system. Optional.",
    )
    maintenance_context: Optional[str] = Field(
        None,
        description="Relevant recent maintenance notes. Optional.",
    )
    operator_note: Optional[str] = Field(
        None,
        description="Free-text operator observation. Optional.",
    )
