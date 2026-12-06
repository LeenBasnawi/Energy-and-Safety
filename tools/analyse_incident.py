"""
NOTE — legacy local wrapper
---------------------------
This file is a local development copy retained for reference. It imports from
``src.agent.incident_agent`` and is NOT the deployable package.

The self-contained watsonx Orchestrate deployment package is under
``orchestrate_tool/`` — that directory contains co-located copies of the
inference module, agent logic, and model artefact and is what should be
deployed to a watsonx Orchestrate environment.

analyse_incident.py
===================
IBM watsonx Orchestrate Python tool wrapper for the 3W Flow Instability
incident-analysis agent.

This module exposes the existing ``analyse(payload)`` function from
``src.agent.incident_agent`` as a single Orchestrate Python tool named
``analyse_incident``.

SAFETY CONTRACT (inherited — not weakened)
-------------------------------------------
This wrapper is a **decision-support interface only**.

``autonomous_action_allowed`` is ALWAYS ``False`` in every output.
All consequential safety decisions require human approval.
This tool MUST NEVER autonomously:
  - shut down or isolate equipment
  - evacuate personnel
  - change operating parameters
  - issue commands to any industrial control system

It may only surface human-review recommendations and risk signals.
"""
from __future__ import annotations

from typing import List, Optional

from ibm_watsonx_orchestrate.agent_builder.tools import tool, ToolPermission

from src.agent.incident_agent import analyse


@tool(
    name="analyse_incident",
    description=(
        "Analyse a 10-minute P-TPT sensor window from an oil-and-gas well for "
        "Flow Instability risk. Returns a risk level (LOW / MEDIUM / HIGH), "
        "incident status, plain-language summary, evidence list, and recommended "
        "operator actions. This is a decision-support signal only — "
        "autonomous_action_allowed is always False."
    ),
    permission=ToolPermission.READ_ONLY,
)
def analyse_incident(
    p_tpt_samples: List[float],
    well_id: Optional[str] = None,
    recent_alarm: Optional[str] = None,
    maintenance_context: Optional[str] = None,
    operator_note: Optional[str] = None,
) -> dict:
    """
    Run the full 3W Flow Instability incident-analysis workflow.

    Parameters
    ----------
    p_tpt_samples : list of float
        Raw 1-Hz P-TPT pressure readings for a single 10-minute window.
        Must contain at least 60 finite, non-NaN values (ideally 600).
    well_id : str, optional
        Well identifier (e.g. ``"WELL-7A"``). Used for context in the report.
    recent_alarm : str, optional
        Text of the most recent DCS / SCADA alarm, if any.
    maintenance_context : str, optional
        Free-text summary of recent maintenance activity on the well.
    operator_note : str, optional
        Free-text note from the operator on shift.

    Returns
    -------
    dict
        model_prediction        "NORMAL" | "FLOW_INSTABILITY"
        risk_probability        float [0, 1]
        risk_level              "LOW" | "MEDIUM" | "HIGH"
        incident_status         "NORMAL" | "REVIEW_REQUIRED" |
                                "POTENTIAL_FLOW_INSTABILITY"
        summary                 str — plain-language explanation
        evidence                list[str]
        recommended_actions     list[str]  (human operators only)
        human_review_required   bool
        autonomous_action_allowed  False  (always — never changes)
        model_version           "V6 Compact"

    Raises
    ------
    AgentInputError
        If the payload is structurally invalid.
    InferenceInputError
        If the sensor samples are invalid (NaN, Inf, too short, non-numeric).
    """
    payload = {
        "p_tpt_samples":       p_tpt_samples,
        "well_id":             well_id,
        "recent_alarm":        recent_alarm,
        "maintenance_context": maintenance_context,
        "operator_note":       operator_note,
    }
    return analyse(payload)
