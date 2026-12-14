"""
incident_agent.py
=================
MVP incident-analysis agent workflow for the 3W Flow Instability prototype.

Workflow
--------
  Sensor data (P-TPT window)
  → V6 Flow Instability risk signal  (src.inference.v6_inference.predict)
  → Context-aware incident assessment
  → Risk / severity classification
  → Explainable recommendation
  → Human review / escalation output

SAFETY CONTRACT
---------------
This agent is a **decision-support prototype only**.

It MUST NEVER:
  - automatically shut down equipment
  - isolate equipment or pipelines
  - evacuate personnel
  - change operating parameters
  - issue commands to any industrial control system

For any elevated-risk condition it MAY ONLY:
  - generate a notification or alert for a human operator
  - recommend inspection by qualified personnel
  - recommend reviewing related sensor readings and alarms
  - recommend escalation to an authorised operator or safety engineer

``autonomous_action_allowed`` is ALWAYS ``False`` in every output.

All consequential safety decisions require human approval.

PUBLIC INTERFACE
----------------
  analyse(payload) → dict

  payload keys:
    p_tpt_samples         required   list | np.ndarray of float
    well_id               optional   str | None
    recent_alarm          optional   str | None
    maintenance_context   optional   str | None
    operator_note         optional   str | None
    diagnostic_context    optional   dict with frame, window_start and input_id

  Returns:
    model_prediction        "NORMAL" | "FLOW_INSTABILITY"
    risk_probability        float [0, 1]
    risk_level              "LOW" | "MEDIUM" | "HIGH"
    incident_status         "NORMAL" | "REVIEW_REQUIRED" | "POTENTIAL_FLOW_INSTABILITY"
    summary                 str  (plain-language explanation)
    evidence                list[str]
    recommended_actions     list[str]
    human_review_required   bool
    autonomous_action_allowed  False  (always)
    model_version           "V6 Compact"

  Raises:
    AgentInputError         for missing / malformed payload
    InferenceInputError     propagated from v6_inference for bad sensor data
"""
from __future__ import annotations

import logging
from typing import Any, Union

import numpy as np

from src.inference.v6_inference import (
    MODEL_VERSION,
    THRESHOLD,
    InferenceInputError,
    predict,
)

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

RISK_LOW    = "LOW"
RISK_MEDIUM = "MEDIUM"
RISK_HIGH   = "HIGH"

STATUS_NORMAL   = "NORMAL"
STATUS_REVIEW   = "REVIEW_REQUIRED"
STATUS_POTENTIAL = "POTENTIAL_FLOW_INSTABILITY"

# Probability thresholds for the two-tier risk escalation above 0.50
# (0.50 is V6's classification boundary — fixed)
MEDIUM_THRESHOLD = THRESHOLD          # 0.50 — FI prediction, moderate signal
HIGH_THRESHOLD   = 0.75              # strong FI signal → elevated urgency

# Keywords that constitute a "relevant alarm" — alarm text is not authoritative
# but can increase urgency when it corroborates the model signal.
_ALARM_KEYWORDS = frozenset({
    "instability", "flow", "unstable", "pressure", "fluctuation",
    "surge", "slug", "abnormal", "alert", "warning", "critical",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class AgentInputError(ValueError):
    """Raised for missing or structurally malformed agent payload."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_field(payload: dict, key: str, required: bool = False) -> Any:
    """Return payload[key] or None; raise AgentInputError if required and absent."""
    value = payload.get(key)
    if required and value is None:
        raise AgentInputError(
            f"Required field '{key}' is missing or None in the agent payload."
        )
    return value


def _alarm_is_relevant(alarm_text: str | None) -> bool:
    """
    Return True when the alarm text contains at least one keyword that could
    be correlated with flow instability.  Conservative: only used to escalate
    urgency, never to override a NORMAL model signal.
    """
    if not alarm_text:
        return False
    lower = alarm_text.lower()
    return any(kw in lower for kw in _ALARM_KEYWORDS)


def _classify_risk(
    model_prediction: str,
    risk_probability: float,
    alarm_is_relevant: bool,
) -> tuple[str, str]:
    """
    Return (risk_level, incident_status).

    Rules (explicit, easy to change):
    - NORMAL prediction + prob < 0.50 → LOW / NORMAL
    - FI prediction + prob in [0.50, HIGH_THRESHOLD) → MEDIUM / REVIEW_REQUIRED
      (or if alarm corroborates a near-normal signal: MEDIUM / REVIEW_REQUIRED)
    - FI prediction + prob >= HIGH_THRESHOLD → HIGH / POTENTIAL_FLOW_INSTABILITY
    - FI prediction + relevant alarm (regardless of probability band) → at least HIGH
    """
    is_fi = (model_prediction == "FLOW_INSTABILITY")

    if not is_fi:
        # NORMAL prediction — alarm can nudge to MEDIUM for operator awareness
        if alarm_is_relevant:
            return RISK_MEDIUM, STATUS_REVIEW
        return RISK_LOW, STATUS_NORMAL

    # FI prediction path
    if risk_probability >= HIGH_THRESHOLD or alarm_is_relevant:
        return RISK_HIGH, STATUS_POTENTIAL
    return RISK_MEDIUM, STATUS_REVIEW


def _build_evidence(
    model_prediction: str,
    risk_probability: float,
    well_id: str | None,
    recent_alarm: str | None,
    maintenance_context: str | None,
    operator_note: str | None,
    alarm_is_relevant: bool,
) -> list[str]:
    """
    Collect structured evidence items.
    ML evidence comes first; contextual evidence follows.
    Missing optional fields are explicitly noted.
    """
    evidence: list[str] = []

    # --- ML evidence ---
    evidence.append(
        f"[ML] V6 Compact model prediction: {model_prediction} "
        f"(risk probability = {risk_probability:.4f}, threshold = {THRESHOLD})"
    )
    if well_id:
        evidence.append(f"[CONTEXT] Well identifier: {well_id}")
    else:
        evidence.append("[CONTEXT] Well identifier: not provided")

    # --- Contextual evidence ---
    if recent_alarm:
        relevance = "relevant to flow instability" if alarm_is_relevant else "not directly linked to flow instability"
        evidence.append(
            f"[CONTEXT] Recent alarm reported: \"{recent_alarm}\" ({relevance})"
        )
    else:
        evidence.append("[CONTEXT] Recent alarm: none reported")

    if maintenance_context:
        evidence.append(f"[CONTEXT] Maintenance context: \"{maintenance_context}\"")
    else:
        evidence.append("[CONTEXT] Maintenance context: not provided")

    if operator_note:
        evidence.append(f"[CONTEXT] Operator note: \"{operator_note}\"")
    else:
        evidence.append("[CONTEXT] Operator note: not provided")

    return evidence


def _build_recommended_actions(
    risk_level: str,
    model_prediction: str,
    alarm_is_relevant: bool,
    well_id: str | None,
) -> list[str]:
    """
    Return a list of recommended human actions.

    SAFETY: No item in this list may instruct an autonomous system to
    shut down, isolate, evacuate, or actuate any equipment.
    All items are recommendations for human operators only.
    """
    well_ref = f" for {well_id}" if well_id else ""
    actions: list[str] = []

    if risk_level == RISK_LOW:
        actions.append(
            f"Continue standard monitoring{well_ref}. No immediate action required."
        )
        actions.append(
            "Review next 10-minute window to confirm stable operating conditions."
        )

    elif risk_level == RISK_MEDIUM:
        actions.append(
            f"Operator review recommended{well_ref}: "
            "verify current P-TPT trend on the control panel."
        )
        actions.append(
            "Cross-check adjacent sensor readings (T-TPT, flow rate, choke position) "
            "for corroborating evidence of instability."
        )
        actions.append(
            "Review recent alarm log and maintenance notes for{} context.".format(
                f" {well_id}" if well_id else " this well"
            )
        )
        actions.append(
            "If instability is visually confirmed, escalate to a qualified engineer "
            "for further assessment."
        )

    elif risk_level == RISK_HIGH:
        actions.append(
            f"[URGENT] Immediate human review required{well_ref}. "
            "Do NOT rely solely on this AI signal for safety decisions."
        )
        actions.append(
            "Alert an authorised operator and/or safety engineer to assess "
            "current well conditions immediately."
        )
        actions.append(
            "Review P-TPT trend and all associated sensor readings in real time."
        )
        if alarm_is_relevant:
            actions.append(
                "Recent alarm corroborates the model signal — investigate alarm root cause."
            )
        actions.append(
            "Document findings and follow site-specific emergency response procedures "
            "if conditions are confirmed by the operator."
        )
        actions.append(
            "Any intervention (choke adjustment, shutdown, isolation) requires "
            "authorisation from a qualified engineer — this system does not issue "
            "such commands."
        )

    return actions


def _build_summary(
    model_prediction: str,
    risk_probability: float,
    risk_level: str,
    incident_status: str,
    well_id: str | None,
    recent_alarm: str | None,
    maintenance_context: str | None,
    operator_note: str | None,
    alarm_is_relevant: bool,
    human_review_required: bool,
) -> str:
    """
    Compose a plain-language summary.  Clearly separates ML findings,
    contextual evidence, and the human-review recommendation.
    Does not invent context that was not provided.
    """
    well_str = f" for well {well_id}" if well_id else ""

    # ML finding
    if model_prediction == "FLOW_INSTABILITY":
        ml_line = (
            f"The V6 Compact model detected a **Flow Instability signal**{well_str} "
            f"with a risk probability of {risk_probability:.4f} "
            f"(threshold = {THRESHOLD}). "
        )
    else:
        ml_line = (
            f"The V6 Compact model assessed conditions as **Normal**{well_str} "
            f"with a risk probability of {risk_probability:.4f} "
            f"(below the classification threshold of {THRESHOLD}). "
        )

    # Risk level
    risk_line = f"Risk level: **{risk_level}**. "

    # Context
    ctx_parts: list[str] = []
    if recent_alarm:
        rel = "relevant to flow instability" if alarm_is_relevant else "unrelated to flow instability"
        ctx_parts.append(f"a recent alarm (\"{recent_alarm}\", {rel})")
    if maintenance_context:
        ctx_parts.append(f"maintenance context (\"{maintenance_context}\")")
    if operator_note:
        ctx_parts.append(f"an operator note (\"{operator_note}\")")

    if ctx_parts:
        ctx_line = "Additional context provided: " + "; ".join(ctx_parts) + ". "
    else:
        ctx_line = "No additional operational context was provided. "

    # Review recommendation
    if human_review_required:
        review_line = (
            "Human review is recommended. "
            "This output is an AI risk signal — all consequential decisions "
            "must be made by a qualified human operator or safety engineer."
        )
    else:
        review_line = (
            "No immediate human review is required. "
            "Continue standard monitoring."
        )

    return ml_line + risk_line + ctx_line + review_line


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _diagnostic_evidence(context, samples, well_id) -> dict:
    """Isolate optional diagnostics from the completed V6 assessment."""
    unavailable = {
        "model2_type": "diagnostic_evidence",
        "predictive_classification": False,
        "autonomous_action_allowed": False,
        "evidence_level": "unavailable",
        "evidence_reasons": ["No diagnostic assessment was completed."],
        "cross_sensor_consistency": "insufficient_evidence",
        "compared_directions": {},
        "sensor_diagnostics": {},
        "limitations": [],
        "provenance": None,
    }
    try:
        from src.model2_diagnostics import diagnose_window

        if not isinstance(context, dict) or not {"frame", "window_start", "input_id"} <= context.keys():
            raise ValueError("Expected frame, window_start and input_id")
        evidence = diagnose_window(
            context["frame"], window_start=context["window_start"],
            input_id=context["input_id"], expected_well_id=well_id,
            expected_p_tpt=samples,
        )
        if (evidence.keys() != unavailable.keys()
                or evidence["model2_type"] != "diagnostic_evidence"
                or evidence["predictive_classification"] is not False
                or evidence["autonomous_action_allowed"] is not False
                or evidence["evidence_level"] not in ("insufficient", "limited", "sufficient")):
            raise RuntimeError("Unexpected Model 2 evidence contract")
        return evidence
    except ValueError as exc:
        logging.getLogger(__name__).warning("Diagnostic context rejected: %s", exc)
        unavailable["limitations"].append(
            "Check the source, well and alignment with the 600-second pressure window."
        )
    except Exception:
        logging.getLogger(__name__).exception("Model 2 diagnostic failure")
        unavailable["limitations"].append("Sensor diagnostics failed. Review the source data manually.")
    return unavailable


def analyse(payload: dict) -> dict:
    """
    Run the full incident-analysis workflow for one 10-minute P-TPT window.

    Parameters
    ----------
    payload : dict
        Must contain:
            p_tpt_samples : list | np.ndarray of float
        May contain (all optional, may be None):
            well_id               : str
            recent_alarm          : str
            maintenance_context   : str
            operator_note         : str

    Returns
    -------
    dict
        See module docstring for field descriptions.
        Supplying diagnostic_context adds a separate diagnostic_evidence section.
        ``autonomous_action_allowed`` is always ``False``.

    Raises
    ------
    AgentInputError
        If the payload is not a dict or ``p_tpt_samples`` is missing.
    InferenceInputError
        Propagated from v6_inference if sensor data is invalid.
    """
    # --- 1. Validate payload structure ---
    if not isinstance(payload, dict):
        raise AgentInputError(
            f"Payload must be a dict, got {type(payload).__name__}."
        )

    samples             = _extract_field(payload, "p_tpt_samples", required=True)
    well_id             = _extract_field(payload, "well_id")
    recent_alarm        = _extract_field(payload, "recent_alarm")
    maintenance_context = _extract_field(payload, "maintenance_context")
    operator_note       = _extract_field(payload, "operator_note")

    # Coerce string well_id / context to str or None
    well_id             = str(well_id).strip() or None if well_id else None
    recent_alarm        = str(recent_alarm).strip() or None if recent_alarm else None
    maintenance_context = str(maintenance_context).strip() or None if maintenance_context else None
    operator_note       = str(operator_note).strip() or None if operator_note else None

    # --- 2. Run V6 inference (validation happens inside predict()) ---
    inference_result = predict(samples)   # raises InferenceInputError if invalid

    model_prediction = inference_result["prediction"]
    risk_probability = inference_result["risk_probability"]

    # --- 3. Assess contextual signals ---
    alarm_relevant = _alarm_is_relevant(recent_alarm)

    # --- 4. Classify risk level ---
    risk_level, incident_status = _classify_risk(
        model_prediction, risk_probability, alarm_relevant
    )

    # --- 5. Determine human-review requirement ---
    human_review_required = risk_level in (RISK_MEDIUM, RISK_HIGH)

    # --- 6. Build evidence list ---
    evidence = _build_evidence(
        model_prediction, risk_probability,
        well_id, recent_alarm, maintenance_context, operator_note,
        alarm_relevant,
    )

    # --- 7. Build recommended actions ---
    recommended_actions = _build_recommended_actions(
        risk_level, model_prediction, alarm_relevant, well_id
    )

    # --- 8. Build plain-language summary ---
    summary = _build_summary(
        model_prediction, risk_probability, risk_level, incident_status,
        well_id, recent_alarm, maintenance_context, operator_note,
        alarm_relevant, human_review_required,
    )

    # --- 9. Compose output ---
    result = {
        "model_prediction":         model_prediction,
        "risk_probability":         risk_probability,
        "risk_level":               risk_level,
        "incident_status":          incident_status,
        "summary":                  summary,
        "evidence":                 evidence,
        "recommended_actions":      recommended_actions,
        "human_review_required":    human_review_required,
        "autonomous_action_allowed": False,          # ALWAYS False — never changes
        "model_version":            MODEL_VERSION,
    }
    if "diagnostic_context" in payload:
        result["diagnostic_evidence"] = _diagnostic_evidence(
            payload["diagnostic_context"], samples, well_id
        )
    return result
