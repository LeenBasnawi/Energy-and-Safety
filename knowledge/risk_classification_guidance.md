# Risk Classification Guidance

> **Prototype project guidance only. Not an approved site SOP, not a certified safety
> standard, and not a substitute for facility-specific procedures. All operational
> decisions require authorised human approval.**

---

## About This Document

This document describes the risk classification logic implemented in the Energy & Safety
prototype project. It is derived directly from `docs/incident_agent_workflow.md`.

**This describes project prototype classification logic. It is not a facility operating
policy.** It documents how the prototype assigns LOW, MEDIUM, and HIGH risk levels based
on the V6 Compact model output and optional operator context. It does not define
escalation procedures, response protocols, or safety-critical actions. Those require
site-specific review by qualified personnel.

---

## Risk Levels and Incident Status Values

The prototype produces three risk levels and three incident status values.

| Risk Level | Incident Status | Meaning |
|---|---|---|
| LOW | NORMAL | Model assessed conditions as normal; no corroborating alarm context |
| MEDIUM | REVIEW_REQUIRED | Elevated concern requiring operator verification |
| HIGH | POTENTIAL_FLOW_INSTABILITY | Strong flow instability signal; immediate human review needed |

---

## Classification Logic

The following table documents the prototype's classification rules, as implemented in
`src/agent/incident_agent.py`.

| Condition | Risk Level | Incident Status |
|---|---|---|
| NORMAL model prediction, no relevant alarm | LOW | NORMAL |
| NORMAL model prediction + relevant alarm keyword | MEDIUM | REVIEW_REQUIRED |
| FLOW_INSTABILITY prediction, probability in [0.50, 0.75), no alarm | MEDIUM | REVIEW_REQUIRED |
| FLOW_INSTABILITY prediction, probability ≥ 0.75 | HIGH | POTENTIAL_FLOW_INSTABILITY |
| FLOW_INSTABILITY prediction + relevant alarm (any probability ≥ 0.50) | HIGH | POTENTIAL_FLOW_INSTABILITY |

### What MEDIUM Risk Means

A MEDIUM risk classification means the prototype has identified an elevated concern
that requires operator verification, but the signal is not strong enough alone to
warrant the highest risk level. MEDIUM risk (incident status: REVIEW_REQUIRED) is
assigned in two circumstances:

1. The model predicts NORMAL conditions, but a relevant alarm keyword was present in
   the recent alarm field — the MEDIUM classification reflects that the alarm context
   warrants a closer look even though the ML model did not detect a flow instability
   signal.

2. The model predicts FLOW_INSTABILITY with a risk probability in the range
   [0.50, 0.75) and no corroborating alarm is present — the MEDIUM classification
   reflects a moderate flow instability signal that requires human review before
   any action is taken.

The MEDIUM risk level triggers `human_review_required = True`. It does not
constitute an authoritative fault diagnosis or an instruction to take action.

### What HIGH Risk Means

A HIGH risk classification (incident status: POTENTIAL_FLOW_INSTABILITY) is assigned
when the flow instability signal is strong:

- The model predicts FLOW_INSTABILITY with a risk probability at or above the
  high-risk threshold of 0.75, regardless of alarm context.
- The model predicts FLOW_INSTABILITY at any probability ≥ 0.50 and a relevant alarm
  is also present.

HIGH risk triggers `human_review_required = True` with the highest urgency flag.

### What LOW Risk Means

A LOW risk classification (incident status: NORMAL) is assigned when the model
predicts NORMAL conditions and no relevant alarm is present. `human_review_required`
is False. Standard monitoring continues.

### Probability Thresholds

- **Classification boundary:** 0.50 — probabilities at or above this value are
  classified as FLOW_INSTABILITY; below as NORMAL.
- **High-risk boundary:** 0.75 — FLOW_INSTABILITY predictions at or above this
  probability are assigned HIGH risk regardless of alarm context.

These thresholds are fixed in the prototype and were not operationally tuned for any
specific facility. They reflect neutral defaults chosen before final test evaluation.

### Alarm Context Interaction

Alarm context (the `recent_alarm` field) is assessed using keyword-based matching.
A relevant alarm can increase the urgency of an assessment (e.g. escalate NORMAL to
MEDIUM) but it cannot suppress a FLOW_INSTABILITY model signal. The ML output always
takes precedence. Context never silently overrides the model.

Alarm relevance is non-authoritative pattern matching. It does not replace a qualified
operator's judgement about whether an alarm is genuinely relevant to flow instability
at the specific well.

---

## Human Review Required

The `human_review_required` field is `True` for MEDIUM and HIGH risk assessments.
It is `False` for LOW.

This flag is a decision-support indicator only. It signals that an operator should
review the assessment. It does not substitute for the facility's own escalation
procedures or the judgement of authorised personnel.

---

## Autonomous Action Constraint

`autonomous_action_allowed` is always `False` in every output of this prototype,
regardless of risk level. The system never issues commands to any industrial control
system (DCS, SCADA, PLC, SIS), shuts down or isolates equipment, evacuates personnel,
or changes operating parameters. All consequential safety decisions require authorised
human approval.

---

## Evidence Structure

Every result includes a tagged evidence list that separates ML findings from contextual
signals. ML evidence is always listed first. Context never overrides ML. Missing context
is explicitly stated, not invented.

Evidence tag conventions:
- `[ML]` — from the V6 Compact model inference
- `[CONTEXT]` — from operator-supplied context fields

---

*Source: `docs/incident_agent_workflow.md` — Prototype project guidance only.*
