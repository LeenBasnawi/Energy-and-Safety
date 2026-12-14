# Incident Agent Workflow

**Module:** `src/agent/incident_agent.py`\
**Status:** MVP prototype — decision support only. NOT validated for production safety deployment.

---

## ⚠️ Safety Contract

> This agent is a **decision-support prototype** for human situational awareness only.
>
> It MUST NEVER:
> - automatically shut down or isolate equipment
> - evacuate personnel
> - change operating parameters
> - issue commands to any industrial control system
>
> `autonomous_action_allowed` is **always `False`** in every output.\
> All consequential safety decisions require human approval.

---

## Workflow Overview

1. Validate the pressure samples and run Model 1 (V6 Compact).
2. Determine risk and human review from the prediction, probability and
   relevant alarm. Assemble the supporting evidence, recommendations and summary.
3. When supplied, use [window context](#optional-window-evidence) to attach
   Model 2 Sensor Diagnostic Evidence after the assessment is complete.
4. Return the original assessment and any separate diagnostics with
   `autonomous_action_allowed = False`.

## Input / Output Contract

### Python input

The base fields below also support an optional Python `diagnostic_context` dictionary.

```python
payload = {
    "p_tpt_samples":       list[float],   # required — raw 1-Hz P-TPT readings
    "well_id":             str | None,    # optional
    "recent_alarm":        str | None,    # optional — free text
    "maintenance_context": str | None,    # optional — free text
    "operator_note":       str | None,    # optional — free text
}
```

`p_tpt_samples` must contain at least 60 finite, non-NaN float values.\
Ideally 600 samples (10 minutes at 1 Hz). No silent imputation.

### Base output

```python
result = {
    "model_prediction":        "NORMAL" | "FLOW_INSTABILITY",
    "risk_probability":        float,            # 0.0 – 1.0
    "risk_level":              "LOW" | "MEDIUM" | "HIGH",
    "incident_status":         "NORMAL" | "REVIEW_REQUIRED" | "POTENTIAL_FLOW_INSTABILITY",
    "summary":                 str,              # plain-language explanation
    "evidence":                list[str],        # [ML] and [CONTEXT] tagged items
    "recommended_actions":     list[str],        # human-only recommendations
    "human_review_required":   bool,
    "autonomous_action_allowed": False,          # always False
    "model_version":           "V6 Compact",
}
```

---

## Risk Classification Logic

| Condition | Risk Level | Incident Status |
|-----------|------------|-----------------|
| NORMAL prediction, no relevant alarm | LOW | NORMAL |
| NORMAL prediction + relevant alarm | MEDIUM | REVIEW_REQUIRED |
| FI prediction, prob in [0.50, 0.75), no alarm | MEDIUM | REVIEW_REQUIRED |
| FI prediction, prob ≥ 0.75 | HIGH | POTENTIAL_FLOW_INSTABILITY |
| FI prediction + relevant alarm (any prob) | HIGH | POTENTIAL_FLOW_INSTABILITY |

**Decision thresholds**
- Classification boundary: `THRESHOLD = 0.50` (inherits from V6)
- High-risk boundary: `HIGH_THRESHOLD = 0.75`

**Alarm relevance** is keyword-based (`_alarm_is_relevant()`). A relevant alarm
can increase urgency but cannot suppress a NORMAL model signal.
Context **never** silently overrides the ML output.

---

## Evidence Structure

Every result contains a list of tagged evidence items in this order:

```
[ML] V6 Compact model prediction: FLOW_INSTABILITY (risk probability = 0.8120, threshold = 0.50)
[CONTEXT] Well identifier: WELL-00001
[CONTEXT] Recent alarm reported: "pressure fluctuation detected" (relevant to flow instability)
[CONTEXT] Maintenance context: "last inspection 14 days ago"
[CONTEXT] Operator note: "noticed sluggish response this morning"
```

If optional context is absent, it is noted explicitly:
```
[CONTEXT] Recent alarm: none reported
[CONTEXT] Maintenance context: not provided
[CONTEXT] Operator note: not provided
```

**ML evidence comes first. Context never overrides ML. Missing context is stated, not invented.**

---

## Recommended Actions

Actions are purely recommendations for human operators. They are tailored to risk level:

### LOW
- Continue standard monitoring
- Review next 10-minute window to confirm stability

### MEDIUM
- Operator review recommended: verify P-TPT trend on the control panel
- Cross-check adjacent sensors (T-TPT, flow rate, choke position)
- Review alarm log and maintenance notes
- If instability confirmed, escalate to a qualified engineer

### HIGH
- [URGENT] Immediate human review required
- Alert an authorised operator and/or safety engineer
- Review P-TPT trend and all associated sensor readings in real time
- Investigate alarm root cause (if alarm corroborates)
- Document findings; follow site-specific emergency response procedures
- **Any intervention requires authorisation from a qualified engineer — this system does not issue such commands**

---

## Example outputs

These selected fields come from submitting unchanged `GET /api/demo/{scenario_id}`
payloads to `POST /api/analyse`. The high-risk example is synthetic.

| Scenario ID | V6 prediction | Probability | Incident status | Review required | Evidence level |
|---|---|---:|---|---|---|
| `normal` | NORMAL | 0.091044 | NORMAL | No | Insufficient |
| `review_required` | NORMAL | 0.462231 | REVIEW_REQUIRED | Yes | Limited |
| `high_risk_stress_test` | FLOW_INSTABILITY | 1.000000 | POTENTIAL_FLOW_INSTABILITY | Yes | Limited |

In the second case, the pressure alarm raises the review priority. The
prediction remains NORMAL. In all three, `autonomous_action_allowed = False`.
Manual requests without demo metadata return the base fields only.

## Usage

```python
from src.agent.incident_agent import analyse, AgentInputError
from src.inference.v6_inference import InferenceInputError

payload = {
    "p_tpt_samples":       my_p_tpt_window,
    "well_id":             "WELL-00001",
    "recent_alarm":        None,
    "maintenance_context": None,
    "operator_note":       None,
}

try:
    result = analyse(payload)
    print(result["risk_level"], result["incident_status"])
    print(result["summary"])
except AgentInputError as e:
    print(f"Bad payload: {e}")
except InferenceInputError as e:
    print(f"Bad sensor data: {e}")
```

---

## Error Handling

| Exception | Cause |
|-----------|-------|
| `AgentInputError` | Payload is not a dict, or `p_tpt_samples` is missing/None |
| `InferenceInputError` | Sensor data is empty, non-numeric, contains NaN/Inf, or has fewer than 60 samples |

Neither exception is silently swallowed. The caller is responsible for handling them.

---

## Dashboard and chat

The React dashboard sends one `POST /api/analyse`. A verified
`diagnostic_scenario_id` enables the [live diagnostic section](system_architecture.md#live-sensor-diagnostic-evidence).
FastAPI resolves the demo reference before invoking the agent. Arbitrary
manual readings have no assigned clock. SQLite and exports retain the original
incident fields only.

`POST /api/chat` uses [watsonx Orchestrate](watsonx_orchestrate_integration.md).
Its packaged V6 tool and project guidance retrieval run independently of the
dashboard assessment.

## Files

| File | Purpose |
|------|---------|
| `src/agent/incident_agent.py` | Agent implementation |
| `tests/test_incident_agent.py` | Pytest suite (safety + contract + paths) |
| `docs/incident_agent_workflow.md` | This document |
| `src/inference/v6_inference.py` | V6 ML inference module (called, not modified) |
| `docs/v6_model_card.md` | Model limitations and test performance |

---

*MVP prototype — Petrobras 3W hackathon — December 2026.*

## Optional window evidence

The same Python agent completes the Model 1 NORMAL versus FLOW_INSTABILITY
assessment first. It then calls Model 2 once if given diagnostic context.

```python
from src.agent.incident_agent import analyse

result = analyse({
    "p_tpt_samples": pressure_samples,
    "well_id": well_id,
    "diagnostic_context": {"frame": frame, "window_start": start, "input_id": source_id},
})
```

Supply one source and well in a pandas DataFrame with a DatetimeIndex and
one row per second for [start, start + 600 seconds). Use the same 600 ordered
pressure readings as Model 1. Observed P-TPT values must match exactly.
Where supplied, well IDs must agree. The caller remains responsible for source
alignment when identifiers or readings are absent. Only the immediately preceding
600 seconds can supply history. Missing history or sensors appear as limitations.

The ten original fields remain unchanged. Only calls supplying diagnostic_context
get an additional diagnostic_evidence object with the [Model 2 schema](model2_diagnostics.md).
Malformed context or a diagnostic failure yields evidence_level unavailable,
empty sensor diagnostics, null provenance and a limitation. Unexpected errors
are logged. Model 1 validation errors still propagate. Requests without a verified demo reference
retain their original response.

Model 2 cannot override predictions, probabilities, risk or recommendations.
Predictive Model 2 research remains suspended. No hydrate diagnosis is made.
Both sections keep autonomous_action_allowed false. Consequential actions
require authorized human review regardless of the review flag.
