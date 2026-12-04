# Incident Agent Workflow

**Module:** `src/agent/incident_agent.py`  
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
> `autonomous_action_allowed` is **always `False`** in every output.  
> All consequential safety decisions require human approval.

---

## Workflow Overview

```
┌─────────────────────────────────────┐
│  Input payload                      │
│  p_tpt_samples  (required)          │
│  well_id        (optional)          │
│  recent_alarm   (optional)          │
│  maintenance_context (optional)     │
│  operator_note  (optional)          │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  1. Payload validation              │
│     AgentInputError if malformed    │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  2. V6 Inference                    │
│  src.inference.v6_inference.predict │
│  → model_prediction                 │
│  → risk_probability                 │
│  InferenceInputError if bad data    │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  3. Contextual assessment           │
│  Alarm relevance check              │
│  (keyword-based, non-authoritative) │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  4. Risk classification             │
│  LOW / MEDIUM / HIGH                │
│  incident_status                    │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  5. Evidence assembly               │
│  [ML] items  +  [CONTEXT] items     │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  6. Recommended actions             │
│  Human-only recommendations         │
│  No autonomous commands             │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  7. Plain-language summary          │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  Output dict                        │
│  autonomous_action_allowed = False  │
└─────────────────────────────────────┘
```

---

## Input / Output Contract

### Input

```python
payload = {
    "p_tpt_samples":       list[float],   # required — raw 1-Hz P-TPT readings
    "well_id":             str | None,    # optional
    "recent_alarm":        str | None,    # optional — free text
    "maintenance_context": str | None,    # optional — free text
    "operator_note":       str | None,    # optional — free text
}
```

`p_tpt_samples` must contain at least 60 finite, non-NaN float values.  
Ideally 600 samples (10 minutes at 1 Hz). No silent imputation.

### Output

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

**Thresholds** (defined in `incident_agent.py`, easy to change):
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

## Example Outputs

### Example 1 — NORMAL (LOW risk)

**Input:**
```python
{
    "p_tpt_samples": [10_000_000.0] * 600,  # flat signal
    "well_id": "WELL-00001",
    "recent_alarm": None,
    "maintenance_context": None,
    "operator_note": None,
}
```

**Output (approximate):**
```python
{
    "model_prediction": "NORMAL",
    "risk_probability": 0.091044,
    "risk_level": "LOW",
    "incident_status": "NORMAL",
    "summary": "The V6 Compact model assessed conditions as Normal for well WELL-00001 "
               "with a risk probability of 0.0910 (below the classification threshold of 0.5). "
               "Risk level: LOW. No additional operational context was provided. "
               "No immediate human review is required. Continue standard monitoring.",
    "evidence": [
        "[ML] V6 Compact model prediction: NORMAL (risk probability = 0.0910, threshold = 0.50)",
        "[CONTEXT] Well identifier: WELL-00001",
        "[CONTEXT] Recent alarm: none reported",
        "[CONTEXT] Maintenance context: not provided",
        "[CONTEXT] Operator note: not provided",
    ],
    "recommended_actions": [
        "Continue standard monitoring for WELL-00001. No immediate action required.",
        "Review next 10-minute window to confirm stable operating conditions.",
    ],
    "human_review_required": False,
    "autonomous_action_allowed": False,
    "model_version": "V6 Compact",
}
```

---

### Example 2 — FLOW_INSTABILITY (HIGH risk, with alarm)

**Input:**
```python
{
    "p_tpt_samples": noisy_600_samples,     # high fluctuation signal
    "well_id": "WELL-00001",
    "recent_alarm": "critical flow instability alarm triggered",
    "maintenance_context": "ESP replaced 3 days ago",
    "operator_note": "noticed abnormal pressure swings since 06:00",
}
```

**Output (approximate):**
```python
{
    "model_prediction": "FLOW_INSTABILITY",
    "risk_probability": 1.000000,
    "risk_level": "HIGH",
    "incident_status": "POTENTIAL_FLOW_INSTABILITY",
    "summary": "The V6 Compact model detected a Flow Instability signal for well WELL-00001 "
               "with a risk probability of 1.0000 (threshold = 0.5). "
               "Risk level: HIGH. Additional context provided: a recent alarm "
               "('critical flow instability alarm triggered', relevant to flow instability); "
               "maintenance context ('ESP replaced 3 days ago'); "
               "an operator note ('noticed abnormal pressure swings since 06:00'). "
               "Human review is recommended. This output is an AI risk signal — all "
               "consequential decisions must be made by a qualified human operator or safety engineer.",
    "evidence": [
        "[ML] V6 Compact model prediction: FLOW_INSTABILITY (risk probability = 1.0000, threshold = 0.50)",
        "[CONTEXT] Well identifier: WELL-00001",
        "[CONTEXT] Recent alarm reported: \"critical flow instability alarm triggered\" (relevant to flow instability)",
        "[CONTEXT] Maintenance context: \"ESP replaced 3 days ago\"",
        "[CONTEXT] Operator note: \"noticed abnormal pressure swings since 06:00\"",
    ],
    "recommended_actions": [
        "[URGENT] Immediate human review required for WELL-00001. Do NOT rely solely on this AI signal for safety decisions.",
        "Alert an authorised operator and/or safety engineer to assess current well conditions immediately.",
        "Review P-TPT trend and all associated sensor readings in real time.",
        "Recent alarm corroborates the model signal — investigate alarm root cause.",
        "Document findings and follow site-specific emergency response procedures if conditions are confirmed by the operator.",
        "Any intervention (choke adjustment, shutdown, isolation) requires authorisation from a qualified engineer — this system does not issue such commands.",
    ],
    "human_review_required": True,
    "autonomous_action_allowed": False,
    "model_version": "V6 Compact",
}
```

---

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

## Extension Points

The current MVP already includes the React dashboard, FastAPI API, IBM watsonx Orchestrate
integration, SQLite incident history, human-review acknowledgement, export, and project-grounded
RAG. The remaining deliberate extension seams are:

| Extension | Location |
|-----------|----------|
| Richer NLP alarm classification | `_alarm_is_relevant()` |
| Multi-window / trend-based inference | Pre-process before calling `analyse()` |
| Additional validated event classes or sensors | Model / feature pipeline + inference contract |
| Approved facility SOP integration | Trusted, validated knowledge source with governance controls |
| Live historian / OT data connection | Separate read-only integration layer with site authorisation |
| Notification / workflow integration | Downstream of persisted incident results |

Any extension that affects operational decisions must preserve the existing human-in-the-loop
safety contract and must not introduce autonomous OT control.

---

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
