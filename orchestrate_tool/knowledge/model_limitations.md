# Model Limitations and Scope

> **Prototype project guidance only. Not an approved site SOP, not a certified safety
> standard, and not a substitute for facility-specific procedures. All operational
> decisions require authorised human approval.**

---

## About This Document

This document describes the documented limitations and scope constraints of the V6 Compact
Flow Instability model used in this project. It is derived directly from
`docs/v6_model_card.md`. It does not constitute operational guidance, a safety standard,
or an approved procedure. It is intended to help operators understand what the model can
and cannot do.

---

## Model Identity and Certification Status

- **Model name:** V6 Compact
- **Task:** Binary classification — NORMAL vs FLOW_INSTABILITY
- **Dataset:** Petrobras 3W open dataset (real wells, Class 0 and Class 4)
- **Status:** Hackathon proof-of-concept. **NOT validated for production deployment.**
- **This model is NOT:**
  - an autonomous safety decision system
  - a certified or validated production instrument
  - a substitute for qualified engineering judgement
  - approved for any safety-critical deployment
- This model **MUST NOT** be used to make operational or safety decisions without
  independent expert review and re-validation on production-grade data.

---

## Documented Limitations

The following seven limitations are documented in the project model card.

### 1. Small Sample of Physical Wells

The model was trained on 4 development wells and evaluated on 4 held-out test wells.
All 8 wells are from the Petrobras 3W public dataset. Performance on additional well
types, operating regimes, or geographic regions is unknown. Generalisation outside
these wells cannot be assumed.

### 2. Binary Scope Only

The model classifies sensor windows as NORMAL or FLOW_INSTABILITY (3W Class 4) only.
Other well event types are outside scope, including:
- slugging
- gas lift failure
- hydrate formation
- scaling
- sand production
- other 3W event classes

The model will produce a NORMAL or FLOW_INSTABILITY label even for events it was not
trained to detect. These outputs should not be treated as a diagnosis of events outside
the binary scope.

### 3. P-TPT Only

The model uses a single sensor channel: P-TPT (tubing pressure at the pump).
Wells where P-TPT is unavailable or unreliable cannot be served by this model.
WELL-00010 from the 3W dataset is an explicit documented example: its P-TPT sensor
was unavailable throughout, and this well is excluded from all training and evaluation.

### 4. Fixed Operating Point Assumption

All 8 features measure within-window fluctuation amplitude only. They do not capture
absolute pressure level or cross-window history. Very slow-developing or quiescent
instability events with small amplitude changes may not be captured by the model.
The model is sensitive to within-window fluctuation, not to absolute pressure trends.

### 5. 10-Minute Window Latency

The model requires a complete 10-minute window (ideally 600 samples at 1 Hz). It does
not provide sub-minute early warning. A complete window must be collected before
inference can be performed. This is a structural limitation of the feature design.

### 6. Threshold Not Operationally Tuned

The classification threshold is fixed at 0.50. This threshold was set before test
evaluation and was not tuned for any specific operational cost function.
The optimal operating point for a specific application depends on the relative cost
of missed detections vs false alarms in that facility. A threshold of 0.50 is a
neutral default; it has not been reviewed or approved by safety engineers for any
specific installation.

### 7. Prototype Pipeline

This system has no sensor health monitoring, no latency guarantees, no fail-safe logic,
and no regulatory certification. It is a proof-of-concept pipeline only.

---

## Ethical and Safety Obligations

Any use of this model in an operational context must:

- Be reviewed and approved by qualified petroleum engineers and safety experts.
- Be re-validated on the specific well type, operating conditions, and sensor
  configuration of the target installation.
- Comply with applicable industry standards (e.g. IEC 61511 functional safety).
- Never autonomously actuate safety-critical systems.

---

## Test Performance Summary

| Metric | V6 Compact |
|---|---|
| Accuracy | 0.5946 |
| Balanced Accuracy | 0.7035 |
| ROC-AUC | 0.7140 |
| FI Recall | 0.9955 |
| FI Precision | 0.4360 |
| False Positives | 1,445 |
| False Negatives | 5 |

Performance varies by well. WELL-00005 had 1,284 false positives (high false alarm rate).
WELL-00014 had 0 false positives. These per-well variations are expected and documented.

---

*Source: `docs/v6_model_card.md` — Prototype project guidance only.*
