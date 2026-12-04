# Sensor Data Requirements

> **Prototype project guidance only. Not an approved site SOP, not a certified safety
> standard, and not a substitute for facility-specific procedures. All operational
> decisions require authorised human approval.**

---

## About This Document

This document describes the sensor data input requirements for the Energy & Safety
prototype project. It is derived directly from `docs/incident_agent_workflow.md`.

**Prototype project guidance only. Not an approved site SOP, not a certified safety
standard, and not a substitute for facility-specific procedures. All operational
decisions require authorised human approval.**

---

## P-TPT Input Contract

The required input field is `p_tpt_samples`, which must be a list of raw 1-Hz
P-TPT (tubing pressure at the pump) pressure readings (floating-point values).

```
payload = {
    "p_tpt_samples": list[float],  # required — raw 1-Hz P-TPT readings
    ...
}
```

---

## Minimum Sample Count

`p_tpt_samples` must contain **at least 60 finite, non-NaN float values**.

Fewer than 60 samples raises `InferenceInputError`. The call is rejected; there is
no silent imputation or partial window fallback.

---

## Ideal Sample Window

The ideal input is **600 samples** (10 minutes of data at 1 Hz).

The model requires a complete 10-minute window before inference can be performed.
It does not provide sub-minute early warning. Shorter windows are accepted down to
the minimum of 60 samples.

---

## Finite-Value Requirements

Every value in `p_tpt_samples` must be a finite float:

- **No NaN values** — not accepted, not imputed.
- **No infinite values** (positive or negative infinity) — not accepted.
- **No non-numeric values** — not accepted.

Any violation raises `InferenceInputError`. The caller is responsible for ensuring
data quality before calling the inference pipeline.

---

## No Silent Imputation

The inference pipeline enforces a strict no-imputation contract. Invalid inputs raise
`InferenceInputError` — they are never silently corrected, interpolated, or filled.
Missing context fields are stated explicitly in the output, not invented.

---

*Source: `docs/incident_agent_workflow.md` — Prototype project guidance only.*
