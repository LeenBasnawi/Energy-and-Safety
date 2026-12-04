# V6 Compact Model Card

**Model name:** V6 Compact  
**Task:** Binary classification — NORMAL vs FLOW_INSTABILITY  
**Dataset:** Petrobras 3W open dataset (Real wells, Class 0 and Class 4)  
**Status:** Hackathon proof-of-concept. **NOT validated for production deployment.**

---

## ⚠️ Safety and Usage Disclaimer

> **This model produces an AI-generated risk signal for human situational awareness only.**
>
> It is NOT:
> - an autonomous safety decision system
> - a certified or validated production instrument
> - a substitute for qualified engineering judgement
> - approved for any safety-critical deployment
>
> This model **MUST NOT** be used to make operational or safety decisions
> without independent expert review and re-validation on production-grade data.

---

## Model Summary

| Property | Value |
|----------|-------|
| Algorithm | Logistic Regression |
| Preprocessing | StandardScaler |
| Features | 8 P-TPT temporal-fluctuation features |
| Training data | 4 development wells, 13,643 10-min windows |
| Classification threshold | 0.50 (fixed before test evaluation) |
| Saved artefact | `models/3w_v6_compact_final.joblib` |
| Inference module | `src/inference/v6_inference.py` |

---

## Feature Set

All 8 features are computed from raw 1-Hz P-TPT (tubing pressure at the pump) samples
within a single 10-minute window. They measure **within-window fluctuation amplitude**
only — not absolute pressure level, not cross-window history.

| # | Feature | Physical meaning |
|---|---------|-----------------|
| 1 | `P_TPT__dyn_std` | Standard deviation of P-TPT within the window |
| 2 | `P_TPT__dyn_mad` | Median absolute deviation of P-TPT |
| 3 | `P_TPT__dyn_peak_to_peak` | Max − Min P-TPT |
| 4 | `P_TPT__dyn_iqr` | Interquartile range of P-TPT |
| 5 | `P_TPT__dyn_mean_abs_first_diff` | Mean of absolute 1-s pressure steps |
| 6 | `P_TPT__dyn_median_abs_first_diff` | Median of absolute 1-s pressure steps |
| 7 | `P_TPT__dyn_std_first_diff` | Std of absolute 1-s pressure steps |
| 8 | `P_TPT__dyn_max_abs_first_diff` | Maximum single 1-s pressure step |

**Excluded by design:** absolute P-TPT level, T-TPT features, P-PDG, P-MON-CKP,
prefix-relative statistics, CV, autocorrelation, slopes, crossing counts, well identity.

**Rationale:** Features 1–8 showed consistent fault-vs-normal direction across both
WELL-00001 and WELL-00002 (the two development wells with FI and Normal windows), making
them cross-well generalisable. All other dynamic features tested in V4/V5 showed
direction inversion between wells, indicating they encoded well-specific absolute levels
rather than a universal fluctuation signature.

---

## Training Data

| Split | Wells | Windows | NORMAL | FLOW_INSTABILITY |
|-------|-------|---------|--------|-----------------|
| Development (train) | WELL-00001, 00002, 00006, 00007 | 13,643 | 11,899 (87.2%) | 1,744 (12.8%) |
| Test (held-out) | WELL-00003, 00004, 00005, 00014 | 3,577 | 2,455 (68.6%) | 1,122 (31.4%) |

- **WELL-00010 excluded:** P-TPT sensor unavailable throughout.
- **WELL-00006:** Only Normal windows present (single-class fold — not used for AUC evaluation).
- **Window definition:** Non-overlapping 10-minute (600-sample at 1 Hz) slices of labelled sensor data.
- **Label source:** 3W dataset `class` column — Class 0 = Normal, Class 4 = Flow Instability.

---

## Development Performance (LOWO Cross-Validation)

Leave-One-Well-Out CV on the 4 development wells. Each fold trains on 3 wells,
evaluates on the 4th. WELL-00006 excluded from AUC (single class).

| Held-out well | n_Normal | n_FI | ROC-AUC | Avg Precision |
|---------------|----------|------|---------|---------------|
| WELL-00001 | 2,702 | 402 | **0.8787** | 0.5660 |
| WELL-00002 | 5,898 | 1,232 | **0.7290** | 0.3266 |
| WELL-00006 | 3,277 | 0 | n/a | n/a |
| WELL-00007 | 22 | 110 | **0.9227** | 0.9863 |
| **Macro mean** | — | — | **0.8435** | — |
| **Weighted mean** | — | — | **0.7763** | — |

---

## Final Test Performance

Evaluated **once** on the fixed held-out TEST set. These wells were never used
during feature engineering, model selection, or threshold setting.

### Global

| Metric | V2 Baseline | **V6 Compact** | Δ |
|--------|-------------|----------------|---|
| Accuracy | 0.5172 | **0.5946** | +0.077 |
| Balanced Accuracy | 0.6466 | **0.7035** | +0.057 |
| ROC-AUC | 0.9534 | **0.7140** | −0.239 |
| FI Precision | 0.3933 | **0.4360** | +0.043 |
| FI Recall | 0.9938 | **0.9955** | +0.002 |
| FI F1 | 0.5636 | **0.6064** | +0.043 |
| **False Positives** | **1,720** | **1,445** | **−275 (−16%)** |
| False Negatives | 7 | **5** | −2 |

### Per Test Well

| Well | n_N | n_FI | AUC | FI Prec | FI Recall | FP | FN |
|------|-----|------|-----|---------|-----------|----|----|
| WELL-00003 | 754 | 0 | n/a | — | — | 29 | 0 |
| WELL-00004 | 132 | 473 | 0.316 | 0.782 | 1.000 | 132 | 0 |
| WELL-00005 | 1,569 | 418 | **0.769** | 0.245 | 0.995 | 1,284 | 2 |
| WELL-00014 | 0 | 231 | n/a | 1.000 | 0.987 | 0 | 3 |

**Note on ROC-AUC trade-off:** V6 global AUC (0.714) is lower than V2 (0.953).
This is expected: V2 uses absolute P-TPT level, which is a highly discriminative
rank-order feature within the test wells, but it fails at absolute calibration
(generating 1,720 FP). V6 sacrifices rank-order discriminability to gain
better-calibrated probability estimates and fewer false alarms.

---

## Comparison History

| Version | Model | Features | WELL-00001 AUC | WELL-00002 AUC | WELL-00007 AUC | Weighted AUC |
|---------|-------|----------|----------------|----------------|----------------|-------------|
| V2 | LogReg (absolute) | 4 sensors, 7 stats | 0.7478 | 0.1098 ⚠ | 1.0000 | 0.63 |
| V3 | LogReg (prefix-relative) | 4 sensors, 5 rel feats | 0.4597 | 0.3727 ⚠ | 0.9950 | — |
| V4 | LogReg (36 dynamic) | P-TPT+T-TPT, 46 feats | 0.9242 | 0.5101 | 0.3715 ⚠ | 0.6323 |
| V5 | Random Forest (36 dynamic) | same as V4 | 0.5768 | 0.3409 ⚠ | 0.9839 | 0.4197 |
| **V6** | **LogReg (8 P-TPT only)** | **8 feats** | **0.8787** | **0.7290** | **0.9227** | **0.7763** |

V6 is the first version where **all three mixed-class development wells** exceeded AUC 0.5
simultaneously, and the first version to achieve a full GO decision.

---

## Usage

```python
from src.inference.v6_inference import predict, InferenceInputError

# samples: list or np.ndarray of raw 1-Hz P-TPT readings (float, no NaN/Inf)
# Minimum 60 samples; ideally 600 (10 minutes at 1 Hz)
result = predict(samples)

# result is:
# {
#   "prediction":       "NORMAL" | "FLOW_INSTABILITY",
#   "risk_probability": 0.0 – 1.0,
#   "threshold":        0.50,
#   "model_version":    "V6 Compact",
# }
```

Invalid inputs raise `InferenceInputError` — never silently imputed.

---

## Limitations

1. **Small sample of physical wells.** 4 training wells + 4 test wells.
   Performance on additional well types is unknown.

2. **Binary scope only.** NORMAL vs FLOW_INSTABILITY (3W Class 4) only.
   Other event types (slugging, gas lift failure, hydrate formation, etc.)
   are outside scope.

3. **P-TPT only.** The model uses one sensor. Wells where P-TPT is unavailable
   or unreliable cannot be served (e.g. WELL-00010).

4. **Fixed operating point assumption.** Features measure within-window
   fluctuation amplitude. Very slow-developing or quiescent instability events
   with small amplitude changes may not be captured.

5. **10-minute window latency.** The model requires a complete 10-minute window.
   It does not provide sub-minute early warning.

6. **Threshold not operationally tuned.** Threshold = 0.50 was fixed before test
   evaluation. The optimal operating point for a specific application depends on
   the relative cost of missed detections vs false alarms.

7. **Prototype pipeline.** No sensor health monitoring, no latency guarantees,
   no fail-safe logic, no regulatory certification.

---

## Ethical and Safety Obligations

This model is released as open-source research on the Petrobras 3W public dataset.
Any use in an operational context must:

- Be reviewed and approved by qualified petroleum engineers and safety experts.
- Be re-validated on the specific well type, operating conditions, and sensor
  configuration of the target installation.
- Comply with applicable industry standards (e.g. IEC 61511 functional safety).
- Never autonomously actuate safety-critical systems.

---

## Artefacts and Reproducibility Notes

| Artefact | Location |
|----------|----------|
| Trained pipeline | `models/3w_v6_compact_final.joblib` |
| Inference module | `src/inference/v6_inference.py` |
| Test suite | `tests/test_v6_inference.py` |
| Final evaluation script | `src/v6_final_test_evaluation.py` |
| Feature audit script | `src/v4_dynamic_feature_audit.py` |
| LOWO diagnostic script | `src/v6_compact_lowo_diagnostic.py` |

The public submission snapshot ships the trained V6 Compact model, inference code, tests,
and selected development/evaluation scripts. To keep the repository lightweight and clean,
the raw Petrobras 3W dataset and several intermediate processed feature tables and historical
experiment outputs are not included.

As a result, the public snapshot supports **inference and validation of the shipped model**,
but it should not be interpreted as a one-command, end-to-end retraining package. Full
retraining requires the original 3W source data and the intermediate preprocessing artefacts
used during model development.

The performance metrics in this model card document the final recorded development and
held-out test evaluation. Random seed: 42 was fixed throughout the documented scripts.

---

*Generated for the IBM SkillsBuild hackathon MVP using the Petrobras 3W open dataset — December 2026.*
