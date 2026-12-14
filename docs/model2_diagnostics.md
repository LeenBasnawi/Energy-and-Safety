# Model 2 diagnostic evidence

Model 1 (V6 Compact) remains the predictive capability for NORMAL versus FLOW_INSTABILITY.
Model 2 describes the quality and history of measurements in a completed window.
It runs standalone or through the [Incident Analyst Agent](incident_agent_workflow.md#optional-window-evidence).
There is no enabled Model 2 predictor or independent hydrate diagnosis.

## Current MVP

The [dashboard](system_architecture.md#live-sensor-diagnostic-evidence) shows
Sensor Diagnostic Evidence for verified demo inputs. Only P-TPT is populated.
The clock is illustrative and there is no preceding history. Constant Normal
samples yield insufficient evidence. The other two fixtures yield limited
evidence. Manual assessment omits this section. Diagnostic results appear
only in the live response.

## Research history and the scope decision

The [pairwise scope audit](../data/processed/model2/pairwise_scope_audit/summary.txt)
used REAL 600-second windows and held out entire wells. In the NORMAL versus transient
task, leave-one-well-out evaluation produced 181 true detections and 4,077 false positives
(4.25% precision). Only WELL-00014 contained both FLOW and transient observations.
That comparison lacks replication across wells. The [within-well results](../data/processed/model2/pairwise_scope_audit/feature_direction_summary.csv)
also show that the pooled P-PDG IQR rank effect of 0.819 for NORMAL versus transient
fell to a median of 0.034 within paired wells.

The [class-weight comparison](../data/processed/model2/class_weight_sensitivity/metrics.csv)
showed a large recall cost from reducing transient predictions. The
[Random Forest comparison](../data/processed/model2/random_forest_baseline/comparison_with_logistic.csv)
showed poor event transfer despite nearly perfect training scores. The
[sensor reliability audit](../data/processed/model2/sensor_reliability/summary.txt)
documented long fixed readings and strong well-specific availability patterns.
Earlier evaluation scripts remain offline research records. The diagnostic entry point
does not run those experiments, load classifiers or read label columns.

## Calling the standalone module

```python
import json
from src.model2_diagnostics import diagnose_window

# frame is a pandas DataFrame for one well and one source file.
evidence = diagnose_window(frame, window_start=frame.index[600], input_id="record-01")
payload = json.dumps(evidence, allow_nan=False)
```

Pass a nonempty source identifier, a DatetimeIndex, and any available subset of
P-TPT, P-PDG, T-TPT, P-MON-CKP and T-JUS-CKP. Supply one stream per call.
If present, well_id and filename are checked for mixing within the requested intervals.
The caller is responsible for source identity when those columns are absent.

The window [T, T+600s) requires one row per second. Use NaN for absent measurements.
The optional baseline [T-600s, T) must be continuous. A gap disables history comparisons.
The function ignores older rows, samples at or after T+600s and unrelated columns.
Duplicate timestamps, off-grid timestamps and incomplete target indices raise ValueError.
The report becomes available after the window closes.

## Output contract

The fields below describe a completed diagnostic call. If the agent cannot
complete diagnostics, it can return an unavailable evidence level, a limitation,
an empty sensor map and null provenance. The predictive assessment is preserved.

- `model2_type` is `diagnostic_evidence`. Both `predictive_classification` and
  `autonomous_action_allowed` are always false.
- `sensor_diagnostics` always contains five records. `available` requires at least
  480 finite samples. `valid_ratio` uses 600 as the denominator. Below this minimum,
  `quality_state` is `unavailable` and all current summary fields are null.
- The [audited state rule](../src/audit_model2_quality_policy.py) calls a usable
  channel `constant` if population standard deviation is at most 1e-6 times the
  largest of 1 and the absolute first quartile, median and third quartile.
  Otherwise it is `varying`. Constant readings are preserved as quality flags.
  This tolerance is a numerical screen with no physical fault interpretation.
- `current_summary` contains mean, std, range, iqr, slope, first_diff_mean and
  first_diff_std in the existing audit convention. Slope and first differences
  use finite observations in order, so a gap can span several seconds.
- `historical_available` and `historical_median` use the same coverage minimum
  independently. `mean_delta_from_history` is the current mean minus that median
  when both are available. History may already contain changing conditions.
- `cross_sensor_consistency` compares nonzero delta signs for varying channels
  within pressure and temperature separately. At least two comparable channels
  in one family are required. Agreement gives `consistent`, any opposing signs
  give `mixed`, and no eligible pair gives `insufficient_evidence`.
  `compared_directions` lists the participating channels. Even small changes can
  change a sign. Different locations can legitimately move in opposite directions.
- `evidence_level`, `evidence_reasons` and `limitations` describe data support.
  Zero varying channels gives `insufficient`. At least two varying channels with
  usable history gives `sufficient`. All other cases give `limited`.
  These are descriptive reporting rules, independent of agreement, event likelihood
  and operational safety. They are not validated confidence levels.
- `provenance` records input_id, window, history (null when unused), and
  sensors_evaluated. Each interval has ISO timestamps start and end_exclusive.

## Human review and safety

Only authorized humans may approve consequential actions. This module generates
no industrial control commands, operational recommendations, shutdown, startup,
isolation, evacuation or setpoint decisions. It does not classify events or
establish that equipment is safe. It has no PLC, DCS, SCADA or SIS interface.

Run `venv\Scripts\python.exe -m pytest tests/test_model2_diagnostics.py -q` from the project root.
