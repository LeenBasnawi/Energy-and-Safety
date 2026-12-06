# Model 2 Target Strategy

## Purpose

Model 2 is a multiclass industrial event classifier used as an additional ML capability by the existing Incident Analyst Agent.

It is not a second agent.

The current provisional event scope is:

- NORMAL
- FLOW_INSTABILITY
- SEVERE_SLUGGING
- HYDRATE_IN_SERVICE_LINE

The raw Petrobras 3W labels must remain unchanged for traceability.

---

## Raw Label Meaning

| Raw Label | Meaning |
|---|---|
| 0 | NORMAL |
| 3 | SEVERE_SLUGGING |
| 4 | FLOW_INSTABILITY |
| 9 | HYDRATE_IN_SERVICE_LINE |
| 109 | Transient phase associated with HYDRATE_IN_SERVICE_LINE |
| NA | Unlabelled / not used directly as a training target |

---

## Important Rule

The original raw labels must never be overwritten.

In particular:

- Do not modify raw `109` values into `9`.
- Do not modify the original parquet files.
- Preserve `raw_label` for traceability and auditability.
- Any training label must be created as a separate derived target.

---

## Current Evidence About Label 109

Official Petrobras 3W metadata defines Class 9 as a transient-enabled event.

Therefore:

- `9` = HYDRATE_IN_SERVICE_LINE
- `109` = transient phase of Class 9

The current dataset audit showed the following behavior.

### Real Class 9 data

There are 14 real files containing label `109`.

Observed sequences:

- 11 files: `NA -> 0 -> 109`
- 3 files: `NA -> 0 -> 109 -> 9`

Observed duration of `109`:

- Minimum: 182 seconds
- Maximum: 49,161 seconds
- Median: 12,332.5 seconds
- Mean: 13,960.21 seconds

This shows that `109` is not a short or fixed transition.

Most real recordings containing `109` do not reach label `9` before the recording ends.

### Simulated Class 9 data

All 150 simulated Class 9 files follow:

`0 -> 109 -> 9`

All simulated files containing `109` eventually reach `9`.

This differs materially from the real-data behavior and must be considered when designing the training dataset.

---

## Current Target Decision

The intended Model 2 event classes remain:

- NORMAL
- FLOW_INSTABILITY
- SEVERE_SLUGGING
- HYDRATE_IN_SERVICE_LINE

However, label `109` will not yet be automatically mapped to `HYDRATE_IN_SERVICE_LINE`.

The current strategy is:

| Raw Label | Current Training Decision |
|---|---|
| 0 | Candidate target: NORMAL |
| 3 | Candidate target: SEVERE_SLUGGING |
| 4 | Candidate target: FLOW_INSTABILITY |
| 9 | Candidate target: HYDRATE_IN_SERVICE_LINE |
| 109 | Preserve separately until window-level analysis is completed |
| NA | Exclude from direct target assignment |

---

## Why 109 Is Not Yet Merged With 9

Automatically mapping:

`109 -> 9`

could remove useful temporal information.

Label `109` represents a transient stage associated with hydrate development, while label `9` represents the event state itself.

Because the project is focused on predictive maintenance and incident analysis, the transient stage may contain useful early-warning information.

A model that detects `109` behavior could potentially identify developing hydrate conditions before the fully developed event state.

However, this must be demonstrated from the data rather than assumed.

---

## Next Validation Required

Before final target mapping, perform window-level analysis around:

- `0 -> 109`
- `109 -> 9`

The analysis should determine:

- whether `109` windows have a consistent sensor signature,
- whether `109` is distinguishable from NORMAL,
- whether `109` is distinguishable from full HYDRATE,
- how mixed-label windows should be handled,
- whether real and simulated `109` behavior differs materially,
- whether including `109` inside HYDRATE improves or harms generalisation.

Only after this analysis should the final Model 2 training target be fixed.

---

## Safety and System Integration

Model 2 output is decision-support evidence only.

It must not directly trigger:

- shutdown,
- isolation,
- setpoint changes,
- evacuation,
- PLC commands,
- DCS commands,
- SCADA commands,
- SIS commands.

The existing system safety contract remains:

`autonomous_action_allowed = False`

Model 2 predictions will later be combined by the Incident Analyst Agent with:

- alarm context,
- maintenance information,
- operator observations,
- approved knowledge sources.

Any consequential action requires authorized human review.