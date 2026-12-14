# Model 2 scope decision

Predictive Model 2 research is suspended. Model 1 remains the only predictive
capability. Model 2 provides diagnostic evidence standalone or in the Incident
Analyst Agent, with no event classification or hydrate diagnosis.
Consequential actions require authorized human review.
`autonomous_action_allowed = False` always.

See [Model 2 diagnostics](model2_diagnostics.md) for the current API, safety
boundary and REAL cross-well evaluation results. The
[pairwise scope audit](../data/processed/model2/pairwise_scope_audit/summary.txt)
supports scope option 4. Historical label research below is retained for provenance.
No Model 2 training targets are active and raw 109 remains distinct from raw 9.

The [original target proposal](https://github.com/LeenBasnawi/Energy-and-Safety/blob/84736da29e4e53dfbdb88b2e75bda49356e9b3e6/docs/model2_target_strategy.md) records the earlier candidate mapping and validation questions. The scope decision above supersedes it.

## Research history - raw label meaning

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

## Historical evidence about label 109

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
