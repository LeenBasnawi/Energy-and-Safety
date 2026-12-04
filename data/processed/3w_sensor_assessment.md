# 3W Sensor Coverage Assessment — Validation of MVP Feature Set
**Classes in scope:** 0 (Normal Operation), 4 (Flow Instability), 5 (Rapid Productivity Loss), 6 (Quick Restriction in PCK)
**Source data:** `data/raw/3W/petrobras 3W main dataset-{0,4,5,6}.zip`
**Coverage table:** `data/processed/3w_sensor_coverage.csv`
**Script:** `src/compute_sensor_coverage.py`
**Date:** 2026-12-01

> **Label conventions used throughout:**
> - **FACT** — directly calculated from every row of every parquet file in the four zips
> - **RECOMMENDATION** — proposed design choice based on the facts
> - **ASSUMPTION** — not yet validated from these data alone

---

## 1. File Count by Class and Source

**FACT:** Computed from filename prefixes (`WELL-` = REAL, `SIMULATED_` = SIMULATED, `DRAWN_` = DRAWN).
No DRAWN files are present in any of the four classes.

| Class | REAL files | SIMULATED files | DRAWN files | Total |
|-------|-----------|----------------|-------------|-------|
| 0     | 594        | 0               | 0           | 594   |
| 4     | 343        | 0               | 0           | 343   |
| 5     | 11         | 439             | 0           | 450   |
| 6     | 6          | 215             | 0           | 221   |
| **Total** | **954** | **654**        | **0**       | **1,608** |

**FACT:** Classes 0 and 4 are 100% real operational data. Classes 5 and 6 are 97.6% and 97.3% simulated respectively.

---

## 2. Per-Column Coverage — REAL Data Only, Classes 0 and 4

**FACT:** Measured as `non_null_rows / total_rows × 100%` across all rows of all REAL files in each class.

| Column         | Class 0 REAL (%) | Class 4 REAL (%) | Note |
|----------------|-----------------|-----------------|------|
| `T-TPT`        | **89.98**       | **99.97**       | Highest-coverage sensor in both classes |
| `P-TPT`        | **89.98**       | **75.82**       | Very high coverage |
| `P-ANULAR`     | 88.63           | 72.90           | Annular pressure — unexpectedly high |
| `P-PDG`        | **79.53**       | **64.76**       | Good coverage |
| `P-JUS-CKGL`   | 58.22           | 54.82           | Gas-lift downstream |
| `P-MON-CKP`    | **53.88**       | **67.36**       | Good coverage |
| `ESTADO-PXO`   | 53.88           | 37.12           | Gas-lift crossover valve status |
| `ESTADO-W2`    | 53.88           | 37.12           | Wing valve 2 status |
| `ESTADO-XO`    | 53.88           | 37.12           | Crossover valve status |
| `ESTADO-SDV-P` | 52.82           | 60.05           | Production shutoff valve status |
| `ESTADO-M1`    | 49.30           | 37.12           | Motor 1 status |
| `ESTADO-M2`    | 49.30           | 37.12           | Motor 2 status |
| `ESTADO-W1`    | 49.30           | 43.22           | Wing valve 1 status |
| `T-JUS-CKP`    | **48.12**       | **43.19**       | Moderate coverage |
| `ESTADO-DHSV`  | 48.12           | 37.12           | Downhole safety valve status |
| `QGL`          | 42.37           | 19.62           | Gas-lift injection rate |
| `T-PDG`        | **38.85**       | **56.28**       | Moderate but present |
| `ESTADO-SDV-GL`| 37.79           | 43.75           | Gas-lift shutoff valve status |
| `ABER-CKP`     | **12.87**       | **32.59**       | Low but non-zero (see Section 5) |
| `ABER-CKGL`    | 11.69           | 32.60           | Gas-lift check valve aperture |
| `T-MON-CKP`    | 1.18            | 0.00            | Near-zero in Class 0, absent in Class 4 |
| `P-JUS-CKP`    | 1.18            | 0.00            | Near-zero in Class 0, **absent in Class 4** |
| `P-JUS-BS`     | 0.00            | 0.00            | Entirely absent in both |
| `P-MON-SDV-P`  | 0.00            | 0.00            | Entirely absent in both |
| `P-MON-CKGL`   | 0.00            | 0.00            | Entirely absent in both |
| `QBS`          | 0.00            | 0.00            | Entirely absent in both |
| `PT-P`         | 0.00            | 0.00            | Entirely absent in both |

---

## 3. Per-Column Coverage — Classes 5 and 6 (split by REAL vs SIMULATED)

**FACT:** This is the most critical finding. The columns present in REAL vs SIMULATED files for classes 5 and 6
are almost entirely non-overlapping.

### Class 5 — 11 REAL files (439,408 rows) vs 439 SIMULATED files (12,862,269 rows)

| Column       | REAL (%)  | SIMULATED (%) | Divergence | Note |
|--------------|-----------|---------------|------------|------|
| `P-PDG`      | **99.74** | **100.00**    | None       | Present in both |
| `P-TPT`      | **99.74** | **100.00**    | None       | Present in both |
| `T-TPT`      | **99.74** | **100.00**    | None       | Present in both |
| `P-MON-CKP`  | **99.74** | **100.00**    | None       | Present in both |
| `T-JUS-CKP`  | **99.74** | **100.00**    | None       | Present in both |
| `T-PDG`      | **99.74** | **0.00**      | ⚠️ CRITICAL | Present in REAL, **absent in SIMULATED** |
| `P-ANULAR`   | 99.74     | 0.00          | ⚠️ CRITICAL | Present in REAL only |
| `P-JUS-CKGL` | 99.74     | 0.00          | ⚠️ CRITICAL | Present in REAL only |
| `QGL`        | 99.74     | 0.00          | ⚠️ CRITICAL | Present in REAL only |
| All `ESTADO-*` | 98.03–99.74 | 0.00     | ⚠️ CRITICAL | Present in REAL only |
| `P-JUS-CKP`  | **0.00**  | **100.00**    | ⚠️ CRITICAL | Present in SIMULATED **only** |
| `T-MON-CKP`  | 0.00      | 100.00        | ⚠️ CRITICAL | Present in SIMULATED **only** |
| `ABER-CKP`   | 13.65     | 0.00          | Divergent   | Present in REAL only |

### Class 6 — 6 REAL files (77,477 rows) vs 215 SIMULATED files (5,804,790 rows)

| Column       | REAL (%)  | SIMULATED (%) | Divergence | Note |
|--------------|-----------|---------------|------------|------|
| `P-PDG`      | **100.00**| **100.00**    | None       | Present in both |
| `P-TPT`      | **100.00**| **100.00**    | None       | Present in both |
| `T-TPT`      | 100.00    | 0.00          | ⚠️ CRITICAL | Present in REAL only |
| `P-ANULAR`   | 100.00    | 0.00          | ⚠️ CRITICAL | Present in REAL only |
| `P-MON-CKP`  | 24.28     | **100.00**    | ⚠️ CRITICAL | Mostly SIMULATED |
| `T-JUS-CKP`  | 24.28     | **100.00**    | ⚠️ CRITICAL | Mostly SIMULATED |
| `T-PDG`      | 24.28     | 0.00          | ⚠️ CRITICAL | Present in REAL only (partial) |
| All `ESTADO-*` | 0.00–24.28 | 0.00       | —           | Near-absent in both |
| `ABER-CKP`   | 24.28     | 0.00          | Divergent   | Present in REAL only |
| `P-JUS-CKP`  | 0.00      | **100.00**    | ⚠️ CRITICAL | Present in SIMULATED **only** |
| `T-MON-CKP`  | 0.00      | 100.00        | ⚠️ CRITICAL | Present in SIMULATED **only** |

---

## 4. Specific Evaluation of the 8 Candidate Variables

**FACT:** Coverage numbers from `3w_sensor_coverage.csv`, REAL source only unless stated.

| Column       | C0 REAL (%) | C4 REAL (%) | C5 REAL (%) | C5 SIM (%) | C6 REAL (%) | C6 SIM (%) | Verdict |
|-------------|------------|------------|------------|------------|------------|------------|---------|
| `P-PDG`     | 79.53      | 64.76      | 99.74      | 100.00     | 100.00     | 100.00     | ✅ Adequate in REAL for all classes |
| `T-PDG`     | 38.85      | 56.28      | 99.74      | **0.00**   | 24.28      | **0.00**   | ⚠️ Present in REAL but **absent from all SIMULATED** |
| `P-TPT`     | 89.98      | 75.82      | 99.74      | 100.00     | 100.00     | 100.00     | ✅ Best-covered sensor overall |
| `T-TPT`     | 89.98      | 99.97      | 99.74      | 100.00     | 100.00     | **0.00**   | ⚠️ Absent from Class 6 SIMULATED |
| `P-MON-CKP` | 53.88      | 67.36      | 99.74      | 100.00     | 24.28      | 100.00     | ⚠️ Low in Class 6 REAL (24%) |
| `P-JUS-CKP` | 1.18       | **0.00**   | **0.00**   | 100.00     | **0.00**   | 100.00     | ❌ Present **only in SIMULATED** for C5/C6; absent in ALL REAL C4 |
| `T-JUS-CKP` | 48.12      | 43.19      | 99.74      | 100.00     | 24.28      | 100.00     | ⚠️ Low in Class 6 REAL (24%); SIMULATED-dominant |
| `ABER-CKP`  | 12.87      | 32.59      | 13.65      | **0.00**   | 24.28      | **0.00**   | ⚠️ Present in REAL (low-moderate); absent in SIMULATED |

---

## 5. ABER-CKP and ESTADO-* Evaluation

### 5.1 ABER-CKP (Aperture of Production Check Valve)

**FACT:**
- Class 0 REAL: 12.87% coverage (1,564,717 / 12,158,183 rows)
- Class 4 REAL: 32.59% coverage (1,202,607 / 3,689,683 rows)
- Class 5 REAL: 13.65% coverage (59,987 / 439,408 rows)
- Class 6 REAL: 24.28% coverage (18,808 / 77,477 rows)
- All SIMULATED (C5, C6): **0.00%** — entirely absent

**Physics evaluation:**
Class 6 is defined as "Quick Restriction in PCK" (production check valve). `ABER-CKP` is the aperture
(fractional opening position) of that exact valve.

- A **commanded partial closure** (operator reducing setpoint) would appear as a step change in `ABER-CKP`
  followed by a pressure differential change — the aperture is the cause, not the symptom.
- A **physical restriction** (scaling, blockage, partial mechanical failure) would appear as an unchanged
  `ABER-CKP` setpoint but a rising `P-MON-CKP` − `P-JUS-CKP` differential — the aperture is constant but
  flow is obstructed.

**RECOMMENDATION:** `ABER-CKP` CAN distinguish these two scenarios IF it has adequate coverage in the files
where the event occurs. With 24.28% coverage in Class 6 REAL files and 32.59% in Class 4 REAL files,
it covers roughly 1-in-4 to 1-in-3 rows. However, its **complete absence from all SIMULATED files** (Class
5 and 6 SIMULATED = 0.00%) means it cannot be used in a combined real+simulated feature set without producing
97%+ missing values for classes 5 and 6.

**RECOMMENDATION:** Use `ABER-CKP` as an optional feature for a **REAL-data-only secondary analysis** of
Class 6 event characterisation. Do not include it in the primary MVP feature set for a combined model.

### 5.2 ESTADO-* Columns (11 binary/discrete status flags)

**FACT:**
- Classes 0 and 4 REAL: 37–60% coverage range (varies by valve/motor)
- Classes 5 and 6 REAL: 98–100% coverage (nearly fully populated in the 11 and 6 real files)
- Classes 5 and 6 SIMULATED: **0.00% for all 11 ESTADO columns**

**Physics evaluation:**
`ESTADO-*` columns encode the state (open/closed, on/off) of discrete control elements:
downhole safety valve (DHSV), motors, wing valves, crossover valve, shutoff valves.

- For fault **detection** (continuous sensor anomaly → fault), `ESTADO-*` columns are low-value because they
  change state only during operator interventions, not gradually during fault development.
- For fault **isolation** (distinguishing a PCK restriction from a shutoff valve command), `ESTADO-SDV-P` and
  `ESTADO-W1`/`ESTADO-W2` could confirm whether valve-commanded events (not faults) are misclassified.
- However: they are **entirely absent from simulated files**, making them unusable in any combined model.

**RECOMMENDATION:** Exclude all `ESTADO-*` columns from the MVP feature set. The simulation gap (0% coverage
in 97%+ of Class 5 and 6 files) makes them unusable at scale. Flag for **post-MVP validation** using REAL
files only: a separate classifier could check if shutoff valve state changes co-occur with apparent Class 6
events in real data.

---

## 6. Smallest Feature Set with Adequate REAL Coverage

### 6.1 For Classes 0 and 4 (all REAL data)

**FACT:** The columns with ≥50% coverage in both Class 0 and Class 4 REAL files are:

| Column      | C0 REAL (%) | C4 REAL (%) |
|-------------|------------|------------|
| `T-TPT`     | 89.98      | 99.97      |
| `P-TPT`     | 89.98      | 75.82      |
| `P-PDG`     | 79.53      | 64.76      |
| `P-MON-CKP` | 53.88      | 67.36      |

Three additional columns with 37–57% coverage (meaningful partial presence):

| Column      | C0 REAL (%) | C4 REAL (%) |
|-------------|------------|------------|
| `T-PDG`     | 38.85      | 56.28      |
| `T-JUS-CKP` | 48.12      | 43.19      |
| `ESTADO-SDV-P` | 52.82   | 60.05      |

**RECOMMENDATION — Minimum REAL-sufficient feature set for Classes 0 vs 4:**

| Column      | Justification |
|-------------|--------------|
| `P-PDG`     | 79/65% coverage; primary reservoir pressure indicator |
| `T-TPT`     | 90/100% coverage; highest coverage in dataset |
| `P-TPT`     | 90/76% coverage; near-wellbore pressure |
| `P-MON-CKP` | 54/67% coverage; manifold pressure upstream of valve |
| `T-PDG`     | 39/56% coverage; thermal downhole signal |
| `T-JUS-CKP` | 48/43% coverage; thermal downstream of valve |

This 6-sensor set has adequate coverage in both REAL classes, avoids the SIMULATED-dependency trap,
and covers both pressure and temperature channels for downhole and near-wellhead domains.

### 6.2 For Classes 5 and 6 (predominantly simulated)

**FACT:** Only two sensors are consistently populated in **both REAL and SIMULATED** files for both classes 5 and 6:

| Column  | C5 REAL (%) | C5 SIM (%) | C6 REAL (%) | C6 SIM (%) |
|---------|------------|------------|------------|------------|
| `P-PDG` | 99.74      | 100.00     | 100.00     | 100.00     |
| `P-TPT` | 99.74      | 100.00     | 100.00     | 100.00     |

For a wider but partially source-biased set, additionally:

| Column      | C5 REAL (%) | C5 SIM (%) | C6 REAL (%) | C6 SIM (%) | Caveat |
|------------|------------|------------|------------|------------|--------|
| `T-TPT`    | 99.74      | 100.00     | 100.00     | 0.00       | Absent from C6 SIMULATED |
| `P-MON-CKP`| 99.74      | 100.00     | 24.28      | 100.00     | Low in C6 REAL |
| `T-JUS-CKP`| 99.74      | 100.00     | 24.28      | 100.00     | Low in C6 REAL |

**RECOMMENDATION:** For classes 5 and 6, only `P-PDG` and `P-TPT` can be used without accepting either
significant missingness or source-biased coverage. Any model trained on more columns will learn to distinguish
the SIMULATED sensor set from the REAL sensor set rather than the fault physics. This is the dominant
structural problem for these two classes.

---

## 7. Source-Leakage Risk per Feature

**FACT:** The following pattern was computed directly from the coverage table:

| Column      | Present in C5/C6 REAL | Present in C5/C6 SIMULATED | Risk level |
|-------------|----------------------|---------------------------|------------|
| `T-PDG`     | ✅ Yes (99.74%)       | ❌ No (0.00%)              | 🔴 HIGH — model learns "T-PDG present ⟹ REAL" |
| `P-ANULAR`  | ✅ Yes (99.74%)       | ❌ No (0.00%)              | 🔴 HIGH |
| `P-JUS-CKGL`| ✅ Yes (99.74%)       | ❌ No (0.00%)              | 🔴 HIGH |
| `QGL`       | ✅ Yes (99.74%)       | ❌ No (0.00%)              | 🔴 HIGH |
| All `ESTADO-*` | ✅ Yes (98–100%)   | ❌ No (0.00%)              | 🔴 HIGH — entire group |
| `ABER-CKP`  | ✅ Yes (13.65%)       | ❌ No (0.00%)              | 🔴 HIGH |
| `P-JUS-CKP` | ❌ No (0.00%)         | ✅ Yes (100.00%)           | 🔴 HIGH — model learns "P-JUS-CKP present ⟹ SIMULATED" |
| `T-MON-CKP` | ❌ No (0.00%)         | ✅ Yes (100.00%)           | 🔴 HIGH |
| `T-TPT`     | ✅ Yes (C5: 99.74%)   | ✅/❌ (C5: 100%, C6: 0%)   | 🟡 MEDIUM — C6 SIMULATED gap |

**ANY feature that is present in REAL but absent in SIMULATED, or vice versa, will act as a proxy for
source identity, not fault physics.** A model with access to missingness patterns will trivially separate
Classes 5 (REAL, sensor-rich) from Class 5 (SIMULATED, sensor-sparse) based on null patterns alone.

**RECOMMENDATION:** When combining REAL and SIMULATED data for training, **apply masking or restrict
to the intersection set** (`P-PDG`, `P-TPT`, and optionally `T-TPT`, `P-MON-CKP`, `T-JUS-CKP` with
explicit null handling). Do not use imputation to fill source-biased nulls.

---

## 8. Correction to Previous Subset-Size Recommendation

The previous assessment (Section 7.3 of `3w_data_assessment.md`) recommended:
> *"Use all 954 real files + a capped sample of simulated files (≈100–150 per class)"*
> *"Working file count: ≈ 754 files"*

**The arithmetic in that recommendation was wrong.** Here is the correct calculation:

### 8.1 Previous recommendation audit

The claim "≈ 754 files" was derived as:
- 594 (Class 0 real) + 343 (Class 4 real) + 11 (Class 5 real) + 100 (Class 5 sim cap)
  + 6 (Class 6 real) + 100 (Class 6 sim cap)
- = 594 + 343 + 11 + 100 + 6 + 100 = **1,154 files** — not 754.

**FACT:** The figure 754 was arithmetically incorrect. The correct total under that strategy is 1,154 files.

Additionally, the previous recommendation confused the total "954 real" with the working set size, then
added simulated on top — yielding a number higher than 754 but the report stated 754. This was an error.

### 8.2 Corrected recommendations

**Strategy A — All REAL + 100 SIMULATED per class (corrected arithmetic):**

| Class | REAL | SIMULATED (capped) | Subtotal |
|-------|------|--------------------|---------|
| 0     | 594  | 0                  | 594     |
| 4     | 343  | 0                  | 343     |
| 5     | 11   | 100                | 111     |
| 6     | 6    | 100                | 106     |
| **Total** | **954** | **200**        | **1,154** |

**Strategy B — Conservative REAL-only (maximum physical grounding):**

| Class | REAL | SIMULATED | Total |
|-------|------|-----------|-------|
| 0     | 594  | 0         | 594   |
| 4     | 343  | 0         | 343   |
| 5     | 11   | 0         | 11    |
| 6     | 6    | 0         | 6     |
| **Total** | **954** | **0**  | **954** |

**CAVEAT (Strategy B):** With only 11 Class 5 and 6 Class 6 REAL files, a model cannot learn to reliably
classify these fault types from REAL data alone. It is effectively a binary classifier (Normal vs
Flow Instability) augmented with 17 near-unrepresentable examples.

**Strategy C — Minimal balanced subset (hackathon compute budget):**

| Class | REAL | SIMULATED | Total | Note |
|-------|------|-----------|-------|------|
| 0     | 100  | 0         | 100   | Random subset of 594 |
| 4     | 100  | 0         | 100   | Random subset of 343 |
| 5     | 11   | 89        | 100   | All REAL + fill to 100 |
| 6     | 6    | 94        | 100   | All REAL + fill to 100 |
| **Total** | **217** | **183** | **400** | |

**RECOMMENDATION:** For a hackathon MVP, **Strategy C (400 files)** is the most tractable. It balances
the classes, includes all available REAL data for the under-represented classes, and limits compute
to ~400 files × ~25,000 rows = ~10M rows before feature extraction.

---

## 9. Revised MVP Feature Set Recommendation

**RECOMMENDATION — 5-sensor MVP set, valid across both REAL and the REAL+SIMULATED intersection:**

| Rank | Column      | C0 REAL (%) | C4 REAL (%) | C5 (both) (%) | C6 REAL (%) | C6 SIM (%) |
|------|-------------|------------|------------|--------------|------------|------------|
| 1    | `P-PDG`     | 79.53      | 64.76      | 99.74–100    | 100.00     | 100.00     |
| 2    | `P-TPT`     | 89.98      | 75.82      | 99.74–100    | 100.00     | 100.00     |
| 3    | `T-TPT`     | 89.98      | 99.97      | 99.74–100    | 100.00     | 0.00 (⚠️)  |
| 4    | `P-MON-CKP` | 53.88      | 67.36      | 99.74–100    | 24.28      | 100.00     |
| 5    | `T-JUS-CKP` | 48.12      | 43.19      | 99.74–100    | 24.28      | 100.00     |

**Additional sensor for REAL-only models** (adds thermal downhole signal):

| Rank | Column  | C0 REAL (%) | C4 REAL (%) | C5 REAL (%) | C6 REAL (%) |
|------|---------|------------|------------|------------|------------|
| 6    | `T-PDG` | 38.85      | 56.28      | 99.74      | 24.28      |

### 9.1 Corrections to previous recommendations

| Previous claim | Corrected finding |
|----------------|------------------|
| `P-JUS-CKP` was listed as a core sensor with presumed adequate coverage | **FACT: 0% coverage in ALL REAL files for Class 4, Class 5, and Class 6. 1.18% in Class 0 (a single file). Unusable in any REAL-data model.** |
| `T-MON-CKP` was noted as a secondary candidate pending verification | **FACT: 0% in Class 4 REAL, 1.18% in Class 0 REAL, 0% in Class 5 REAL, 0% in Class 6 REAL. Present only in SIMULATED. Reject.** |
| `T-PDG` was listed as a core discriminating sensor | **FACT: 0% in ALL SIMULATED files for Classes 5 and 6. Usable in REAL-only models; source-biased in combined models.** |
| Gas-lift sensors assumed absent (P-ANULAR, QGL, P-JUS-CKGL) | **FACT: These are unexpectedly present in Class 5 REAL files at ~100% — the 11 Class 5 real wells appear to be gas-lift wells. They are absent in SIMULATED.** |
| Subset size "≈ 754 files" | **FACT: Correct arithmetic for that strategy is 1,154 files.** |

### 9.2 Discriminatory logic by class (revised with coverage constraints)

| Class | Key discriminating signals (REAL-validated sensors only) |
|-------|----------------------------------------------------------|
| **0 — Normal** | Stable levels in `P-PDG`, `P-TPT`, `T-TPT`; `P-MON-CKP` within expected band |
| **4 — Flow Instability** | Oscillating or erratic `P-PDG` / `P-MON-CKP`; `T-TPT` stable (not a thermal event) |
| **5 — Rapid Productivity Loss** | Declining trend in `P-PDG`; `P-TPT` decreasing; `T-PDG` declining (REAL only) — note: `T-PDG` absent from SIMULATED makes Class 5 simulated physically underspecified |
| **6 — Quick Restriction in PCK** | Sudden differential between `P-PDG` and downstream; `P-MON-CKP` spike; `T-JUS-CKP` may spike — but only 6 REAL files exist; discrimination primarily from SIMULATED |

---

## 10. Summary Table

| Finding | Type | Action required |
|---------|------|----------------|
| `P-PDG` and `P-TPT` are the only two sensors with ≥64% REAL coverage in all 4 classes and present in all SIMULATED | FACT | Use in all models |
| `P-JUS-CKP` has 0% coverage in Class 4, 5, 6 REAL; present only in SIMULATED | FACT | **Remove from feature set immediately** |
| `T-MON-CKP` has 0% coverage in Class 4, 5, 6 REAL; present only in SIMULATED | FACT | **Remove from feature set immediately** |
| `T-PDG` present in REAL but entirely absent from SIMULATED (Classes 5 and 6) | FACT | Use for REAL-only model; flag as source-biased for combined model |
| `ABER-CKP` has 13–32% REAL coverage and 0% SIMULATED coverage | FACT | Optional for REAL-only Class 6 characterisation only |
| All `ESTADO-*` have 0% SIMULATED coverage | FACT | Exclude from combined model; flag for REAL-only post-MVP |
| Previous subset size "754 files" is incorrect | FACT | Corrected to 1,154 (Strategy A) or 400 (Strategy C) |
| `P-ANULAR`, `QGL`, `P-JUS-CKGL` unexpectedly present in Class 5 REAL | FACT | These 11 Class 5 REAL wells are gas-lift configured; gas-lift sensors are real but unavailable in simulation |
| Combined REAL+SIMULATED training with more than 2 sensors will learn source identity | FACT | ASSUMPTION about model behaviour; test empirically before concluding |
| 6 sensors provide adequate coverage for Classes 0 and 4 REAL-only binary classification | RECOMMENDATION | Implement as first baseline |

---

*All coverage percentages are exact row-level measurements over all parquet files in the four 3W zip archives.
No models were trained. No data was written to data/raw/.*
