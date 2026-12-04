# 3W Dataset — Data-Preparation Assessment
**Classes in scope:** 0 (Normal Operation), 4 (Flow Instability), 5 (Rapid Productivity Loss), 6 (Quick Restriction in PCK)
**Source files:** `data/processed/3w_file_report.csv`, `data/processed/3w_class_summary.csv`
**Date:** 2026-12-01

---

## 1. Sensor / Variable Columns Available Across All Four Classes

**FACT:** Every single file across all 1,608 parquet files in all four classes carries an identical column schema
of 29 columns. There are no per-class column differences at the schema level.

The 27 sensor/variable columns (excluding metadata columns `class` and `state`) are:

| # | Column | Type description |
|---|--------|-----------------|
| 1 | `ABER-CKGL` | Aperture / valve opening — gas-lift check valve |
| 2 | `ABER-CKP` | Aperture / valve opening — production check valve |
| 3 | `ESTADO-DHSV` | Status — downhole safety valve |
| 4 | `ESTADO-M1` | Status — motor 1 |
| 5 | `ESTADO-M2` | Status — motor 2 |
| 6 | `ESTADO-PXO` | Status — gas-lift crossover valve |
| 7 | `ESTADO-SDV-GL` | Status — gas-lift shutoff valve |
| 8 | `ESTADO-SDV-P` | Status — production shutoff valve |
| 9 | `ESTADO-W1` | Status — wing valve 1 |
| 10 | `ESTADO-W2` | Status — wing valve 2 |
| 11 | `ESTADO-XO` | Status — crossover valve |
| 12 | `P-ANULAR` | Pressure — annular |
| 13 | `P-JUS-BS` | Pressure — downstream of BS pump |
| 14 | `P-JUS-CKGL` | Pressure — downstream of gas-lift check valve |
| 15 | `P-JUS-CKP` | Pressure — downstream of production check valve |
| 16 | `P-MON-CKGL` | Pressure — upstream of gas-lift check valve |
| 17 | `P-MON-CKP` | Pressure — upstream of production check valve |
| 18 | `P-MON-SDV-P` | Pressure — upstream of production shutoff valve |
| 19 | `P-PDG` | Permanent downhole gauge pressure |
| 20 | `P-TPT` | Temperature/pressure transducer pressure |
| 21 | `PT-P` | Production tubing pressure |
| 22 | `QBS` | Flow rate — BS pump |
| 23 | `QGL` | Gas-lift injection rate |
| 24 | `T-JUS-CKP` | Temperature — downstream of production check valve |
| 25 | `T-MON-CKP` | Temperature — upstream of production check valve |
| 26 | `T-PDG` | Permanent downhole gauge temperature |
| 27 | `T-TPT` | Temperature/pressure transducer temperature |

**All 27 sensor columns are schema-present in every file of every class.**

---

## 2. Columns Available Only in Some Classes

**FACT:** There are **no structurally missing columns** at the file/class level. All four classes expose the
same 29-column schema in every file. Column availability is not an inter-class schema problem.

**HOWEVER**, column availability at the *row level* is a severe issue (see Section 3). Many columns contain
predominantly NaN values within files. Schema-presence ≠ value-presence.

---

## 3. Sensor Availability Across Files and Classes — Missing Data Frequencies

### 3.1 File-level missing data (whole-file aggregate)

The `missing_pct` in the report is a file-level aggregate across all columns and all rows.

| Class | Files | avg missing% | min missing% | max missing% | Files >50% missing | Files >70% missing |
|-------|-------|-------------|-------------|-------------|-------------------|-------------------|
| 0 | 594 | 57.2% | 29.9% | 90.8% | 292 (49%) | 266 (45%) |
| 4 | 343 | 61.3% | 29.9% | 81.6% | 195 (57%) | 195 (57%) |
| 5 | 450 | 68.0% | 25.1% | 69.0% | 439 (98%) | 0 (0%) |
| 6 | 221 | 72.1% | 37.9% | 81.0% | 218 (99%) | 218 (99%) |

**Key observations:**

- **Class 0 (Normal):** Moderate aggregate missing (avg 57%). A subset of 266 files exceeds 70% — these likely
  correspond to wells where certain sensor sets were not installed or were offline. The min of 29.9% suggests
  roughly a third of columns are always populated.

- **Class 4 (Flow Instability):** Worse than Class 0. All 195 files above the 50% threshold also exceed 70%,
  indicating a hard floor around 70% missing for a significant sub-population.

- **Class 5 (Rapid Productivity Loss):** Narrow band (25–69%); 98% of files exceed 50% missing but *none*
  exceed 70%. **FACT: 439 of 450 Class 5 files are SIMULATED.** Real Class 5 files (11 files) have an average
  missing rate of only 29.8%, while simulated files average 70.1%. The class-level average of 68% is dominated
  by simulation artifacts, not real sensor dropout.

- **Class 6 (Quick Restriction in PCK):** Highest average missing (72%). **FACT: 215 of 221 Class 6 files are
  SIMULATED.** Only 6 real files exist. The same simulation-vs-real distinction applies.

### 3.2 Real vs. Simulated file composition

| Class | Real files | Simulated files | % Simulated |
|-------|-----------|----------------|-------------|
| 0 | 594 | 0 | 0% |
| 4 | 343 | 0 | 0% |
| 5 | 11 | 439 | 97.6% |
| 6 | 6 | 215 | 97.3% |

**This is the single most important structural fact in the dataset.** Classes 0 and 4 are entirely real
operational data. Classes 5 and 6 are almost entirely synthetic. Any model trained on these four classes
is not learning four equally grounded fault signatures — it is learning to separate two real-world conditions
(0, 4) from two simulation-generated conditions (5, 6).

### 3.3 Inferred sensor availability by column type

Because per-column missing statistics are not in the reports, the following is **inferred** from the aggregate
missing rates, the known 3W dataset structure, and domain knowledge. Columns fall into two behavioural groups:

**Group A — Likely well-populated (present across most real rows):**
- `P-PDG`, `T-PDG` (downhole gauges — primary production sensors, usually active)
- `P-TPT`, `T-TPT` (TPT sensors — high availability in real data)
- `P-MON-CKP`, `P-JUS-CKP` (manifold-side pressures)
- `T-MON-CKP`, `T-JUS-CKP`

**Group B — Likely sparse (high missingness driven by configuration/installation):**
- `P-ANULAR` (only installed in gas-lift wells)
- `P-JUS-BS`, `QBS` (only relevant for wells with electrical submersible pumps)
- `QGL` (only relevant for gas-lift wells)
- `P-JUS-CKGL`, `P-MON-CKGL` (gas-lift check valve pressures — subset of wells)
- `PT-P` (may duplicate `P-MON-CKP` in some configurations)

**Group C — Binary/discrete status columns (always present but low information variance):**
- All `ESTADO-*` columns (11 variables) — these are ON/OFF state indicators, not continuous sensors.
  High aggregate missing may partly reflect these being zero or constant during stable operation.
- `ABER-CKGL`, `ABER-CKP` — valve apertures (semi-continuous)

**RECOMMENDATION:** Per-column missing rates must be computed at the parquet-read stage before finalising
exclusions. The aggregate file missing% cannot isolate which specific columns are driving the sparsity.

---

## 4. Sensors with Excessive Missing Data — MVP Exclusion Recommendations

### 4.1 Candidates for exclusion

The following are **recommended exclusions** for the MVP based on structural reasoning and the aggregate
missing evidence:

| Column(s) | Reason for exclusion |
|-----------|---------------------|
| `P-ANULAR` | Gas-lift annular pressure — only present for gas-lift configured wells; absent for the majority; confirmed sparse by domain knowledge |
| `P-JUS-BS`, `QBS` | BS (bottom-hole submersible) pump metrics — only relevant for a minority configuration; likely all-NaN in non-ESP wells |
| `QGL` | Gas-lift injection rate — only valid for gas-lift wells; identical structural absence as `P-ANULAR` |
| `P-JUS-CKGL`, `P-MON-CKGL` | Pressures around the gas-lift check valve — same subset restriction |
| All 11 `ESTADO-*` columns | Binary state flags with low discriminatory power for time-series fault detection; they indicate valve/motor configuration state, not fault dynamics |
| `ABER-CKGL`, `ABER-CKP` | Aperture setpoints — controlled inputs, not sensor readings; near-constant during stable operation |

**Rationale:** The ~30% minimum missing rate seen in the best-instrumented files is consistent with roughly
8–9 columns being entirely absent per file. The gas-lift and ESP-specific columns (5–6 columns) plus
structural/status variables account for this floor.

### 4.2 Why missing values are NOT random

Missing values in this dataset are **structurally missing, not randomly missing (MNAR)**:
- Gas-lift sensors (`QGL`, `P-ANULAR`, `P-JUS-CKGL`, `P-MON-CKGL`) are absent for entire files because
  the well does not use gas-lift. Imputation would fabricate physics.
- BS pump sensors (`P-JUS-BS`, `QBS`) are absent for non-ESP configurations for the same reason.
- Simulated files (Classes 5 and 6) may have systematically different sensors populated than real files,
  compounding the structural missingness pattern.

**Do not impute** structurally absent columns. Remove them from the feature set.

---

## 5. Recommended Minimum Reliable Sensor Set for MVP

### 5.1 Core sensor set (recommended)

These 7 continuous physical sensors are expected to be populated across all well types and are
physically relevant to distinguishing the four classes:

| Column | Physical meaning | Discriminatory rationale |
|--------|-----------------|-------------------------|
| `P-PDG` | Downhole pressure (gauge) | Primary production indicator; differentiates reservoir dynamics |
| `T-PDG` | Downhole temperature | Thermal signature changes with productivity loss (Class 5) |
| `P-TPT` | TPT pressure | Near-wellbore pressure; sensitive to restriction events (Class 6) |
| `T-TPT` | TPT temperature | Thermal signature near wellbore |
| `P-MON-CKP` | Upstream production valve pressure | Manifold pressure; changes with flow instability (Class 4) |
| `P-JUS-CKP` | Downstream production valve pressure | Differential pressure across CKP; restriction indicator |
| `T-JUS-CKP` | Downstream CKP temperature | Temperature differential across valve |

### 5.2 Discriminatory logic by class

| Class | Key discriminating signals |
|-------|--------------------------|
| **0 — Normal** | Stable levels in all sensors; `P-PDG` and `P-TPT` within expected bands; valve pressures steady |
| **4 — Flow Instability** | Oscillating or erratic `P-PDG` / `P-MON-CKP`; flow fluctuations visible in pressure differentials |
| **5 — Rapid Productivity Loss** | Declining trend in `P-PDG` and `T-PDG` over time; reduced `P-TPT`; progressive loss of wellbore pressure support |
| **6 — Quick Restriction in PCK** | Sudden increase in differential pressure across CKP (`P-MON-CKP` − `P-JUS-CKP`); `T-JUS-CKP` may spike |

**Note:** `T-MON-CKP` is a secondary candidate if column-level missingness analysis confirms it is
well-populated across real files.

### 5.3 Optional additions (verify per-column missing first)

- `P-MON-SDV-P` — upstream of production shutoff valve; useful if consistently populated
- `PT-P` — if it represents a distinct measurement point and is not redundant with `P-MON-CKP`

---

## 6. Well/Source Identifier Analysis and Train/Test Split Strategy

### 6.1 Well distribution across classes

| Well | Classes present |
|------|----------------|
| WELL-00001 | 0, 4 |
| WELL-00002 | 0, 4, 6 |
| WELL-00003 | 0 only |
| WELL-00004 | 0, 4, 6 |
| WELL-00005 | 0, 4 |
| WELL-00006 | 0 only |
| WELL-00007 | 0, 4 |
| WELL-00008 | 0 only |
| WELL-00010 | 4 only |
| WELL-00014 | 4 only |
| WELL-00015 | 5 only |
| WELL-00016 | 5 only |
| WELL-00019 | 0 only |
| WELL-00020 | 5 only |
| SIMULATED | 5, 6 |

**Key observations:**
- 5 wells (00001, 00002, 00004, 00005, 00007) appear in **both Class 0 and Class 4**. These wells have
  time-separated normal and fault events.
- 2 wells (00002, 00004) appear in **Classes 0, 4, and 6** — the widest multi-class overlap.
- Classes 5 and 6 real data comes from **completely different wells** (00015, 00016, 00020) with no overlap
  with the Class 0/4 real-data wells.
- `SIMULATED` is a shared pseudo-identifier for all synthetically generated files, not a real well.

### 6.2 Data leakage risk

**Row-level random splits will cause severe data leakage** because:
1. Files from the same real well contribute multiple parquet files (e.g., WELL-00001 has many Class 0 files
   and many Class 4 files). A row-level split will put rows from the same well-timestamp into both train and
   test sets.
2. Time series within a file are temporally autocorrelated — adjacent rows are not independent observations.
3. The same well exhibits both Class 0 and Class 4 behaviour; a model exposed to some of a well's Class 0
   data in training could trivially memorise well-specific baselines and "cheat" on Class 4 test data from
   the same well.

### 6.3 Recommended split strategy

**Use a file-level, well-stratified split, not a row-level split.**

**Step 1 — Assign each file a group key = `well_id`** (treat `SIMULATED` as a single group).

**Step 2 — Withhold entire wells for the test fold:**

Recommended test wells (chosen to preserve class balance while isolating real data):
- Class 0 test: WELL-00008 (real, Class 0 only — no leakage risk)
- Class 4 test: WELL-00014 (real, Class 4 only — no leakage risk)
- Class 5 test: WELL-00016 (real) + a held-out SIMULATED subset
- Class 6 test: a held-out SIMULATED subset (only 6 real files; splitting real is not viable)

**Step 3 — Do not split within a well across the train/test boundary.**

**Step 4 — For cross-validation:** Use `GroupKFold` with `groups=well_id` to ensure no well appears in
both a train and validation fold in any split.

**Leakage caveat for SIMULATED:** All 654 simulated files (439 Class 5 + 215 Class 6) share the identifier
`SIMULATED`. If the simulator uses deterministic physics (same underlying model for all files), train/test
split within SIMULATED is leaky in a subtler sense — the model may generalise not to real faults but to
simulator artefacts. This risk cannot be eliminated without understanding the simulation protocol.

---

## 7. File Subset Recommendation for Hackathon MVP

### 7.1 Full dataset facts

| Class | Total files | Real | Simulated | Total rows |
|-------|------------|------|-----------|-----------|
| 0 | 594 | 594 | 0 | 12,158,183 |
| 4 | 343 | 343 | 0 | 3,689,683 |
| 5 | 450 | 11 | 439 | 13,301,677 |
| 6 | 221 | 6 | 215 | 5,882,267 |
| **Total** | **1,608** | **954** | **654** | **35,031,810** |

### 7.2 Recommendation: Use a structured subset, not all 1,608 files

**Recommendation: Use all 954 real files + a capped sample of simulated files (≈100–150 per class).**

Rationale:

1. **Class imbalance is already severe.** Class 0 has 594 files vs. 6 real Class 6 files. Using all simulated
   Class 5 and 6 files without balancing will cause the model to overfit to simulation characteristics.

2. **Simulated files dominate Classes 5 and 6.** Training primarily on simulated data for these classes
   produces a classifier that detects simulation artefacts, not real fault physics. For a hackathon MVP
   this may appear to work (high accuracy on held-out simulated test data) while being unvalidated on real
   operational use.

3. **35M rows is not manageable in a hackathon timeframe.** Even at 1-row-per-second processing, loading
   and feature-engineering 35M time-series rows without a cluster will be a bottleneck.

4. **Within-file time-series are highly autocorrelated.** Many consecutive rows encode the same state.
   A per-file aggregation strategy (e.g., sliding window features, file-level summary statistics) will
   reduce data volume by orders of magnitude without losing discriminatory signal.

### 7.3 Suggested subset strategy

| Class | Files to use | Selection rule |
|-------|-------------|---------------|
| 0 | All 594 real files | Baseline class — use fully |
| 4 | All 343 real files | Use fully; most limited real class |
| 5 | 11 real + 100 simulated | Stratify simulated by well-simulation ID if available; cap to match Class 4 scale |
| 6 | 6 real + 100 simulated | Same approach |

**Working file count:** ≈ 754 files. **Estimated rows:** ≈ 16–18M before feature extraction.

**If compute is very constrained:** Use feature-level aggregation (e.g., 10-minute rolling windows) so each
file contributes one row of aggregate features (mean, std, slope of key sensors). This reduces the problem
to a ~750-row tabular classification task, fully tractable on a laptop.

---

## 8. Summary of Facts vs. Recommendations

### 8.1 Confirmed facts from reports

- All 1,608 files share an identical 29-column schema — no structural column gaps between classes.
- Average file-level missing data ranges from 57% (Class 0) to 72% (Class 6).
- 439/450 Class 5 files and 215/221 Class 6 files are sourced from `SIMULATED`, not real wells.
- Real Class 5 files average 29.8% missing; simulated files average 70.1% missing — a systematic difference.
- Wells WELL-00001, 00002, 00004, 00005, 00007 appear in both Class 0 and Class 4.
- Wells WELL-00002 and 00004 appear in Classes 0, 4, and 6.
- Class 5 real files come from WELL-00015, 00016, 00020 — no overlap with Class 0/4 wells.
- Class 4 has the smallest total row count (3.69M); Class 5 has the largest (13.3M).

### 8.2 Assumptions and recommendations

- Per-column missing rates are **inferred** from domain knowledge and aggregate file statistics.
  **Action required:** compute per-column null rates in a preprocessing script before finalising exclusions.
- Gas-lift and ESP-specific sensors are assumed structurally absent for non-matching configurations —
  this must be confirmed by inspecting actual per-column null counts.
- The 7-sensor core set is a physics-informed recommendation; correlation analysis against the class label
  should be run to validate discriminatory power.
- Simulated files are assumed to use a physics-based simulator consistent with the real Petrobras 3W
  protocol; if the simulation model is miscalibrated or uses different sensor models, real-world
  generalisation of a model trained on simulated data will be unknown.

---

*Assessment produced from `3w_file_report.csv` and `3w_class_summary.csv` only. No parquet files were read.
No models were trained.*
