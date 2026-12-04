# 3W Binary Dataset — Sensor Quality Audit
**Source:** `data/processed/3w_binary_window_features.csv`
**Date:** 2026-12-02
**Sensor quality CSV:** `data/processed/3w_binary_sensor_quality.csv`
**Well quality CSV:** `data/processed/3w_binary_well_quality.csv`

> **Label conventions:**
> - **FACT** — directly computed from the prepared window features
> - **FLAG** — suspicious value requiring validation before modelling
> - **RECOMMENDATION** — proposed action based on the facts

---

## 0. Dataset Overview
**FACT:** Total windows: **23,645**

| Class | Class name | Windows | Unique wells |
|-------|-----------|---------|-------------|
| 0 | Normal | 17,808 | 8 |
| 4 | FlowInstability | 5,837 | 7 |

## 1. Raw Timestamp Sampling Interval
**FACT:** Median raw timestamp interval = **1.0 seconds** (sampled from one representative WELL- parquet file in class 0).
This confirms the 1 Hz (1 sample/second) assumption used during window preparation. Each 10-minute window corresponds to 600 rows.

---

## 2. Per-Sensor Quality Metrics — by Class and Well
### 2.1  P-PDG
**FACT:** Computed across 15 (class × well_id) combinations.

| class | well_id | n_windows | pct_completely_missing | pct_full_coverage_100 | pct_mean_zero | pct_flat_zero | pct_std_zero | n_nonzero_var | pct_nonzero_var | FLAG |
|-------|---------|-----------|----------------------|---------------------|--------------|--------------|-------------|--------------|----------------|------|
| 0 | WELL-00001 | 3,260 | 0.0% | 100.0% | 71.4% | 71.4% | 99.9% | 2 | 0.1% | ⚠️ CONSTANT/ZERO |
| 0 | WELL-00002 | 7,152 | 0.0% | 99.9% | 99.8% | 99.8% | 100.0% | 1 | 0.0% | ⚠️ CONSTANT/ZERO |
| 0 | WELL-00003 | 910 | 0.0% | 97.0% | 0.0% | 0.0% | 0.0% | 910 | 100.0% | OK |
| 0 | WELL-00004 | 204 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0.0% | ⚠️ CONSTANT/ZERO |
| 0 | WELL-00005 | 2,055 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0.0% | ⚠️ CONSTANT/ZERO |
| 0 | WELL-00006 | 3,955 | 0.0% | 100.0% | 26.6% | 26.6% | 97.5% | 98 | 2.5% | ⚠️ CONSTANT/ZERO |
| 0 | WELL-00007 | 34 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 34 | 100.0% | OK |
| 0 | WELL-00019 | 238 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 238 | 100.0% | OK |
| 4 | WELL-00001 | 618 | 0.0% | 100.0% | 59.7% | 59.7% | 99.8% | 1 | 0.2% | ⚠️ CONSTANT/ZERO |
| 4 | WELL-00002 | 1,904 | 0.0% | 100.0% | 98.2% | 98.2% | 98.2% | 34 | 1.8% | ⚠️ CONSTANT/ZERO |
| 4 | WELL-00004 | 731 | 0.0% | 98.8% | 100.0% | 100.0% | 100.0% | 0 | 0.0% | ⚠️ CONSTANT/ZERO |
| 4 | WELL-00005 | 646 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0.0% | ⚠️ CONSTANT/ZERO |
| 4 | WELL-00007 | 170 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 170 | 100.0% | OK |
| 4 | WELL-00010 | 1,411 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0.0% | ⚠️ CONSTANT/ZERO |
| 4 | WELL-00014 | 357 | 0.0% | 99.4% | 0.0% | 0.0% | 0.0% | 357 | 100.0% | OK |

### 2.2  P-TPT
**FACT:** Computed across 15 (class × well_id) combinations.

| class | well_id | n_windows | pct_completely_missing | pct_full_coverage_100 | pct_mean_zero | pct_flat_zero | pct_std_zero | n_nonzero_var | pct_nonzero_var | FLAG |
|-------|---------|-----------|----------------------|---------------------|--------------|--------------|-------------|--------------|----------------|------|
| 0 | WELL-00001 | 3,260 | 0.0% | 100.0% | 0.0% | 0.0% | 6.6% | 3,045 | 93.4% | OK |
| 0 | WELL-00002 | 7,152 | 0.0% | 99.9% | 0.0% | 0.0% | 7.4% | 6,623 | 92.6% | OK |
| 0 | WELL-00003 | 910 | 0.0% | 97.0% | 0.0% | 0.0% | 0.0% | 910 | 100.0% | OK |
| 0 | WELL-00004 | 204 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 204 | 100.0% | OK |
| 0 | WELL-00005 | 2,055 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 2,055 | 100.0% | OK |
| 0 | WELL-00006 | 3,955 | 0.0% | 100.0% | 0.0% | 0.0% | 41.0% | 2,334 | 59.0% | OK |
| 0 | WELL-00007 | 34 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 34 | 100.0% | OK |
| 0 | WELL-00019 | 238 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 238 | 100.0% | OK |
| 4 | WELL-00001 | 618 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 618 | 100.0% | OK |
| 4 | WELL-00002 | 1,904 | 0.0% | 100.0% | 0.0% | 0.0% | 6.6% | 1,778 | 93.4% | OK |
| 4 | WELL-00004 | 731 | 0.0% | 98.4% | 0.0% | 0.0% | 0.0% | 731 | 100.0% | OK |
| 4 | WELL-00005 | 646 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 646 | 100.0% | OK |
| 4 | WELL-00007 | 170 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 170 | 100.0% | OK |
| 4 | WELL-00010 | 1,411 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0.0% | ⚠️ CONSTANT/ZERO |
| 4 | WELL-00014 | 357 | 0.0% | 99.4% | 0.0% | 0.0% | 0.0% | 357 | 100.0% | OK |

### 2.3  T-TPT
**FACT:** Computed across 15 (class × well_id) combinations.

| class | well_id | n_windows | pct_completely_missing | pct_full_coverage_100 | pct_mean_zero | pct_flat_zero | pct_std_zero | n_nonzero_var | pct_nonzero_var | FLAG |
|-------|---------|-----------|----------------------|---------------------|--------------|--------------|-------------|--------------|----------------|------|
| 0 | WELL-00001 | 3,260 | 0.0% | 100.0% | 0.0% | 0.0% | 0.3% | 3,250 | 99.7% | OK |
| 0 | WELL-00002 | 7,152 | 0.0% | 99.9% | 0.0% | 0.0% | 0.8% | 7,095 | 99.2% | OK |
| 0 | WELL-00003 | 910 | 0.0% | 96.9% | 0.0% | 0.0% | 0.0% | 910 | 100.0% | OK |
| 0 | WELL-00004 | 204 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 204 | 100.0% | OK |
| 0 | WELL-00005 | 2,055 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 2,055 | 100.0% | OK |
| 0 | WELL-00006 | 3,955 | 0.0% | 100.0% | 0.0% | 0.0% | 4.5% | 3,775 | 95.5% | OK |
| 0 | WELL-00007 | 34 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 34 | 100.0% | OK |
| 0 | WELL-00019 | 238 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 238 | 100.0% | OK |
| 4 | WELL-00001 | 618 | 0.0% | 100.0% | 0.0% | 0.0% | 0.2% | 617 | 99.8% | OK |
| 4 | WELL-00002 | 1,904 | 0.0% | 100.0% | 0.0% | 0.0% | 8.5% | 1,743 | 91.5% | OK |
| 4 | WELL-00004 | 731 | 0.0% | 98.6% | 0.0% | 0.0% | 0.0% | 731 | 100.0% | OK |
| 4 | WELL-00005 | 646 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 646 | 100.0% | OK |
| 4 | WELL-00007 | 170 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 170 | 100.0% | OK |
| 4 | WELL-00010 | 1,411 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1,411 | 100.0% | OK |
| 4 | WELL-00014 | 357 | 0.0% | 99.4% | 0.0% | 0.0% | 0.0% | 357 | 100.0% | OK |

### 2.4  P-MON-CKP
**FACT:** Computed across 15 (class × well_id) combinations.

| class | well_id | n_windows | pct_completely_missing | pct_full_coverage_100 | pct_mean_zero | pct_flat_zero | pct_std_zero | n_nonzero_var | pct_nonzero_var | FLAG |
|-------|---------|-----------|----------------------|---------------------|--------------|--------------|-------------|--------------|----------------|------|
| 0 | WELL-00001 | 3,260 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 3,260 | 100.0% | OK |
| 0 | WELL-00002 | 7,152 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0.0% | ⚠️ CONSTANT/ZERO |
| 0 | WELL-00003 | 910 | 0.0% | 99.7% | 0.0% | 0.0% | 0.0% | 910 | 100.0% | OK |
| 0 | WELL-00004 | 204 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 204 | 100.0% | OK |
| 0 | WELL-00005 | 2,055 | 0.0% | 99.9% | 0.0% | 0.0% | 0.0% | 2,055 | 100.0% | OK |
| 0 | WELL-00006 | 3,955 | 0.0% | 100.0% | 0.0% | 0.0% | 1.4% | 3,900 | 98.6% | OK |
| 0 | WELL-00007 | 34 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 34 | 100.0% | OK |
| 0 | WELL-00019 | 238 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 238 | 100.0% | OK |
| 4 | WELL-00001 | 618 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 618 | 100.0% | OK |
| 4 | WELL-00002 | 1,904 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0.0% | ⚠️ CONSTANT/ZERO |
| 4 | WELL-00004 | 731 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 731 | 100.0% | OK |
| 4 | WELL-00005 | 646 | 0.0% | 99.8% | 0.0% | 0.0% | 0.0% | 646 | 100.0% | OK |
| 4 | WELL-00007 | 170 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 170 | 100.0% | OK |
| 4 | WELL-00010 | 1,411 | 0.0% | 99.7% | 0.0% | 0.0% | 0.0% | 1,411 | 100.0% | OK |
| 4 | WELL-00014 | 357 | 0.0% | 99.2% | 0.0% | 0.0% | 0.0% | 357 | 100.0% | OK |

---

## 3. Flagged Sensor/Well Combinations (Constant or Zero ≥80% of Windows with Data)
**FACT:** 13 sensor/well combinations are flagged (constant or zero in ≥80% of windows that contain data).

| sensor | class | well_id | n_windows | pct_completely_missing | pct_flat_zero | pct_std_zero | pct_const_or_zero_given_data |
|--------|-------|---------|-----------|----------------------|--------------|-------------|-----------------------------|
| P-MON-CKP | 0 | WELL-00002 | 7,152 | 100.0% | 0.0% | 0.0% | nan% |
| P-MON-CKP | 4 | WELL-00002 | 1,904 | 100.0% | 0.0% | 0.0% | nan% |
| P-PDG | 0 | WELL-00001 | 3,260 | 0.0% | 71.4% | 99.9% | 99.9% |
| P-PDG | 0 | WELL-00002 | 7,152 | 0.0% | 99.8% | 100.0% | 100.0% |
| P-PDG | 0 | WELL-00004 | 204 | 0.0% | 100.0% | 100.0% | 100.0% |
| P-PDG | 0 | WELL-00005 | 2,055 | 100.0% | 0.0% | 0.0% | nan% |
| P-PDG | 0 | WELL-00006 | 3,955 | 0.0% | 26.6% | 97.5% | 97.5% |
| P-PDG | 4 | WELL-00001 | 618 | 0.0% | 59.7% | 99.8% | 99.8% |
| P-PDG | 4 | WELL-00002 | 1,904 | 0.0% | 98.2% | 98.2% | 98.2% |
| P-PDG | 4 | WELL-00004 | 731 | 0.0% | 100.0% | 100.0% | 100.0% |
| P-PDG | 4 | WELL-00005 | 646 | 100.0% | 0.0% | 0.0% | nan% |
| P-PDG | 4 | WELL-00010 | 1,411 | 100.0% | 0.0% | 0.0% | nan% |
| P-TPT | 4 | WELL-00010 | 1,411 | 100.0% | 0.0% | 0.0% | nan% |

> **Important:** Zero values are NOT treated as missing. They are flagged here as
> **suspicious values requiring domain validation** before they can be used for modelling.
> A reading of zero for a pressure sensor like P-PDG underground may indicate:
> (a) a legitimate transient (brief sensor loss), (b) an instrument fault (stuck-at-zero),
> or (c) a true near-zero pressure. This cannot be resolved without domain expert input.

---

## 4. Zero Value Analysis
**FLAG — Zeros are suspicious for pressure/temperature sensors.** In the 3W dataset, true physical zeros are extremely rare for downhole gauges (P-PDG, P-TPT) and physically implausible for temperatures (T-TPT). A zero reading most likely indicates: stuck-at-zero sensor fault, logging gap filled with zero, or a data pipeline artifact.

### 4.1 Global zero summary by sensor and class
- **P-PDG** class 0: avg pct_mean_zero=37.2%, avg pct_flat_zero=37.2% (across 8 wells)
- **P-PDG** class 4: avg pct_mean_zero=36.8%, avg pct_flat_zero=36.8% (across 7 wells)
- **P-TPT** class 0: avg pct_mean_zero=0.0%, avg pct_flat_zero=0.0% (across 8 wells)
- **P-TPT** class 4: avg pct_mean_zero=0.0%, avg pct_flat_zero=0.0% (across 7 wells)
- **T-TPT** class 0: avg pct_mean_zero=0.0%, avg pct_flat_zero=0.0% (across 8 wells)
- **T-TPT** class 4: avg pct_mean_zero=0.0%, avg pct_flat_zero=0.0% (across 7 wells)
- **P-MON-CKP** class 0: avg pct_mean_zero=0.0%, avg pct_flat_zero=0.0% (across 8 wells)
- **P-MON-CKP** class 4: avg pct_mean_zero=0.0%, avg pct_flat_zero=0.0% (across 7 wells)

---

## 5. Well-Level Multi-Sensor Availability and Variance
**FACT:** For each (class, well_id) — count of windows by sensor availability tier.

| class | well_id | total_windows | all4_present | %all4 | 3plus_present | %3plus | all4_nonzero_var | %all4_nonzero_var |
|-------|---------|---------------|-------------|-------|----------------|-------|-----------------|------------------|
| 0 | WELL-00001 | 3,260 | 3,260 | 100.0% | 3,260 | 100.0% | 2 | 0.1% |
| 0 | WELL-00002 | 7,152 | 0 | 0.0% | 7,152 | 100.0% | 0 | 0.0% |
| 0 | WELL-00003 | 910 | 910 | 100.0% | 910 | 100.0% | 910 | 100.0% |
| 0 | WELL-00004 | 204 | 204 | 100.0% | 204 | 100.0% | 0 | 0.0% |
| 0 | WELL-00005 | 2,055 | 0 | 0.0% | 2,055 | 100.0% | 0 | 0.0% |
| 0 | WELL-00006 | 3,955 | 3,955 | 100.0% | 3,955 | 100.0% | 49 | 1.2% |
| 0 | WELL-00007 | 34 | 34 | 100.0% | 34 | 100.0% | 34 | 100.0% |
| 0 | WELL-00019 | 238 | 238 | 100.0% | 238 | 100.0% | 238 | 100.0% |
| 4 | WELL-00001 | 618 | 618 | 100.0% | 618 | 100.0% | 1 | 0.2% |
| 4 | WELL-00002 | 1,904 | 0 | 0.0% | 1,904 | 100.0% | 0 | 0.0% |
| 4 | WELL-00004 | 731 | 731 | 100.0% | 731 | 100.0% | 0 | 0.0% |
| 4 | WELL-00005 | 646 | 0 | 0.0% | 646 | 100.0% | 0 | 0.0% |
| 4 | WELL-00007 | 170 | 170 | 100.0% | 170 | 100.0% | 170 | 100.0% |
| 4 | WELL-00010 | 1,411 | 0 | 0.0% | 0 | 0.0% | 0 | 0.0% |
| 4 | WELL-00014 | 357 | 357 | 100.0% | 357 | 100.0% | 357 | 100.0% |

---

## 6. Recommendation: Safe Candidates for the First Baseline Model
The following criteria define a window as a **safe candidate** for the baseline model. These are RECOMMENDATIONS only. No split has been performed. No rows are dropped from the CSV.

**Inclusion criteria (all must hold):**
1. At least 3 of the 4 sensors are present (coverage_pct > 0).
2. All present sensors have non-zero variance (std > 0) — i.e., the signal is not flat.
3. No sensor has pct_flat_zero (min == 0 AND max == 0) — i.e., not stuck at zero.

**Exclusion flags (any one triggers exclusion):**
- All 4 sensors completely missing.
- Any present sensor has std == 0 (constant reading — cannot contribute signal).
- Any present sensor has min == max == 0 (suspicious stuck-at-zero artifact).

**FACT:** Applying these criteria to the 23,645 total windows:

| Class | Total | Safe candidates | Unsafe / excluded | Safe % |
|-------|-------|----------------|------------------|--------|
| 0 (Normal) | 17,808 | 3,289 | 14,519 | 18.5% |
| 4 (FlowInstability) | 5,837 | 1,207 | 4,630 | 20.7% |
| **Total** | **23,645** | **4,496** | **19,149** | **19.0%** |

**Per-well breakdown of safe candidates:**

| class | well_id | total | safe | safe_pct |
|-------|---------|-------|------|----------|
| 0 | WELL-00001 | 3,260 | 2 | 0.1% |
| 0 | WELL-00002 | 7,152 | 1 | 0.0% |
| 0 | WELL-00003 | 910 | 910 | 100.0% |
| 0 | WELL-00004 | 204 | 0 | 0.0% |
| 0 | WELL-00005 | 2,055 | 2,055 | 100.0% |
| 0 | WELL-00006 | 3,955 | 49 | 1.2% |
| 0 | WELL-00007 | 34 | 34 | 100.0% |
| 0 | WELL-00019 | 238 | 238 | 100.0% |
| 4 | WELL-00001 | 618 | 1 | 0.2% |
| 4 | WELL-00002 | 1,904 | 33 | 1.7% |
| 4 | WELL-00004 | 731 | 0 | 0.0% |
| 4 | WELL-00005 | 646 | 646 | 100.0% |
| 4 | WELL-00007 | 170 | 170 | 100.0% |
| 4 | WELL-00010 | 1,411 | 0 | 0.0% |
| 4 | WELL-00014 | 357 | 357 | 100.0% |

**RECOMMENDATION:**
The 4,496 safe-candidate windows (19.0% of total) are suitable starting material for a baseline binary classifier (class 0 vs class 4). Before creating a train/test split, verify zero-value flags with a domain expert: if the zeros are instrument artifacts, those additional windows should also be excluded.

Do NOT apply a row-level random split. Use a well-grouped split (e.g. `GroupShuffleSplit` or `GroupKFold` with `groups=well_id`) to prevent data leakage between wells that appear in both class 0 and class 4.

---

*Audit produced from prepared features only. No raw parquet data was modified.*
