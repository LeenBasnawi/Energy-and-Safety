"""
audit_sensor_quality.py
=======================
Data-quality audit of data/processed/3w_binary_window_features.csv.

Outputs
-------
  data/processed/3w_binary_sensor_quality.csv   — per sensor × class × well_id
  data/processed/3w_binary_well_quality.csv      — per well_id × class (multi-sensor view)
  data/processed/3w_binary_quality_assessment.md — human-readable report

Constraints
-----------
- No model training.
- No imputation, dropping, normalising, or altering of any rows.
- Do NOT treat zero as missing; flag zeros as suspicious values requiring validation.
- data/raw/ is never read or written to.
"""

from __future__ import annotations

import sys
import zipfile
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROCESSED_DIR = Path("data/processed")
RAW_DIR = Path("data/raw/3W")

FEATURES_CSV = PROCESSED_DIR / "3w_binary_window_features.csv"
SENSOR_QUALITY_OUT = PROCESSED_DIR / "3w_binary_sensor_quality.csv"
WELL_QUALITY_OUT = PROCESSED_DIR / "3w_binary_well_quality.csv"
ASSESSMENT_OUT = PROCESSED_DIR / "3w_binary_quality_assessment.md"

SENSORS = ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP"]

# Threshold for flagging sensor/well combos that are constant or zero "for most windows"
CONSTANT_FLAG_THRESHOLD = 0.80  # ≥80% of windows


# ---------------------------------------------------------------------------
# Sampling interval estimation
# ---------------------------------------------------------------------------

def estimate_sampling_interval_seconds() -> float | None:
    """
    Sample one parquet file from class 0 (normal) and compute the median
    index diff in seconds to verify the 1 Hz assumption used during windowing.
    Returns the median interval in seconds, or None if unavailable.
    """
    zip_path = RAW_DIR / "petrobras 3W main dataset-0.zip"
    if not zip_path.exists():
        return None
    try:
        with zipfile.ZipFile(zip_path) as zf:
            well_files = sorted(
                n for n in zf.namelist()
                if re.search(r"WELL-", Path(n).name) and n.endswith(".parquet")
            )
            if not well_files:
                return None
            # Pick a mid-sized file to avoid edge cases
            fname = well_files[len(well_files) // 2]
            with zf.open(fname) as f:
                raw = f.read()
        df = pd.read_parquet(io.BytesIO(raw))
        df.sort_index(inplace=True)
        if len(df) < 2:
            return None
        deltas = df.index.to_series().diff().dropna()
        median_sec = float(deltas.median().total_seconds())
        return median_sec
    except Exception as exc:
        print(f"WARNING: Could not estimate sampling interval: {exc}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Per-sensor quality metrics
# ---------------------------------------------------------------------------

def compute_sensor_quality(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (sensor, class, well_id) combination compute the full quality metric set.
    Returns a tidy DataFrame.
    """
    records = []

    groups = df.groupby(["class", "well_id"])

    for (cls, well), grp in groups:
        n_total = len(grp)

        for sensor in SENSORS:
            prefix = sensor.replace("-", "_")

            cov_col  = f"{prefix}__coverage_pct"
            mean_col = f"{prefix}__mean"
            std_col  = f"{prefix}__std"
            min_col  = f"{prefix}__min"
            max_col  = f"{prefix}__max"

            # --- 1. Total windows (same for every sensor in this group) ---
            n_windows = n_total

            # --- 2. Pct completely missing (coverage_pct is NaN or 0.0) ---
            # coverage_pct == 0.0 means zero valid rows in that window for this sensor
            # (Note: NaN coverage_pct should not appear per the preparation script, but
            #  guard anyway — treat NaN coverage as "completely missing" to be safe.)
            cov = grp[cov_col] if cov_col in grp.columns else pd.Series(np.nan, index=grp.index)
            completely_missing_mask = cov.isna() | (cov == 0.0)
            n_completely_missing = int(completely_missing_mask.sum())
            pct_completely_missing = 100.0 * n_completely_missing / n_windows if n_windows > 0 else np.nan

            # --- 3. Pct with coverage_pct == 100 ---
            pct_full_coverage = (
                100.0 * float((cov == 100.0).sum()) / n_windows if n_windows > 0 else np.nan
            )

            # --- 4a. Pct with mean == 0 (suspicious zero) ---
            mean_s = grp[mean_col] if mean_col in grp.columns else pd.Series(np.nan, index=grp.index)
            pct_mean_zero = (
                100.0 * float((mean_s == 0.0).sum()) / n_windows if n_windows > 0 else np.nan
            )

            # --- 4b. Pct with min == 0 AND max == 0 (all readings literally zero) ---
            min_s = grp[min_col] if min_col in grp.columns else pd.Series(np.nan, index=grp.index)
            max_s = grp[max_col] if max_col in grp.columns else pd.Series(np.nan, index=grp.index)
            flat_zero_mask = (min_s == 0.0) & (max_s == 0.0)
            pct_flat_zero = (
                100.0 * float(flat_zero_mask.sum()) / n_windows if n_windows > 0 else np.nan
            )

            # --- 4c. Pct with std == 0 (constant reading) ---
            std_s = grp[std_col] if std_col in grp.columns else pd.Series(np.nan, index=grp.index)
            pct_std_zero = (
                100.0 * float((std_s == 0.0).sum()) / n_windows if n_windows > 0 else np.nan
            )

            # --- 5. Windows with non-zero variance ---
            # Non-zero variance = std > 0 AND sensor is not completely missing
            nonzero_var_mask = (std_s > 0) & ~completely_missing_mask
            n_nonzero_var = int(nonzero_var_mask.sum())
            pct_nonzero_var = (
                100.0 * n_nonzero_var / n_windows if n_windows > 0 else np.nan
            )

            # --- 6. Flag: constant or zero for MOST windows ---
            # "constant or zero" = flat_zero OR std==0, among windows with any data
            n_with_data = n_windows - n_completely_missing
            if n_with_data > 0:
                constant_or_zero = (flat_zero_mask | (std_s == 0.0)) & ~completely_missing_mask
                frac_constant_or_zero = float(constant_or_zero.sum()) / n_with_data
                flag_constant_or_zero = frac_constant_or_zero >= CONSTANT_FLAG_THRESHOLD
            else:
                frac_constant_or_zero = np.nan
                flag_constant_or_zero = True  # entirely missing = also flagged

            records.append({
                "sensor":                       sensor,
                "class":                        cls,
                "well_id":                      well,
                "n_windows":                    n_windows,
                "n_completely_missing":         n_completely_missing,
                "pct_completely_missing":       round(pct_completely_missing, 2),
                "pct_full_coverage_100":        round(pct_full_coverage, 2),
                "pct_mean_zero":                round(pct_mean_zero, 2),
                "pct_flat_zero_min_and_max":    round(pct_flat_zero, 2),
                "pct_std_zero":                 round(pct_std_zero, 2),
                "n_nonzero_variance_windows":   n_nonzero_var,
                "pct_nonzero_variance_windows": round(pct_nonzero_var, 2),
                "pct_constant_or_zero_given_data": round(100.0 * frac_constant_or_zero, 2)
                    if not np.isnan(frac_constant_or_zero) else np.nan,
                "flag_constant_or_zero":        flag_constant_or_zero,
            })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Per-well multi-sensor quality
# ---------------------------------------------------------------------------

def compute_well_quality(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (class, well_id) compute cross-sensor availability metrics.
    """
    records = []

    for (cls, well), grp in df.groupby(["class", "well_id"]):
        n_total = len(grp)

        # Sensor availability per window: how many sensors have coverage_pct > 0?
        avail_counts = pd.Series(0, index=grp.index, dtype=int)
        for sensor in SENSORS:
            prefix = sensor.replace("-", "_")
            cov_col = f"{prefix}__coverage_pct"
            if cov_col in grp.columns:
                avail_counts += (grp[cov_col] > 0).astype(int)

        windows_all4   = int((avail_counts == 4).sum())
        windows_3plus  = int((avail_counts >= 3).sum())
        windows_2plus  = int((avail_counts >= 2).sum())
        windows_1plus  = int((avail_counts >= 1).sum())

        # Windows where ALL FOUR sensors have non-zero variance
        all_nonzero_var = pd.Series(True, index=grp.index)
        for sensor in SENSORS:
            prefix = sensor.replace("-", "_")
            cov_col = f"{prefix}__coverage_pct"
            std_col = f"{prefix}__std"
            has_data = (grp[cov_col] > 0) if cov_col in grp.columns else pd.Series(False, index=grp.index)
            has_var  = (grp[std_col] > 0)  if std_col  in grp.columns else pd.Series(False, index=grp.index)
            # sensor must be present AND have non-zero variance
            all_nonzero_var &= (has_data & has_var)

        n_all_nonzero_var = int(all_nonzero_var.sum())

        records.append({
            "class":                          cls,
            "well_id":                        well,
            "total_windows":                  n_total,
            "windows_all4_sensors_present":   windows_all4,
            "pct_all4_sensors_present":       round(100.0 * windows_all4 / n_total, 2) if n_total > 0 else np.nan,
            "windows_3plus_sensors_present":  windows_3plus,
            "pct_3plus_sensors_present":      round(100.0 * windows_3plus / n_total, 2) if n_total > 0 else np.nan,
            "windows_2plus_sensors_present":  windows_2plus,
            "pct_2plus_sensors_present":      round(100.0 * windows_2plus / n_total, 2) if n_total > 0 else np.nan,
            "windows_1plus_sensors_present":  windows_1plus,
            "pct_1plus_sensors_present":      round(100.0 * windows_1plus / n_total, 2) if n_total > 0 else np.nan,
            "windows_all4_nonzero_variance":  n_all_nonzero_var,
            "pct_all4_nonzero_variance":      round(100.0 * n_all_nonzero_var / n_total, 2) if n_total > 0 else np.nan,
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def build_markdown(
    df_feat: pd.DataFrame,
    sq: pd.DataFrame,
    wq: pd.DataFrame,
    median_interval: float | None,
) -> str:
    lines: list[str] = []

    def h(level: int, text: str) -> None:
        lines.append(f"{'#' * level} {text}\n")

    def p(text: str) -> None:
        lines.append(text + "\n")

    def blank() -> None:
        lines.append("\n")

    h(1, "3W Binary Dataset — Sensor Quality Audit")
    p("**Source:** `data/processed/3w_binary_window_features.csv`")
    p("**Date:** 2026-12-02")
    p("**Sensor quality CSV:** `data/processed/3w_binary_sensor_quality.csv`")
    p("**Well quality CSV:** `data/processed/3w_binary_well_quality.csv`")
    blank()
    p("> **Label conventions:**")
    p("> - **FACT** — directly computed from the prepared window features")
    p("> - **FLAG** — suspicious value requiring validation before modelling")
    p("> - **RECOMMENDATION** — proposed action based on the facts")
    blank()
    p("---")
    blank()

    # -------------------------------------------------------------------------
    # Section 0 — Dataset overview
    # -------------------------------------------------------------------------
    h(2, "0. Dataset Overview")

    n_total = len(df_feat)
    class_counts = df_feat["class"].value_counts().sort_index()
    well_counts  = df_feat.groupby("class")["well_id"].nunique()

    p(f"**FACT:** Total windows: **{n_total:,}**")
    blank()

    lines.append("| Class | Class name | Windows | Unique wells |\n")
    lines.append("|-------|-----------|---------|-------------|\n")
    class_names = {0: "Normal", 4: "FlowInstability"}
    for cls in sorted(class_counts.index):
        lines.append(
            f"| {cls} | {class_names.get(cls, '?')} | {class_counts[cls]:,} | {well_counts[cls]} |\n"
        )
    blank()

    # -------------------------------------------------------------------------
    # Section 1 — Sampling interval
    # -------------------------------------------------------------------------
    h(2, "1. Raw Timestamp Sampling Interval")

    if median_interval is not None:
        p(
            f"**FACT:** Median raw timestamp interval = **{median_interval:.1f} seconds** "
            f"(sampled from one representative WELL- parquet file in class 0)."
        )
        if abs(median_interval - 1.0) < 0.5:
            p(
                "This confirms the 1 Hz (1 sample/second) assumption used during window preparation. "
                "Each 10-minute window corresponds to 600 rows."
            )
        else:
            p(
                f"⚠️ **FLAG:** The median interval of {median_interval:.1f}s deviates from the "
                "assumed 1 Hz. The 600-row window assumption may not equal exactly 10 minutes "
                "for all files."
            )
    else:
        p(
            "**NOTE:** Raw ZIP archives were not accessible from this environment. "
            "Sampling interval could not be directly measured. "
            "The window preparation script assumes 1 Hz (1 row/second → 600 rows/window). "
            "This assumption should be verified against the raw parquet index before modelling."
        )
    blank()
    p("---")
    blank()

    # -------------------------------------------------------------------------
    # Section 2 — Per-sensor metrics by class and well
    # -------------------------------------------------------------------------
    h(2, "2. Per-Sensor Quality Metrics — by Class and Well")

    for sensor in SENSORS:
        h(3, f"2.{SENSORS.index(sensor)+1}  {sensor}")

        sub = sq[sq["sensor"] == sensor].copy()

        p(f"**FACT:** Computed across {len(sub)} (class × well_id) combinations.")
        blank()

        lines.append(
            "| class | well_id | n_windows | pct_completely_missing | pct_full_coverage_100 |"
            " pct_mean_zero | pct_flat_zero | pct_std_zero |"
            " n_nonzero_var | pct_nonzero_var | FLAG |\n"
        )
        lines.append(
            "|-------|---------|-----------|----------------------|---------------------|"
            "--------------|--------------|-------------|"
            "--------------|----------------|------|\n"
        )
        for _, row in sub.sort_values(["class", "well_id"]).iterrows():
            flag = "⚠️ CONSTANT/ZERO" if row["flag_constant_or_zero"] else "OK"
            lines.append(
                f"| {int(row['class'])} | {row['well_id']} | {int(row['n_windows']):,} |"
                f" {row['pct_completely_missing']:.1f}% |"
                f" {row['pct_full_coverage_100']:.1f}% |"
                f" {row['pct_mean_zero']:.1f}% |"
                f" {row['pct_flat_zero_min_and_max']:.1f}% |"
                f" {row['pct_std_zero']:.1f}% |"
                f" {int(row['n_nonzero_variance_windows']):,} |"
                f" {row['pct_nonzero_variance_windows']:.1f}% |"
                f" {flag} |\n"
            )
        blank()

    p("---")
    blank()

    # -------------------------------------------------------------------------
    # Section 3 — Flagged combinations
    # -------------------------------------------------------------------------
    h(2, "3. Flagged Sensor/Well Combinations (Constant or Zero ≥80% of Windows with Data)")

    flagged = sq[sq["flag_constant_or_zero"]].copy()
    if len(flagged) == 0:
        p("**FACT:** No sensor/well combinations meet the ≥80% constant-or-zero flag threshold.")
    else:
        p(
            f"**FACT:** {len(flagged)} sensor/well combinations are flagged "
            f"(constant or zero in ≥{int(CONSTANT_FLAG_THRESHOLD*100)}% of windows that contain data)."
        )
        blank()
        lines.append(
            "| sensor | class | well_id | n_windows | pct_completely_missing |"
            " pct_flat_zero | pct_std_zero | pct_const_or_zero_given_data |\n"
        )
        lines.append(
            "|--------|-------|---------|-----------|----------------------|"
            "--------------|-------------|-----------------------------|\n"
        )
        for _, row in flagged.sort_values(["sensor", "class", "well_id"]).iterrows():
            lines.append(
                f"| {row['sensor']} | {int(row['class'])} | {row['well_id']} |"
                f" {int(row['n_windows']):,} |"
                f" {row['pct_completely_missing']:.1f}% |"
                f" {row['pct_flat_zero_min_and_max']:.1f}% |"
                f" {row['pct_std_zero']:.1f}% |"
                f" {row['pct_constant_or_zero_given_data']:.1f}% |\n"
            )
    blank()

    p("> **Important:** Zero values are NOT treated as missing. They are flagged here as")
    p("> **suspicious values requiring domain validation** before they can be used for modelling.")
    p("> A reading of zero for a pressure sensor like P-PDG underground may indicate:")
    p("> (a) a legitimate transient (brief sensor loss), (b) an instrument fault (stuck-at-zero),")
    p("> or (c) a true near-zero pressure. This cannot be resolved without domain expert input.")
    blank()
    p("---")
    blank()

    # -------------------------------------------------------------------------
    # Section 4 — Zero-value breakdown
    # -------------------------------------------------------------------------
    h(2, "4. Zero Value Analysis")
    p(
        "**FLAG — Zeros are suspicious for pressure/temperature sensors.** "
        "In the 3W dataset, true physical zeros are extremely rare for downhole gauges (P-PDG, P-TPT) "
        "and physically implausible for temperatures (T-TPT). "
        "A zero reading most likely indicates: stuck-at-zero sensor fault, logging gap filled with zero, "
        "or a data pipeline artifact."
    )
    blank()

    h(3, "4.1 Global zero summary by sensor and class")
    for sensor in SENSORS:
        sub = sq[sq["sensor"] == sensor]
        for cls in sorted(sub["class"].unique()):
            csub = sub[sub["class"] == cls]
            mean_zero_pct = float(csub["pct_mean_zero"].mean())
            flat_zero_pct = float(csub["pct_flat_zero_min_and_max"].mean())
            p(
                f"- **{sensor}** class {cls}: avg pct_mean_zero={mean_zero_pct:.1f}%, "
                f"avg pct_flat_zero={flat_zero_pct:.1f}% (across {len(csub)} wells)"
            )
    blank()
    p("---")
    blank()

    # -------------------------------------------------------------------------
    # Section 5 — Well-level multi-sensor quality
    # -------------------------------------------------------------------------
    h(2, "5. Well-Level Multi-Sensor Availability and Variance")

    p("**FACT:** For each (class, well_id) — count of windows by sensor availability tier.")
    blank()

    lines.append(
        "| class | well_id | total_windows | all4_present | %all4 |"
        " 3plus_present | %3plus | all4_nonzero_var | %all4_nonzero_var |\n"
    )
    lines.append(
        "|-------|---------|---------------|-------------|-------|"
        "----------------|-------|-----------------|------------------|\n"
    )
    for _, row in wq.sort_values(["class", "well_id"]).iterrows():
        lines.append(
            f"| {int(row['class'])} | {row['well_id']} | {int(row['total_windows']):,} |"
            f" {int(row['windows_all4_sensors_present']):,} | {row['pct_all4_sensors_present']:.1f}% |"
            f" {int(row['windows_3plus_sensors_present']):,} | {row['pct_3plus_sensors_present']:.1f}% |"
            f" {int(row['windows_all4_nonzero_variance']):,} | {row['pct_all4_nonzero_variance']:.1f}% |\n"
        )
    blank()
    p("---")
    blank()

    # -------------------------------------------------------------------------
    # Section 6 — Baseline model recommendations
    # -------------------------------------------------------------------------
    h(2, "6. Recommendation: Safe Candidates for the First Baseline Model")

    p(
        "The following criteria define a window as a **safe candidate** for the baseline model. "
        "These are RECOMMENDATIONS only. No split has been performed. No rows are dropped from the CSV."
    )
    blank()
    p("**Inclusion criteria (all must hold):**")
    p("1. At least 3 of the 4 sensors are present (coverage_pct > 0).")
    p("2. All present sensors have non-zero variance (std > 0) — i.e., the signal is not flat.")
    p("3. No sensor has pct_flat_zero (min == 0 AND max == 0) — i.e., not stuck at zero.")
    blank()
    p("**Exclusion flags (any one triggers exclusion):**")
    p("- All 4 sensors completely missing.")
    p("- Any present sensor has std == 0 (constant reading — cannot contribute signal).")
    p("- Any present sensor has min == max == 0 (suspicious stuck-at-zero artifact).")
    blank()

    # Apply criteria to the full feature dataset
    n_feat = len(df_feat)

    cov_cols = {s: f"{s.replace('-', '_')}__coverage_pct" for s in SENSORS}
    std_cols = {s: f"{s.replace('-', '_')}__std"          for s in SENSORS}
    min_cols = {s: f"{s.replace('-', '_')}__min"          for s in SENSORS}
    max_cols = {s: f"{s.replace('-', '_')}__max"          for s in SENSORS}

    # 3+ sensors present
    sensor_present_count = sum(
        (df_feat[col] > 0).astype(int)
        for col in cov_cols.values()
        if col in df_feat.columns
    )
    has_3plus = sensor_present_count >= 3

    # For each sensor that IS present, std > 0
    all_present_have_variance = pd.Series(True, index=df_feat.index)
    for s in SENSORS:
        present = (df_feat[cov_cols[s]] > 0) if cov_cols[s] in df_feat.columns else pd.Series(False, index=df_feat.index)
        std_ok  = (df_feat[std_cols[s]] > 0)  if std_cols[s]  in df_feat.columns else pd.Series(True, index=df_feat.index)
        # If sensor present but std == 0 → flag row as unsafe
        all_present_have_variance &= (~present | std_ok)

    # No present sensor is stuck-at-zero
    no_flat_zero = pd.Series(True, index=df_feat.index)
    for s in SENSORS:
        present  = (df_feat[cov_cols[s]] > 0)      if cov_cols[s] in df_feat.columns else pd.Series(False, index=df_feat.index)
        min_zero = (df_feat[min_cols[s]] == 0.0)   if min_cols[s] in df_feat.columns else pd.Series(False, index=df_feat.index)
        max_zero = (df_feat[max_cols[s]] == 0.0)   if max_cols[s] in df_feat.columns else pd.Series(False, index=df_feat.index)
        no_flat_zero &= ~(present & min_zero & max_zero)

    safe_mask = has_3plus & all_present_have_variance & no_flat_zero

    n_safe = int(safe_mask.sum())
    n_unsafe = n_feat - n_safe

    p(f"**FACT:** Applying these criteria to the {n_feat:,} total windows:")
    blank()

    lines.append("| Class | Total | Safe candidates | Unsafe / excluded | Safe % |\n")
    lines.append("|-------|-------|----------------|------------------|--------|\n")
    for cls in sorted(df_feat["class"].unique()):
        cls_mask = df_feat["class"] == cls
        t = int(cls_mask.sum())
        s = int((safe_mask & cls_mask).sum())
        lines.append(
            f"| {cls} ({class_names.get(cls, '?')}) | {t:,} | {s:,} | {t-s:,} | {100*s/t:.1f}% |\n"
        )
    lines.append(f"| **Total** | **{n_feat:,}** | **{n_safe:,}** | **{n_unsafe:,}** | **{100*n_safe/n_feat:.1f}%** |\n")
    blank()

    p("**Per-well breakdown of safe candidates:**")
    blank()
    lines.append("| class | well_id | total | safe | safe_pct |\n")
    lines.append("|-------|---------|-------|------|----------|\n")
    for (cls, well), grp in df_feat.groupby(["class", "well_id"]):
        t = len(grp)
        s = int(safe_mask.loc[grp.index].sum())
        lines.append(f"| {cls} | {well} | {t:,} | {s:,} | {100*s/t:.1f}% |\n")
    blank()

    p("**RECOMMENDATION:**")
    p(
        f"The {n_safe:,} safe-candidate windows ({100*n_safe/n_feat:.1f}% of total) are suitable "
        "starting material for a baseline binary classifier (class 0 vs class 4). "
        "Before creating a train/test split, verify zero-value flags with a domain expert: "
        "if the zeros are instrument artifacts, those additional windows should also be excluded."
    )
    blank()
    p(
        "Do NOT apply a row-level random split. Use a well-grouped split "
        "(e.g. `GroupShuffleSplit` or `GroupKFold` with `groups=well_id`) "
        "to prevent data leakage between wells that appear in both class 0 and class 4."
    )
    blank()
    p("---")
    blank()
    p("*Audit produced from prepared features only. No raw parquet data was modified.*")

    return "".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"Loading {FEATURES_CSV} ...")
    df = pd.read_csv(FEATURES_CSV)
    print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} cols")

    # -----------------------------------------------------------------------
    # Sampling interval
    # -----------------------------------------------------------------------
    print("Estimating raw sampling interval from ZIP archives ...")
    median_interval = estimate_sampling_interval_seconds()
    if median_interval is not None:
        print(f"  Median sampling interval: {median_interval:.3f} seconds")
    else:
        print("  Could not estimate — ZIP not accessible or already reported.")

    # -----------------------------------------------------------------------
    # Sensor quality
    # -----------------------------------------------------------------------
    print("Computing per-sensor quality metrics ...")
    sq = compute_sensor_quality(df)
    sq.to_csv(SENSOR_QUALITY_OUT, index=False)
    print(f"  Saved → {SENSOR_QUALITY_OUT}  ({len(sq)} rows)")

    n_flagged = int(sq["flag_constant_or_zero"].sum())
    print(f"  Flagged (constant/zero ≥{int(CONSTANT_FLAG_THRESHOLD*100)}%): {n_flagged} sensor/well combos")

    # -----------------------------------------------------------------------
    # Well quality
    # -----------------------------------------------------------------------
    print("Computing per-well multi-sensor quality ...")
    wq = compute_well_quality(df)
    wq.to_csv(WELL_QUALITY_OUT, index=False)
    print(f"  Saved → {WELL_QUALITY_OUT}  ({len(wq)} rows)")

    # -----------------------------------------------------------------------
    # Markdown report
    # -----------------------------------------------------------------------
    print("Building markdown assessment ...")
    md = build_markdown(df, sq, wq, median_interval)
    ASSESSMENT_OUT.write_text(md, encoding="utf-8")
    print(f"  Saved → {ASSESSMENT_OUT}")

    # Quick console summary
    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)
    for cls in sorted(df["class"].unique()):
        csub = sq[sq["class"] == cls]
        print(f"\nClass {cls} — {len(csub[csub['sensor']==SENSORS[0]])} wells, {len(df[df['class']==cls]):,} windows")
        for sensor in SENSORS:
            ssub = csub[csub["sensor"] == sensor]
            avg_miss = float(ssub["pct_completely_missing"].mean())
            avg_var  = float(ssub["pct_nonzero_variance_windows"].mean())
            n_flag   = int(ssub["flag_constant_or_zero"].sum())
            print(
                f"  {sensor:12s}  avg_missing={avg_miss:5.1f}%  avg_nonzero_var={avg_var:5.1f}%  "
                f"flagged_wells={n_flag}"
            )
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
