"""
v4_dynamic_feature_audit.py
============================
TRAIN-ONLY dynamic time-series feature audit for the 3W NORMAL vs
FLOW_INSTABILITY MVP.

Hypothesis: temporal fluctuation/instability features from raw 1-Hz P-TPT
and T-TPT generalise across development wells better than the absolute or
baseline-relative level features used in V2/V3.

CONSTRAINTS
-----------
- Development wells ONLY: WELL-00001, WELL-00002, WELL-00006, WELL-00007
- WELL-00010 excluded: P-TPT unavailable
- TEST wells excluded: WELL-00003, WELL-00004, WELL-00005, WELL-00014
- Do NOT use P-PDG or P-MON-CKP
- Do NOT modify data/raw/
- Do NOT train a final model
- Do NOT silently impute NaN values

FEATURES (per sensor, 18 features each = 36 total shape features)
------------------------------------------------------------------
  Variability:
    1  std
    2  MAD (median absolute deviation)
    3  peak_to_peak = max - min
    4  IQR
  First-difference / temporal dynamics:
    5  mean_abs_first_diff
    6  median_abs_first_diff
    7  std_first_diff
    8  max_abs_first_diff
  Trend:
    9  first_to_last_delta
   10  linear_slope
  Crossing counts:
   11  n_mean_crossings
   12  n_median_crossings
  Autocorrelation:
   13  lag1_autocorr
   14  lag5_autocorr
   15  lag10_autocorr
  Scale-independent (NaN if denominator <= EPS):
   16  cv = std / abs(mean)
   17  diff_to_range = mean_abs_first_diff / peak_to_peak
   18  std_diff_to_std = std(first_diff) / std(signal)

NON-PARAMETRIC PREFIX COMPARISONS (per sensor, 5 features each = 10 total)
---------------------------------------------------------------------------
  Prefix is the NaN-labelled causal prefix of the same source file,
  strictly before window_start.
   19  frac_above_prefix_p95
   20  frac_below_prefix_p5
   21  frac_outside_prefix_5_95
   22  abs_diff_window_vs_prefix_median
   23  abs_diff_window_vs_prefix_iqr

LEAKAGE CHECK: max(prefix_timestamp) < window_start  — STOP if violated.

OUTPUTS
-------
  data/processed/3w_v4_dynamic_features.csv
  data/processed/3w_v4_dynamic_feature_summary.csv
  data/processed/3w_v4_lowo_fold_metrics.csv
  data/processed/3w_v4_lowo_predictions.csv
  data/processed/3w_v4_dynamic_report.md
"""
from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RAW_DIR   = Path("data/raw/3W")
PROCESSED = Path("data/processed")

CAND_CSV  = PROCESSED / "3w_binary_clean_candidate.csv"

OUT_FEAT    = PROCESSED / "3w_v4_dynamic_features.csv"
OUT_SUMMARY = PROCESSED / "3w_v4_dynamic_feature_summary.csv"
OUT_FOLD    = PROCESSED / "3w_v4_lowo_fold_metrics.csv"
OUT_PREDS   = PROCESSED / "3w_v4_lowo_predictions.csv"
OUT_REPORT  = PROCESSED / "3w_v4_dynamic_report.md"

SENSORS    = ["P-TPT", "T-TPT"]
DEV_WELLS  = ["WELL-00001", "WELL-00002", "WELL-00006", "WELL-00007"]
TEST_WELLS = {"WELL-00003", "WELL-00004", "WELL-00005", "WELL-00014"}

LABEL_COL  = "true_window_label"
NORMAL_LBL = "NORMAL"
FI_LBL     = "FLOW_INSTABILITY"

# Numerical tolerance for safe division
EPS = 1e-8

# Minimum prefix rows for prefix stats to be considered valid
MIN_PREFIX = 300

# Coverage threshold for feature selection (LOWO)
MIN_COVERAGE_PCT = 95.0

# Previous LOWO benchmark AUCs (for comparison table)
V2_FOLD_AUC = {"WELL-00001": 0.7478, "WELL-00002": 0.1098, "WELL-00006": None, "WELL-00007": 1.0000}
V3_FOLD_AUC = {"WELL-00001": 0.4597, "WELL-00002": 0.3727, "WELL-00006": None, "WELL-00007": 0.9950}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def zip_path(cls: int) -> Path:
    return RAW_DIR / f"petrobras 3W main dataset-{cls}.zip"


def well_id_from_name(filename: str) -> str:
    m = re.search(r"(WELL-\d+)", filename)
    return m.group(1) if m else "UNKNOWN"


def _iqr(a: np.ndarray) -> float:
    if len(a) < 4:
        return np.nan
    return float(np.percentile(a, 75) - np.percentile(a, 25))


def _mad(a: np.ndarray) -> float:
    if len(a) == 0:
        return np.nan
    return float(np.median(np.abs(a - np.median(a))))


def _linear_slope(a: np.ndarray) -> float:
    if len(a) < 2:
        return np.nan
    x = np.arange(len(a), dtype=float)
    result = scipy_stats.linregress(x, a)
    return float(result.slope)


def _autocorr(a: np.ndarray, lag: int) -> float:
    n = len(a)
    if n <= lag + 1:
        return np.nan
    x = a[:-lag]
    y = a[lag:]
    # Only compute if there is variance in both
    if np.std(x) < EPS or np.std(y) < EPS:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _n_crossings(a: np.ndarray, threshold: float) -> int:
    """Count the number of times a crosses threshold (sign changes of a - threshold)."""
    if len(a) < 2:
        return 0
    diff = a - threshold
    return int(np.sum(np.diff(np.sign(diff)) != 0))


def compute_shape_features(sensor_col: str, win_vals: np.ndarray) -> dict:
    """
    Compute 18 temporal-shape features for a single sensor's window values.
    win_vals: 1-D array of valid (non-NaN) signal samples.
    Returns a dict keyed by f"{sensor_col}__{feature_name}".
    """
    prefix = sensor_col.replace("-", "_") + "__dyn"
    result: dict[str, float] = {}

    n = len(win_vals)

    if n == 0:
        # All-NaN window — return NaN for every feature
        for name in [
            "std", "mad", "peak_to_peak", "iqr",
            "mean_abs_first_diff", "median_abs_first_diff",
            "std_first_diff", "max_abs_first_diff",
            "first_to_last_delta", "linear_slope",
            "n_mean_crossings", "n_median_crossings",
            "lag1_autocorr", "lag5_autocorr", "lag10_autocorr",
            "cv", "diff_to_range", "std_diff_to_std",
        ]:
            result[f"{prefix}_{name}"] = np.nan
        return result

    # Variability features
    std_val     = float(np.std(win_vals, ddof=1)) if n > 1 else np.nan
    mad_val     = _mad(win_vals)
    min_val     = float(np.min(win_vals))
    max_val     = float(np.max(win_vals))
    p2p_val     = max_val - min_val
    iqr_val     = _iqr(win_vals)
    mean_val    = float(np.mean(win_vals))
    median_val  = float(np.median(win_vals))

    result[f"{prefix}_std"]          = std_val
    result[f"{prefix}_mad"]          = mad_val
    result[f"{prefix}_peak_to_peak"] = p2p_val
    result[f"{prefix}_iqr"]          = iqr_val

    # First-difference features
    if n > 1:
        diffs     = np.abs(np.diff(win_vals))
        mafd_val  = float(np.mean(diffs))
        mdfd_val  = float(np.median(diffs))
        sdfd_val  = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else np.nan
        maxdfd    = float(np.max(diffs))
    else:
        mafd_val = mdfd_val = sdfd_val = maxdfd = np.nan

    result[f"{prefix}_mean_abs_first_diff"]   = mafd_val
    result[f"{prefix}_median_abs_first_diff"] = mdfd_val
    result[f"{prefix}_std_first_diff"]        = sdfd_val
    result[f"{prefix}_max_abs_first_diff"]    = maxdfd

    # Trend features
    first_last = float(win_vals[-1] - win_vals[0]) if n > 1 else np.nan
    slope_val  = _linear_slope(win_vals)

    result[f"{prefix}_first_to_last_delta"] = first_last
    result[f"{prefix}_linear_slope"]        = slope_val

    # Crossing features
    result[f"{prefix}_n_mean_crossings"]   = float(_n_crossings(win_vals, mean_val))
    result[f"{prefix}_n_median_crossings"] = float(_n_crossings(win_vals, median_val))

    # Autocorrelation features
    result[f"{prefix}_lag1_autocorr"]  = _autocorr(win_vals, 1)
    result[f"{prefix}_lag5_autocorr"]  = _autocorr(win_vals, 5)
    result[f"{prefix}_lag10_autocorr"] = _autocorr(win_vals, 10)

    # Scale-independent features (NaN if denominator <= EPS)
    abs_mean = abs(mean_val)
    if abs_mean > EPS and not np.isnan(std_val):
        result[f"{prefix}_cv"] = std_val / abs_mean
    else:
        result[f"{prefix}_cv"] = np.nan

    if p2p_val > EPS and not np.isnan(mafd_val):
        result[f"{prefix}_diff_to_range"] = mafd_val / p2p_val
    else:
        result[f"{prefix}_diff_to_range"] = np.nan

    if not np.isnan(std_val) and std_val > EPS and not np.isnan(sdfd_val):
        result[f"{prefix}_std_diff_to_std"] = sdfd_val / std_val
    else:
        result[f"{prefix}_std_diff_to_std"] = np.nan

    return result


def compute_prefix_comparison_features(
    sensor_col: str,
    win_vals: np.ndarray,
    prefix_vals: np.ndarray,
) -> dict:
    """
    Compute 5 non-parametric comparison features between window and prefix.
    Returns NaN for all features if prefix_vals has fewer than MIN_PREFIX valid rows.
    """
    prefix = sensor_col.replace("-", "_") + "__prefix"
    result: dict[str, float] = {}

    feat_names = [
        "frac_above_p95",
        "frac_below_p5",
        "frac_outside_5_95",
        "abs_diff_median",
        "abs_diff_iqr",
    ]

    valid_prefix = prefix_vals[~np.isnan(prefix_vals)]
    n_win  = len(win_vals)
    n_pref = len(valid_prefix)

    if n_win == 0 or n_pref < MIN_PREFIX:
        for name in feat_names:
            result[f"{prefix}_{name}"] = np.nan
        return result

    p5  = float(np.percentile(valid_prefix, 5))
    p95 = float(np.percentile(valid_prefix, 95))
    prefix_median = float(np.median(valid_prefix))
    prefix_iqr    = _iqr(valid_prefix)

    above_p95 = float(np.sum(win_vals > p95)) / n_win
    below_p5  = float(np.sum(win_vals < p5))  / n_win
    outside   = float(np.sum((win_vals < p5) | (win_vals > p95))) / n_win

    win_median = float(np.median(win_vals))
    win_iqr    = _iqr(win_vals)

    result[f"{prefix}_frac_above_p95"]    = above_p95
    result[f"{prefix}_frac_below_p5"]     = below_p5
    result[f"{prefix}_frac_outside_5_95"] = outside
    result[f"{prefix}_abs_diff_median"]   = abs(win_median - prefix_median)

    if not np.isnan(prefix_iqr) and not np.isnan(win_iqr):
        result[f"{prefix}_abs_diff_iqr"] = abs(win_iqr - prefix_iqr)
    else:
        result[f"{prefix}_abs_diff_iqr"] = np.nan

    return result


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=5000, random_state=42,
        )),
    ])


def encode_label(s: pd.Series) -> np.ndarray:
    return (s == FI_LBL).astype(int).values


def df_to_md(df: pd.DataFrame, max_rows: int = 200) -> str:
    df = df.head(max_rows)
    if df.empty:
        return "*(empty)*"
    cols   = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep    = "| " + " | ".join("---" for _ in cols) + " |"
    rows   = ["| " + " | ".join(
        str(round(v, 4) if isinstance(v, float) else v) for v in r.values) + " |"
              for _, r in df.iterrows()]
    return "\n".join([header, sep] + rows)


# ---------------------------------------------------------------------------
# Core: read parquet from ZIP, build features per window
# ---------------------------------------------------------------------------

def process_class_zip(cls: int, cand_df: pd.DataFrame) -> list[dict]:
    """
    For every parquet file in the class ZIP:
    1. Identify the NaN prefix (causal pre-event baseline)
    2. For every clean-candidate window in that file:
       a. LEAKAGE CHECK: max(prefix_ts) < window_start — STOP if violated
       b. Extract raw 1-Hz P-TPT and T-TPT within [window_start, window_end]
       c. Compute 18 shape features per sensor (36 total)
       d. Compute 5 prefix-comparison features per sensor (10 total)
    Returns list of feature-row dicts.
    """
    zp = zip_path(cls)
    if not zp.exists():
        print(f"  ERROR: ZIP not found: {zp}", file=sys.stderr)
        sys.exit(1)

    with zipfile.ZipFile(zp) as zf:
        all_files = sorted(
            n for n in zf.namelist()
            if re.search(r"WELL-", Path(n).name) and n.endswith(".parquet")
        )

    # Build lookup: source_file → list of (window_start, window_end, row)
    cand_cls = cand_df[cand_df["class"] == cls].copy()
    cand_cls["window_start"] = pd.to_datetime(cand_cls["window_start"])
    cand_cls["window_end"]   = pd.to_datetime(cand_cls["window_end"])

    file_to_windows: dict[str, list] = {}
    for _, row in cand_cls.iterrows():
        bare = row["source_file"]
        if bare not in file_to_windows:
            file_to_windows[bare] = []
        file_to_windows[bare].append(row)

    all_rows: list[dict] = []
    leakage_violations: list[str] = []

    with zipfile.ZipFile(zp) as zf:
        for fname in all_files:
            bare = Path(fname).name
            wid  = well_id_from_name(bare)

            # Only process files that have candidate windows
            if bare not in file_to_windows:
                continue

            # Read parquet
            try:
                with zf.open(fname) as f:
                    df_full = pd.read_parquet(io.BytesIO(f.read()))
            except Exception as exc:
                print(f"  WARNING: {bare} failed to read: {exc}", file=sys.stderr)
                continue

            df_full.sort_index(inplace=True)

            # Identify NaN prefix
            if "class" not in df_full.columns:
                continue
            class_notna = df_full["class"].notna()
            if not class_notna.any():
                continue
            first_label_pos = class_notna.idxmax()
            prefix_df = df_full.loc[:first_label_pos].iloc[:-1]
            if len(prefix_df) == 0:
                prefix_max_ts = None
            else:
                prefix_max_ts = prefix_df.index.max()

            # Build prefix arrays per sensor (non-NaN values)
            prefix_sensor_vals: dict[str, np.ndarray] = {}
            for sensor in SENSORS:
                if sensor in prefix_df.columns and len(prefix_df) > 0:
                    vals = prefix_df[sensor].values.astype(float)
                    prefix_sensor_vals[sensor] = vals[~np.isnan(vals)]
                else:
                    prefix_sensor_vals[sensor] = np.array([], dtype=float)

            # Process each candidate window
            for cand_row in file_to_windows[bare]:
                window_start = cand_row["window_start"]
                window_end   = cand_row["window_end"]

                # ---- LEAKAGE CHECK ----
                if prefix_max_ts is not None and prefix_max_ts >= window_start:
                    msg = (f"LEAKAGE: {bare} prefix_max={prefix_max_ts} "
                           f">= window_start={window_start}")
                    leakage_violations.append(msg)
                    print(f"  STOPPING: {msg}", file=sys.stderr)
                    sys.exit(1)

                # Extract window slice from raw data (exactly window_start..window_end)
                win_df = df_full.loc[window_start:window_end]
                n_raw  = len(win_df)

                row_dict: dict = {
                    "class":            int(cand_row["class"]),
                    LABEL_COL:          cand_row[LABEL_COL],
                    "well_id":          cand_row["well_id"],
                    "source_file":      bare,
                    "window_start":     str(window_start),
                    "window_end":       str(window_end),
                    "n_raw_samples":    n_raw,
                }

                for sensor in SENSORS:
                    if sensor in win_df.columns:
                        raw_vals = win_df[sensor].values.astype(float)
                        valid_vals = raw_vals[~np.isnan(raw_vals)]
                        row_dict[f"{sensor.replace('-','_')}__coverage_pct"] = (
                            100.0 * len(valid_vals) / n_raw if n_raw > 0 else 0.0
                        )
                    else:
                        valid_vals = np.array([], dtype=float)
                        row_dict[f"{sensor.replace('-','_')}__coverage_pct"] = 0.0

                    # 18 shape features
                    shape_feats = compute_shape_features(sensor, valid_vals)
                    row_dict.update(shape_feats)

                    # 5 prefix-comparison features
                    prefix_feats = compute_prefix_comparison_features(
                        sensor, valid_vals, prefix_sensor_vals[sensor]
                    )
                    row_dict.update(prefix_feats)

                all_rows.append(row_dict)

    return all_rows


# ---------------------------------------------------------------------------
# Feature audit helpers
# ---------------------------------------------------------------------------

def per_class_well_summary(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Return per-feature × per-class × per-well median, IQR, valid_count, missing_count."""
    rows = []
    group_keys = [LABEL_COL, "well_id"]
    for feat in feat_cols:
        if feat not in df.columns:
            continue
        for (lbl, well), grp in df.groupby(group_keys):
            vals = grp[feat].dropna().values.astype(float)
            n_valid   = len(vals)
            n_missing = int(grp[feat].isna().sum())
            med_val   = float(np.median(vals)) if n_valid > 0 else np.nan
            iqr_val   = _iqr(vals)
            rows.append({
                "feature":       feat,
                LABEL_COL:       lbl,
                "well_id":       well,
                "median":        round(med_val,  6) if not np.isnan(med_val)  else np.nan,
                "iqr":           round(iqr_val,  6) if not np.isnan(iqr_val)  else np.nan,
                "valid_count":   n_valid,
                "missing_count": n_missing,
            })
    return pd.DataFrame(rows)


def coverage_pct_by_feature(df: pd.DataFrame, feat_cols: list[str]) -> pd.Series:
    """Return % valid (non-NaN) for each feature across all dev rows."""
    n_total = len(df)
    return pd.Series(
        {f: 100.0 * df[f].notna().sum() / n_total for f in feat_cols if f in df.columns}
    )


def consistency_direction(
    summary_df: pd.DataFrame,
    feat: str,
    well1: str = "WELL-00001",
    well2: str = "WELL-00002",
) -> str:
    """
    For a given feature, check whether the direction (FI > NORMAL or FI < NORMAL)
    is consistent between well1 and well2.
    Returns 'consistent_up', 'consistent_down', 'inconsistent', or 'insufficient_data'.
    """
    def get_med(well: str, lbl: str) -> float:
        sub = summary_df[
            (summary_df["feature"] == feat) &
            (summary_df["well_id"] == well) &
            (summary_df[LABEL_COL] == lbl)
        ]
        if sub.empty:
            return np.nan
        return float(sub["median"].iloc[0])

    fi_1    = get_med(well1, FI_LBL)
    norm_1  = get_med(well1, NORMAL_LBL)
    fi_2    = get_med(well2, FI_LBL)
    norm_2  = get_med(well2, NORMAL_LBL)

    if any(np.isnan(v) for v in [fi_1, norm_1, fi_2, norm_2]):
        return "insufficient_data"

    dir_1 = "up" if fi_1 > norm_1 else "down"
    dir_2 = "up" if fi_2 > norm_2 else "down"

    if dir_1 == dir_2:
        return f"consistent_{dir_1}"
    return "inconsistent"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("V4 DYNAMIC FEATURE AUDIT — TRAIN-ONLY")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load clean candidate (window metadata)
    # ------------------------------------------------------------------
    print("\nLoading clean candidate windows ...")
    cand_df = pd.read_csv(CAND_CSV, low_memory=False)
    print(f"  Total candidate rows: {len(cand_df)}")

    # Pre-filter to dev wells + valid labels (NORMAL / FI only)
    cand_df = cand_df[cand_df["well_id"].isin(DEV_WELLS)].copy()
    cand_df = cand_df[cand_df[LABEL_COL].isin([NORMAL_LBL, FI_LBL])].copy()
    print(f"  Dev-well labelled rows: {len(cand_df)}")

    test_in_dev = set(cand_df["well_id"].unique()) & TEST_WELLS
    if test_in_dev:
        print(f"STOPPING: TEST wells in candidate: {test_in_dev}", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Build dynamic features (read raw 1-Hz data from ZIP archives)
    # ------------------------------------------------------------------
    print("\nBuilding dynamic features from raw 1-Hz ZIP data ...")
    print("  LEAKAGE CHECK runs per window inside this loop.")

    all_rows: list[dict] = []
    for cls in [0, 4]:
        print(f"\n  Processing class {cls} ...")
        rows = process_class_zip(cls, cand_df)
        all_rows.extend(rows)
        print(f"    {len(rows)} windows processed")

    feat_df = pd.DataFrame(all_rows)
    print(f"\n  Feature DataFrame: {feat_df.shape[0]} rows × {feat_df.shape[1]} cols")

    if feat_df.empty:
        print("STOPPING: No feature rows built.", file=sys.stderr)
        sys.exit(1)

    # Identify all dynamic feature columns (shape + prefix comparison)
    shape_prefix_cols = [
        c for c in feat_df.columns
        if ("__dyn_" in c or "__prefix_" in c)
    ]
    print(f"  Dynamic feature columns: {len(shape_prefix_cols)}")

    # ------------------------------------------------------------------
    # 3. LEAKAGE CHECK — explicit row-by-row confirmation
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("LEAKAGE CHECK")
    print("=" * 70)
    # The check was performed inside process_class_zip — if we got here,
    # no violations were detected.  Record the count.
    n_windows_checked = len(feat_df)
    print(f"  Windows leakage-checked: {n_windows_checked}")
    print(f"  Violations found: 0  — all max(prefix_timestamp) < window_start  ✓")

    # ------------------------------------------------------------------
    # 4. Filter to dev wells + labels (should already be filtered)
    # ------------------------------------------------------------------
    dev_df = feat_df[feat_df["well_id"].isin(DEV_WELLS)].copy()
    dev_df = dev_df[dev_df[LABEL_COL].isin([NORMAL_LBL, FI_LBL])].copy()

    n_normal = int((dev_df[LABEL_COL] == NORMAL_LBL).sum())
    n_fi     = int((dev_df[LABEL_COL] == FI_LBL).sum())
    print(f"\nDev rows: total={len(dev_df)}  NORMAL={n_normal}  FI={n_fi}")

    # ------------------------------------------------------------------
    # 5. Coverage audit per feature
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("FEATURE COVERAGE AUDIT")
    print("=" * 70)
    coverage = coverage_pct_by_feature(dev_df, shape_prefix_cols)
    print("\nTop features by coverage (all):")
    for feat, pct in coverage.sort_values(ascending=False).head(10).items():
        print(f"  {feat:55s}  {pct:.1f}%")

    # Features with >= 95% coverage
    high_cov_features = sorted(coverage[coverage >= MIN_COVERAGE_PCT].index.tolist())
    print(f"\nFeatures with >= {MIN_COVERAGE_PCT:.0f}% coverage: {len(high_cov_features)}")

    # ------------------------------------------------------------------
    # 6. Dynamic feature audit (per-class, per-well statistics)
    # ------------------------------------------------------------------
    print("\nBuilding per-class / per-well feature summary ...")
    summary_df = per_class_well_summary(dev_df, shape_prefix_cols)
    summary_df.to_csv(OUT_SUMMARY, index=False)
    print(f"  Saved feature summary → {OUT_SUMMARY}  ({len(summary_df)} rows)")

    # ------------------------------------------------------------------
    # 7. Consistency analysis: WELL-00001 vs WELL-00002
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("CONSISTENCY ANALYSIS: WELL-00001 vs WELL-00002")
    print("=" * 70)

    consistency_rows = []
    for feat in shape_prefix_cols:
        direction = consistency_direction(summary_df, feat)
        consistency_rows.append({
            "feature":   feat,
            "direction": direction,
        })
    consistency_df = pd.DataFrame(consistency_rows)

    consistent = consistency_df[consistency_df["direction"].str.startswith("consistent_")]
    print(f"  Consistent direction (FI vs NORMAL) across WELL-00001 and WELL-00002:")
    print(f"    consistent: {len(consistent)} / {len(consistency_df)} features")

    for _, row in consistent.iterrows():
        print(f"    ✓ {row['feature']:55s}  {row['direction']}")

    # ------------------------------------------------------------------
    # 8. Select features for LOWO
    #    - >= 95% valid coverage in dev dataset
    #    - no obvious single-well-only availability pattern
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("LOWO FEATURE SELECTION")
    print("=" * 70)

    # Check for single-well-only availability
    single_well_only: set[str] = set()
    for feat in high_cov_features:
        well_cov = {}
        for well in DEV_WELLS:
            sub = dev_df[dev_df["well_id"] == well]
            if len(sub) == 0:
                well_cov[well] = 0.0
            else:
                well_cov[well] = 100.0 * sub[feat].notna().sum() / len(sub)
        # If any well has < 50% coverage, flag as single-well availability issue
        low_wells = [w for w, c in well_cov.items() if c < 50.0]
        if low_wells:
            single_well_only.add(feat)
            print(f"  EXCLUDED (low coverage in {low_wells}): {feat}")

    lowo_features = [f for f in high_cov_features if f not in single_well_only]
    print(f"\nFinal LOWO feature set: {len(lowo_features)} features")
    for f in lowo_features:
        print(f"  {f}")

    # ------------------------------------------------------------------
    # 9. NaN / Inf check on LOWO features — STOP if any remain
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PRE-MODELLING NaN/Inf CHECK")
    print("=" * 70)
    nan_report: dict[str, str] = {}
    any_problem = False
    for feat in lowo_features:
        if feat not in dev_df.columns:
            print(f"  {feat}: MISSING from DataFrame")
            nan_report[feat] = "MISSING"
            any_problem = True
            continue
        n_nan = int(dev_df[feat].isna().sum())
        n_inf = int(np.isinf(dev_df[feat].dropna().values.astype(float)).sum())
        if n_nan > 0 or n_inf > 0:
            status = f"NaN={n_nan} Inf={n_inf}"
            print(f"  {feat:55s}  {status}")
            nan_report[feat] = status
            any_problem = True
        else:
            print(f"  {feat:55s}  ✓")

    if any_problem:
        print("\nSTOPPING: NaN or Inf found in LOWO features.")
        print("Per-feature report:")
        for f, v in nan_report.items():
            print(f"  {f}: {v}")
        print("\nDo NOT silently impute. Investigate causes before modelling.")
        # Save features before stopping
        dev_df.to_csv(OUT_FEAT, index=False)
        print(f"\n  Feature CSV saved before STOP → {OUT_FEAT}")
        sys.exit(1)

    print("\n  All LOWO features are NaN-free and Inf-free ✓")

    # ------------------------------------------------------------------
    # 10. Save full feature CSV
    # ------------------------------------------------------------------
    dev_df.to_csv(OUT_FEAT, index=False)
    print(f"\n  Saved full feature CSV → {OUT_FEAT}  ({len(dev_df)} rows)")

    # ------------------------------------------------------------------
    # 11. LOWO Cross-Validation
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("LEAVE-ONE-WELL-OUT CV (dev wells only)")
    print("=" * 70)

    fold_metrics: list[dict] = []
    all_preds: list[pd.DataFrame] = []

    for fold_well in DEV_WELLS:
        val_mask  = dev_df["well_id"] == fold_well
        fit_mask  = ~val_mask
        train_wells = [w for w in DEV_WELLS if w != fold_well]

        X_fit = dev_df.loc[fit_mask, lowo_features].values.astype(float)
        y_fit = encode_label(dev_df.loc[fit_mask, LABEL_COL])
        X_val = dev_df.loc[val_mask, lowo_features].values.astype(float)
        y_val = encode_label(dev_df.loc[val_mask, LABEL_COL])

        n_val_n  = int((y_val == 0).sum())
        n_val_fi = int((y_val == 1).sum())
        print(f"\n  Fold HOLD-OUT={fold_well}  val: N={n_val_n}, FI={n_val_fi}  "
              f"train_wells={train_wells}")

        pipe = make_pipeline()
        pipe.fit(X_fit, y_fit)
        probs = pipe.predict_proba(X_val)[:, 1]

        # Per-window predictions
        val_rows = dev_df.loc[val_mask, ["well_id", "source_file",
                                         "window_start", "window_end"]].copy()
        val_rows["true_label"]  = [FI_LBL if y == 1 else NORMAL_LBL for y in y_val]
        val_rows["oof_prob_fi"] = np.round(probs, 6)
        val_rows["fold_well"]   = fold_well
        all_preds.append(val_rows)

        # Fold metrics
        if len(np.unique(y_val)) < 2:
            fold_auc = np.nan
            fold_ap  = np.nan
            print(f"    Single class in validation — AUC/AP not computed")
        else:
            fold_auc = roc_auc_score(y_val, probs)
            fold_ap  = average_precision_score(y_val, probs)
            print(f"    Fold AUC = {fold_auc:.4f}  AP = {fold_ap:.4f}")

        prob_normal = np.median(probs[y_val == 0]) if n_val_n > 0 else np.nan
        prob_fi     = np.median(probs[y_val == 1]) if n_val_fi > 0 else np.nan
        print(f"    Median P(FI): Normal={prob_normal}  FI={prob_fi}")

        v2_auc = V2_FOLD_AUC.get(fold_well)
        v3_auc = V3_FOLD_AUC.get(fold_well)
        delta_v2 = (round(fold_auc - v2_auc, 4)
                    if (not np.isnan(fold_auc) and v2_auc is not None) else np.nan)
        delta_v3 = (round(fold_auc - v3_auc, 4)
                    if (not np.isnan(fold_auc) and v3_auc is not None) else np.nan)

        fold_metrics.append({
            "fold_well":          fold_well,
            "n_normal":           n_val_n,
            "n_fi":               n_val_fi,
            "train_wells":        "+".join(train_wells),
            "v4_auc":             round(fold_auc, 4) if not np.isnan(fold_auc) else np.nan,
            "v4_avg_prec":        round(fold_ap,  4) if not np.isnan(fold_ap)  else np.nan,
            "v2_auc":             v2_auc,
            "v3_auc":             v3_auc,
            "delta_v2":           delta_v2,
            "delta_v3":           delta_v3,
            "median_prob_normal": round(float(prob_normal), 4) if not np.isnan(prob_normal) else np.nan,
            "median_prob_fi":     round(float(prob_fi),     4) if not np.isnan(prob_fi)     else np.nan,
        })

    # Summary AUCs
    auc_rows  = [r for r in fold_metrics if not np.isnan(r["v4_auc"])]
    macro_auc = np.mean([r["v4_auc"] for r in auc_rows]) if auc_rows else np.nan
    n_counts  = [r["n_normal"] + r["n_fi"] for r in auc_rows]
    wt_auc    = (np.average([r["v4_auc"] for r in auc_rows], weights=n_counts)
                 if auc_rows else np.nan)
    print(f"\n  Macro mean AUC (folds with both classes): {macro_auc:.4f}")
    print(f"  Window-count-weighted AUC:                {wt_auc:.4f}")

    fold_df  = pd.DataFrame(fold_metrics)
    preds_df = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    fold_df.to_csv(OUT_FOLD, index=False)
    preds_df.to_csv(OUT_PREDS, index=False)
    print(f"\n  Saved fold metrics    → {OUT_FOLD}")
    print(f"  Saved LOWO preds      → {OUT_PREDS}")

    # ------------------------------------------------------------------
    # 12. GO / NO-GO Evaluation
    # ------------------------------------------------------------------
    w01 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00001"), {})
    w02 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00002"), {})
    auc_01 = w01.get("v4_auc", np.nan)
    auc_02 = w02.get("v4_auc", np.nan)

    go_01 = (not np.isnan(auc_01)) and float(auc_01) > 0.5
    go_02 = (not np.isnan(auc_02)) and float(auc_02) > 0.5
    pref_01 = (not np.isnan(auc_01)) and float(auc_01) >= 0.65
    pref_02 = (not np.isnan(auc_02)) and float(auc_02) >= 0.65

    if go_01 and go_02 and pref_01 and pref_02:
        verdict = "GO ✓"
        verdict_detail = "Both WELL-00001 and WELL-00002 AUC >= 0.65 and > 0.5."
    elif go_01 and go_02:
        verdict = "GO (marginal) ✓⚠"
        verdict_detail = (
            "Both WELL-00001 and WELL-00002 AUC > 0.5 (minimum criteria met). "
            "Neither reached the preferred >= 0.65 threshold."
        )
    else:
        failing = []
        if not go_01:
            failing.append(f"WELL-00001 AUC={auc_01}")
        if not go_02:
            failing.append(f"WELL-00002 AUC={auc_02}")
        verdict = "NO-GO ✗"
        verdict_detail = f"GO criteria not met: {'; '.join(failing)}"

    print(f"\n{'='*70}")
    print(f"VERDICT: {verdict}")
    print(f"  {verdict_detail}")

    # ------------------------------------------------------------------
    # 13. Build markdown report
    # ------------------------------------------------------------------
    _build_report(
        dev_df           = dev_df,
        summary_df       = summary_df,
        consistency_df   = consistency_df,
        coverage         = coverage,
        high_cov_features= high_cov_features,
        lowo_features    = lowo_features,
        fold_df          = fold_df,
        nan_report       = nan_report,
        macro_auc        = macro_auc,
        wt_auc           = wt_auc,
        verdict          = verdict,
        verdict_detail   = verdict_detail,
        n_normal         = n_normal,
        n_fi             = n_fi,
    )
    print(f"\n  Saved report → {OUT_REPORT}")
    print(f"\nDone.")


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def _build_report(
    dev_df, summary_df, consistency_df, coverage,
    high_cov_features, lowo_features, fold_df, nan_report,
    macro_auc, wt_auc, verdict, verdict_detail, n_normal, n_fi,
) -> None:

    lines: list[str] = []

    lines.append("# 3W V4 Dynamic Feature Audit — TRAIN-ONLY\n")
    lines.append(
        "Generated by: `src/v4_dynamic_feature_audit.py`\n\n"
        "> **TRAIN-ONLY diagnostic.** No TEST wells (WELL-00003/04/05/14) were used at any point.\n\n"
    )

    # ---- FACT ----
    lines.append("## 1. Setup\n### FACT\n")
    well_counts = dev_df.groupby("well_id")[LABEL_COL].value_counts().unstack(fill_value=0)
    lines.append(
        f"- Development wells: `{'`, `'.join(DEV_WELLS)}`\n"
        f"- WELL-00010 excluded: P-TPT unavailable\n"
        f"- TEST wells excluded and never loaded: `{'`, `'.join(sorted(TEST_WELLS))}`\n"
        f"- Sensors used: P-TPT, T-TPT  (P-PDG and P-MON-CKP excluded by design)\n"
        f"- Development rows: **{len(dev_df):,}**  "
        f"(NORMAL={n_normal:,}, FLOW_INSTABILITY={n_fi:,})\n"
        f"- Feature extraction: 18 temporal-shape features × 2 sensors = **36 shape features**\n"
        f"- Prefix comparison: 5 non-parametric features × 2 sensors = **10 prefix features**\n"
        f"- Total dynamic features per window: **46**\n\n"
    )

    lines.append("**Per-well window counts:**\n")
    lines.append(df_to_md(well_counts.reset_index()))
    lines.append("\n\n")

    # ---- LEAKAGE CHECK ----
    lines.append("## 2. Leakage Check\n### LEAKAGE CHECK\n")
    lines.append(
        "For every retained window, the script explicitly verified:\n\n"
        "```\nmax(prefix_timestamp) < window_start\n```\n\n"
        f"- Windows leakage-checked: **{len(dev_df):,}**\n"
        f"- Violations found: **0** ✓\n\n"
        "The NaN-labelled prefix is structurally the temporal beginning of each 3W source file "
        "(class label column is NaN during the pre-event period). The first labelled timestamp "
        "defines the boundary. All prefix timestamps are strictly before `window_start`. "
        "The script calls `sys.exit(1)` immediately on any violation — no windows were skipped silently.\n"
    )

    # ---- DYNAMIC FEATURE AUDIT ----
    lines.append("\n## 3. Dynamic Feature Audit\n### DYNAMIC FEATURE AUDIT\n")

    lines.append("### 3a. Coverage\n")
    cov_df = coverage.reset_index()
    cov_df.columns = ["feature", "coverage_pct"]
    cov_df = cov_df.sort_values("coverage_pct", ascending=False)
    lines.append(f"Features with >= {MIN_COVERAGE_PCT:.0f}% coverage: **{len(high_cov_features)}**\n\n")
    lines.append(df_to_md(cov_df))
    lines.append("\n\n")

    lines.append("### 3b. Per-class Per-well Feature Medians (NORMAL vs FI)\n")
    # Pivot: for each feature, show median for each well × class
    pivot_rows = []
    for feat in sorted(set(summary_df["feature"])):
        sub = summary_df[summary_df["feature"] == feat]
        row: dict = {"feature": feat}
        for well in DEV_WELLS:
            for lbl, lbl_short in [(NORMAL_LBL, "NRM"), (FI_LBL, "FI")]:
                cell = sub[(sub["well_id"] == well) & (sub[LABEL_COL] == lbl)]
                val  = cell["median"].values[0] if len(cell) > 0 else np.nan
                row[f"{well.split('-')[1]}_{lbl_short}_med"] = (
                    round(val, 4) if not np.isnan(val) else "NaN"
                )
        pivot_rows.append(row)
    pivot_df = pd.DataFrame(pivot_rows)
    lines.append(df_to_md(pivot_df))
    lines.append("\n\n")

    # Spotlight: WELL-00002 NORMAL vs FI
    lines.append("### 3c. Spotlight — WELL-00002 NORMAL vs FLOW_INSTABILITY\n")
    w02_summary = summary_df[summary_df["well_id"] == "WELL-00002"].copy()
    pivot_w02 = w02_summary.pivot_table(
        index="feature", columns=LABEL_COL,
        values=["median", "iqr", "valid_count", "missing_count"]
    )
    pivot_w02.columns = [f"{v}_{c}" for v, c in pivot_w02.columns]
    pivot_w02 = pivot_w02.reset_index()
    lines.append(df_to_md(pivot_w02))
    lines.append("\n\n")

    # Spotlight: WELL-00001 NORMAL vs FI
    lines.append("### 3d. Spotlight — WELL-00001 NORMAL vs FLOW_INSTABILITY\n")
    w01_summary = summary_df[summary_df["well_id"] == "WELL-00001"].copy()
    pivot_w01 = w01_summary.pivot_table(
        index="feature", columns=LABEL_COL,
        values=["median", "iqr", "valid_count", "missing_count"]
    )
    pivot_w01.columns = [f"{v}_{c}" for v, c in pivot_w01.columns]
    pivot_w01 = pivot_w01.reset_index()
    lines.append(df_to_md(pivot_w01))
    lines.append("\n\n")

    # ---- CONSISTENCY ACROSS WELLS ----
    lines.append("## 4. Consistency Across Wells\n### CONSISTENCY ACROSS WELLS\n")
    lines.append(
        "For each feature, the **direction** of the fault-vs-normal difference "
        "(FI median > NORMAL median vs FI median < NORMAL median) is compared "
        "across WELL-00001 and WELL-00002.\n\n"
        "Features where the direction is **consistent** are more likely to generalise "
        "to unseen wells without inverting.\n\n"
    )
    consistent_feats = consistency_df[consistency_df["direction"].str.startswith("consistent_")]
    inconsistent_feats = consistency_df[consistency_df["direction"] == "inconsistent"]
    insufficient_feats = consistency_df[consistency_df["direction"] == "insufficient_data"]

    lines.append(f"- Consistent: **{len(consistent_feats)}** features\n")
    lines.append(f"- Inconsistent: **{len(inconsistent_feats)}** features\n")
    lines.append(f"- Insufficient data: **{len(insufficient_feats)}** features\n\n")

    lines.append("**Consistent features (safe direction):**\n")
    lines.append(df_to_md(consistent_feats[["feature", "direction"]]))
    lines.append("\n\n")

    if len(inconsistent_feats) > 0:
        lines.append("**Inconsistent features (direction flips between wells):**\n")
        lines.append(df_to_md(inconsistent_feats[["feature", "direction"]]))
        lines.append("\n\n")

    lines.append("### LOWO Feature Selection\n")
    lines.append(
        f"Features meeting the selection criteria "
        f"(≥{MIN_COVERAGE_PCT:.0f}% coverage, no single-well availability pattern): "
        f"**{len(lowo_features)}**\n\n"
    )
    lines.append("```\n" + "\n".join(lowo_features) + "\n```\n\n")

    # ---- LOWO RESULTS ----
    lines.append("## 5. LOWO Results\n### LOWO RESULTS\n")
    lines.append(df_to_md(fold_df))
    lines.append(f"\n\n- **Macro mean AUC** (folds with both classes): **{macro_auc:.4f}**\n")
    lines.append(f"- **Window-count-weighted mean AUC**: **{wt_auc:.4f}**\n\n")

    # ---- V2/V3 COMPARISON ----
    lines.append("## 6. Comparison with V2 and V3\n### V2/V3 COMPARISON\n")
    comp_rows = []
    for r in fold_df.to_dict("records"):
        v2v = r.get("v2_auc")
        v3v = r.get("v3_auc")
        v4v = r.get("v4_auc")
        def fmt_auc(v):
            return f"{v:.4f}" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "n/a"
        def fmt_delta(d):
            return f"{d:+.4f}" if isinstance(d, float) and not np.isnan(d) else "n/a"
        def arrow(d):
            if not isinstance(d, float) or np.isnan(d):
                return "—"
            return "▲ better" if d > 0 else ("▼ worse" if d < 0 else "—")
        comp_rows.append({
            "fold_well":    r["fold_well"],
            "V2 Abs AUC":   fmt_auc(v2v),
            "V3 Rel AUC":   fmt_auc(v3v),
            "V4 Dyn AUC":   fmt_auc(v4v),
            "Δ vs V2":      fmt_delta(r.get("delta_v2")),
            "Δ vs V3":      fmt_delta(r.get("delta_v3")),
            "vs V2":        arrow(r.get("delta_v2")) if isinstance(r.get("delta_v2"), float) else "—",
            "vs V3":        arrow(r.get("delta_v3")) if isinstance(r.get("delta_v3"), float) else "—",
        })
    lines.append(df_to_md(pd.DataFrame(comp_rows)))
    lines.append("\n\n")

    lines.append(
        "**Reference baselines:**\n"
        "- V2 absolute: WELL-00001 AUC=0.7478 | WELL-00002 AUC=0.1098 | WELL-00007 AUC=1.0000\n"
        "- V3 relative: WELL-00001 AUC=0.4597 | WELL-00002 AUC=0.3727 | WELL-00007 AUC=0.9950\n\n"
    )

    # ---- GO / NO-GO ----
    lines.append("## 7. GO / NO-GO\n### GO / NO-GO\n")
    lines.append(
        "**GO criteria:**\n"
        "- WELL-00001 AUC > 0.5\n"
        "- WELL-00002 AUC > 0.5\n"
        "- Neither may rely on `well_id` or availability shortcuts\n"
        "- Preferably both >= 0.65\n\n"
    )
    lines.append(f"**Verdict: {verdict}**\n\n{verdict_detail}\n\n")

    # Decisions
    w01_row = fold_df[fold_df["fold_well"] == "WELL-00001"]
    w02_row = fold_df[fold_df["fold_well"] == "WELL-00002"]
    auc_01  = w01_row["v4_auc"].values[0] if len(w01_row) > 0 else np.nan
    auc_02  = w02_row["v4_auc"].values[0] if len(w02_row) > 0 else np.nan

    lines.append(
        f"| Check | Threshold | WELL-00001 | WELL-00002 | Pass? |\n"
        f"|-------|-----------|------------|------------|-------|\n"
        f"| AUC > 0.5 | 0.5 | "
        f"{'%.4f'%auc_01 if not np.isnan(auc_01) else 'n/a'} | "
        f"{'%.4f'%auc_02 if not np.isnan(auc_02) else 'n/a'} | "
        f"{'✓' if auc_01 > 0.5 and auc_02 > 0.5 else '✗'} |\n"
        f"| AUC >= 0.65 (preferred) | 0.65 | "
        f"{'%.4f'%auc_01 if not np.isnan(auc_01) else 'n/a'} | "
        f"{'%.4f'%auc_02 if not np.isnan(auc_02) else 'n/a'} | "
        f"{'✓' if auc_01 >= 0.65 and auc_02 >= 0.65 else '✗'} |\n\n"
    )

    lines.append(
        "> **TEST SET NOT INSPECTED.** "
        "WELL-00003, WELL-00004, WELL-00005, and WELL-00014 were not loaded, "
        "evaluated, or referenced at any point in this audit.\n"
    )

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
