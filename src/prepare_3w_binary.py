"""
prepare_3w_binary.py
====================
Build the first modeling dataset for the Petrobras 3W MVP.

Scope
-----
- Classes: 0 (Normal Operation) and 4 (Flow Instability)
- Files:   REAL only  — filenames starting with "WELL-"
- Sensors: P-PDG, P-TPT, T-TPT, P-MON-CKP

Procedure
---------
1. Read WELL- parquet files directly from ZIP archives.
2. Slice into non-overlapping 10-minute time windows.
3. For every sensor × window compute:
     mean, std, min, max, median, slope (linear trend), coverage_pct (non-null %)
4. Keep metadata: class, well_id, source_file, window_start, window_end.
5. Drop a window ONLY when ALL four sensors are completely missing.
6. Save feature table  → data/processed/3w_binary_window_features.csv
7. Save prep summary   → data/processed/3w_binary_prep_summary.csv

Constraints
-----------
- No train/test split.
- No normalisation.
- No NaN imputation.
- data/raw/ is never written to.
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

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RAW_DIR = Path("data/raw/3W")
PROCESSED_DIR = Path("data/processed")
CLASSES = {0: "Normal", 4: "FlowInstability"}
SENSORS = ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP"]
WINDOW_SECONDS = 10 * 60  # 10 minutes = 600 s  → 600 rows at 1 Hz

FEATURES_OUT = PROCESSED_DIR / "3w_binary_window_features.csv"
SUMMARY_OUT = PROCESSED_DIR / "3w_binary_prep_summary.csv"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _zip_path(cls: int) -> Path:
    return RAW_DIR / f"petrobras 3W main dataset-{cls}.zip"


def _well_id_from_name(filename: str) -> str:
    """Extract WELL-XXXXX from a bare filename."""
    m = re.search(r"(WELL-\d+)", filename)
    return m.group(1) if m else "UNKNOWN"


def _linear_slope(values: np.ndarray) -> float:
    """Return the OLS slope of values over integer x. Returns NaN if <2 valid points."""
    valid = values[~np.isnan(values)]
    if len(valid) < 2:
        return np.nan
    x = np.arange(len(valid), dtype=float)
    result = scipy_stats.linregress(x, valid)
    return float(result.slope)


def _window_stats(series: pd.Series) -> dict:
    """Compute all 7 per-window statistics for one sensor series."""
    arr = series.values.astype(float)
    n_total = len(arr)
    n_valid = int(np.sum(~np.isnan(arr)))
    coverage = 100.0 * n_valid / n_total if n_total > 0 else 0.0
    if n_valid == 0:
        return {
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "median": np.nan,
            "slope": np.nan,
            "coverage_pct": 0.0,
        }
    valid = arr[~np.isnan(arr)]
    return {
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
        "median": float(np.median(valid)),
        "slope": _linear_slope(arr),          # uses full-length arr (preserves time axis)
        "coverage_pct": coverage,
    }


def _process_file(
    file_bytes: bytes,
    cls: int,
    well_id: str,
    source_file: str,
) -> list[dict]:
    """
    Read one parquet file, slice into non-overlapping 600-row windows,
    compute features, return list of row dicts.
    """
    df = pd.read_parquet(io.BytesIO(file_bytes))

    # Subset to the four sensors; keep only columns that exist (all should)
    present = [s for s in SENSORS if s in df.columns]
    df = df[present]

    # Sort by index to guarantee temporal order
    df.sort_index(inplace=True)

    n_rows = len(df)
    if n_rows == 0:
        return []

    rows = []
    n_windows = n_rows // WINDOW_SECONDS  # integer division → non-overlapping full windows

    for w in range(n_windows):
        start_idx = w * WINDOW_SECONDS
        end_idx = start_idx + WINDOW_SECONDS
        window = df.iloc[start_idx:end_idx]

        window_start = window.index[0]
        window_end = window.index[-1]

        # Check: drop only if ALL four sensors are completely missing
        all_missing = all(
            window[s].isna().all() for s in present
        ) if present else True

        # If a sensor is entirely absent from schema add NaN column placeholder
        # (already filtered to `present`; missing sensors will simply have no stats)
        if all_missing:
            continue

        row: dict = {
            "class": cls,
            "well_id": well_id,
            "source_file": source_file,
            "window_start": window_start,
            "window_end": window_end,
        }

        for sensor in SENSORS:
            prefix = sensor.replace("-", "_")
            if sensor in window.columns:
                st = _window_stats(window[sensor])
            else:
                # Sensor absent from this file's schema (shouldn't happen per assessment)
                st = {k: np.nan for k in ("mean", "std", "min", "max", "median", "slope")}
                st["coverage_pct"] = 0.0
            for stat_name, val in st.items():
                row[f"{prefix}__{stat_name}"] = val

        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []

    # Per-class tracking for summary
    summary_data: dict[int, dict] = {}

    for cls in CLASSES:
        zpath = _zip_path(cls)
        if not zpath.exists():
            print(f"ERROR: ZIP not found: {zpath}", file=sys.stderr)
            sys.exit(1)

        with zipfile.ZipFile(zpath) as zf:
            well_files = sorted(
                n for n in zf.namelist()
                if re.search(r"WELL-", Path(n).name) and n.endswith(".parquet")
            )

        n_files = len(well_files)
        print(f"\nClass {cls} ({CLASSES[cls]}): {n_files} WELL- files found")

        wells_seen: set[str] = set()
        file_rows: list[dict] = []
        errors = 0

        with zipfile.ZipFile(zpath) as zf:
            for i, fname in enumerate(well_files, 1):
                bare = Path(fname).name
                well_id = _well_id_from_name(bare)
                wells_seen.add(well_id)

                if i % 50 == 0 or i == n_files:
                    print(f"  [{i}/{n_files}] Processing {bare} ...")

                try:
                    with zf.open(fname) as f:
                        file_bytes = f.read()
                    rows = _process_file(file_bytes, cls, well_id, bare)
                    file_rows.extend(rows)
                except Exception as exc:
                    print(f"  WARNING: Failed on {bare}: {exc}", file=sys.stderr)
                    errors += 1

        summary_data[cls] = {
            "n_files": n_files,
            "n_wells": len(wells_seen),
            "wells": sorted(wells_seen),
            "n_windows": len(file_rows),
            "errors": errors,
        }
        print(
            f"  → {len(file_rows)} windows from {len(wells_seen)} unique wells "
            f"({errors} file errors)"
        )
        all_rows.extend(file_rows)

    # -------------------------------------------------------------------
    # Build feature DataFrame
    # -------------------------------------------------------------------
    print(f"\nBuilding feature DataFrame from {len(all_rows)} total windows ...")
    feat_df = pd.DataFrame(all_rows)

    if feat_df.empty:
        print("ERROR: No windows generated. Check ZIP contents.", file=sys.stderr)
        sys.exit(1)

    feat_df.to_csv(FEATURES_OUT, index=False)
    print(f"Saved features → {FEATURES_OUT}  ({feat_df.shape[0]} rows × {feat_df.shape[1]} cols)")

    # -------------------------------------------------------------------
    # Build summary
    # -------------------------------------------------------------------
    summary_rows = []

    # Coverage columns
    cov_cols = {s: f"{s.replace('-', '_')}__coverage_pct" for s in SENSORS}

    def sensor_avail_count(row: pd.Series) -> int:
        """Count how many of the 4 sensors have coverage_pct > 0."""
        return sum(
            1 for col in cov_cols.values()
            if col in feat_df.columns and row.get(col, 0) > 0
        )

    for cls in CLASSES:
        cls_df = feat_df[feat_df["class"] == cls]
        n_w = len(cls_df)
        sd = summary_data[cls]

        # Sensor availability buckets
        if n_w > 0:
            avail_counts = cls_df.apply(
                lambda r: sum(
                    1 for col in cov_cols.values()
                    if col in cls_df.columns and r.get(col, 0.0) > 0
                ),
                axis=1,
            )
        else:
            avail_counts = pd.Series([], dtype=int)

        def bucket(k: int) -> int:
            return int((avail_counts == k).sum()) if n_w > 0 else 0

        # Per-sensor window-level coverage stats
        per_sensor_stats = {}
        for sensor in SENSORS:
            col = cov_cols[sensor]
            if col in cls_df.columns and n_w > 0:
                vals = cls_df[col]
                per_sensor_stats[sensor] = {
                    "mean_coverage_pct": round(float(vals.mean()), 2),
                    "pct_windows_with_any_data": round(
                        100.0 * float((vals > 0).mean()), 2
                    ),
                }
            else:
                per_sensor_stats[sensor] = {
                    "mean_coverage_pct": np.nan,
                    "pct_windows_with_any_data": np.nan,
                }

        row_dict = {
            "class": cls,
            "class_name": CLASSES[cls],
            "n_files_processed": sd["n_files"],
            "n_file_errors": sd["errors"],
            "unique_wells": sd["n_wells"],
            "well_ids": "|".join(sd["wells"]),
            "total_windows": n_w,
            "windows_4of4_sensors": bucket(4),
            "windows_3of4_sensors": bucket(3),
            "windows_2of4_sensors": bucket(2),
            "windows_1of4_sensors": bucket(1),
            "windows_0of4_sensors": bucket(0),
        }
        for sensor in SENSORS:
            row_dict[f"{sensor}__mean_coverage_pct"] = per_sensor_stats[sensor][
                "mean_coverage_pct"
            ]
            row_dict[f"{sensor}__pct_windows_with_any_data"] = per_sensor_stats[
                sensor
            ]["pct_windows_with_any_data"]

        summary_rows.append(row_dict)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_OUT, index=False)
    print(f"Saved summary  → {SUMMARY_OUT}")

    # -------------------------------------------------------------------
    # Print concise summary to stdout
    # -------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PREPARATION SUMMARY")
    print("=" * 60)
    for _, r in summary_df.iterrows():
        print(f"\nClass {int(r['class'])} — {r['class_name']}")
        print(f"  Files processed : {int(r['n_files_processed'])}  (errors: {int(r['n_file_errors'])})")
        print(f"  Unique wells    : {int(r['unique_wells'])}  ({r['well_ids']})")
        print(f"  Total windows   : {int(r['total_windows'])}")
        print(f"  Sensor coverage (windows with data):")
        for s in SENSORS:
            cov = r[f"{s}__mean_coverage_pct"]
            any_d = r[f"{s}__pct_windows_with_any_data"]
            print(f"    {s:12s}  avg coverage={cov:.1f}%  windows_with_any={any_d:.1f}%")
        print(f"  Sensor availability buckets:")
        print(f"    4/4 sensors : {int(r['windows_4of4_sensors'])}")
        print(f"    3/4 sensors : {int(r['windows_3of4_sensors'])}")
        print(f"    2/4 sensors : {int(r['windows_2of4_sensors'])}")
        print(f"    1/4 sensors : {int(r['windows_1of4_sensors'])}")
        print(f"    0/4 sensors : {int(r['windows_0of4_sensors'])}  (dropped)")
    print("\n" + "=" * 60)
    total_cls0 = int(summary_df.loc[summary_df["class"] == 0, "total_windows"].iloc[0])
    total_cls4 = int(summary_df.loc[summary_df["class"] == 4, "total_windows"].iloc[0])
    print(f"Grand total windows : {total_cls0 + total_cls4}")
    print(f"Feature file        : {FEATURES_OUT}")
    print(f"Summary file        : {SUMMARY_OUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
