"""
inspect_3w.py
-------------
Inspects all Parquet files inside the four Petrobras 3W dataset archives
(classes 0, 4, 5, 6) without touching or modifying any raw data.

Outputs
-------
data/processed/3w_file_report.csv   – one row per Parquet file
data/processed/3w_class_summary.csv – one row per class (0, 4, 5, 6)

Usage
-----
    python src/inspect_3w.py
"""

from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_DIR = Path("data/raw/3W")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARCHIVE_PATTERN = "petrobras 3W main dataset-{cls}.zip"
CLASSES = [0, 4, 5, 6]

FILE_REPORT_PATH = OUT_DIR / "3w_file_report.csv"
CLASS_SUMMARY_PATH = OUT_DIR / "3w_class_summary.csv"

# Column that holds the class/event label inside a parquet file (if present)
LABEL_CANDIDATES = ["class", "label", "event_type", "fault_label", "state"]

# Column that holds the timestamp (index or column)
TS_CANDIDATES = ["timestamp", "time", "datetime", "date"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_well_id(filename: str) -> str:
    """
    Extract the well/source identifier from a filename.

    Expected pattern:  WELL-XXXXX_YYYYMMDDHHMMSS.parquet
    Returns the WELL-XXXXX part, or the stem if no match.
    """
    stem = Path(filename).stem          # e.g. WELL-00001_20170201060114
    match = re.match(r"^(WELL-\d+)", stem, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    # Fallback: everything before the first underscore
    parts = stem.split("_")
    return parts[0] if parts else stem


def _find_label_col(columns: list[str]) -> str | None:
    """Return the first column name that looks like a class label."""
    lower = {c.lower(): c for c in columns}
    for cand in LABEL_CANDIDATES:
        if cand in lower:
            return lower[cand]
    return None


def _find_ts_col(df: pd.DataFrame) -> str | None:
    """Return the timestamp column name, or None if the index is datetime."""
    if isinstance(df.index, pd.DatetimeIndex):
        return "__index__"
    lower = {c.lower(): c for c in df.columns}
    for cand in TS_CANDIDATES:
        if cand in lower:
            return lower[cand]
    return None


def _ts_range(df: pd.DataFrame, ts_col: str | None) -> tuple[str, str]:
    """Return (ts_start, ts_end) as ISO strings, or ('', '') if unavailable."""
    try:
        if ts_col == "__index__":
            series = df.index.to_series()
        elif ts_col and ts_col in df.columns:
            series = pd.to_datetime(df[ts_col], errors="coerce")
        else:
            return ("", "")
        series = series.dropna()
        if series.empty:
            return ("", "")
        return (str(series.min()), str(series.max()))
    except Exception:
        return ("", "")


def _missing_pct(df: pd.DataFrame) -> float:
    """Overall missing-value percentage across all cells."""
    total = df.size
    if total == 0:
        return 0.0
    return round(df.isna().sum().sum() / total * 100, 4)


# ---------------------------------------------------------------------------
# Core inspection
# ---------------------------------------------------------------------------

def inspect_archive(cls: int) -> list[dict]:
    """
    Open the zip archive for `cls`, read every .parquet file inside,
    and return a list of per-file metadata dicts.
    """
    archive_path = RAW_DIR / ARCHIVE_PATTERN.format(cls=cls)
    if not archive_path.exists():
        print(f"  [WARNING] Archive not found: {archive_path}")
        return []

    records: list[dict] = []

    with zipfile.ZipFile(archive_path, "r") as zf:
        parquet_files = [n for n in zf.namelist() if n.lower().endswith(".parquet")]
        print(f"  Class {cls}: {len(parquet_files)} parquet files in {archive_path.name}")

        for fname in parquet_files:
            try:
                raw_bytes = zf.read(fname)
                df = pd.read_parquet(io.BytesIO(raw_bytes))
            except Exception as exc:
                print(f"    [ERROR] Could not read {fname}: {exc}")
                records.append({
                    "class": cls,
                    "filename": fname,
                    "well_id": _extract_well_id(fname),
                    "n_rows": None,
                    "n_cols": None,
                    "columns": None,
                    "missing_pct": None,
                    "ts_start": None,
                    "ts_end": None,
                    "label_col": None,
                    "unique_labels": None,
                    "error": str(exc),
                })
                continue

            well_id = _extract_well_id(fname)
            n_rows, n_cols = df.shape
            columns = df.columns.tolist()

            label_col = _find_label_col(columns)
            if label_col:
                unique_labels = sorted(df[label_col].dropna().unique().tolist())
                unique_labels_str = "|".join(str(v) for v in unique_labels)
            else:
                unique_labels_str = ""

            ts_col = _find_ts_col(df)
            ts_start, ts_end = _ts_range(df, ts_col)

            missing = _missing_pct(df)

            records.append({
                "class": cls,
                "filename": fname,
                "well_id": well_id,
                "n_rows": n_rows,
                "n_cols": n_cols,
                "columns": "|".join(str(c) for c in columns),
                "missing_pct": missing,
                "ts_start": ts_start,
                "ts_end": ts_end,
                "label_col": label_col or "",
                "unique_labels": unique_labels_str,
                "error": "",
            })

    return records


# ---------------------------------------------------------------------------
# Summary builder
# ---------------------------------------------------------------------------

def build_class_summary(file_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-file report into one row per class."""
    summaries = []

    for cls in CLASSES:
        sub = file_df[file_df["class"] == cls].copy()
        if sub.empty:
            summaries.append({"class": cls})
            continue

        valid = sub[sub["n_rows"].notna()].copy()
        valid["n_rows"] = valid["n_rows"].astype(int)

        # Collect unique sensor/variable names across all files
        all_cols: set[str] = set()
        for col_str in valid["columns"].dropna():
            all_cols.update(col_str.split("|"))

        # Unique wells
        unique_wells = valid["well_id"].nunique()

        # Missing-data stats
        miss_mean = round(valid["missing_pct"].mean(), 4) if not valid.empty else None
        miss_min = round(valid["missing_pct"].min(), 4) if not valid.empty else None
        miss_max = round(valid["missing_pct"].max(), 4) if not valid.empty else None

        summaries.append({
            "class": cls,
            "total_files": len(sub),
            "files_ok": len(valid),
            "files_error": len(sub) - len(valid),
            "total_rows": int(valid["n_rows"].sum()),
            "unique_wells": unique_wells,
            "sensor_columns": "|".join(sorted(all_cols)),
            "missing_pct_mean": miss_mean,
            "missing_pct_min": miss_min,
            "missing_pct_max": miss_max,
            "rows_min": int(valid["n_rows"].min()),
            "rows_max": int(valid["n_rows"].max()),
            "rows_median": float(valid["n_rows"].median()),
        })

    return pd.DataFrame(summaries)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== 3W Dataset Inspector ===\n")

    all_records: list[dict] = []
    for cls in CLASSES:
        all_records.extend(inspect_archive(cls))

    if not all_records:
        print("No records collected — check that archives exist in", RAW_DIR)
        return

    file_df = pd.DataFrame(all_records)
    file_df.to_csv(FILE_REPORT_PATH, index=False)
    print(f"\nFile report saved → {FILE_REPORT_PATH}  ({len(file_df)} rows)")

    summary_df = build_class_summary(file_df)
    summary_df.to_csv(CLASS_SUMMARY_PATH, index=False)
    print(f"Class summary saved → {CLASS_SUMMARY_PATH}  ({len(summary_df)} rows)")

    # Quick console preview
    print("\n--- Class Summary ---")
    with pd.option_context("display.width", 120, "display.max_columns", 20):
        print(summary_df.drop(columns=["sensor_columns"], errors="ignore").to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
