"""
Compute exact per-column null coverage statistics from 3W parquet archives.

Outputs:
  data/processed/3w_sensor_coverage.csv   — per-column, per-class, per-source coverage table
  data/processed/3w_sensor_assessment.md  — written by the calling script after results are known

Source-type encoding (from 3W filename convention):
  WELL-XXXXX_*.parquet  -> REAL
  SIMULATED_*.parquet   -> SIMULATED
  DRAWN_*.parquet       -> DRAWN

Usage (from workspace root):
  .venv/Scripts/python src/compute_sensor_coverage.py
"""

import io
import os
import re
import sys
import zipfile
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
WORKSPACE = Path(__file__).resolve().parent.parent
RAW_3W    = WORKSPACE / "data" / "raw" / "3W"
PROCESSED = WORKSPACE / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

CLASSES = [0, 4, 5, 6]

ZIP_PATTERN = re.compile(r"petrobras 3W main dataset-(\d+)\.zip")

SENSOR_COLS = [
    "ABER-CKGL", "ABER-CKP",
    "ESTADO-DHSV", "ESTADO-M1", "ESTADO-M2", "ESTADO-PXO",
    "ESTADO-SDV-GL", "ESTADO-SDV-P", "ESTADO-W1", "ESTADO-W2", "ESTADO-XO",
    "P-ANULAR", "P-JUS-BS", "P-JUS-CKGL", "P-JUS-CKP",
    "P-MON-CKGL", "P-MON-CKP", "P-MON-SDV-P",
    "P-PDG", "P-TPT", "PT-P", "QBS", "QGL",
    "T-JUS-CKP", "T-MON-CKP", "T-PDG", "T-TPT",
]

CANDIDATE_COLS = [
    "P-PDG", "T-PDG", "P-TPT", "T-TPT",
    "P-MON-CKP", "P-JUS-CKP", "T-JUS-CKP", "ABER-CKP",
]

ESTADO_COLS = [c for c in SENSOR_COLS if c.startswith("ESTADO-")]


def source_type(filename: str) -> str:
    if filename.startswith("WELL-"):
        return "REAL"
    if filename.startswith("SIMULATED"):
        return "SIMULATED"
    if filename.startswith("DRAWN"):
        return "DRAWN"
    return "UNKNOWN"


def read_parquet_from_zip(zf: zipfile.ZipFile, inner_path: str) -> pd.DataFrame:
    with zf.open(inner_path) as f:
        buf = io.BytesIO(f.read())
    return pd.read_parquet(buf)


# ---------------------------------------------------------------------------
# Accumulator structure
# Key: (class_id, source, column) -> dict with total_rows, non_null_rows
# Also track file counts per (class_id, source)
# ---------------------------------------------------------------------------

# per-cell counts: (class_id, source, column) -> [total_rows, non_null_rows]
cell_counts: dict[tuple, list[int, int]] = defaultdict(lambda: [0, 0])

# file counts: (class_id, source) -> int
file_counts: dict[tuple, int] = defaultdict(int)

# per-file missing pct (all cols): list of dicts for verification
file_records: list[dict] = []

print("Scanning zip files...")

for zip_path in sorted(RAW_3W.glob("*.zip")):
    m = ZIP_PATTERN.match(zip_path.name)
    if not m:
        print(f"  Skipping unrecognised zip: {zip_path.name}")
        continue
    class_id = int(m.group(1))
    if class_id not in CLASSES:
        print(f"  Skipping class {class_id} (not in scope)")
        continue

    print(f"\nProcessing class {class_id}: {zip_path.name}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = [e for e in zf.namelist() if e.endswith(".parquet")]
        print(f"  Found {len(entries)} parquet files")

        for idx, inner_path in enumerate(entries):
            fname = Path(inner_path).name
            src = source_type(fname)
            key_base = (class_id, src)
            file_counts[key_base] += 1

            try:
                df = read_parquet_from_zip(zf, inner_path)
            except Exception as exc:
                print(f"  ERROR reading {inner_path}: {exc}")
                continue

            n_rows = len(df)

            # accumulate per-column non-null counts
            for col in SENSOR_COLS:
                key = (class_id, src, col)
                if col in df.columns:
                    non_null = int(df[col].notna().sum())
                else:
                    non_null = 0
                cell_counts[key][0] += n_rows
                cell_counts[key][1] += non_null

            if idx % 50 == 0 and idx > 0:
                print(f"    ... {idx}/{len(entries)} files processed")

    print(f"  Done class {class_id}.")

print("\nAll zip files processed. Building coverage table...")

# ---------------------------------------------------------------------------
# Build the flat coverage DataFrame
# ---------------------------------------------------------------------------
rows = []

for class_id in CLASSES:
    sources_in_class = set(src for (c, src) in file_counts if c == class_id)

    for col in SENSOR_COLS:
        # overall (across all sources in this class)
        total_all = sum(
            cell_counts[(class_id, src, col)][0]
            for src in sources_in_class
        )
        nonnull_all = sum(
            cell_counts[(class_id, src, col)][1]
            for src in sources_in_class
        )
        overall_cov = (nonnull_all / total_all * 100.0) if total_all > 0 else 0.0

        for src in ["REAL", "SIMULATED", "DRAWN"]:
            total_src = cell_counts[(class_id, src, col)][0]
            nonnull_src = cell_counts[(class_id, src, col)][1]
            files_src = file_counts.get((class_id, src), 0)
            cov_src = (nonnull_src / total_src * 100.0) if total_src > 0 else np.nan

            rows.append({
                "class": class_id,
                "column": col,
                "source": src,
                "files": files_src,
                "total_rows": total_src,
                "non_null_rows": nonnull_src,
                "coverage_pct": round(cov_src, 2) if not np.isnan(cov_src) else None,
                "coverage_pct_overall_class": round(overall_cov, 2),
                "is_candidate": col in CANDIDATE_COLS,
                "is_estado": col.startswith("ESTADO-"),
            })

coverage_df = pd.DataFrame(rows)
out_csv = PROCESSED / "3w_sensor_coverage.csv"
coverage_df.to_csv(out_csv, index=False)
print(f"Saved: {out_csv}  ({len(coverage_df)} rows)")

# ---------------------------------------------------------------------------
# Print summary to stdout for verification
# ---------------------------------------------------------------------------
print("\n=== FILE COUNTS BY CLASS AND SOURCE ===")
for (cls, src), cnt in sorted(file_counts.items()):
    print(f"  Class {cls}, {src}: {cnt} files")

print("\n=== OVERALL COVERAGE BY CLASS (all sources combined) ===")
overall = (
    coverage_df
    .groupby(["class", "column"])
    .apply(lambda g: pd.Series({
        "total_rows": g.groupby("source").apply(
            lambda s: s["total_rows"].iloc[0]
        ).sum(),
        "non_null_rows": g.groupby("source").apply(
            lambda s: s["non_null_rows"].iloc[0]
        ).sum(),
    }), include_groups=False)
    .reset_index()
)
overall["coverage_pct"] = (overall["non_null_rows"] / overall["total_rows"] * 100).round(2)

for cls in CLASSES:
    sub = overall[overall["class"] == cls].sort_values("coverage_pct", ascending=False)
    print(f"\n  Class {cls}:")
    for _, r in sub.iterrows():
        bar = "#" * int(r["coverage_pct"] / 5)
        print(f"    {r['column']:<20} {r['coverage_pct']:6.1f}%  {bar}")

print("\n=== CANDIDATE COLUMN COVERAGE (REAL only) ===")
real_cov = coverage_df[(coverage_df["source"] == "REAL") & (coverage_df["is_candidate"])]
pivot = real_cov.pivot_table(
    index="column",
    columns="class",
    values="coverage_pct",
    aggfunc="first"
)
print(pivot.to_string())

print("\n=== ESTADO / ABER-CKP COVERAGE (REAL, Class 0 and 4) ===")
mask = (
    (coverage_df["source"] == "REAL")
    & (coverage_df["class"].isin([0, 4]))
    & (coverage_df["is_estado"] | (coverage_df["column"] == "ABER-CKP"))
)
sub = coverage_df[mask][["class", "column", "coverage_pct"]].sort_values(
    ["class", "coverage_pct"], ascending=[True, False]
)
print(sub.to_string(index=False))

print("\nDone. Run generate_assessment.py next to produce the markdown report.")
