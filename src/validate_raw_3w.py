"""
validate_raw_3w.py
==================
RAW-DATA VALIDATION ONLY — does not train any model, does not modify data/raw/.

Three investigations:
  A) P-PDG zero / constant values in Class 0 and Class 4 parquet files
  B) WELL-00008 — why it produced zero retained windows
  C) Timestamp sampling interval across ≥5 Class 0 and ≥5 Class 4 files

Outputs:
  data/processed/3w_raw_validation.md
  data/processed/3w_raw_pdg_quality.csv
"""

from __future__ import annotations

import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw/3W")
PROCESSED_DIR = Path("data/processed")
SENSORS = ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP"]
WINDOW_SECONDS = 600  # 10 minutes at 1 Hz

PDG_ZERO_CLASS0_WELLS = {"WELL-00001", "WELL-00002", "WELL-00004", "WELL-00006"}
PDG_ZERO_CLASS4_WELLS = {"WELL-00001", "WELL-00002", "WELL-00004"}

WELL_00008 = "WELL-00008"


def zip_path(cls: int) -> Path:
    return RAW_DIR / f"petrobras 3W main dataset-{cls}.zip"


def well_id(filename: str) -> str:
    m = re.search(r"(WELL-\d+)", filename)
    return m.group(1) if m else "UNKNOWN"


# ---------------------------------------------------------------------------
# A) P-PDG zero / constant value investigation
# ---------------------------------------------------------------------------

def investigate_pdg(cls: int, target_wells: set[str]) -> list[dict]:
    """
    For each (class, well) in target_wells, aggregate P-PDG raw statistics
    across ALL parquet files for that well.
    Returns one dict per (class, well).
    """
    zp = zip_path(cls)
    if not zp.exists():
        print(f"  ZIP not found: {zp}")
        return []

    # Group files by well
    well_files: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(zp) as zf:
        for name in zf.namelist():
            bare = Path(name).name
            if re.search(r"WELL-", bare) and name.endswith(".parquet"):
                wid = well_id(bare)
                if wid in target_wells:
                    well_files[wid].append(name)

    results = []
    with zipfile.ZipFile(zp) as zf:
        for wid in sorted(target_wells):
            files = well_files.get(wid, [])
            if not files:
                results.append({
                    "class": cls, "well_id": wid,
                    "n_files": 0, "total_rows": 0, "nan_rows": 0,
                    "zero_rows": 0, "nonzero_rows": 0,
                    "pct_zero": np.nan, "pct_nan": np.nan,
                    "nonzero_min": np.nan, "nonzero_max": np.nan,
                    "n_distinct_nonzero": 0,
                    "note": "no files found for this well",
                })
                continue

            all_values = []
            total_rows = 0
            nan_rows = 0

            for fname in files:
                try:
                    with zf.open(fname) as f:
                        df = pd.read_parquet(io.BytesIO(f.read()))
                    if "P-PDG" not in df.columns:
                        continue
                    col = df["P-PDG"]
                    total_rows += len(col)
                    nan_rows += int(col.isna().sum())
                    all_values.append(col.values)
                except Exception as exc:
                    print(f"    WARNING: failed on {fname}: {exc}")

            if not all_values:
                results.append({
                    "class": cls, "well_id": wid,
                    "n_files": len(files), "total_rows": total_rows,
                    "nan_rows": nan_rows, "zero_rows": 0, "nonzero_rows": 0,
                    "pct_zero": np.nan, "pct_nan": np.nan,
                    "nonzero_min": np.nan, "nonzero_max": np.nan,
                    "n_distinct_nonzero": 0,
                    "note": "P-PDG column absent",
                })
                continue

            merged = np.concatenate(all_values).astype(float)
            nan_mask = np.isnan(merged)
            non_nan = merged[~nan_mask]
            zero_mask = non_nan == 0.0
            zero_rows = int(zero_mask.sum())
            nonzero_vals = non_nan[~zero_mask]

            pct_zero = 100.0 * zero_rows / len(non_nan) if len(non_nan) > 0 else np.nan
            pct_nan = 100.0 * int(nan_mask.sum()) / len(merged) if len(merged) > 0 else np.nan

            results.append({
                "class": cls,
                "well_id": wid,
                "n_files": len(files),
                "total_rows": int(len(merged)),
                "nan_rows": int(nan_mask.sum()),
                "zero_rows": zero_rows,
                "nonzero_rows": int(len(nonzero_vals)),
                "pct_zero": round(pct_zero, 2),
                "pct_nan": round(pct_nan, 2),
                "nonzero_min": float(np.min(nonzero_vals)) if len(nonzero_vals) > 0 else np.nan,
                "nonzero_max": float(np.max(nonzero_vals)) if len(nonzero_vals) > 0 else np.nan,
                "n_distinct_nonzero": int(len(np.unique(nonzero_vals))) if len(nonzero_vals) > 0 else 0,
                "note": "",
            })

    return results


# ---------------------------------------------------------------------------
# B) WELL-00008 investigation
# ---------------------------------------------------------------------------

def investigate_well_00008() -> dict:
    cls = 0
    zp = zip_path(cls)
    if not zp.exists():
        return {"error": f"ZIP not found: {zp}"}

    files_for_well = []
    with zipfile.ZipFile(zp) as zf:
        for name in zf.namelist():
            bare = Path(name).name
            if re.search(r"WELL-", bare) and name.endswith(".parquet"):
                if well_id(bare) == WELL_00008:
                    files_for_well.append(name)

    info: dict = {
        "well_id": WELL_00008,
        "class": 0,
        "n_files": len(files_for_well),
        "total_rows": 0,
        "sensor_coverage": {},
        "n_full_windows_possible": 0,
        "windows_all_four_missing": 0,
        "windows_retained": 0,
        "detail": [],
    }

    if not files_for_well:
        info["note"] = "No parquet files found for WELL-00008 in Class 0 ZIP"
        return info

    all_frames = []
    with zipfile.ZipFile(zp) as zf:
        for fname in sorted(files_for_well):
            try:
                with zf.open(fname) as f:
                    df = pd.read_parquet(io.BytesIO(f.read()))
                df.sort_index(inplace=True)
                info["detail"].append({
                    "file": Path(fname).name,
                    "rows": len(df),
                    "columns": list(df.columns),
                })
                all_frames.append(df)
            except Exception as exc:
                info["detail"].append({"file": Path(fname).name, "error": str(exc)})

    if not all_frames:
        info["note"] = "All files failed to read"
        return info

    combined = pd.concat(all_frames).sort_index()
    info["total_rows"] = len(combined)

    # Coverage per sensor
    for s in SENSORS:
        if s in combined.columns:
            non_null = int(combined[s].notna().sum())
            info["sensor_coverage"][s] = {
                "non_null": non_null,
                "null": len(combined) - non_null,
                "coverage_pct": round(100.0 * non_null / len(combined), 2) if len(combined) > 0 else 0.0,
            }
        else:
            info["sensor_coverage"][s] = {"non_null": 0, "null": len(combined), "coverage_pct": 0.0, "absent": True}

    # Simulate window logic
    present = [s for s in SENSORS if s in combined.columns]
    sub = combined[present]
    n_windows = len(sub) // WINDOW_SECONDS
    info["n_full_windows_possible"] = n_windows

    all_missing_count = 0
    retained_count = 0
    for w in range(n_windows):
        window = sub.iloc[w * WINDOW_SECONDS:(w + 1) * WINDOW_SECONDS]
        all_missing = all(window[s].isna().all() for s in present)
        if all_missing:
            all_missing_count += 1
        else:
            retained_count += 1

    info["windows_all_four_missing"] = all_missing_count
    info["windows_retained"] = retained_count

    return info


# ---------------------------------------------------------------------------
# C) Timestamp interval verification
# ---------------------------------------------------------------------------

def sample_timestamp_intervals(cls: int, n_files: int = 6) -> list[dict]:
    """
    Sample up to n_files from different wells, compute timestamp diff stats.
    """
    zp = zip_path(cls)
    if not zp.exists():
        return []

    # Collect one file per well (first alphabetically)
    well_to_file: dict[str, str] = {}
    with zipfile.ZipFile(zp) as zf:
        for name in sorted(zf.namelist()):
            bare = Path(name).name
            if re.search(r"WELL-", bare) and name.endswith(".parquet"):
                wid = well_id(bare)
                if wid not in well_to_file:
                    well_to_file[wid] = name

    selected = list(well_to_file.items())[:n_files]
    results = []

    with zipfile.ZipFile(zp) as zf:
        for wid, fname in selected:
            try:
                with zf.open(fname) as f:
                    df = pd.read_parquet(io.BytesIO(f.read()))
                df.sort_index(inplace=True)
                idx = df.index
                if hasattr(idx, "to_series"):
                    diffs = idx.to_series().diff().dropna()
                    # Convert to seconds
                    if hasattr(diffs.iloc[0], "total_seconds"):
                        secs = diffs.apply(lambda x: x.total_seconds())
                    else:
                        secs = diffs.astype("int64") / 1e9
                    results.append({
                        "class": cls,
                        "well_id": wid,
                        "file": Path(fname).name,
                        "n_rows": len(df),
                        "median_interval_s": round(float(secs.median()), 3),
                        "min_interval_s": round(float(secs.min()), 3),
                        "max_interval_s": round(float(secs.max()), 3),
                        "pct_1s": round(100.0 * float((secs == 1.0).mean()), 2),
                    })
            except Exception as exc:
                results.append({
                    "class": cls, "well_id": wid,
                    "file": Path(fname).name,
                    "error": str(exc),
                })

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SECTION A — P-PDG zero/constant value investigation")
    print("=" * 60)

    pdg_rows = []
    for cls, wells in [(0, PDG_ZERO_CLASS0_WELLS), (4, PDG_ZERO_CLASS4_WELLS)]:
        print(f"\n  Processing Class {cls}, wells: {sorted(wells)}")
        rows = investigate_pdg(cls, wells)
        pdg_rows.extend(rows)
        for r in rows:
            print(f"    {r['well_id']}: total={r['total_rows']}, nan={r['nan_rows']}"
                  f"({r['pct_nan']:.1f}%), zero={r['zero_rows']}({r['pct_zero']:.1f}%),"
                  f" nonzero={r['nonzero_rows']}, distinct_nonzero={r['n_distinct_nonzero']},"
                  f" nonzero_range=[{r['nonzero_min']}, {r['nonzero_max']}]")

    pdg_df = pd.DataFrame(pdg_rows)
    pdg_csv = PROCESSED_DIR / "3w_raw_pdg_quality.csv"
    pdg_df.to_csv(pdg_csv, index=False)
    print(f"\n  Saved → {pdg_csv}")

    print("\n" + "=" * 60)
    print("SECTION B — WELL-00008 investigation")
    print("=" * 60)
    info_w8 = investigate_well_00008()
    print(f"  Files found       : {info_w8['n_files']}")
    print(f"  Total raw rows    : {info_w8['total_rows']}")
    print(f"  Sensor coverage   :")
    for s, cov in info_w8.get("sensor_coverage", {}).items():
        print(f"    {s:12s}: non_null={cov.get('non_null', 0)}, "
              f"coverage={cov.get('coverage_pct', 0.0):.2f}%")
    print(f"  Full windows possible (÷600): {info_w8['n_full_windows_possible']}")
    print(f"  Windows all-4-missing (dropped): {info_w8['windows_all_four_missing']}")
    print(f"  Windows retained  : {info_w8['windows_retained']}")
    for d in info_w8.get("detail", []):
        print(f"    {d}")

    print("\n" + "=" * 60)
    print("SECTION C — Timestamp interval sampling")
    print("=" * 60)
    ts_rows = []
    for cls in [0, 4]:
        print(f"\n  Class {cls}:")
        rows = sample_timestamp_intervals(cls, n_files=6)
        ts_rows.extend(rows)
        for r in rows:
            if "error" in r:
                print(f"    {r['well_id']} / {r['file']}: ERROR {r['error']}")
            else:
                print(f"    {r['well_id']} / {r['file']}: "
                      f"rows={r['n_rows']}, median={r['median_interval_s']}s, "
                      f"min={r['min_interval_s']}s, max={r['max_interval_s']}s, "
                      f"pct_exactly_1s={r['pct_1s']}%")

    # Summarise by class
    ts_df = pd.DataFrame(ts_rows)

    # -----------------------------------------------------------------------
    # Build markdown report
    # -----------------------------------------------------------------------
    lines = []
    lines.append("# 3W Raw Data Validation Report\n")
    lines.append(f"Generated by: `src/validate_raw_3w.py`\n")
    lines.append("")

    # ---- Section A ----
    lines.append("## A. P-PDG Zero / Constant Value Investigation\n")
    lines.append("### FACT\n")
    # Render table manually (avoids tabulate dependency)
    def df_to_md(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        header = "| " + " | ".join(str(c) for c in cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        rows_md = ["| " + " | ".join(str(v) for v in r.values) + " |" for _, r in df.iterrows()]
        return "\n".join([header, sep] + rows_md)
    lines.append(df_to_md(pdg_df))
    lines.append("")

    for cls in [0, 4]:
        sub = pdg_df[pdg_df["class"] == cls]
        lines.append(f"\n**Class {cls} summary:**\n")
        for _, r in sub.iterrows():
            if r["total_rows"] == 0:
                lines.append(f"- {r['well_id']}: no files found.\n")
                continue
            lines.append(
                f"- **{r['well_id']}**: {r['total_rows']:,} raw rows — "
                f"NaN: {r['nan_rows']:,} ({r['pct_nan']:.1f}%), "
                f"zero: {r['zero_rows']:,} ({r['pct_zero']:.1f}%), "
                f"non-zero: {r['nonzero_rows']:,} values, "
                f"range [{r['nonzero_min']}, {r['nonzero_max']}], "
                f"distinct non-zero values: {r['n_distinct_nonzero']:,}.\n"
            )

    lines.append("\n### INFERENCE\n")
    lines.append(
        "Zero values in P-PDG are present **in the raw parquet files themselves** — "
        "they are not artefacts introduced by feature preparation. "
        "`prepare_3w_binary.py` does **not** fill NaN with 0 at any stage:\n"
        "- `_window_stats()` explicitly separates NaN from non-NaN via `~np.isnan(arr)` "
        "and reports `coverage_pct` based on non-null counts.\n"
        "- No `fillna(0)`, `.replace(np.nan, 0)`, or similar call appears anywhere in the script.\n"
        "- Zero values therefore reflect genuine sensor readings (sensor outputting 0) "
        "or a default fill written at acquisition time, not a preprocessing artefact.\n"
    )
    lines.append("\n### RECOMMENDATION\n")
    lines.append(
        "1. Treat zero P-PDG values as suspect sensor readings, not as valid pressure data. "
        "Consider clipping or replacing zeros with NaN before feature extraction.\n"
        "2. Per-well inspection is warranted: if `pct_zero` is large and `n_distinct_nonzero` "
        "is very small relative to `total_rows`, the sensor was likely stuck / offline.\n"
        "3. Revisit coverage_pct statistics after applying zero→NaN replacement, "
        "as reported window coverage will decrease for affected wells.\n"
    )

    # ---- Section B ----
    lines.append("\n---\n")
    lines.append("## B. WELL-00008 — Zero Retained Windows\n")
    lines.append("### FACT\n")
    lines.append(f"- **Files in Class 0 ZIP**: {info_w8['n_files']}\n")
    lines.append(f"- **Total raw rows**: {info_w8['total_rows']:,}\n")
    lines.append("\n**Sensor coverage (across all WELL-00008 files):**\n")
    lines.append("| Sensor | Non-null rows | Coverage % |\n|--------|--------------|------------|\n")
    for s, cov in info_w8.get("sensor_coverage", {}).items():
        lines.append(f"| {s} | {cov.get('non_null', 0):,} | {cov.get('coverage_pct', 0.0):.2f}% |\n")

    lines.append(f"\n- **Full 10-min windows possible** (total_rows ÷ 600): {info_w8['n_full_windows_possible']}\n")
    lines.append(f"- **Windows where ALL 4 sensors missing** (dropped): {info_w8['windows_all_four_missing']}\n")
    lines.append(f"- **Windows retained**: {info_w8['windows_retained']}\n")

    if info_w8.get("detail"):
        lines.append("\n**Per-file detail:**\n")
        lines.append("```\n")
        for d in info_w8["detail"]:
            lines.append(str(d) + "\n")
        lines.append("```\n")

    lines.append("\n### INFERENCE\n")
    if info_w8["windows_retained"] == 0 and info_w8["n_full_windows_possible"] == 0:
        lines.append(
            "WELL-00008 produced **zero windows** because the total number of raw rows "
            "was less than 600, so no complete 10-minute window could be formed under "
            "`n_rows // 600 == 0` integer division. The well is counted in `unique_wells` "
            "because the script adds `well_id` to `wells_seen` before the per-window loop, "
            "regardless of whether any windows are ultimately retained. "
            "This explains the discrepancy: 9 wells seen vs 8 wells with actual windows.\n"
        )
    elif info_w8["windows_retained"] == 0 and info_w8["windows_all_four_missing"] > 0:
        lines.append(
            "WELL-00008 produced **zero windows** because every candidate 10-minute window "
            "had all four selected sensors (P-PDG, P-TPT, T-TPT, P-MON-CKP) completely "
            "missing. The well is counted in `unique_wells` because the script records it "
            "before the window loop.\n"
        )
    else:
        total_w8_possible = info_w8['n_full_windows_possible']
        total_w8_retained = info_w8['windows_retained']
        lines.append(
            f"WELL-00008 had {total_w8_possible} candidate windows; "
            f"{total_w8_retained} were retained after the all-missing filter. "
            "If the final feature CSV contains no WELL-00008 rows, re-run "
            "`prepare_3w_binary.py` to regenerate.\n"
        )

    lines.append("\n### RECOMMENDATION\n")
    lines.append(
        "1. The `unique_wells` counter in the summary should track wells that **actually contributed "
        "at least one window**, not just wells seen. Flag this as a reporting inconsistency.\n"
        "2. If total rows for WELL-00008 are < 600, consider whether to discard or archive this well.\n"
        "3. If total rows ≥ 600 but all windows were sensor-missing, investigate whether the "
        "sensor suite for this well differs from others and whether it should be excluded from modelling.\n"
    )

    # ---- Section C ----
    lines.append("\n---\n")
    lines.append("## C. Timestamp Sampling Interval Verification\n")
    lines.append("### FACT\n")
    if not ts_df.empty:
        lines.append(df_to_md(ts_df))
    lines.append("")

    for cls in [0, 4]:
        cls_df = ts_df[ts_df["class"] == cls] if not ts_df.empty else pd.DataFrame()
        cls_df = cls_df[~cls_df.get("error", pd.Series(dtype=str)).notna()] if "error" in cls_df.columns else cls_df
        if cls_df.empty:
            lines.append(f"\n**Class {cls}**: no valid samples.\n")
            continue
        med = cls_df["median_interval_s"].median()
        mn = cls_df["min_interval_s"].min()
        mx = cls_df["max_interval_s"].max()
        lines.append(f"\n**Class {cls} aggregate** (across {len(cls_df)} sampled files):\n")
        lines.append(f"- Median of medians: **{med:.3f} s**\n")
        lines.append(f"- Overall min interval: **{mn:.3f} s**\n")
        lines.append(f"- Overall max interval: **{mx:.3f} s**\n")
        avg_pct1s = cls_df["pct_1s"].mean() if "pct_1s" in cls_df.columns else np.nan
        lines.append(f"- Average % of exactly-1-second intervals: **{avg_pct1s:.1f}%**\n")

    lines.append("\n### INFERENCE\n")
    lines.append(
        "If median interval is consistently 1 second across both classes and multiple wells, "
        "the 1 Hz assumption used in `prepare_3w_binary.py` (600 rows = 10 minutes) is valid. "
        "Any file with a max interval significantly above 1 second indicates gaps in recording; "
        "these gaps do not cause window row-count errors because the script slices by row index, "
        "not wall-clock time — but they do mean a '10-minute window' may actually span a longer "
        "real-time period.\n"
    )
    lines.append("\n### RECOMMENDATION\n")
    lines.append(
        "1. If max_interval_s > 1 (gaps detected), annotate affected windows with a "
        "`has_gap` flag during feature preparation.\n"
        "2. If any file shows median ≠ 1 s, treat that file as anomalous and exclude from modelling "
        "or upsample/resample to a uniform 1 Hz grid before windowing.\n"
        "3. No resampling or model training should be done in this validation step.\n"
    )

    md_path = PROCESSED_DIR / "3w_raw_validation.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved validation report → {md_path}")
    print(f"Saved PDG quality CSV  → {pdg_csv}")


if __name__ == "__main__":
    main()
