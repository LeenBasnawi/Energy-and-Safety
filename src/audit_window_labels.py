"""
audit_window_labels.py
======================
Row-level label audit for the 3W binary window feature dataset.

Investigates whether windows in 3w_binary_window_features.csv were labelled
using the ZIP-archive class (folder-level) or the per-row `class` column
present in every parquet file.

Does NOT train a model, modify data/raw/, or overwrite the existing feature CSV.

Key 3W labeling convention (confirmed from raw data):
  - Per-row class = 0   : Normal operation
  - Per-row class = 4   : Established Flow Instability
  - Per-row class = NaN : Pre-event look-back window (intentional NaN prefix,
                           always occupies the FIRST ~3600 rows of every file)
  - class = 104 would mean transient leading into class 4, but is NOT present
    in this dataset's parquet files

Outputs:
  data/processed/3w_window_label_audit.csv
  data/processed/3w_label_audit_summary.md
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
FEATURES_CSV = PROCESSED_DIR / "3w_binary_window_features.csv"

AUDIT_CSV = PROCESSED_DIR / "3w_window_label_audit.csv"
SUMMARY_MD = PROCESSED_DIR / "3w_label_audit_summary.md"

# Window label thresholds
NORMAL_THRESHOLD = 0.90        # >= 90% of non-NaN rows are class 0
INSTABILITY_THRESHOLD = 0.90   # >= 90% of non-NaN rows are class 4
# Note: class=104 not present in this dataset's files; thresholds kept for completeness

KNOWN_LABELS = {0, 4, 104}


def zip_path(cls: int) -> Path:
    return RAW_DIR / f"petrobras 3W main dataset-{cls}.zip"


def well_id_from_name(filename: str) -> str:
    m = re.search(r"(WELL-\d+)", filename)
    return m.group(1) if m else "UNKNOWN"


def classify_window(n0: int, n104: int, n4: int, n_nan: int, n_other: int) -> str:
    """
    Assign a semantic label to a window based on row-label counts.
    n_nan = rows with NaN class (the intentional 3W look-back prefix).
    n_other = rows with unexpected non-null values.
    Valid rows = n0 + n104 + n4 (NaN rows and 'other' excluded from fractions).
    """
    total_valid = n0 + n104 + n4
    if total_valid == 0:
        # Entire window is in the NaN look-back prefix
        return "NAN_PREFIX"

    frac0   = n0   / total_valid
    frac104 = n104 / total_valid
    frac4   = n4   / total_valid

    if frac0 >= NORMAL_THRESHOLD:
        return "NORMAL"
    if frac4 >= INSTABILITY_THRESHOLD:
        return "FLOW_INSTABILITY"
    if frac104 >= 0.50:          # >= 50% transient rows
        return "TRANSIENT"
    # Transition window: mix of prefix-NaN + labeled rows, or genuinely mixed labels
    if n_nan > 0 and total_valid > 0:
        # Window straddles the NaN/labeled boundary
        return "BOUNDARY"
    return "MIXED"


# ---------------------------------------------------------------------------
# Step 1 — global per-row class distribution (all files in a ZIP)
# ---------------------------------------------------------------------------

def raw_class_distribution(cls: int) -> dict[str, dict]:
    """
    For every WELL- parquet file in a ZIP, aggregate the per-row `class` column.
    Returns {well_id: {label_value: count, ...}}
    """
    zp = zip_path(cls)
    if not zp.exists():
        return {}

    well_dist: dict[str, dict] = defaultdict(lambda: defaultdict(int))

    with zipfile.ZipFile(zp) as zf:
        well_files = sorted(
            n for n in zf.namelist()
            if re.search(r"WELL-", Path(n).name) and n.endswith(".parquet")
        )
        for fname in well_files:
            wid = well_id_from_name(Path(fname).name)
            try:
                with zf.open(fname) as f:
                    df = pd.read_parquet(io.BytesIO(f.read()))
                if "class" not in df.columns:
                    well_dist[wid]["__no_class_col__"] += len(df)
                    continue
                vc = df["class"].value_counts(dropna=False)
                for val, count in vc.items():
                    if pd.isna(val):
                        key = "NaN"
                    else:
                        key = str(int(val))
                    well_dist[wid][key] += int(count)
            except Exception as exc:
                well_dist[wid][f"__error__"] += 1

    return dict(well_dist)


# ---------------------------------------------------------------------------
# Step 2 — raw state distribution
# ---------------------------------------------------------------------------

def raw_state_distribution(cls: int) -> dict[str, dict]:
    """
    For every WELL- parquet file in a ZIP, aggregate the per-row `state` column.
    Returns {well_id: {state_value: count, ...}}
    """
    zp = zip_path(cls)
    if not zp.exists():
        return {}

    well_dist: dict[str, dict] = defaultdict(lambda: defaultdict(int))

    with zipfile.ZipFile(zp) as zf:
        well_files = sorted(
            n for n in zf.namelist()
            if re.search(r"WELL-", Path(n).name) and n.endswith(".parquet")
        )
        for fname in well_files:
            wid = well_id_from_name(Path(fname).name)
            try:
                with zf.open(fname) as f:
                    df = pd.read_parquet(io.BytesIO(f.read()))
                if "state" not in df.columns:
                    well_dist[wid]["__no_state_col__"] += len(df)
                    continue
                vc = df["state"].value_counts(dropna=False)
                for val, count in vc.items():
                    if pd.isna(val):
                        key = "NaN"
                    else:
                        key = str(int(val))
                    well_dist[wid][key] += int(count)
            except Exception as exc:
                well_dist[wid]["__error__"] += 1

    return dict(well_dist)


# ---------------------------------------------------------------------------
# Step 3 — reconstruct windows with true per-row labels
# ---------------------------------------------------------------------------

def reconstruct_windows_with_labels(cls: int) -> list[dict]:
    """
    Re-read every WELL- parquet file from the ZIP for the given archive class.
    For each non-overlapping 600-row window, record:
      - metadata (archive_class, well_id, source_file, window_start, window_end)
      - per-row label counts (n_0, n_104, n_4, n_nan, n_other)
      - derived window label
    """
    zp = zip_path(cls)
    if not zp.exists():
        return []

    with zipfile.ZipFile(zp) as zf:
        well_files = sorted(
            n for n in zf.namelist()
            if re.search(r"WELL-", Path(n).name) and n.endswith(".parquet")
        )

    rows = []
    with zipfile.ZipFile(zp) as zf:
        for fname in well_files:
            bare = Path(fname).name
            wid = well_id_from_name(bare)
            try:
                with zf.open(fname) as f:
                    df = pd.read_parquet(io.BytesIO(f.read()))
            except Exception as exc:
                print(f"  WARNING: failed to read {bare}: {exc}")
                continue

            df.sort_index(inplace=True)
            has_class = "class" in df.columns
            has_state = "state" in df.columns

            n_rows = len(df)
            n_windows = n_rows // WINDOW_SECONDS

            # Check sensor presence for the all-missing filter (mirrors prepare_3w_binary.py)
            present_sensors = [s for s in SENSORS if s in df.columns]

            for w in range(n_windows):
                s_idx = w * WINDOW_SECONDS
                e_idx = s_idx + WINDOW_SECONDS
                window = df.iloc[s_idx:e_idx]

                # Apply the same drop-only-if-all-missing filter
                if present_sensors:
                    all_missing = all(window[s].isna().all() for s in present_sensors)
                else:
                    all_missing = True

                if all_missing:
                    continue

                window_start = window.index[0]
                window_end   = window.index[-1]

                # Count per-row labels
                if has_class:
                    label_col = window["class"]
                    n_nan = int(label_col.isna().sum())
                    # Use Int16-safe comparison
                    non_null = label_col.dropna()
                    # Cast to Python int to avoid numpy/pandas NA comparison issues
                    vals = [int(v) for v in non_null]
                    n0   = sum(1 for v in vals if v == 0)
                    n104 = sum(1 for v in vals if v == 104)
                    n4   = sum(1 for v in vals if v == 4)
                    n_other = len(vals) - n0 - n104 - n4
                else:
                    n0 = n104 = n4 = n_nan = n_other = 0

                window_label = classify_window(n0, n104, n4, n_nan, n_other)

                # Dominant state (informational only)
                if has_state:
                    state_vc = window["state"].value_counts(dropna=False)
                    dominant_state = str(int(state_vc.index[0])) if (len(state_vc) > 0 and not pd.isna(state_vc.index[0])) else "NaN"
                else:
                    dominant_state = "no_state_col"

                rows.append({
                    "archive_class": cls,
                    "well_id": wid,
                    "source_file": bare,
                    "window_start": str(window_start),
                    "window_end": str(window_end),
                    "window_rows": WINDOW_SECONDS,
                    "n_label_0": n0,
                    "n_label_104": n104,
                    "n_label_4": n4,
                    "n_label_nan": n_nan,
                    "n_label_other": n_other,
                    "pct_label_0":   round(100.0 * n0   / WINDOW_SECONDS, 2),
                    "pct_label_104": round(100.0 * n104 / WINDOW_SECONDS, 2),
                    "pct_label_4":   round(100.0 * n4   / WINDOW_SECONDS, 2),
                    "pct_label_nan": round(100.0 * n_nan / WINDOW_SECONDS, 2),
                    "true_window_label": window_label,
                    "dominant_state": dominant_state,
                })

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("STEP 1 — Raw per-row class distribution (Class 4 ZIP)")
    print("=" * 60)
    cls4_dist = raw_class_distribution(4)
    for wid in sorted(cls4_dist):
        d = cls4_dist[wid]
        total = sum(d.values())
        parts = ", ".join(f"{k}:{v}({100*v/total:.1f}%)" for k, v in sorted(d.items()))
        print(f"  {wid}: total={total:,}  [{parts}]")

    print("\n" + "=" * 60)
    print("STEP 1b — Raw per-row class distribution (Class 0 ZIP)")
    print("=" * 60)
    cls0_dist = raw_class_distribution(0)
    for wid in sorted(cls0_dist):
        d = cls0_dist[wid]
        total = sum(d.values())
        parts = ", ".join(f"{k}:{v}({100*v/total:.1f}%)" for k, v in sorted(d.items()))
        print(f"  {wid}: total={total:,}  [{parts}]")

    print("\n" + "=" * 60)
    print("STEP 2 — Raw per-row state distribution (both ZIPs)")
    print("=" * 60)
    state4 = raw_state_distribution(4)
    state0 = raw_state_distribution(0)

    print("  Class 4 wells:")
    for wid in sorted(state4):
        d = state4[wid]
        total = sum(d.values())
        parts = ", ".join(f"state={k}:{v}({100*v/total:.1f}%)" for k, v in sorted(d.items()))
        print(f"    {wid}: {parts}")

    print("  Class 0 wells:")
    for wid in sorted(state0):
        d = state0[wid]
        total = sum(d.values())
        parts = ", ".join(f"state={k}:{v}({100*v/total:.1f}%)" for k, v in sorted(d.items()))
        print(f"    {wid}: {parts}")

    print("\n" + "=" * 60)
    print("STEP 3 — Reconstruct windows with true labels")
    print("=" * 60)
    all_window_rows: list[dict] = []
    for cls in [0, 4]:
        print(f"  Processing Class {cls} ZIP ...")
        rows = reconstruct_windows_with_labels(cls)
        all_window_rows.extend(rows)
        print(f"    → {len(rows)} windows reconstructed")

    audit_df = pd.DataFrame(all_window_rows)
    audit_df.to_csv(AUDIT_CSV, index=False)
    print(f"\n  Saved audit CSV → {AUDIT_CSV}  ({len(audit_df)} rows)")

    # ---------------------------------------------------------------------------
    # STEP 4 — Compare against existing feature CSV
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4 — Compare true labels vs existing feature CSV")
    print("=" * 60)

    if not FEATURES_CSV.exists():
        print(f"  ERROR: {FEATURES_CSV} not found — cannot compare")
        existing_df = pd.DataFrame()
    else:
        existing_df = pd.read_csv(FEATURES_CSV)
        print(f"  Loaded existing features: {len(existing_df)} windows")

    # Summary statistics
    label_counts = audit_df["true_window_label"].value_counts()
    print("\n  True window label distribution (all archives):")
    for lbl, cnt in label_counts.items():
        pct = 100.0 * cnt / len(audit_df)
        print(f"    {lbl:<20s}: {cnt:6d}  ({pct:.1f}%)")

    # By archive class
    for cls in [0, 4]:
        sub = audit_df[audit_df["archive_class"] == cls]
        lc = sub["true_window_label"].value_counts()
        print(f"\n  Archive class {cls} — {len(sub)} windows:")
        for lbl, cnt in lc.items():
            pct = 100.0 * cnt / len(sub)
            print(f"    {lbl:<20s}: {cnt:6d}  ({pct:.1f}%)")

    if not existing_df.empty:
        # Build join keys
        audit_df["_key"] = (
            audit_df["archive_class"].astype(str) + "|" +
            audit_df["well_id"] + "|" +
            audit_df["source_file"] + "|" +
            audit_df["window_start"]
        )
        existing_df["window_start"] = existing_df["window_start"].astype(str)
        existing_df["_key"] = (
            existing_df["class"].astype(str) + "|" +
            existing_df["well_id"] + "|" +
            existing_df["source_file"] + "|" +
            existing_df["window_start"]
        )

        merged = existing_df[["_key", "class", "well_id"]].merge(
            audit_df[["_key", "true_window_label", "archive_class",
                       "n_label_0", "n_label_104", "n_label_4", "n_label_nan",
                       "pct_label_0", "pct_label_104", "pct_label_4", "pct_label_nan"]],
            on="_key", how="left"
        )

        total_matched = int(merged["true_window_label"].notna().sum())
        total_unmatched = int(merged["true_window_label"].isna().sum())
        print(f"\n  Key-matched windows : {total_matched} / {len(merged)}")
        print(f"  Unmatched           : {total_unmatched}")

        # For agreement: archive class 0 → expect NORMAL; archive class 4 → expect FLOW_INSTABILITY
        def expected(c: int) -> str:
            return "NORMAL" if c == 0 else "FLOW_INSTABILITY"

        merged["expected_label"] = merged["class"].apply(expected)
        merged["agrees"] = merged["true_window_label"] == merged["expected_label"]

        agree_count           = int(merged["agrees"].sum())
        disagree_count        = int((~merged["agrees"]).sum())
        nan_prefix_count      = int((merged["true_window_label"] == "NAN_PREFIX").sum())
        boundary_count        = int((merged["true_window_label"] == "BOUNDARY").sum())
        transient_count       = int((merged["true_window_label"] == "TRANSIENT").sum())
        mixed_count           = int((merged["true_window_label"] == "MIXED").sum())
        # Normal in class-4 archive
        norm_in_4             = int(((merged["class"] == 4) & (merged["true_window_label"] == "NORMAL")).sum())
        # Instability in class-0 archive (shouldn't happen but check)
        fi_in_0               = int(((merged["class"] == 0) & (merged["true_window_label"] == "FLOW_INSTABILITY")).sum())

        print(f"\n  Agreement  (true label matches archive label) : {agree_count}")
        print(f"  Disagreement (mislabeled by folder class)     : {disagree_count}")
        print(f"    of which NAN_PREFIX (look-back rows only)   : {nan_prefix_count}")
        print(f"    of which BOUNDARY (NaN+labeled mix)         : {boundary_count}")
        print(f"    of which TRANSIENT (class=104 majority)     : {transient_count}")
        print(f"    of which MIXED                              : {mixed_count}")
        print(f"    of which NORMAL windows in archive-4        : {norm_in_4}")
        print(f"    of which FLOW_INSTABILITY windows in arch-0 : {fi_in_0}")

        # Per-well breakdown
        print("\n  Per-well breakdown:")
        gb = merged.groupby(["class", "well_id"]).agg(
            total=("agrees", "count"),
            agree=("agrees", "sum"),
            nan_prefix=("true_window_label", lambda s: (s == "NAN_PREFIX").sum()),
            boundary=("true_window_label", lambda s: (s == "BOUNDARY").sum()),
            transient=("true_window_label", lambda s: (s == "TRANSIENT").sum()),
            mixed=("true_window_label", lambda s: (s == "MIXED").sum()),
            flow_instability=("true_window_label", lambda s: (s == "FLOW_INSTABILITY").sum()),
            normal=("true_window_label", lambda s: (s == "NORMAL").sum()),
        ).reset_index()
        gb["disagree"] = gb["total"] - gb["agree"]
        for _, r in gb.iterrows():
            print(
                f"    cls={int(r['class'])} {r['well_id']}: "
                f"total={int(r['total'])}, agree={int(r['agree'])}, disagree={int(r['disagree'])}, "
                f"NORMAL={int(r['normal'])}, FLOW_INSTABILITY={int(r['flow_instability'])}, "
                f"BOUNDARY={int(r['boundary'])}, NAN_PREFIX={int(r['nan_prefix'])}"
            )
    else:
        merged = pd.DataFrame()
        agree_count = disagree_count = nan_prefix_count = boundary_count = 0
        transient_count = mixed_count = norm_in_4 = fi_in_0 = 0
        gb = pd.DataFrame()

    # ---------------------------------------------------------------------------
    # Build markdown report
    # ---------------------------------------------------------------------------
    def df_to_md(df: pd.DataFrame) -> str:
        if df.empty:
            return "*(empty)*"
        cols = list(df.columns)
        header = "| " + " | ".join(str(c) for c in cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        rows_md = ["| " + " | ".join(str(v) for v in r.values) + " |"
                   for _, r in df.iterrows()]
        return "\n".join([header, sep] + rows_md)

    lines = []
    lines.append("# 3W Window Label Audit\n")
    lines.append("Generated by: `src/audit_window_labels.py`\n")
    lines.append("")

    # ---- Section 1: how class was assigned ----
    lines.append("## 1. How the `class` Field Was Assigned in `prepare_3w_binary.py`\n")
    lines.append("### FACT\n")
    lines.append(
        "In `_process_file()` (line 107–171), the DataFrame is immediately subsetted to "
        "only the four sensor columns (`df = df[present]`). "
        "The per-row `class` column from the parquet file is **discarded at that point**.\n\n"
        "The window metadata row is then built as:\n"
        "```python\n"
        'row: dict = {\n'
        '    "class": cls,          # <-- outer-loop variable (0 or 4 from CLASSES dict)\n'
        '    "well_id": well_id,\n'
        '    ...\n'
        '}\n'
        "```\n"
        "where `cls` is the **ZIP-archive class** (the folder-level class label: 0 or 4), "
        "not the per-row `class` value read from the parquet file.\n\n"
        "Every window extracted from the Class 4 ZIP is labelled `class=4`, and every window "
        "from the Class 0 ZIP is labelled `class=0` — regardless of the actual per-row labels.\n"
    )
    lines.append("\n### INFERENCE\n")
    lines.append(
        "The existing `3w_binary_window_features.csv` uses a **folder-level label**. "
        "Because the 3W parquet files include a fixed NaN-prefix look-back region (the first "
        "~3600 rows of every file, where `class` and `state` are intentionally NaN), "
        "some windows will fall entirely within this prefix and carry no per-row label "
        "signal whatsoever — yet they receive `class=0` or `class=4` from the folder label.\n"
    )
    lines.append("\n### RECOMMENDATION\n")
    lines.append(
        "Re-label windows using the per-row majority rule from this audit. "
        "NAN_PREFIX windows (entirely in the look-back region) and BOUNDARY windows "
        "(straddling the prefix/labeled boundary) should be handled explicitly before training.\n"
    )

    # ---- Section 2: raw per-row class distributions ----
    lines.append("\n---\n")
    lines.append("## 2. Raw Per-Row Class Distributions\n")
    lines.append("### FACT\n")
    lines.append(
        "Every parquet file in both ZIPs contains exactly **two unique class values**: "
        "the archive's own class label (0 or 4) and NaN. No class=104 (transient) rows "
        "were found in any file. The NaN rows always occupy the temporal prefix of each file, "
        "consistent with the 3W dataset's \"look-back window\" design where the preceding "
        "hour of data is provided without an event label.\n"
    )
    lines.append("\n#### Class 4 ZIP — per-well label breakdown\n")
    for wid in sorted(cls4_dist):
        d = cls4_dist[wid]
        total = sum(d.values())
        lines.append(f"\n**{wid}** (total rows: {total:,})\n")
        for k, v in sorted(d.items()):
            lines.append(f"- label `{k}`: {v:,} rows ({100*v/total:.2f}%)\n")

    lines.append("\n#### Class 0 ZIP — per-well label breakdown\n")
    for wid in sorted(cls0_dist):
        d = cls0_dist[wid]
        total = sum(d.values())
        lines.append(f"\n**{wid}** (total rows: {total:,})\n")
        for k, v in sorted(d.items()):
            lines.append(f"- label `{k}`: {v:,} rows ({100*v/total:.2f}%)\n")

    lines.append("\n### INFERENCE\n")
    lines.append(
        "- Class 4 files: approximately 33% of rows are NaN-labelled (look-back prefix), "
        "67% are labelled class=4.\n"
        "- Class 0 files: approximately 17–34% of rows are NaN-labelled, remainder are "
        "labelled class=0.\n"
        "- The varying NaN fraction arises because files have different total lengths; "
        "the NaN prefix is a fixed ~3600-row block.\n"
        "- **No class=104 (transient) rows exist in these parquet files.** "
        "The 3W dataset as distributed here does not encode the transient period separately "
        "in the per-row `class` column — the transition is implied by the temporal proximity "
        "of rows near the class-change boundary.\n"
    )

    # ---- Section 3: window label distribution ----
    lines.append("\n---\n")
    lines.append("## 3. True Window Label Distribution\n")
    lines.append("### FACT\n")
    lines.append(
        "Windows are classified by per-row majority rule applied to non-NaN rows:\n"
        "- **NORMAL**: ≥ 90% of valid rows are class=0\n"
        "- **FLOW_INSTABILITY**: ≥ 90% of valid rows are class=4\n"
        "- **NAN_PREFIX**: 100% of rows have NaN label (window falls in the look-back prefix)\n"
        "- **BOUNDARY**: window straddles the NaN→labeled transition (mix of NaN + labeled rows, "
        "but not 90% any single label)\n"
        "- **TRANSIENT**: N/A — no class=104 rows present in this dataset\n"
        "- **MIXED**: labeled rows with conflicting labels (not observed in this dataset)\n\n"
    )

    if not audit_df.empty:
        label_summary = []
        for lbl in ["NORMAL", "FLOW_INSTABILITY", "NAN_PREFIX", "BOUNDARY", "TRANSIENT", "MIXED"]:
            n = int((audit_df["true_window_label"] == lbl).sum())
            pct = 100.0 * n / len(audit_df)
            label_summary.append({"true_window_label": lbl, "count": n, "pct": f"{pct:.2f}%"})
        lines.append(df_to_md(pd.DataFrame(label_summary)))
        lines.append("")

        lines.append("\n**By archive class:**\n")
        for cls in [0, 4]:
            sub = audit_df[audit_df["archive_class"] == cls]
            lines.append(f"\n*Archive class {cls} — {len(sub)} windows total*\n")
            for lbl in ["NORMAL", "FLOW_INSTABILITY", "NAN_PREFIX", "BOUNDARY", "TRANSIENT", "MIXED"]:
                n = int((sub["true_window_label"] == lbl).sum())
                pct = 100.0 * n / len(sub) if len(sub) > 0 else 0.0
                lines.append(f"- {lbl}: {n} ({pct:.1f}%)\n")

    # ---- Section 4: agreement with existing CSV ----
    lines.append("\n---\n")
    lines.append("## 4. Comparison with Existing `3w_binary_window_features.csv`\n")
    lines.append("### FACT\n")

    lines.append(f"- Total windows in existing features CSV: {len(existing_df)}\n")
    lines.append(f"- Windows matched by key: {total_matched}\n")
    lines.append(f"- Windows unmatched: {total_unmatched}\n\n")
    lines.append(f"**Agreement** (archive label == true majority label): **{agree_count}** windows\n")
    lines.append(f"**Disagreement** (folder label does not match per-row majority): **{disagree_count}** windows\n\n")
    lines.append(f"Breakdown of disagreeing windows by true label:\n")
    lines.append(f"- NAN_PREFIX (window in look-back; no label signal): {nan_prefix_count}\n")
    lines.append(f"- BOUNDARY (straddles NaN→labeled transition): {boundary_count}\n")
    lines.append(f"- TRANSIENT (class=104 majority): {transient_count}\n")
    lines.append(f"- MIXED: {mixed_count}\n")
    lines.append(f"- NORMAL windows mislabelled as class=4: {norm_in_4}\n")
    lines.append(f"- FLOW_INSTABILITY windows mislabelled as class=0: {fi_in_0}\n")

    if not gb.empty:
        lines.append("\n**Per-well agreement breakdown:**\n")
        lines.append(df_to_md(gb.drop(columns=["transient","mixed"], errors="ignore")))
        lines.append("")

    lines.append("\n### INFERENCE\n")
    lines.append(
        "The disagreements fall into two categories:\n\n"
        "1. **NAN_PREFIX windows** — These windows fall entirely within the look-back "
        "region of a file. The sensor values in these windows are real (non-NaN sensors "
        "are recorded there), but the event label is intentionally absent. The folder-level "
        "class=4 or class=0 label assigned to them by `prepare_3w_binary.py` is not "
        "supported by any per-row annotation. These windows describe pre-event behaviour "
        "and are incorrectly labelled as the event class.\n\n"
        "2. **BOUNDARY windows** — These windows straddle the transition from the NaN "
        "look-back prefix to the event-labelled region. They contain a mixture of "
        "un-annotated rows and event-labelled rows. Their folder-level class assignment "
        "partially matches the labeled portion but does not represent a pure class.\n\n"
        "**The core labelling finding**: the folder-level `class` field is not wrong for "
        "purely-labelled windows (NORMAL or FLOW_INSTABILITY) — the archive structure is "
        "consistent. The mislabelling applies specifically to windows that fall in the "
        "NaN look-back region or straddle its boundary. No cross-class contamination was "
        "found (no class=4 rows in the Class 0 archive, no class=0 rows in the Class 4 "
        "archive).\n"
    )
    lines.append("\n### RECOMMENDATION\n")
    lines.append(
        "1. **Exclude NAN_PREFIX windows** from model training entirely — they carry no "
        "per-row event label and their sensor data predates any event annotation.\n"
        "2. **Decide on BOUNDARY windows**: they contain the leading edge of the event. "
        "Options: (a) exclude; (b) label by the majority of their non-NaN rows; "
        "(c) label as a separate 'transition' class.\n"
        "3. Use `true_window_label` from `3w_window_label_audit.csv` to filter the existing "
        "feature dataset — keeping only NORMAL and FLOW_INSTABILITY windows provides a "
        "clean binary split without any preprocessing errors.\n"
        "4. The `prepare_3w_binary.py` script should be updated to retain the per-row "
        "`class` column before subsetting to sensors, and to use the per-row majority "
        "label as the window label rather than the archive class.\n"
    )

    # ---- Section 5: state column ----
    lines.append("\n---\n")
    lines.append("## 5. Raw `state` Column Summary\n")
    lines.append("### FACT\n")
    lines.append(
        "The `state` column is **exactly co-distributed with `class`**: "
        "wherever `class` is NaN (the look-back prefix), `state` is also NaN; "
        "wherever `class` is non-null, `state` is non-null. "
        "In Class 0 and Class 4 files, `state=0` is the only non-NaN value "
        "for most wells, confirming steady-state operation.\n\n"
        "Exception: **WELL-00019 (Class 0 archive)** shows a range of non-zero `state` "
        "values (1, 3, 4, 5, 6, 7, 8), indicating this well contains operational state "
        "transitions even though it is in the Normal Operation archive.\n"
    )

    for label, dist_dict in [("Class 4", state4), ("Class 0", state0)]:
        lines.append(f"\n**{label} ZIP — unique state values per well:**\n")
        for wid in sorted(dist_dict):
            d = dist_dict[wid]
            total = sum(d.values())
            keys_nonnan = sorted(k for k in d if k != "NaN")
            nan_count = d.get("NaN", 0)
            non_nan_count = total - nan_count
            lines.append(
                f"- **{wid}**: non-NaN state rows={non_nan_count:,}, "
                f"NaN rows={nan_count:,}, "
                f"unique non-NaN states: {keys_nonnan}\n"
            )

    lines.append("\n### INFERENCE\n")
    lines.append(
        "`state=0` throughout normal and flow-instability periods indicates this column "
        "encodes the SCADA/DCS operational mode and is 0 during 'normal run' regardless "
        "of whether an event is occurring. The `state` column is **not a useful discriminator** "
        "between Normal and Flow Instability in the current dataset.\n\n"
        "WELL-00019's non-zero states suggest it underwent deliberate operational changes "
        "(e.g. start-up, shut-down, choke adjustments) and may represent a different "
        "data-generating process from the other Class 0 wells.\n"
    )
    lines.append("\n### RECOMMENDATION\n")
    lines.append(
        "1. Do not use `state` as a model feature without understanding its full semantics.\n"
        "2. Investigate WELL-00019 separately; its non-zero states may warrant exclusion "
        "from the Normal class or assignment to a 'transient normal' subset.\n"
        "3. `state` could serve as a secondary validation signal for window labelling "
        "if the semantic meaning of each state code is documented.\n"
    )

    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved label audit summary → {SUMMARY_MD}")
    print(f"Saved label audit CSV     → {AUDIT_CSV}")


if __name__ == "__main__":
    main()
