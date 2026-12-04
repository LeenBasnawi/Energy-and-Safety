"""
build_clean_candidate.py
========================
Produce data/processed/3w_binary_clean_candidate.csv:
  the first clean modelling-candidate dataset for the 3W binary baseline.

Rules applied
-------------
1. Join 3w_binary_window_features.csv + 3w_window_label_audit.csv on
   (class / archive_class, well_id, source_file, window_start).
2. Keep only true_window_label IN {NORMAL, FLOW_INSTABILITY}.
3. Exclude WELL-00019 from class 0.
4. Drop all P-PDG feature columns.
5. Add binary missingness indicators (1 = zero coverage):
   P_TPT_missing, T_TPT_missing, P_MON_CKP_missing.
6. No imputation, no normalisation.

Does NOT train a model, modify data/raw/, or overwrite prior processed files.

Outputs
-------
  data/processed/3w_binary_clean_candidate.csv
  data/processed/3w_binary_clean_candidate_summary.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path("data/processed")
FEATURES_CSV = PROCESSED / "3w_binary_window_features.csv"
AUDIT_CSV    = PROCESSED / "3w_window_label_audit.csv"
OUT_CSV      = PROCESSED / "3w_binary_clean_candidate.csv"
OUT_MD       = PROCESSED / "3w_binary_clean_candidate_summary.md"

KEEP_LABELS  = {"NORMAL", "FLOW_INSTABILITY"}
EXCLUDE_WELL = "WELL-00019"

RETAINED_SENSORS = ["P_TPT", "T_TPT", "P_MON_CKP"]
STAT_SUFFIXES    = ["mean", "std", "min", "max", "median", "slope", "coverage_pct"]
PDGP_PREFIX      = "P_PDG"

METADATA_COLS = [
    "class",           # archive-level class (0 / 4)  — kept for reference
    "true_window_label",   # from audit: NORMAL / FLOW_INSTABILITY
    "well_id",
    "source_file",
    "window_start",
    "window_end",
]


def df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "*(empty)*"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep    = "| " + " | ".join("---" for _ in cols) + " |"
    rows   = ["| " + " | ".join(str(v) for v in r.values) + " |"
              for _, r in df.iterrows()]
    return "\n".join([header, sep] + rows)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load inputs
    # ------------------------------------------------------------------
    print("Loading feature CSV ...")
    feat = pd.read_csv(FEATURES_CSV, low_memory=False)
    print(f"  shape: {feat.shape}")

    print("Loading audit CSV ...")
    audit = pd.read_csv(AUDIT_CSV, low_memory=False)
    print(f"  shape: {audit.shape}")

    total_input_rows = len(feat)

    # ------------------------------------------------------------------
    # Build join keys — identical logic used in audit_window_labels.py
    # audit uses 'archive_class'; features uses 'class'
    # ------------------------------------------------------------------
    feat["_key"]  = (feat["class"].astype(str)  + "|" +
                     feat["well_id"]              + "|" +
                     feat["source_file"]          + "|" +
                     feat["window_start"].astype(str))

    audit["_key"] = (audit["archive_class"].astype(str) + "|" +
                     audit["well_id"]                    + "|" +
                     audit["source_file"]                + "|" +
                     audit["window_start"].astype(str))

    # Bring across only the audit columns we need
    audit_slim = audit[["_key", "true_window_label",
                         "n_label_0", "n_label_104", "n_label_4", "n_label_nan"]].copy()

    # Verify every feature row maps to exactly one audit row
    dupes = audit_slim["_key"].duplicated().sum()
    if dupes:
        print(f"  WARNING: {dupes} duplicate keys in audit CSV — keeping first occurrence")
        audit_slim = audit_slim.drop_duplicates(subset="_key", keep="first")

    merged = feat.merge(audit_slim, on="_key", how="left")
    unmatched = merged["true_window_label"].isna().sum()
    if unmatched:
        print(f"  WARNING: {unmatched} feature rows had no matching audit row — these will be dropped")

    print(f"\nAfter join: {len(merged)} rows, {merged['true_window_label'].isna().sum()} unmatched")

    # ------------------------------------------------------------------
    # Step 1: count NAN_PREFIX before removal
    # ------------------------------------------------------------------
    nan_prefix_mask = merged["true_window_label"] == "NAN_PREFIX"
    n_nan_prefix    = int(nan_prefix_mask.sum())

    other_excl_mask = ~merged["true_window_label"].isin(KEEP_LABELS | {"NAN_PREFIX"}) & merged["true_window_label"].notna()
    n_other_excl    = int(other_excl_mask.sum())

    # ------------------------------------------------------------------
    # Step 2: filter to NORMAL / FLOW_INSTABILITY only
    # ------------------------------------------------------------------
    df = merged[merged["true_window_label"].isin(KEEP_LABELS)].copy()
    print(f"After label filter ({', '.join(KEEP_LABELS)}): {len(df)} rows")

    # ------------------------------------------------------------------
    # Step 3: exclude WELL-00019 (class 0 only, but filter globally)
    # ------------------------------------------------------------------
    well19_mask  = (df["well_id"] == EXCLUDE_WELL) & (df["class"] == 0)
    n_well19     = int(well19_mask.sum())
    df = df[~well19_mask].copy()
    print(f"After excluding {EXCLUDE_WELL}: {len(df)} rows  ({n_well19} removed)")

    # ------------------------------------------------------------------
    # Step 4: drop all P-PDG feature columns
    # ------------------------------------------------------------------
    pdg_cols = [c for c in df.columns if c.startswith(PDGP_PREFIX + "__") or
                c.startswith(PDGP_PREFIX + "_")]
    df = df.drop(columns=pdg_cols)
    print(f"Dropped {len(pdg_cols)} P-PDG columns: {pdg_cols}")

    # ------------------------------------------------------------------
    # Step 5: add missingness indicators
    # ------------------------------------------------------------------
    for sensor in RETAINED_SENSORS:
        cov_col = f"{sensor}__coverage_pct"
        ind_col = f"{sensor}_missing"
        if cov_col in df.columns:
            df[ind_col] = (df[cov_col] == 0.0).astype(int)
        else:
            # Sensor column entirely absent — treat as missing for all windows
            df[ind_col] = 1
            print(f"  NOTE: {cov_col} not found; {ind_col} set to 1 for all rows")

    # ------------------------------------------------------------------
    # Step 6: build final column order
    # ------------------------------------------------------------------
    feature_cols = []
    for sensor in RETAINED_SENSORS:
        for stat in STAT_SUFFIXES:
            col = f"{sensor}__{stat}"
            if col in df.columns:
                feature_cols.append(col)

    missing_indicator_cols = [f"{s}_missing" for s in RETAINED_SENSORS]

    final_cols = METADATA_COLS + feature_cols + missing_indicator_cols

    # Verify all expected columns exist
    missing_in_df = [c for c in final_cols if c not in df.columns]
    if missing_in_df:
        print(f"  WARNING: expected columns not found: {missing_in_df}")
        final_cols = [c for c in final_cols if c in df.columns]

    df_out = df[final_cols].copy()
    df_out = df_out.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nSaved → {OUT_CSV}  ({df_out.shape[0]} rows × {df_out.shape[1]} cols)")

    # ------------------------------------------------------------------
    # Verification checks
    # ------------------------------------------------------------------
    print("\n--- VERIFICATION ---")

    chk_nan_prefix = int((df_out["true_window_label"] == "NAN_PREFIX").sum())
    chk_well19     = int((df_out["well_id"] == EXCLUDE_WELL).sum())
    chk_pdg        = [c for c in df_out.columns if c.startswith(PDGP_PREFIX)]
    chk_labels     = set(df_out["true_window_label"].unique())
    chk_class_vals = set(df_out["class"].unique())

    print(f"  NAN_PREFIX windows remaining   : {chk_nan_prefix}  (expect 0)")
    print(f"  WELL-00019 rows remaining      : {chk_well19}  (expect 0)")
    print(f"  P-PDG columns remaining        : {chk_pdg}  (expect [])")
    print(f"  true_window_label values       : {chk_labels}  (expect {{NORMAL, FLOW_INSTABILITY}})")
    print(f"  class values                   : {chk_class_vals}  (expect {{0, 4}})")

    all_ok = (
        chk_nan_prefix == 0 and
        chk_well19 == 0 and
        len(chk_pdg) == 0 and
        chk_labels == KEEP_LABELS
    )
    print(f"\n  All checks passed: {all_ok}")

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    n_normal = int((df_out["true_window_label"] == "NORMAL").sum())
    n_fi     = int((df_out["true_window_label"] == "FLOW_INSTABILITY").sum())

    wells_normal = sorted(df_out.loc[df_out["true_window_label"] == "NORMAL", "well_id"].unique())
    wells_fi     = sorted(df_out.loc[df_out["true_window_label"] == "FLOW_INSTABILITY", "well_id"].unique())

    per_well = (
        df_out.groupby(["class", "well_id", "true_window_label"])
        .size()
        .reset_index(name="n_windows")
        .sort_values(["class", "well_id"])
    )

    # Missingness per sensor
    miss_summary = []
    for sensor in RETAINED_SENSORS:
        ind_col = f"{sensor}_missing"
        cov_col = f"{sensor}__coverage_pct"
        n_missing = int(df_out[ind_col].sum())
        pct_missing = round(100.0 * n_missing / len(df_out), 2)
        avg_cov = round(float(df_out[cov_col].mean()), 2) if cov_col in df_out.columns else float("nan")
        miss_summary.append({
            "sensor": sensor,
            "windows_with_zero_coverage": n_missing,
            "pct_windows_missing": pct_missing,
            "avg_coverage_pct_non_missing": avg_cov,
        })

    miss_df = pd.DataFrame(miss_summary)

    print("\n  Per-sensor missingness:")
    for _, r in miss_df.iterrows():
        print(f"    {r['sensor']:15s}: {r['windows_with_zero_coverage']} missing windows "
              f"({r['pct_windows_missing']:.1f}%), avg coverage = {r['avg_coverage_pct_non_missing']:.1f}%")

    print("\n  Per-well window counts:")
    for _, r in per_well.iterrows():
        print(f"    cls={int(r['class'])} {r['well_id']:15s} {r['true_window_label']:20s}: {int(r['n_windows'])}")

    # ------------------------------------------------------------------
    # Build markdown summary
    # ------------------------------------------------------------------
    lines = []
    lines.append("# 3W Binary Clean Candidate Dataset Summary\n")
    lines.append("Generated by: `src/build_clean_candidate.py`\n")
    lines.append("")

    lines.append("## Filtering Pipeline\n")
    lines.append("### FACT\n")
    lines.append(f"| Step | Count |\n|------|-------|\n"
                 f"| Total rows in `3w_binary_window_features.csv` | {total_input_rows:,} |\n"
                 f"| Rows with no audit match (dropped) | {unmatched} |\n"
                 f"| NAN_PREFIX windows removed | {n_nan_prefix:,} |\n"
                 f"| Other excluded labels (BOUNDARY/TRANSIENT/MIXED) | {n_other_excl} |\n"
                 f"| WELL-00019 (class 0) rows removed | {n_well19:,} |\n"
                 f"| **Final NORMAL windows** | **{n_normal:,}** |\n"
                 f"| **Final FLOW_INSTABILITY windows** | **{n_fi:,}** |\n"
                 f"| **Total rows in clean candidate** | **{len(df_out):,}** |\n")
    lines.append("")

    lines.append("## Class Balance\n")
    lines.append(f"- NORMAL (class=0): **{n_normal:,}** windows from {len(wells_normal)} wells: "
                 f"{', '.join(wells_normal)}\n")
    lines.append(f"- FLOW_INSTABILITY (class=4): **{n_fi:,}** windows from {len(wells_fi)} wells: "
                 f"{', '.join(wells_fi)}\n")
    imbalance = round(n_normal / n_fi, 2) if n_fi > 0 else float("nan")
    lines.append(f"- Class imbalance ratio (NORMAL:FLOW_INSTABILITY): **{imbalance}:1**\n")
    lines.append("")

    lines.append("## Per-Well Window Counts\n")
    lines.append(df_to_md(per_well))
    lines.append("")

    lines.append("## Sensor Coverage & Missingness\n")
    lines.append("*Missingness indicator = 1 when `coverage_pct == 0` for that sensor in that window.*\n")
    lines.append(df_to_md(miss_df))
    lines.append("")

    lines.append("## Columns in Final Dataset\n")
    lines.append("### Metadata\n")
    for c in METADATA_COLS:
        lines.append(f"- `{c}`\n")
    lines.append("\n### Features (3 sensors × 7 statistics = up to 21 columns)\n")
    for c in feature_cols:
        lines.append(f"- `{c}`\n")
    lines.append("\n### Missingness Indicators\n")
    for c in missing_indicator_cols:
        lines.append(f"- `{c}`\n")
    lines.append("")

    lines.append("## Verification\n")
    lines.append(f"- NAN_PREFIX windows remaining: **{chk_nan_prefix}** (expect 0) {'✓' if chk_nan_prefix == 0 else '✗'}\n")
    lines.append(f"- WELL-00019 rows remaining: **{chk_well19}** (expect 0) {'✓' if chk_well19 == 0 else '✗'}\n")
    lines.append(f"- P-PDG columns remaining: **{chk_pdg if chk_pdg else 'none'}** (expect none) {'✓' if not chk_pdg else '✗'}\n")
    lines.append(f"- true_window_label values: **{sorted(chk_labels)}** (expect [FLOW_INSTABILITY, NORMAL]) {'✓' if chk_labels == KEEP_LABELS else '✗'}\n")
    lines.append(f"- class values: **{sorted(chk_class_vals)}** (expect [0, 4]) {'✓' if chk_class_vals == {0, 4} else '✗'}\n")
    lines.append(f"\n**All checks passed: {all_ok}**\n")

    lines.append("\n## Excluded: WELL-00019 Documentation\n")
    lines.append(
        "WELL-00019 was excluded from the class=0 (NORMAL) set for this first baseline because "
        "its raw `state` column contains multiple non-zero operational states (1, 3, 4, 5, 6, 7, 8) "
        "covering approximately 65.9% of its rows. All other Class 0 wells have `state=0` for "
        "100% of their labelled rows. This well is retained as a **robustness test candidate** "
        "and should be evaluated separately to test whether a model trained without it "
        "generalises to this different operational regime.\n\n"
        "WELL-00019 contributed **{well19_n} windows** (all NORMAL) that were excluded.\n".format(
            well19_n=n_well19
        )
    )

    lines.append("\n## Notes on Modelling Readiness\n")
    lines.append(
        "1. **No imputation performed** — NaN feature values remain as-is. "
        "Tree-based models (random forest, gradient boosting) can handle these natively. "
        "Linear models will require imputation before use.\n"
        "2. **No normalisation performed** — apply standardisation or min-max scaling "
        "as a preprocessing step inside any cross-validation loop, not before.\n"
        "3. **P-PDG excluded** — zero or near-zero P-PDG values in many wells (documented in "
        "`3w_raw_pdg_quality.csv`) make this sensor unreliable for the first baseline.\n"
        "4. **GroupShuffleSplit or GroupKFold on `well_id`** must be used for train/test splits "
        "to prevent data leakage across windows from the same physical well.\n"
        "5. **Class imbalance** ({ratio}:1) should be addressed via class weighting or "
        "oversampling, not evaluated on raw accuracy.\n".format(ratio=imbalance)
    )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved summary → {OUT_MD}")


if __name__ == "__main__":
    main()
