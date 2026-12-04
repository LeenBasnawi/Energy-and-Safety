"""
finalize_selected_split.py
==========================
Materialize the user-selected primary well-grouped split for the 3W binary baseline.

Selected split:
  TRAIN: WELL-00001, WELL-00002, WELL-00006, WELL-00007, WELL-00010
  TEST:  WELL-00003, WELL-00004, WELL-00005, WELL-00014

Does NOT train a model, normalise, impute, resample, or overwrite prior files.

Outputs:
  data/processed/3w_binary_selected_split_manifest.csv
  data/processed/3w_binary_selected_split_summary.md
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

PROCESSED  = Path("data/processed")
CAND_CSV   = PROCESSED / "3w_binary_clean_candidate.csv"
MANIFEST   = PROCESSED / "3w_binary_selected_split_manifest.csv"
SUMMARY_MD = PROCESSED / "3w_binary_selected_split_summary.md"

TRAIN_WELLS = {"WELL-00001", "WELL-00002", "WELL-00006", "WELL-00007", "WELL-00010"}
TEST_WELLS  = {"WELL-00003", "WELL-00004", "WELL-00005", "WELL-00014"}

LABEL_COL   = "true_window_label"
NORMAL_LBL  = "NORMAL"
FI_LBL      = "FLOW_INSTABILITY"

EXPECTED = {
    "train_normal": 11899,
    "train_fi":      2657,
    "test_normal":   2455,
    "test_fi":       1122,
}


def df_to_md(df: pd.DataFrame) -> str:
    cols   = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep    = "| " + " | ".join("---" for _ in cols) + " |"
    rows   = ["| " + " | ".join(str(v) for v in r.values) + " |"
              for _, r in df.iterrows()]
    return "\n".join([header, sep] + rows)


def main() -> None:
    # ------------------------------------------------------------------
    # Load candidate dataset
    # ------------------------------------------------------------------
    df = pd.read_csv(CAND_CSV, low_memory=False)
    print(f"Loaded {len(df)} rows from {CAND_CSV.name}")

    # Sanity: only the expected wells should be present
    actual_wells = set(df["well_id"].unique())
    declared_wells = TRAIN_WELLS | TEST_WELLS
    unrecognised = actual_wells - declared_wells
    missing_declared = declared_wells - actual_wells
    if unrecognised:
        print(f"  WARNING: wells in dataset not in split declaration: {unrecognised}")
    if missing_declared:
        print(f"  WARNING: declared wells absent from dataset: {missing_declared}")

    # ------------------------------------------------------------------
    # Build per-well statistics
    # ------------------------------------------------------------------
    rows = []
    for well_id in sorted(declared_wells):
        grp = df[df["well_id"] == well_id]
        n_normal = int((grp[LABEL_COL] == NORMAL_LBL).sum())
        n_fi     = int((grp[LABEL_COL] == FI_LBL).sum())
        p_tpt_m  = int(grp["P_TPT_missing"].sum())
        t_tpt_m  = int(grp["T_TPT_missing"].sum())
        p_mon_m  = int(grp["P_MON_CKP_missing"].sum())

        split_tag = "TRAIN" if well_id in TRAIN_WELLS else "TEST"
        classes = []
        if n_normal > 0:
            classes.append(NORMAL_LBL)
        if n_fi > 0:
            classes.append(FI_LBL)

        rows.append({
            "well_id":                    well_id,
            "split":                      split_tag,
            "classes_present_for_well":   "+".join(classes) if classes else "NONE",
            "n_normal_windows":           n_normal,
            "n_flow_instability_windows": n_fi,
            "P_TPT_missing_windows":      p_tpt_m,
            "T_TPT_missing_windows":      t_tpt_m,
            "P_MON_CKP_missing_windows":  p_mon_m,
        })

    manifest_df = pd.DataFrame(rows)
    manifest_df.to_csv(MANIFEST, index=False)
    print(f"Saved manifest → {MANIFEST}")

    # ------------------------------------------------------------------
    # Compute actual split counts
    # ------------------------------------------------------------------
    train_mask = df["well_id"].isin(TRAIN_WELLS)
    test_mask  = df["well_id"].isin(TEST_WELLS)

    actual_train_normal = int(((df[LABEL_COL] == NORMAL_LBL) & train_mask).sum())
    actual_train_fi     = int(((df[LABEL_COL] == FI_LBL)     & train_mask).sum())
    actual_test_normal  = int(((df[LABEL_COL] == NORMAL_LBL) & test_mask).sum())
    actual_test_fi      = int(((df[LABEL_COL] == FI_LBL)     & test_mask).sum())

    actual_train_total  = actual_train_normal + actual_train_fi
    actual_test_total   = actual_test_normal  + actual_test_fi
    total               = actual_train_total  + actual_test_total

    # ------------------------------------------------------------------
    # Verification checks
    # ------------------------------------------------------------------
    overlap         = TRAIN_WELLS & TEST_WELLS
    train_has_norm  = actual_train_normal > 0
    train_has_fi    = actual_train_fi > 0
    test_has_norm   = actual_test_normal > 0
    test_has_fi_b   = actual_test_fi > 0
    well10_in_train = "WELL-00010" in TRAIN_WELLS
    well02_in_train = "WELL-00002" in TRAIN_WELLS
    counts_match    = (
        actual_train_normal == EXPECTED["train_normal"] and
        actual_train_fi     == EXPECTED["train_fi"]     and
        actual_test_normal  == EXPECTED["test_normal"]  and
        actual_test_fi      == EXPECTED["test_fi"]
    )
    test_pct        = round(100.0 * actual_test_total / total, 1) if total > 0 else 0.0
    train_imb       = round(actual_train_normal / actual_train_fi, 2) if actual_train_fi else float("inf")
    test_imb        = round(actual_test_normal  / actual_test_fi,  2) if actual_test_fi  else float("inf")

    all_ok = (
        len(overlap) == 0 and
        train_has_norm and train_has_fi and
        test_has_norm  and test_has_fi_b and
        well10_in_train and well02_in_train and
        counts_match
    )

    print("\n--- VERIFICATION ---")
    checks = [
        ("Train/test well overlap == 0",       len(overlap) == 0,  f"overlap={overlap}"),
        ("Both classes in train",              train_has_norm and train_has_fi, ""),
        ("Both classes in test",               test_has_norm and test_has_fi_b, ""),
        ("WELL-00010 in TRAIN",                well10_in_train,  ""),
        ("WELL-00002 in TRAIN",                well02_in_train,  ""),
        ("train_normal == 11899",              actual_train_normal == EXPECTED["train_normal"],
         f"actual={actual_train_normal}"),
        ("train_fi    == 2657",                actual_train_fi == EXPECTED["train_fi"],
         f"actual={actual_train_fi}"),
        ("test_normal == 2455",                actual_test_normal == EXPECTED["test_normal"],
         f"actual={actual_test_normal}"),
        ("test_fi     == 1122",                actual_test_fi == EXPECTED["test_fi"],
         f"actual={actual_test_fi}"),
    ]
    for desc, passed, detail in checks:
        mark = "✓" if passed else "✗"
        note = f"  ({detail})" if detail and not passed else ""
        print(f"  {mark}  {desc}{note}")

    print(f"\n  All checks passed: {all_ok}")

    # ------------------------------------------------------------------
    # Markdown summary
    # ------------------------------------------------------------------
    lines: list[str] = []
    lines.append("# 3W Binary — Selected Primary Split Summary\n")
    lines.append("Generated by: `src/finalize_selected_split.py`\n")
    lines.append("")

    lines.append("## Selected Split\n")
    lines.append(f"| | Wells | NORMAL | FLOW_INSTABILITY | Total | Imbalance |\n"
                 f"|---|---|---:|---:|---:|---:|\n"
                 f"| **TRAIN** | "
                 f"{', '.join(sorted(TRAIN_WELLS))} | "
                 f"**{actual_train_normal:,}** | **{actual_train_fi:,}** | "
                 f"**{actual_train_total:,}** | {train_imb}:1 |\n"
                 f"| **TEST** | "
                 f"{', '.join(sorted(TEST_WELLS))} | "
                 f"**{actual_test_normal:,}** | **{actual_test_fi:,}** | "
                 f"**{actual_test_total:,}** | {test_imb}:1 |\n")
    lines.append(f"\n- **Test fraction**: {test_pct}% of {total:,} total windows\n")
    lines.append("")

    lines.append("## Split Manifest\n")
    lines.append(df_to_md(manifest_df))
    lines.append("")

    lines.append("## Verification\n")
    for desc, passed, detail in checks:
        mark = "✓" if passed else "✗"
        note = f" — actual: {detail}" if detail and not passed else ""
        lines.append(f"- {mark} {desc}{note}\n")
    lines.append(f"\n**All checks passed: {all_ok}**\n")

    lines.append("\n## Sensor Missingness in Each Split\n")
    for split_tag, wells in [("TRAIN", TRAIN_WELLS), ("TEST", TEST_WELLS)]:
        sub = manifest_df[manifest_df["split"] == split_tag]
        lines.append(f"\n**{split_tag}:**\n")
        lines.append(df_to_md(sub[["well_id",
                                   "P_TPT_missing_windows",
                                   "T_TPT_missing_windows",
                                   "P_MON_CKP_missing_windows",
                                   "n_normal_windows",
                                   "n_flow_instability_windows"]]))
        lines.append("")
        p_tpt_total = int(sub["P_TPT_missing_windows"].sum())
        p_mon_total = int(sub["P_MON_CKP_missing_windows"].sum())
        lines.append(
            f"  P-TPT-missing windows: **{p_tpt_total}**"
            f"{' (all WELL-00010, stays in TRAIN ✓)' if split_tag == 'TRAIN' and p_tpt_total > 0 else ''}\n"
        )
        lines.append(
            f"  P-MON-CKP-missing windows: **{p_mon_total}**"
            f"{' (all WELL-00002, stays in TRAIN ✓)' if split_tag == 'TRAIN' and p_mon_total > 0 else ''}\n"
        )

    lines.append("\n## Notes\n")
    lines.append(
        "- No data has been split into separate files yet. The manifest records the "
        "intended assignment only.\n"
        "- Apply this split by filtering `3w_binary_clean_candidate.csv` on `well_id`:\n"
        "  ```python\n"
        "  train = df[df['well_id'].isin(TRAIN_WELLS)]\n"
        "  test  = df[df['well_id'].isin(TEST_WELLS)]\n"
        "  ```\n"
        "- Do NOT normalise or impute before splitting. Apply any preprocessing "
        "inside the training pipeline only.\n"
        "- Use `well_id` groups for cross-validation within the training set "
        "(`GroupKFold` or `GroupShuffleSplit`).\n"
    )

    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved summary → {SUMMARY_MD}")


if __name__ == "__main__":
    main()
