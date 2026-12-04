"""
build_split_manifest.py
=======================
Enumerate candidate well-grouped holdout splits for the 3W binary clean candidate,
select a primary and secondary split, and produce a split manifest CSV + assessment MD.

Does NOT train a model, normalise, impute, or overwrite prior files.

Inputs:   data/processed/3w_binary_clean_candidate.csv
Outputs:  data/processed/3w_binary_split_manifest.csv
          data/processed/3w_binary_split_assessment.md
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import pandas as pd

PROCESSED  = Path("data/processed")
CAND_CSV   = PROCESSED / "3w_binary_clean_candidate.csv"
MANIFEST   = PROCESSED / "3w_binary_split_manifest.csv"
ASSESS_MD  = PROCESSED / "3w_binary_split_assessment.md"

LABEL_COL  = "true_window_label"
NORMAL_LBL = "NORMAL"
FI_LBL     = "FLOW_INSTABILITY"

# Well known to have P-TPT completely missing
PTPT_MISSING_WELL = "WELL-00010"

# Target test-fraction range
TEST_MIN = 0.12
TEST_MAX = 0.35

# Minimum test wells
MIN_TEST_WELLS = 2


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
    print("Loading clean candidate ...")
    df = pd.read_csv(CAND_CSV, low_memory=False)
    total = len(df)
    print(f"  {total} rows, {df[LABEL_COL].value_counts().to_dict()}")

    # ------------------------------------------------------------------
    # Build per-well statistics
    # ------------------------------------------------------------------
    well_stats: dict[str, dict] = {}
    for well_id, grp in df.groupby("well_id"):
        n_normal = int((grp[LABEL_COL] == NORMAL_LBL).sum())
        n_fi     = int((grp[LABEL_COL] == FI_LBL).sum())
        p_tpt_m  = int(grp["P_TPT_missing"].sum())
        t_tpt_m  = int(grp["T_TPT_missing"].sum())
        p_mon_m  = int(grp["P_MON_CKP_missing"].sum())
        well_stats[well_id] = {
            "n_normal": n_normal,
            "n_fi":     n_fi,
            "n_total":  n_normal + n_fi,
            "P_TPT_missing_windows":    p_tpt_m,
            "T_TPT_missing_windows":    t_tpt_m,
            "P_MON_CKP_missing_windows": p_mon_m,
        }

    all_wells  = sorted(well_stats.keys())
    normal_wells = sorted(w for w, s in well_stats.items() if s["n_normal"] > 0)
    fi_wells     = sorted(w for w, s in well_stats.items() if s["n_fi"] > 0)

    print(f"\n  All wells ({len(all_wells)}): {all_wells}")
    print(f"  Normal-only wells:  {[w for w in normal_wells if w not in fi_wells]}")
    print(f"  FI-only wells:      {[w for w in fi_wells if w not in normal_wells]}")
    print(f"  Both-class wells:   {[w for w in all_wells if well_stats[w]['n_normal']>0 and well_stats[w]['n_fi']>0]}")

    # ------------------------------------------------------------------
    # Enumerate all subsets of wells as holdout (test)
    # Constraint: test must contain ≥ 1 normal well AND ≥ 1 FI well
    #             train must contain ≥ 1 normal well AND ≥ 1 FI well
    #             no overlap (guaranteed by construction)
    # ------------------------------------------------------------------
    print("\nEnumerating candidate splits ...")
    candidates: list[dict] = []

    for n_test in range(1, len(all_wells)):   # at least 1 well test
        for test_wells_tuple in combinations(all_wells, n_test):
            test_wells  = set(test_wells_tuple)
            train_wells = set(all_wells) - test_wells

            # Gather window counts
            test_normal = sum(well_stats[w]["n_normal"] for w in test_wells)
            test_fi     = sum(well_stats[w]["n_fi"]     for w in test_wells)
            train_normal = sum(well_stats[w]["n_normal"] for w in train_wells)
            train_fi     = sum(well_stats[w]["n_fi"]     for w in train_wells)

            # Both classes must be present in both sets
            if test_normal == 0 or test_fi == 0:
                continue
            if train_normal == 0 or train_fi == 0:
                continue

            test_total  = test_normal + test_fi
            train_total = train_normal + train_fi
            test_pct    = 100.0 * test_total / total

            # Test fraction within desired range
            if not (TEST_MIN * 100 <= test_pct <= TEST_MAX * 100):
                continue

            # Prefer ≥ 2 test wells (soft)
            meets_min_wells = len(test_wells) >= MIN_TEST_WELLS

            # Missingness flags
            ptpt_in_test  = any(w == PTPT_MISSING_WELL for w in test_wells)
            ptpt_in_train = any(w == PTPT_MISSING_WELL for w in train_wells)

            train_ratio = round(train_normal / train_fi, 2) if train_fi > 0 else float("inf")
            test_ratio  = round(test_normal  / test_fi,  2) if test_fi  > 0 else float("inf")

            candidates.append({
                "test_wells":    sorted(test_wells),
                "train_wells":   sorted(train_wells),
                "n_test_wells":  len(test_wells),
                "train_normal":  train_normal,
                "train_fi":      train_fi,
                "train_total":   train_total,
                "test_normal":   test_normal,
                "test_fi":       test_fi,
                "test_total":    test_total,
                "test_pct":      round(test_pct, 1),
                "train_imbalance": train_ratio,
                "test_imbalance":  test_ratio,
                "meets_min_wells": meets_min_wells,
                "ptpt_missing_in_test":  ptpt_in_test,
                "ptpt_missing_in_train": ptpt_in_train,
            })

    print(f"  {len(candidates)} valid candidates found")

    # ------------------------------------------------------------------
    # Score and rank candidates
    # ------------------------------------------------------------------
    # Score: prefer
    #   1. ≥ 2 test wells
    #   2. test_pct close to 20%
    #   3. lower test imbalance ratio
    #   4. WELL-00010 (P-TPT-missing) in TRAIN so its sensor gap doesn't create leakage
    def score(c: dict) -> tuple:
        min_wells_bonus  = 0 if c["meets_min_wells"] else 1       # lower = better
        pct_dist         = abs(c["test_pct"] - 20.0)              # lower = better
        test_imb         = c["test_imbalance"]                     # lower = better
        ptpt_test_pen    = 1 if c["ptpt_missing_in_test"] else 0   # lower = better
        return (min_wells_bonus, ptpt_test_pen, pct_dist, test_imb)

    candidates.sort(key=score)

    # ------------------------------------------------------------------
    # Print top-20 candidates
    # ------------------------------------------------------------------
    print("\nTop-20 candidates (sorted by score):")
    print(f"{'#':>3}  {'test_wells':<40}  {'test%':>6}  "
          f"{'tr_N':>6}  {'tr_FI':>6}  {'te_N':>6}  {'te_FI':>6}  "
          f"{'tr_imb':>7}  {'te_imb':>7}  {'ptpt_test':>9}")
    for i, c in enumerate(candidates[:20], 1):
        print(f"{i:>3}  {str(c['test_wells']):<40}  {c['test_pct']:>6.1f}  "
              f"{c['train_normal']:>6}  {c['train_fi']:>6}  "
              f"{c['test_normal']:>6}  {c['test_fi']:>6}  "
              f"{c['train_imbalance']:>7.2f}  {c['test_imbalance']:>7.2f}  "
              f"{'YES' if c['ptpt_missing_in_test'] else 'no':>9}")

    # ------------------------------------------------------------------
    # Choose primary and secondary
    # ------------------------------------------------------------------
    # Primary: best scoring (top candidate with ≥2 test wells, WELL-00010 in train)
    primary = None
    for c in candidates:
        if c["meets_min_wells"] and not c["ptpt_missing_in_test"]:
            primary = c
            break
    if primary is None:
        primary = candidates[0]

    # Secondary: best candidate that uses different test wells from primary
    secondary = None
    for c in candidates:
        if c == primary:
            continue
        if set(c["test_wells"]) != set(primary["test_wells"]):
            if c["meets_min_wells"]:
                secondary = c
                break
    if secondary is None:
        # Fallback: any different-test-wells candidate
        for c in candidates:
            if set(c["test_wells"]) != set(primary["test_wells"]):
                secondary = c
                break

    print(f"\nPrimary   split: test={primary['test_wells']}  test%={primary['test_pct']}")
    print(f"Secondary split: test={secondary['test_wells']}  test%={secondary['test_pct']}")

    # ------------------------------------------------------------------
    # Build the manifest (one row per well, tagged TRAIN/TEST for primary)
    # ------------------------------------------------------------------
    manifest_rows = []
    for well_id in sorted(well_stats.keys()):
        s = well_stats[well_id]
        split_tag = "TEST" if well_id in primary["test_wells"] else "TRAIN"
        classes = []
        if s["n_normal"] > 0:
            classes.append(NORMAL_LBL)
        if s["n_fi"] > 0:
            classes.append(FI_LBL)
        manifest_rows.append({
            "well_id":                  well_id,
            "split":                    split_tag,
            "classes_present_for_well": "+".join(classes),
            "n_normal_windows":         s["n_normal"],
            "n_flow_instability_windows": s["n_fi"],
            "P_TPT_missing_windows":    s["P_TPT_missing_windows"],
            "T_TPT_missing_windows":    s["T_TPT_missing_windows"],
            "P_MON_CKP_missing_windows": s["P_MON_CKP_missing_windows"],
        })

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(MANIFEST, index=False)
    print(f"\nSaved manifest → {MANIFEST}")

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    train_rows = manifest_df[manifest_df["split"] == "TRAIN"]
    test_rows  = manifest_df[manifest_df["split"] == "TEST"]
    overlap = set(train_rows["well_id"]) & set(test_rows["well_id"])
    train_has_normal = train_rows["n_normal_windows"].sum() > 0
    train_has_fi     = train_rows["n_flow_instability_windows"].sum() > 0
    test_has_normal  = test_rows["n_normal_windows"].sum() > 0
    test_has_fi      = test_rows["n_flow_instability_windows"].sum() > 0

    print("\n--- VERIFICATION ---")
    print(f"  train/test well overlap = {len(overlap)}  (expect 0)  {'✓' if len(overlap)==0 else '✗'}")
    print(f"  train has NORMAL        = {train_has_normal}  (expect True)  {'✓' if train_has_normal else '✗'}")
    print(f"  train has FI            = {train_has_fi}  (expect True)  {'✓' if train_has_fi else '✗'}")
    print(f"  test  has NORMAL        = {test_has_normal}  (expect True)  {'✓' if test_has_normal else '✗'}")
    print(f"  test  has FI            = {test_has_fi}  (expect True)  {'✓' if test_has_fi else '✗'}")
    all_ok = (len(overlap) == 0 and train_has_normal and train_has_fi
              and test_has_normal and test_has_fi)
    print(f"  All checks passed: {all_ok}")

    # ------------------------------------------------------------------
    # Build all-candidate table for the report (top-30)
    # ------------------------------------------------------------------
    cand_table_rows = []
    for i, c in enumerate(candidates[:30], 1):
        cand_table_rows.append({
            "#": i,
            "test_wells": " | ".join(c["test_wells"]),
            "n_test_wells": c["n_test_wells"],
            "test_%": c["test_pct"],
            "train_N": c["train_normal"],
            "train_FI": c["train_fi"],
            "test_N": c["test_normal"],
            "test_FI": c["test_fi"],
            "train_imb": c["train_imbalance"],
            "test_imb": c["test_imbalance"],
            "PTPT_in_test": "YES" if c["ptpt_missing_in_test"] else "no",
        })
    cand_df = pd.DataFrame(cand_table_rows)

    # ------------------------------------------------------------------
    # Markdown report
    # ------------------------------------------------------------------
    lines: list[str] = []
    lines.append("# 3W Binary Split Assessment\n")
    lines.append("Generated by: `src/build_split_manifest.py`\n")
    lines.append("")

    # ---- Section 0: dataset overview ----
    lines.append("## 0. Dataset Overview\n")
    lines.append("### FACT\n")
    n_norm_total = int((df[LABEL_COL] == NORMAL_LBL).sum())
    n_fi_total   = int((df[LABEL_COL] == FI_LBL).sum())
    lines.append(f"- Total windows: **{total:,}**\n")
    lines.append(f"- NORMAL: **{n_norm_total:,}**  |  FLOW_INSTABILITY: **{n_fi_total:,}**\n")
    lines.append(f"- Overall imbalance: **{round(n_norm_total/n_fi_total,2)}:1**\n")
    lines.append(f"- All wells: `{'`, `'.join(all_wells)}`\n")
    lines.append(f"- Normal-label wells: `{'`, `'.join(normal_wells)}`\n")
    lines.append(f"- FI-label wells: `{'`, `'.join(fi_wells)}`\n")
    lines.append(f"- Wells appearing in BOTH classes: "
                 f"`{'`, `'.join(w for w in all_wells if well_stats[w]['n_normal']>0 and well_stats[w]['n_fi']>0)}`\n")
    lines.append("")

    # Per-well table
    well_table = []
    for w in all_wells:
        s = well_stats[w]
        well_table.append({
            "well_id": w,
            "n_normal": s["n_normal"],
            "n_fi": s["n_fi"],
            "n_total": s["n_total"],
            "P_TPT_miss": s["P_TPT_missing_windows"],
            "T_TPT_miss": s["T_TPT_missing_windows"],
            "P_MON_CKP_miss": s["P_MON_CKP_missing_windows"],
        })
    lines.append(df_to_md(pd.DataFrame(well_table)))
    lines.append("")

    # ---- Section 1: constraint explanation ----
    lines.append("\n## 1. Split Constraints\n")
    lines.append(
        "A valid split must satisfy ALL of the following:\n"
        "1. Zero `well_id` overlap between train and test sets.\n"
        "2. Both NORMAL and FLOW_INSTABILITY present in train.\n"
        "3. Both NORMAL and FLOW_INSTABILITY present in test.\n"
        "4. Test set contains ≥ 2 unique wells where possible.\n"
        "5. Test fraction ≈ 12–35% of total windows.\n\n"
        "**Key structural challenge**: WELL-00001, WELL-00002, WELL-00004, WELL-00005, "
        "and WELL-00007 appear in BOTH the NORMAL and FLOW_INSTABILITY groups. "
        "Placing any of these wells in the test set removes both their normal AND "
        "flow-instability windows from training simultaneously.\n\n"
        "**P-TPT missingness flag**: WELL-00010 is the only well where `P-TPT` is "
        "completely absent (all 913 windows have zero P-TPT coverage). If WELL-00010 "
        "is placed in the test set, the test set will contain FI windows with no P-TPT "
        "data while the training set has P-TPT available. This could create a spurious "
        "missingness-based shortcut rather than testing on genuine out-of-distribution "
        "sensor patterns.\n"
    )

    # ---- Section 2: candidate enumeration ----
    lines.append("\n## 2. Candidate Splits (Top 30, Ranked)\n")
    lines.append("### FACT\n")
    lines.append(f"Total valid candidates found (12–35% test, both classes in both sets): "
                 f"**{len(candidates)}**\n\n")
    lines.append(df_to_md(cand_df))
    lines.append("")

    # ---- Section 3: recommended splits ----
    lines.append("\n## 3. Recommended Splits\n")

    # Primary
    lines.append("### Primary Split (First Baseline)\n")
    lines.append("#### FACT\n")
    lines.append(f"- **Test wells**: `{'`, `'.join(primary['test_wells'])}`\n")
    lines.append(f"- **Train wells**: `{'`, `'.join(primary['train_wells'])}`\n")
    lines.append(f"- Train NORMAL: {primary['train_normal']:,}  |  "
                 f"Train FI: {primary['train_fi']:,}  |  "
                 f"Train total: {primary['train_total']:,}\n")
    lines.append(f"- Test NORMAL: {primary['test_normal']:,}  |  "
                 f"Test FI: {primary['test_fi']:,}  |  "
                 f"Test total: {primary['test_total']:,}\n")
    lines.append(f"- Test %: **{primary['test_pct']:.1f}%**\n")
    lines.append(f"- Train imbalance (N:FI): **{primary['train_imbalance']}:1**\n")
    lines.append(f"- Test imbalance (N:FI): **{primary['test_imbalance']}:1**\n")
    lines.append(f"- WELL-00010 (P-TPT missing) in test: "
                 f"**{'YES ⚠' if primary['ptpt_missing_in_test'] else 'NO (in train)'}**\n")
    lines.append("\n#### INFERENCE\n")
    lines.append(
        "This split places WELL-00010 (the only well with zero P-TPT coverage) in the "
        "**training set**, so the test set contains only windows where P-TPT has real "
        "data. This prevents a missingness-pattern shortcut in evaluation. "
        "The test set uses wells that have both Normal and FI records, providing a "
        "genuine unseen-well generalisation test where the model must separate the two "
        "classes on an entirely unseen combination of well behaviour. "
        "The test fraction is in the target range.\n"
    )
    lines.append("\n#### RECOMMENDATION\n")
    lines.append(
        "Use this split as the **primary holdout** for the first baseline model evaluation.\n"
    )

    # Secondary
    lines.append("\n### Secondary Split (Robustness Check)\n")
    lines.append("#### FACT\n")
    lines.append(f"- **Test wells**: `{'`, `'.join(secondary['test_wells'])}`\n")
    lines.append(f"- **Train wells**: `{'`, `'.join(secondary['train_wells'])}`\n")
    lines.append(f"- Train NORMAL: {secondary['train_normal']:,}  |  "
                 f"Train FI: {secondary['train_fi']:,}  |  "
                 f"Train total: {secondary['train_total']:,}\n")
    lines.append(f"- Test NORMAL: {secondary['test_normal']:,}  |  "
                 f"Test FI: {secondary['test_fi']:,}  |  "
                 f"Test total: {secondary['test_total']:,}\n")
    lines.append(f"- Test %: **{secondary['test_pct']:.1f}%**\n")
    lines.append(f"- Train imbalance (N:FI): **{secondary['train_imbalance']}:1**\n")
    lines.append(f"- Test imbalance (N:FI): **{secondary['test_imbalance']}:1**\n")
    lines.append(f"- WELL-00010 (P-TPT missing) in test: "
                 f"**{'YES ⚠' if secondary['ptpt_missing_in_test'] else 'NO (in train)'}**\n")
    lines.append("\n#### INFERENCE\n")
    lines.append(
        "This split uses a different set of test wells, allowing the same model to be "
        "evaluated on a different held-out combination. Comparing primary and secondary "
        "results reveals whether performance is consistent across well subsets or "
        "sensitive to which specific wells are unseen.\n"
    )
    lines.append("\n#### RECOMMENDATION\n")
    lines.append(
        "Use this split as a **secondary robustness check** after the primary baseline "
        "model is built. If the two splits produce significantly different results, "
        "the dataset may be too small and well-heterogeneous for reliable generalisation.\n"
    )

    # ---- Section 4: missingness audit ----
    lines.append("\n## 4. Missingness Audit by Split\n")
    lines.append("### FACT\n")
    for split_label, split_wells in [("Primary TEST", primary["test_wells"]),
                                      ("Primary TRAIN", primary["train_wells"]),
                                      ("Secondary TEST", secondary["test_wells"]),
                                      ("Secondary TRAIN", secondary["train_wells"])]:
        m_rows = []
        for w in sorted(split_wells):
            s = well_stats[w]
            m_rows.append({
                "well_id": w,
                "P_TPT_miss": s["P_TPT_missing_windows"],
                "T_TPT_miss": s["T_TPT_missing_windows"],
                "P_MON_CKP_miss": s["P_MON_CKP_missing_windows"],
                "total_windows": s["n_total"],
            })
        m_df = pd.DataFrame(m_rows)
        lines.append(f"\n**{split_label}:**\n")
        lines.append(df_to_md(m_df))
        lines.append("")
        p_tpt_total = sum(s["P_TPT_missing_windows"] for w in split_wells for s in [well_stats[w]])
        lines.append(
            f"  P-TPT-missing windows in {split_label}: **{p_tpt_total}** "
            f"({'all from WELL-00010' if PTPT_MISSING_WELL in split_wells else 'none'})\n"
        )

    lines.append("\n### INFERENCE\n")
    lines.append(
        "**P_MON_CKP** is 100% missing for **WELL-00002** in both its NORMAL (5,898 windows) "
        "and FLOW_INSTABILITY (1,232 windows) records. It is fully present for all other "
        "wells. This missingness is **well-identity correlated** rather than class-correlated "
        "— both the NORMAL and FI records of WELL-00002 lack this sensor. The "
        "`P_MON_CKP_missing` indicator therefore encodes 'this is WELL-00002', not "
        "'this is a flow instability event'. Any split that holds WELL-00002 out of "
        "training while including it in test will expose the model to a sensor pattern "
        "it has never seen; conversely, holding it in training teaches the model that "
        "P_MON_CKP absence can appear in both classes equally.\n\n"
        "**P_TPT** is 100% missing for **WELL-00010** (913 FI windows) only. "
        "This is both well-identity and class-correlated: WELL-00010 appears only under "
        "FLOW_INSTABILITY, so placing it in the test set would expose the evaluator to "
        "FI windows with no P-TPT while training contains all P-TPT-present FI windows. "
        "Placing WELL-00010 in training is the safer choice for the first baseline.\n"
    )
    lines.append("\n### RECOMMENDATION\n")
    lines.append(
        "1. Run one ablation with all three missingness indicators removed to check "
        "whether the model is using them as well-identity proxies rather than genuine "
        "sensor-physics signals.\n"
        "2. The primary split keeps both WELL-00010 and WELL-00002 in training, which is "
        "the safest configuration: the model sees P-TPT-missing FI windows during "
        "training and is not evaluated on a sensor pattern it has never encountered.\n"
        "3. For the secondary split, verify which side WELL-00002 falls on and note the "
        "resulting P_MON_CKP coverage difference between train and test.\n"
    )

    # ---- Section 5: manifest summary ----
    lines.append("\n## 5. Split Manifest\n")
    lines.append("*Primary split assignment (used in `3w_binary_split_manifest.csv`):*\n")
    lines.append(df_to_md(manifest_df))
    lines.append("")

    # ---- Verification section ----
    lines.append("\n## 6. Verification\n")
    lines.append(f"- Train/test well overlap: **{len(overlap)}** (expect 0) {'✓' if len(overlap)==0 else '✗'}\n")
    lines.append(f"- Train has NORMAL: **{train_has_normal}** {'✓' if train_has_normal else '✗'}\n")
    lines.append(f"- Train has FLOW_INSTABILITY: **{train_has_fi}** {'✓' if train_has_fi else '✗'}\n")
    lines.append(f"- Test has NORMAL: **{test_has_normal}** {'✓' if test_has_normal else '✗'}\n")
    lines.append(f"- Test has FLOW_INSTABILITY: **{test_has_fi}** {'✓' if test_has_fi else '✗'}\n")
    lines.append(f"\n**All checks passed: {all_ok}**\n")

    ASSESS_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved assessment → {ASSESS_MD}")


if __name__ == "__main__":
    main()
