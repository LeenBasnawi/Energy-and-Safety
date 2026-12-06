"""
v3_lowo_diagnostic.py
=====================
TRAIN-ONLY Leave-One-Well-Out diagnostic for V3 relative features.

Purpose: determine whether causal pre-event-relative P-TPT/T-TPT features
resolve the WELL-00002 cross-well inversion observed with absolute features.

Does NOT touch TEST wells or select any threshold.

Inputs:
  data/processed/3w_binary_clean_candidate.csv
  data/processed/3w_relative_feature_candidate.csv
  data/processed/3w_pre_event_baseline_audit.csv

Outputs:
  data/processed/3w_v3_relative_features.csv
  data/processed/3w_v3_lowo_fold_metrics.csv
  data/processed/3w_v3_lowo_predictions.csv
  data/processed/3w_v3_lowo_report.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED  = Path("data/processed")

CAND_CSV   = PROCESSED / "3w_binary_clean_candidate.csv"
REL_CSV    = PROCESSED / "3w_relative_feature_candidate.csv"
AUDIT_CSV  = PROCESSED / "3w_pre_event_baseline_audit.csv"

OUT_FEAT   = PROCESSED / "3w_v3_relative_features.csv"
OUT_FOLD   = PROCESSED / "3w_v3_lowo_fold_metrics.csv"
OUT_PREDS  = PROCESSED / "3w_v3_lowo_predictions.csv"
OUT_REPORT = PROCESSED / "3w_v3_lowo_report.md"

TEST_WELLS = {"WELL-00003","WELL-00004","WELL-00005","WELL-00014"}
DEV_WELLS  = ["WELL-00001","WELL-00002","WELL-00006","WELL-00007"]

LABEL_COL  = "true_window_label"
NORMAL_LBL = "NORMAL"
FI_LBL     = "FLOW_INSTABILITY"

# Features from relative feature CSV
REL_FEATURES = [
    "P_TPT_rel_mean_delta",   "P_TPT_rel_median_delta",
    "P_TPT_rel_min_delta",    "P_TPT_rel_max_delta",
    "T_TPT_rel_mean_delta",   "T_TPT_rel_median_delta",
    "T_TPT_rel_min_delta",    "T_TPT_rel_max_delta",
]
# Two std_delta features (derived here from audit + candidate)
STD_FEATURES = ["P_TPT_rel_std_delta", "T_TPT_rel_std_delta"]
ALL_FEATURES = REL_FEATURES + STD_FEATURES

EXPECTED_DEV = {NORMAL_LBL: 11899, FI_LBL: 1744}

# Previous V2 absolute-feature LOWO fold AUCs (for comparison)
V2_FOLD_AUC = {
    "WELL-00001": 0.7478,
    "WELL-00002": 0.1098,
    "WELL-00006": None,    # Normal-only fold — AUC undefined
    "WELL-00007": 1.0000,
}


def encode_label(s: pd.Series) -> np.ndarray:
    return (s == FI_LBL).astype(int).values


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=5000, random_state=42,
        )),
    ])


def df_to_md(df: pd.DataFrame, max_rows: int = 100) -> str:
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


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load inputs
    # ------------------------------------------------------------------
    print("Loading inputs ...")
    cand   = pd.read_csv(CAND_CSV, low_memory=False)
    rel    = pd.read_csv(REL_CSV,  low_memory=False)
    audit  = pd.read_csv(AUDIT_CSV, low_memory=False)
    print(f"  cand: {cand.shape}  rel: {rel.shape}  audit: {audit.shape}")

    # ------------------------------------------------------------------
    # 2. Build join key and merge
    # ------------------------------------------------------------------
    # Merge relative features onto candidate using class + well_id + source_file + window_start
    cand["_key"] = (cand["class"].astype(str) + "|" +
                    cand["well_id"]             + "|" +
                    cand["source_file"]         + "|" +
                    cand["window_start"].astype(str))
    rel["_key"]  = (rel["class"].astype(str)   + "|" +
                    rel["well_id"]              + "|" +
                    rel["source_file"]          + "|" +
                    rel["window_start"].astype(str))

    rel_slim = rel[["_key"] + REL_FEATURES].drop_duplicates("_key")
    merged   = cand.merge(rel_slim, on="_key", how="left")
    assert len(merged) == len(cand), "Row count changed after merge"

    # ------------------------------------------------------------------
    # 3. Build std_delta features using audit baseline stats
    # ------------------------------------------------------------------
    # audit key: class + well_id + source_file
    audit_key = (audit["class"].astype(str) + "|" +
                 audit["well_id"]            + "|" +
                 audit["source_file"])
    audit_lookup = {}
    for _, row in audit.iterrows():
        k = row["class"], row["well_id"], row["source_file"]
        audit_lookup[k] = {
            "P_TPT_base_std": row.get("P_TPT_base_std", np.nan),
            "T_TPT_base_std": row.get("T_TPT_base_std", np.nan),
        }

    p_std_deltas = []
    t_std_deltas = []
    for _, row in merged.iterrows():
        k = (int(row["class"]), row["well_id"], row["source_file"])
        if k in audit_lookup:
            p_base = audit_lookup[k]["P_TPT_base_std"]
            t_base = audit_lookup[k]["T_TPT_base_std"]
        else:
            p_base = np.nan
            t_base = np.nan
        p_std_deltas.append(row.get("P_TPT__std", np.nan) - p_base
                            if pd.notna(p_base) and pd.notna(row.get("P_TPT__std", np.nan))
                            else np.nan)
        t_std_deltas.append(row.get("T_TPT__std", np.nan) - t_base
                            if pd.notna(t_base) and pd.notna(row.get("T_TPT__std", np.nan))
                            else np.nan)

    merged["P_TPT_rel_std_delta"] = p_std_deltas
    merged["T_TPT_rel_std_delta"] = t_std_deltas

    # ------------------------------------------------------------------
    # 4. Filter to dev wells, excluding TEST and WELL-00010
    # ------------------------------------------------------------------
    dev_df = merged[merged["well_id"].isin(DEV_WELLS)].copy()
    dev_df = dev_df[dev_df[LABEL_COL].isin([NORMAL_LBL, FI_LBL])].copy()

    # Verify no test wells
    test_in_dev = set(dev_df["well_id"].unique()) & TEST_WELLS
    if test_in_dev:
        print(f"STOPPING: TEST wells found in dev set: {test_in_dev}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 5. Verify exact expected dev row counts
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PRE-MODELLING VERIFICATION")
    print("=" * 60)

    actual = {
        NORMAL_LBL: int((dev_df[LABEL_COL] == NORMAL_LBL).sum()),
        FI_LBL:     int((dev_df[LABEL_COL] == FI_LBL).sum()),
    }
    checks = [
        ("Total dev rows == 13643", len(dev_df) == 13643, len(dev_df)),
        ("Dev NORMAL == 11899", actual[NORMAL_LBL] == EXPECTED_DEV[NORMAL_LBL], actual[NORMAL_LBL]),
        ("Dev FI == 1744",      actual[FI_LBL]     == EXPECTED_DEV[FI_LBL],     actual[FI_LBL]),
        ("No TEST wells in dev", len(test_in_dev) == 0, str(test_in_dev)),
    ]
    all_ok = True
    for desc, passed, detail in checks:
        mark = "✓" if passed else "✗"
        print(f"  {mark}  {desc}  (actual={detail})")
        if not passed:
            all_ok = False
    if not all_ok:
        print("STOPPING: pre-check failed.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 6. NaN / Inf check on features
    # ------------------------------------------------------------------
    print("\n  Feature NaN/Inf check:")
    nan_report = {}
    any_problem = False
    for feat in ALL_FEATURES:
        if feat not in dev_df.columns:
            print(f"    {feat}: MISSING from dataframe")
            any_problem = True
            nan_report[feat] = "MISSING"
            continue
        n_nan = int(dev_df[feat].isna().sum())
        n_inf = int(np.isinf(dev_df[feat].dropna().values.astype(float)).sum())
        status = "✓" if (n_nan == 0 and n_inf == 0) else f"NaN={n_nan} Inf={n_inf}"
        print(f"    {feat:35s}: {status}")
        if n_nan > 0 or n_inf > 0:
            any_problem = True
            nan_report[feat] = f"NaN={n_nan}, Inf={n_inf}"

    if any_problem:
        print("\nSTOPPING: NaN or Inf found in features. Report:")
        for f, v in nan_report.items():
            if v != "✓":
                print(f"  {f}: {v}")
        print("\nDo not silently impute. Investigate missing/infinite values.")
        sys.exit(1)

    print("\n  All verification checks passed.\n")

    # Save the full dev feature table
    out_cols = (["class", LABEL_COL, "well_id", "source_file",
                 "window_start", "window_end"] + ALL_FEATURES)
    dev_df[out_cols].to_csv(OUT_FEAT, index=False)
    print(f"  Saved V3 feature table → {OUT_FEAT}  ({len(dev_df)} rows)")

    # ------------------------------------------------------------------
    # 7. LOWO cross-validation
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("LEAVE-ONE-WELL-OUT CV (dev wells only)")
    print("=" * 60)

    fold_metrics = []
    all_preds    = []

    for fold_well in DEV_WELLS:
        val_mask = dev_df["well_id"] == fold_well
        fit_mask = ~val_mask
        train_wells = [w for w in DEV_WELLS if w != fold_well]

        X_fit = dev_df.loc[fit_mask, ALL_FEATURES].values.astype(float)
        y_fit = encode_label(dev_df.loc[fit_mask, LABEL_COL])
        X_val = dev_df.loc[val_mask, ALL_FEATURES].values.astype(float)
        y_val = encode_label(dev_df.loc[val_mask, LABEL_COL])

        n_val_n  = int((y_val == 0).sum())
        n_val_fi = int((y_val == 1).sum())
        print(f"\n  Fold HOLD-OUT={fold_well}  "
              f"val: N={n_val_n}, FI={n_val_fi}  "
              f"train_wells={train_wells}")

        pipe = make_pipeline()
        pipe.fit(X_fit, y_fit)
        probs = pipe.predict_proba(X_val)[:, 1]

        # Collect per-window predictions
        val_rows = dev_df.loc[val_mask, ["well_id","source_file","window_start","window_end"]].copy()
        val_rows["true_label"]   = [FI_LBL if y == 1 else NORMAL_LBL for y in y_val]
        val_rows["oof_prob_fi"]  = np.round(probs, 6)
        val_rows["fold_well"]    = fold_well
        all_preds.append(val_rows)

        # Fold metrics
        if len(np.unique(y_val)) < 2:
            fold_auc  = np.nan
            fold_ap   = np.nan
            print(f"    Single class in validation — AUC/AP not computed")
        else:
            fold_auc  = roc_auc_score(y_val, probs)
            fold_ap   = average_precision_score(y_val, probs)
            print(f"    Fold AUC = {fold_auc:.4f}  AP = {fold_ap:.4f}")

        prob_normal = np.median(probs[y_val == 0]) if n_val_n > 0 else np.nan
        prob_fi     = np.median(probs[y_val == 1]) if n_val_fi > 0 else np.nan
        print(f"    Median P(FI): Normal={prob_normal:.4f}  FI={prob_fi:.4f}"
              if not np.isnan(prob_normal) and not np.isnan(prob_fi)
              else f"    Median P(FI): Normal={prob_normal}  FI={prob_fi}")

        v2_auc = V2_FOLD_AUC.get(fold_well)
        delta  = round(fold_auc - v2_auc, 4) if (not np.isnan(fold_auc) and v2_auc is not None) else np.nan
        print(f"    V2 absolute AUC was: {v2_auc}  |  Δ = {delta}")

        fold_metrics.append({
            "fold_well":    fold_well,
            "n_normal":     n_val_n,
            "n_fi":         n_val_fi,
            "train_wells":  "+".join(train_wells),
            "v3_auc":       round(fold_auc, 4) if not np.isnan(fold_auc) else np.nan,
            "v3_avg_prec":  round(fold_ap,  4) if not np.isnan(fold_ap)  else np.nan,
            "v2_auc":       v2_auc,
            "delta_auc":    delta,
            "median_prob_normal": round(float(prob_normal), 4) if not np.isnan(prob_normal) else np.nan,
            "median_prob_fi":     round(float(prob_fi),     4) if not np.isnan(prob_fi)     else np.nan,
        })

    # Summary AUCs
    auc_rows  = [r for r in fold_metrics if not np.isnan(r["v3_auc"])]
    macro_auc = np.mean([r["v3_auc"] for r in auc_rows]) if auc_rows else np.nan
    n_counts  = [r["n_normal"] + r["n_fi"] for r in auc_rows]
    wt_auc    = (np.average([r["v3_auc"] for r in auc_rows], weights=n_counts)
                 if auc_rows else np.nan)
    print(f"\n  Macro mean AUC (folds with both classes): {macro_auc:.4f}")
    print(f"  Window-count-weighted AUC:                {wt_auc:.4f}")

    # Save outputs
    fold_df = pd.DataFrame(fold_metrics)
    fold_df.to_csv(OUT_FOLD, index=False)
    preds_df = pd.concat(all_preds, ignore_index=True)
    preds_df.to_csv(OUT_PREDS, index=False)
    print(f"\n  Saved fold metrics → {OUT_FOLD}")
    print(f"  Saved LOWO preds  → {OUT_PREDS}")

    # ------------------------------------------------------------------
    # 8. Build markdown report
    # ------------------------------------------------------------------
    well00002_v3   = next((r for r in fold_metrics if r["fold_well"] == "WELL-00002"), {})
    w02_v3_auc     = well00002_v3.get("v3_auc", np.nan)
    w02_v2_auc     = 0.1098
    inversion_fixed = (not np.isnan(w02_v3_auc) and float(w02_v3_auc) > 0.5)

    lines: list[str] = []
    lines.append("# 3W Baseline V3 — TRAIN-ONLY LOWO Diagnostic\n")
    lines.append(
        "Generated by: `src/v3_lowo_diagnostic.py`\n\n"
        "> TRAIN-ONLY diagnostic. No TEST wells (WELL-00003/04/05/14) were used.\n\n"
    )

    lines.append("## Setup\n### FACT\n")
    lines.append(
        f"- Development wells: `{'`, `'.join(DEV_WELLS)}`\n"
        f"- WELL-00010 excluded: P-TPT baseline unavailable\n"
        f"- Development rows: **{len(dev_df):,}** "
        f"(NORMAL={actual[NORMAL_LBL]:,}, FI={actual[FI_LBL]:,})\n"
        f"- Feature set: **{len(ALL_FEATURES)} relative features** "
        f"(8 delta features from relative CSV + 2 std_delta computed here)\n"
        f"- Features: `{'`, `'.join(ALL_FEATURES)}`\n"
    )

    lines.append("\n## Leakage Check\n### LEAKAGE CHECK\n")
    lines.append(
        "- No TEST wells included in any fold fitting or evaluation ✓\n"
        "- Relative features are computed from each file's NaN-prefix baseline, "
        "which always precedes `window_start` (confirmed in pre_event_baseline_audit.py) ✓\n"
        "- Baseline statistics (`P_TPT_base_std`, `T_TPT_base_std`) are joined by "
        "`class + well_id + source_file` — strictly source-file-level, no cross-file look-ahead ✓\n"
        "- All 10 features verified NaN-free and Inf-free before modelling ✓\n"
    )

    lines.append("\n## LOWO Results\n### LOWO RESULTS\n")
    lines.append(df_to_md(fold_df))
    lines.append(f"\n- **Macro mean AUC** (folds with both classes): **{macro_auc:.4f}**\n")
    lines.append(f"- **Window-count-weighted mean AUC**: **{wt_auc:.4f}**\n")

    lines.append("\n## Comparison with V2 Absolute Features\n### COMPARISON WITH V2 ABSOLUTE FEATURES\n")
    lines.append(
        "| Fold (held-out well) | V2 Absolute AUC | V3 Relative AUC | Δ AUC | Direction |\n"
        "|----------------------|----------------|----------------|-------|----------|\n"
    )
    for r in fold_metrics:
        v2v = r["v2_auc"]
        v3v = r["v3_auc"]
        d   = r["delta_auc"]
        if v2v is None:
            line = f"| {r['fold_well']} | n/a (single class) | {v3v} | n/a | — |\n"
        elif np.isnan(v3v):
            line = f"| {r['fold_well']} | {v2v} | n/a (single class) | n/a | — |\n"
        else:
            arrow = "▲ better" if float(d) > 0 else ("▼ worse" if float(d) < 0 else "—")
            line  = f"| {r['fold_well']} | {v2v} | {v3v} | {d:+.4f} | {arrow} |\n"
        lines.append(line)
    lines.append("")

    lines.append("\n## Interpretation\n### INTERPRETATION\n")

    # WELL-00002 verdict
    if not np.isnan(w02_v3_auc):
        if inversion_fixed:
            lines.append(
                f"**WELL-00002 inversion STATUS: RESOLVED** ✓\n\n"
                f"V2 absolute-feature fold AUC = {w02_v2_auc:.4f} (severely inverted, below 0.5).\n"
                f"V3 relative-feature fold AUC = {w02_v3_auc:.4f} (correctly oriented, above 0.5).\n\n"
                f"The cross-well P-TPT distribution inversion is eliminated by normalising "
                f"each window's P-TPT features relative to its own source file's pre-event baseline. "
                f"The model trained on other wells can now correctly rank WELL-00002 FI windows "
                f"above WELL-00002 Normal windows.\n"
            )
        else:
            lines.append(
                f"**WELL-00002 inversion STATUS: NOT RESOLVED** ✗\n\n"
                f"V2 absolute-feature fold AUC = {w02_v2_auc:.4f}.\n"
                f"V3 relative-feature fold AUC = {w02_v3_auc:.4f}.\n\n"
                f"The fold AUC remains {'below' if float(w02_v3_auc) < 0.5 else 'at or near'} 0.5. "
                f"Relative features have {'worsened' if float(w02_v3_auc) < w02_v2_auc else 'not substantially improved'} "
                f"the cross-well generalisation for WELL-00002. "
                f"Further investigation is needed before training a final V3 model.\n"
            )
    else:
        lines.append("*WELL-00002 AUC not computed — single class in validation fold.*\n")

    # GO / NO-GO
    lines.append("\n## GO / NO-GO Recommendation\n### GO / NO-GO RECOMMENDATION\n")
    well01_v3 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00001"), {})
    well07_v3 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00007"), {})

    auc_01_v3 = well01_v3.get("v3_auc", np.nan)
    auc_07_v3 = well07_v3.get("v3_auc", np.nan)

    # Heuristic: GO if WELL-00002 AUC > 0.5 AND neither WELL-00001 nor WELL-00007
    # collapsed catastrophically (stayed > 0.5 or only one class exists)
    w01_ok = np.isnan(auc_01_v3) or float(auc_01_v3) > 0.5
    w07_ok = np.isnan(auc_07_v3) or float(auc_07_v3) > 0.5

    if inversion_fixed and w01_ok and w07_ok:
        verdict = "**GO** ✓"
        reason  = (
            "WELL-00002 inversion is resolved (AUC > 0.5), and no other fold "
            "collapsed catastrophically. Train a final V3 model on all development "
            "wells using relative features, then apply it once to the held-out TEST set.\n"
        )
    elif inversion_fixed and not (w01_ok and w07_ok):
        verdict = "**CONDITIONAL GO** ⚠"
        reason  = (
            "WELL-00002 inversion is resolved, but at least one other fold degraded "
            "significantly. Investigate whether the relative features destabilise the "
            "other-well predictions before training the final V3 model.\n"
        )
    else:
        verdict = "**NO-GO** ✗"
        reason  = (
            "WELL-00002 AUC did not exceed 0.5. Relative features alone do not resolve "
            "the cross-well inversion. Do not train a final V3 model until the root cause "
            "is further investigated (e.g. longer feature windows, per-well amplitude "
            "normalisation, additional sensors).\n"
        )

    lines.append(f"{verdict}\n\n{reason}")

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Saved report → {OUT_REPORT}")
    print(f"\nVerdict: {verdict.replace('**','').replace('✓','').replace('✗','').replace('⚠','').strip()}")
    print(f"WELL-00002 V3 AUC: {w02_v3_auc}  (V2 was {w02_v2_auc})")


if __name__ == "__main__":
    main()
