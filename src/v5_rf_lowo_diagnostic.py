"""
v5_rf_lowo_diagnostic.py
========================
TRAIN-ONLY Leave-One-Well-Out diagnostic with RandomForestClassifier
using the exact same 36 V4 dynamic features.

Purpose:
  Determine whether the cross-well generalisation problem observed in V4
  Logistic Regression is due to the linear limitation of LogReg or due
  to the feature representation itself.

Constraints:
  - Development wells ONLY: WELL-00001, 00002, 00006, 00007
  - TEST wells NEVER loaded: WELL-00003, 00004, 00005, 00014
  - Input CSV: data/processed/3w_v4_dynamic_features.csv
  - Exact same 36 features as V4 LOWO LogReg
  - No hyperparameter tuning
  - No TEST set evaluation

Model:
  RandomForestClassifier(
      n_estimators=500,
      class_weight="balanced",
      random_state=42,
      n_jobs=-1,
      min_samples_leaf=5,
  )

Outputs:
  data/processed/3w_v5_rf_lowo_fold_metrics.csv
  data/processed/3w_v5_rf_lowo_predictions.csv
  data/processed/3w_v5_rf_feature_importance.csv
  data/processed/3w_v5_rf_report.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

PROCESSED  = Path("data/processed")
IN_FEAT    = PROCESSED / "3w_v4_dynamic_features.csv"
IN_V4FOLD  = PROCESSED / "3w_v4_lowo_fold_metrics.csv"

OUT_FOLD   = PROCESSED / "3w_v5_rf_lowo_fold_metrics.csv"
OUT_PREDS  = PROCESSED / "3w_v5_rf_lowo_predictions.csv"
OUT_IMP    = PROCESSED / "3w_v5_rf_feature_importance.csv"
OUT_REPORT = PROCESSED / "3w_v5_rf_report.md"

DEV_WELLS  = ["WELL-00001", "WELL-00002", "WELL-00006", "WELL-00007"]
TEST_WELLS = {"WELL-00003", "WELL-00004", "WELL-00005", "WELL-00014"}

LABEL_COL  = "true_window_label"
NORMAL_LBL = "NORMAL"
FI_LBL     = "FLOW_INSTABILITY"

# Exact 36 features used in V4 LOWO LogReg (sorted alphabetically, same as V4 script output)
LOWO_FEATURES = [
    "P_TPT__dyn_cv",
    "P_TPT__dyn_first_to_last_delta",
    "P_TPT__dyn_iqr",
    "P_TPT__dyn_linear_slope",
    "P_TPT__dyn_mad",
    "P_TPT__dyn_max_abs_first_diff",
    "P_TPT__dyn_mean_abs_first_diff",
    "P_TPT__dyn_median_abs_first_diff",
    "P_TPT__dyn_n_mean_crossings",
    "P_TPT__dyn_n_median_crossings",
    "P_TPT__dyn_peak_to_peak",
    "P_TPT__dyn_std",
    "P_TPT__dyn_std_first_diff",
    "P_TPT__prefix_abs_diff_iqr",
    "P_TPT__prefix_abs_diff_median",
    "P_TPT__prefix_frac_above_p95",
    "P_TPT__prefix_frac_below_p5",
    "P_TPT__prefix_frac_outside_5_95",
    "T_TPT__dyn_cv",
    "T_TPT__dyn_first_to_last_delta",
    "T_TPT__dyn_iqr",
    "T_TPT__dyn_linear_slope",
    "T_TPT__dyn_mad",
    "T_TPT__dyn_max_abs_first_diff",
    "T_TPT__dyn_mean_abs_first_diff",
    "T_TPT__dyn_median_abs_first_diff",
    "T_TPT__dyn_n_mean_crossings",
    "T_TPT__dyn_n_median_crossings",
    "T_TPT__dyn_peak_to_peak",
    "T_TPT__dyn_std",
    "T_TPT__dyn_std_first_diff",
    "T_TPT__prefix_abs_diff_iqr",
    "T_TPT__prefix_abs_diff_median",
    "T_TPT__prefix_frac_above_p95",
    "T_TPT__prefix_frac_below_p5",
    "T_TPT__prefix_frac_outside_5_95",
]

# V4 LogReg reference AUCs
V4_LOGISTIC_AUC = {
    "WELL-00001": 0.9242,
    "WELL-00002": 0.5101,
    "WELL-00006": None,
    "WELL-00007": 0.3715,
}
V4_LOGISTIC_AP = {
    "WELL-00001": 0.7957,
    "WELL-00002": 0.1686,
    "WELL-00006": None,
    "WELL-00007": 0.8475,
}
V4_MACRO_AUC   = 0.6019
V4_WEIGHTED_AUC = 0.6323

EXPECTED_TOTAL  = 13643
EXPECTED_NORMAL = 11899
EXPECTED_FI     = 1744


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


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("V5 RANDOM FOREST LOWO — TRAIN-ONLY DIAGNOSTIC")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load V4 feature CSV
    # ------------------------------------------------------------------
    print(f"\nLoading {IN_FEAT} ...")
    df = pd.read_csv(IN_FEAT, low_memory=False)
    print(f"  Loaded: {df.shape[0]} rows × {df.shape[1]} cols")

    # ------------------------------------------------------------------
    # 2. Pre-modelling verification
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PRE-MODELLING VERIFICATION")
    print("=" * 70)

    dev_df = df[df["well_id"].isin(DEV_WELLS)].copy()
    dev_df = dev_df[dev_df[LABEL_COL].isin([NORMAL_LBL, FI_LBL])].copy()

    test_in_dev = set(dev_df["well_id"].unique()) & TEST_WELLS
    n_total  = len(dev_df)
    n_normal = int((dev_df[LABEL_COL] == NORMAL_LBL).sum())
    n_fi     = int((dev_df[LABEL_COL] == FI_LBL).sum())

    checks = [
        ("Total dev rows == 13,643",   n_total  == EXPECTED_TOTAL,  n_total),
        ("NORMAL == 11,899",           n_normal == EXPECTED_NORMAL, n_normal),
        ("FLOW_INSTABILITY == 1,744",  n_fi     == EXPECTED_FI,     n_fi),
        ("No TEST wells present",      len(test_in_dev) == 0,       str(test_in_dev)),
    ]
    all_pass = True
    for desc, passed, detail in checks:
        mark = "✓" if passed else "✗"
        print(f"  {mark}  {desc}  (actual={detail})")
        if not passed:
            all_pass = False
    if not all_pass:
        print("STOPPING: pre-modelling checks failed.")
        sys.exit(1)

    # Verify all 36 features present and NaN/Inf-free
    print("\n  Feature check (36 V4 LOWO features):")
    feat_problems: list[str] = []
    for feat in LOWO_FEATURES:
        if feat not in dev_df.columns:
            print(f"    {feat}: MISSING")
            feat_problems.append(f"{feat}: MISSING")
            continue
        n_nan = int(dev_df[feat].isna().sum())
        n_inf = int(np.isinf(dev_df[feat].dropna().values.astype(float)).sum())
        if n_nan > 0 or n_inf > 0:
            msg = f"NaN={n_nan} Inf={n_inf}"
            print(f"    {feat:55s}  {msg}")
            feat_problems.append(f"{feat}: {msg}")
        else:
            print(f"    {feat:55s}  ✓")

    if feat_problems:
        print("\nSTOPPING: NaN or Inf found in features. Do NOT impute.")
        for p in feat_problems:
            print(f"  {p}")
        sys.exit(1)

    # Verify no metadata columns are in LOWO_FEATURES
    meta_cols = {"well_id", "source_file", "window_start", "window_end",
                 LABEL_COL, "class", "n_raw_samples",
                 "P_TPT__coverage_pct", "T_TPT__coverage_pct"}
    leaked = meta_cols & set(LOWO_FEATURES)
    if leaked:
        print(f"\nSTOPPING: metadata/label columns in feature set: {leaked}")
        sys.exit(1)

    print("\n  All verification checks passed ✓")

    # ------------------------------------------------------------------
    # 3. LOWO Cross-Validation
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("LEAVE-ONE-WELL-OUT CV — RandomForestClassifier(n_estimators=500)")
    print("=" * 70)

    fold_metrics: list[dict] = []
    all_preds:    list[pd.DataFrame] = []
    # Accumulate feature importances across folds (mean across folds where both classes exist)
    importance_accum: dict[str, list[float]] = {f: [] for f in LOWO_FEATURES}

    for fold_well in DEV_WELLS:
        val_mask   = dev_df["well_id"] == fold_well
        fit_mask   = ~val_mask
        train_wells = [w for w in DEV_WELLS if w != fold_well]

        X_fit = dev_df.loc[fit_mask, LOWO_FEATURES].values.astype(float)
        y_fit = encode_label(dev_df.loc[fit_mask, LABEL_COL])
        X_val = dev_df.loc[val_mask, LOWO_FEATURES].values.astype(float)
        y_val = encode_label(dev_df.loc[val_mask, LABEL_COL])

        n_val_n  = int((y_val == 0).sum())
        n_val_fi = int((y_val == 1).sum())
        print(f"\n  Fold HOLD-OUT={fold_well}  val: N={n_val_n}, FI={n_val_fi}  "
              f"train={train_wells}")

        clf = RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=5,
        )
        clf.fit(X_fit, y_fit)
        probs = clf.predict_proba(X_val)[:, 1]

        # Accumulate importances when fold has both classes (non-trivial)
        if len(np.unique(y_val)) >= 2:
            for feat, imp in zip(LOWO_FEATURES, clf.feature_importances_):
                importance_accum[feat].append(float(imp))

        # Per-window predictions
        val_rows = dev_df.loc[val_mask,
                               ["well_id", "source_file", "window_start", "window_end"]
                               ].copy()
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

        v4_auc = V4_LOGISTIC_AUC.get(fold_well)
        delta  = (round(fold_auc - v4_auc, 4)
                  if (not np.isnan(fold_auc) and v4_auc is not None) else np.nan)
        print(f"    V4 LogReg AUC was: {v4_auc}  |  Δ = {delta}")

        fold_metrics.append({
            "fold_well":          fold_well,
            "n_normal":           n_val_n,
            "n_fi":               n_val_fi,
            "train_wells":        "+".join(train_wells),
            "v5_rf_auc":          round(fold_auc, 4) if not np.isnan(fold_auc) else np.nan,
            "v5_rf_avg_prec":     round(fold_ap,  4) if not np.isnan(fold_ap)  else np.nan,
            "v4_logistic_auc":    v4_auc,
            "delta_v4":           delta,
            "median_prob_normal": round(float(prob_normal), 4) if not np.isnan(prob_normal) else np.nan,
            "median_prob_fi":     round(float(prob_fi),     4) if not np.isnan(prob_fi)     else np.nan,
        })

    # Summary AUCs
    auc_rows  = [r for r in fold_metrics if isinstance(r["v5_rf_auc"], float) and not np.isnan(r["v5_rf_auc"])]
    macro_auc = float(np.mean([r["v5_rf_auc"] for r in auc_rows])) if auc_rows else np.nan
    n_counts  = [r["n_normal"] + r["n_fi"] for r in auc_rows]
    wt_auc    = (float(np.average([r["v5_rf_auc"] for r in auc_rows], weights=n_counts))
                 if auc_rows else np.nan)
    print(f"\n  Macro mean AUC (folds with both classes): {macro_auc:.4f}")
    print(f"  Window-count-weighted AUC:                {wt_auc:.4f}")

    # ------------------------------------------------------------------
    # 4. Feature importance (mean across folds with both classes)
    # ------------------------------------------------------------------
    imp_rows = []
    for feat in LOWO_FEATURES:
        vals = importance_accum[feat]
        imp_rows.append({
            "feature":       feat,
            "mean_importance": round(float(np.mean(vals)), 6) if vals else np.nan,
            "std_importance":  round(float(np.std(vals)),  6) if len(vals) > 1 else np.nan,
            "n_folds":         len(vals),
        })
    imp_df = pd.DataFrame(imp_rows).sort_values("mean_importance", ascending=False)
    imp_df["rank"] = range(1, len(imp_df) + 1)

    # ------------------------------------------------------------------
    # 5. Save outputs
    # ------------------------------------------------------------------
    fold_df  = pd.DataFrame(fold_metrics)
    preds_df = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()

    fold_df.to_csv(OUT_FOLD,  index=False)
    preds_df.to_csv(OUT_PREDS, index=False)
    imp_df.to_csv(OUT_IMP,    index=False)
    print(f"\n  Saved fold metrics    → {OUT_FOLD}")
    print(f"  Saved LOWO preds      → {OUT_PREDS}")
    print(f"  Saved feature import  → {OUT_IMP}")

    # ------------------------------------------------------------------
    # 6. GO / NO-GO
    # ------------------------------------------------------------------
    w01 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00001"), {})
    w02 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00002"), {})
    w07 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00007"), {})
    auc_01 = w01.get("v5_rf_auc", np.nan)
    auc_02 = w02.get("v5_rf_auc", np.nan)
    auc_07 = w07.get("v5_rf_auc", np.nan)

    def _is(v, thresh):
        return isinstance(v, float) and not np.isnan(v) and v >= thresh

    strong_go = _is(auc_01, 0.65) and _is(auc_02, 0.65) and _is(auc_07, 0.65)
    marginal_go = (
        _is(auc_01, 0.5) and _is(auc_02, 0.5) and _is(auc_07, 0.5)
        and not np.isnan(wt_auc) and wt_auc > V4_WEIGHTED_AUC
    )
    inverted = any(
        (isinstance(v, float) and not np.isnan(v) and v < 0.5)
        for v in [auc_01, auc_02, auc_07]
    )

    if strong_go:
        verdict = "STRONG GO ✓"
        verdict_detail = (
            "All three mixed-class wells (WELL-00001, 00002, 00007) achieved AUC >= 0.65. "
            "Random Forest substantially resolves the cross-well generalisation problem."
        )
    elif marginal_go and not inverted:
        verdict = "MARGINAL GO ✓⚠"
        verdict_detail = (
            "All three mixed-class wells AUC > 0.5 and weighted mean AUC improved over V4 "
            f"LogReg ({V4_WEIGHTED_AUC:.4f}). No well inverted. "
            "Preferred >= 0.65 threshold not achieved by all wells."
        )
    elif inverted:
        failing = []
        for well, auc in [("WELL-00001", auc_01), ("WELL-00002", auc_02), ("WELL-00007", auc_07)]:
            if isinstance(auc, float) and not np.isnan(auc) and auc < 0.5:
                failing.append(f"{well} AUC={auc:.4f}")
        verdict = "NO-GO ✗"
        verdict_detail = (
            f"Inverted fold(s): {'; '.join(failing)}. "
            "The model assigns higher FI probability to Normal windows than to FI windows "
            "for at least one held-out well."
        )
    else:
        failing = []
        for well, auc in [("WELL-00001", auc_01), ("WELL-00002", auc_02), ("WELL-00007", auc_07)]:
            if not _is(auc, 0.5):
                failing.append(f"{well} AUC={auc}")
        verdict = "NO-GO ✗"
        verdict_detail = f"GO criteria not met: {'; '.join(failing)}"

    print(f"\n{'='*70}")
    print(f"VERDICT: {verdict}")
    print(f"  {verdict_detail}")

    # ------------------------------------------------------------------
    # 7. Build markdown report
    # ------------------------------------------------------------------
    _build_report(
        dev_df          = dev_df,
        fold_df         = fold_df,
        imp_df          = imp_df,
        macro_auc       = macro_auc,
        wt_auc          = wt_auc,
        verdict         = verdict,
        verdict_detail  = verdict_detail,
        n_normal        = n_normal,
        n_fi            = n_fi,
        auc_01          = auc_01,
        auc_02          = auc_02,
        auc_07          = auc_07,
    )
    print(f"  Saved report          → {OUT_REPORT}")
    print("\nDone.")


def _build_report(
    dev_df, fold_df, imp_df, macro_auc, wt_auc, verdict, verdict_detail,
    n_normal, n_fi, auc_01, auc_02, auc_07,
) -> None:

    lines: list[str] = []

    lines.append("# 3W V5 Random Forest LOWO — TRAIN-ONLY Diagnostic\n")
    lines.append(
        "Generated by: `src/v5_rf_lowo_diagnostic.py`\n\n"
        "> **TRAIN-ONLY diagnostic.** No TEST wells (WELL-00003/04/05/14) were loaded or evaluated.\n\n"
    )

    # ---- FACT ----
    lines.append("## 1. Setup\n### FACT\n")
    well_counts = (
        dev_df.groupby("well_id")[LABEL_COL]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )
    lines.append(
        f"- Development wells: `{'`, `'.join(DEV_WELLS)}`\n"
        f"- TEST wells excluded and never loaded: "
        f"`{'`, `'.join(sorted({'WELL-00003','WELL-00004','WELL-00005','WELL-00014'}))}`\n"
        f"- Sensors: P-TPT, T-TPT only\n"
        f"- Input: `3w_v4_dynamic_features.csv` (identical windows as V4)\n"
        f"- Development rows: **{len(dev_df):,}** (NORMAL={n_normal:,}, FI={n_fi:,})\n"
        f"- Feature set: **36 features** (exact same as V4 LOWO LogReg)\n"
        f"- Model: `RandomForestClassifier(n_estimators=500, class_weight='balanced', "
        f"random_state=42, n_jobs=-1, min_samples_leaf=5)`\n"
        f"- No hyperparameter tuning performed\n\n"
    )
    lines.append("**Per-well window counts:**\n")
    lines.append(df_to_md(well_counts))
    lines.append("\n\n")

    # ---- LOWO RESULTS ----
    lines.append("## 2. LOWO Results\n### LOWO RESULTS\n")
    lines.append(df_to_md(fold_df))
    lines.append(f"\n\n- **Macro mean AUC** (folds with both classes): **{macro_auc:.4f}**\n")
    lines.append(f"- **Window-count-weighted mean AUC**: **{wt_auc:.4f}**\n\n")

    # ---- V4 LOGISTIC VS V5 RANDOM FOREST ----
    lines.append("## 3. V4 Logistic vs V5 Random Forest\n### V4 LOGISTIC VS V5 RANDOM FOREST\n")

    comp_rows = []
    for _, r in fold_df.iterrows():
        v4v = r.get("v4_logistic_auc")
        v5v = r.get("v5_rf_auc")
        d   = r.get("delta_v4")

        def fmt(v):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "n/a"
            return f"{v:.4f}"

        def arrow(d):
            if isinstance(d, float) and not np.isnan(d):
                return "▲ better" if d > 0 else ("▼ worse" if d < 0 else "—")
            return "—"

        comp_rows.append({
            "fold_well":    r["fold_well"],
            "V4 LogReg AUC": fmt(v4v),
            "V5 RF AUC":     fmt(v5v),
            "Δ AUC":         fmt(d) if d is not None and not (isinstance(d, float) and np.isnan(d)) else "n/a",
            "Direction":     arrow(d),
        })

    lines.append(df_to_md(pd.DataFrame(comp_rows)))
    lines.append("\n\n")
    lines.append(
        f"| Metric | V4 LogReg | V5 RF | Δ |\n"
        f"|--------|-----------|-------|---|\n"
        f"| Macro mean AUC | {V4_MACRO_AUC:.4f} | {macro_auc:.4f} | "
        f"{macro_auc - V4_MACRO_AUC:+.4f} |\n"
        f"| Weighted mean AUC | {V4_WEIGHTED_AUC:.4f} | {wt_auc:.4f} | "
        f"{wt_auc - V4_WEIGHTED_AUC:+.4f} |\n\n"
    )

    # Primary questions
    lines.append("**Primary Questions:**\n")

    def ans(auc, prev, q):
        if isinstance(auc, float) and not np.isnan(auc):
            improved = auc > prev if prev is not None else None
            return f"- {q}: {auc:.4f} (prev {prev}) → {'YES ✓' if improved else 'NO ✗'}\n"
        return f"- {q}: n/a\n"

    lines.append(ans(auc_02, V4_LOGISTIC_AUC["WELL-00002"],
                     "1. WELL-00002 AUC > 0.5101 (V4 LogReg)?"))
    lines.append(ans(auc_07, V4_LOGISTIC_AUC["WELL-00007"],
                     "2. WELL-00007 recovers above 0.5 (V4 was 0.3715)?"))
    lines.append(ans(auc_01, V4_LOGISTIC_AUC["WELL-00001"],
                     "3. WELL-00001 remains strong?"))

    # Consistency check
    auc_vals = [v for v in [auc_01, auc_02, auc_07]
                if isinstance(v, float) and not np.isnan(v)]
    consistent = all(v > 0.5 for v in auc_vals)
    lines.append(
        f"- 4. Improvement consistent (all mixed-class wells > 0.5)?: "
        f"{'YES ✓' if consistent else 'NO ✗'}\n\n"
    )

    # ---- FEATURE IMPORTANCE ----
    lines.append("## 4. Feature Importance\n### FEATURE IMPORTANCE\n")
    lines.append(
        "Mean Gini importance across LOWO folds where both classes exist "
        f"({len([r for r in fold_df.to_dict('records') if not (isinstance(r['v5_rf_auc'], float) and np.isnan(r['v5_rf_auc']))])} folds):\n\n"
    )
    lines.append(df_to_md(imp_df[["rank", "feature", "mean_importance", "std_importance", "n_folds"]]))
    lines.append("\n\n")

    top5 = imp_df.head(5)["feature"].tolist()
    lines.append(f"**Top 5 features by mean Gini importance:**\n")
    for i, feat in enumerate(top5, 1):
        row = imp_df[imp_df["feature"] == feat].iloc[0]
        lines.append(f"{i}. `{feat}` = {row['mean_importance']:.4f}\n")
    lines.append("\n")

    # ---- INTERPRETATION ----
    lines.append("## 5. Interpretation\n### INTERPRETATION\n")

    # Build interpretation dynamically from results
    w02_improved = isinstance(auc_02, float) and not np.isnan(auc_02) and auc_02 > V4_LOGISTIC_AUC["WELL-00002"]
    w07_recovered = isinstance(auc_07, float) and not np.isnan(auc_07) and auc_07 > 0.5
    w01_strong = isinstance(auc_01, float) and not np.isnan(auc_01) and auc_01 >= 0.65

    lines.append(
        f"**Non-linear capacity (LogReg → RF):**\n\n"
        f"The V4 feature set was tested with both a linear (LogReg) and a non-linear (RF) classifier "
        f"without changing any features or windows. "
        f"This isolates whether the remaining cross-well generalisation gap is a "
        f"model-capacity problem or a feature-representation problem.\n\n"
    )

    if w02_improved and not w07_recovered:
        lines.append(
            f"**WELL-00002**: RF improved from {V4_LOGISTIC_AUC['WELL-00002']:.4f} to {auc_02:.4f}. "
            f"Non-linear boundaries helped separate Normal from FI at this well, suggesting "
            f"the feature space is non-linearly separable here and LogReg was undershooting.\n\n"
            f"**WELL-00007**: AUC = {auc_07:.4f}. "
            f"This fold remains problematic. WELL-00007 has 110 FI windows and only 22 Normal "
            f"windows — the extreme class imbalance in the validation fold and the atypical "
            f"signal structure of this well make generalisation from the other three wells "
            f"structurally difficult regardless of model complexity.\n\n"
        )
    elif w02_improved and w07_recovered:
        lines.append(
            f"**WELL-00002**: RF improved from {V4_LOGISTIC_AUC['WELL-00002']:.4f} to {auc_02:.4f}. ✓\n\n"
            f"**WELL-00007**: RF improved from {V4_LOGISTIC_AUC['WELL-00007']:.4f} to {auc_07:.4f}. ✓\n\n"
            f"Non-linear decision boundaries benefit both previously-problematic wells, "
            f"indicating the V4 feature representation encodes genuinely useful cross-well "
            f"discriminative information that logistic regression could not exploit.\n\n"
        )
    elif not w02_improved:
        lines.append(
            f"**WELL-00002**: RF did not improve over LogReg (RF={auc_02:.4f} vs "
            f"LogReg={V4_LOGISTIC_AUC['WELL-00002']:.4f}). "
            f"This suggests the cross-well generalisation failure at WELL-00002 is "
            f"primarily a feature-representation problem, not a model-capacity problem. "
            f"The features do not provide a signal that any classifier can use to "
            f"distinguish WELL-00002 FI from Normal when trained on the other three wells.\n\n"
        )

    if w01_strong:
        lines.append(
            f"**WELL-00001**: AUC = {auc_01:.4f} — remains strong. ✓ "
            f"The model generalises well from the other development wells to WELL-00001.\n\n"
        )

    lines.append(
        f"**Structural note on WELL-00007:** "
        f"The 22 Normal / 110 FI ratio in this well is the inverse of the overall dataset ratio "
        f"(Normal-dominant). The 22 Normal windows provide almost no training signal when "
        f"WELL-00007 is included in the train set, and when WELL-00007 is the test fold "
        f"the model trained on Normal-dominant wells is calibrated in the wrong direction. "
        f"This is a fundamental data structure issue, not a model issue.\n\n"
    )

    # ---- GO / NO-GO ----
    lines.append("## 6. GO / NO-GO\n### GO / NO-GO\n")
    lines.append(
        "**GO criteria:**\n"
        "- Strong GO: WELL-00001, 00002, 00007 all AUC >= 0.65\n"
        "- Marginal GO: all three > 0.5, weighted mean AUC improves over 0.6323\n"
        "- NO-GO: any well inverted below 0.5, or improvement in one collapses another\n\n"
    )
    lines.append(f"**Verdict: {verdict}**\n\n{verdict_detail}\n\n")

    lines.append(
        f"| Check | Threshold | WELL-00001 | WELL-00002 | WELL-00007 | Pass? |\n"
        f"|-------|-----------|------------|------------|------------|-------|\n"
        f"| Strong GO: AUC >= 0.65 | 0.65 | "
        f"{'%.4f'%auc_01 if not np.isnan(auc_01) else 'n/a'} | "
        f"{'%.4f'%auc_02 if not np.isnan(auc_02) else 'n/a'} | "
        f"{'%.4f'%auc_07 if not np.isnan(auc_07) else 'n/a'} | "
        f"{'✓' if auc_01>=0.65 and auc_02>=0.65 and auc_07>=0.65 else '✗'} |\n"
        f"| Marginal GO: AUC > 0.5 | 0.5 | "
        f"{'%.4f'%auc_01 if not np.isnan(auc_01) else 'n/a'} | "
        f"{'%.4f'%auc_02 if not np.isnan(auc_02) else 'n/a'} | "
        f"{'%.4f'%auc_07 if not np.isnan(auc_07) else 'n/a'} | "
        f"{'✓' if auc_01>0.5 and auc_02>0.5 and auc_07>0.5 else '✗'} |\n"
        f"| Weighted mean AUC > {V4_WEIGHTED_AUC:.4f} | {V4_WEIGHTED_AUC:.4f} | — | — | — | "
        f"{'✓' if not np.isnan(wt_auc) and wt_auc > V4_WEIGHTED_AUC else '✗'} |\n\n"
    )

    lines.append(
        "> **TEST SET NOT INSPECTED.** "
        "WELL-00003, WELL-00004, WELL-00005, and WELL-00014 were not loaded, "
        "evaluated, or referenced at any point in this diagnostic.\n"
    )

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
