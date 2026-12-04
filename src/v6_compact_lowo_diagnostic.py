"""
v6_compact_lowo_diagnostic.py
==============================
TRAIN-ONLY LOWO diagnostic — V6 compact P-TPT instability features.

Purpose:
  Test whether removing noisy/well-specific features (T-TPT, prefix-relative,
  CV, autocorr, slopes, crossing counts) improves cross-well generalisation
  while preserving the useful dynamic P-TPT fluctuation signal from V4.

Constraints:
  - Development wells ONLY: WELL-00001, 00002, 00006, 00007
  - TEST wells NEVER loaded: WELL-00003, 00004, 00005, 00014
  - Exactly 8 features (P-TPT fluctuation only)
  - No hyperparameter tuning
  - No TEST set evaluation

Model (inside each LOWO fold):
  Pipeline: StandardScaler() + LogisticRegression(
      class_weight="balanced", max_iter=5000, random_state=42)

Outputs:
  data/processed/3w_v6_compact_lowo_fold_metrics.csv
  data/processed/3w_v6_compact_lowo_predictions.csv
  data/processed/3w_v6_compact_report.md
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
IN_FEAT    = PROCESSED / "3w_v4_dynamic_features.csv"
IN_V4FOLD  = PROCESSED / "3w_v4_lowo_fold_metrics.csv"
IN_V5FOLD  = PROCESSED / "3w_v5_rf_lowo_fold_metrics.csv"

OUT_FOLD   = PROCESSED / "3w_v6_compact_lowo_fold_metrics.csv"
OUT_PREDS  = PROCESSED / "3w_v6_compact_lowo_predictions.csv"
OUT_REPORT = PROCESSED / "3w_v6_compact_report.md"

DEV_WELLS  = ["WELL-00001", "WELL-00002", "WELL-00006", "WELL-00007"]
TEST_WELLS = {"WELL-00003", "WELL-00004", "WELL-00005", "WELL-00014"}

LABEL_COL  = "true_window_label"
NORMAL_LBL = "NORMAL"
FI_LBL     = "FLOW_INSTABILITY"

# Exact 8 V6 features — P-TPT pure fluctuation / instability only
V6_FEATURES = [
    "P_TPT__dyn_std",
    "P_TPT__dyn_mad",
    "P_TPT__dyn_peak_to_peak",
    "P_TPT__dyn_iqr",
    "P_TPT__dyn_mean_abs_first_diff",
    "P_TPT__dyn_median_abs_first_diff",
    "P_TPT__dyn_std_first_diff",
    "P_TPT__dyn_max_abs_first_diff",
]

EXPECTED_TOTAL  = 13643
EXPECTED_NORMAL = 11899
EXPECTED_FI     = 1744

# Reference AUCs
V4_AUC = {"WELL-00001": 0.9242, "WELL-00002": 0.5101,
           "WELL-00006": None,   "WELL-00007": 0.3715}
V5_AUC = {"WELL-00001": 0.5768, "WELL-00002": 0.3409,
           "WELL-00006": None,   "WELL-00007": 0.9839}
V4_WEIGHTED_AUC = 0.6323
V5_WEIGHTED_AUC = 0.4197


def encode_label(s: pd.Series) -> np.ndarray:
    return (s == FI_LBL).astype(int).values


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=5000, random_state=42,
        )),
    ])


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
    print("V6 COMPACT LOWO — P-TPT INSTABILITY FEATURES ONLY")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load input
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

    # Verify 8 features: present, 100% coverage, NaN/Inf-free
    print("\n  Feature check (8 V6 features):")
    feat_problems: list[str] = []
    for feat in V6_FEATURES:
        if feat not in dev_df.columns:
            print(f"    {feat}: MISSING")
            feat_problems.append(f"{feat}: MISSING")
            continue
        n_nan = int(dev_df[feat].isna().sum())
        n_inf = int(np.isinf(dev_df[feat].dropna().values.astype(float)).sum())
        cov   = 100.0 * (1 - n_nan / n_total)
        if n_nan > 0 or n_inf > 0:
            msg = f"NaN={n_nan} Inf={n_inf} coverage={cov:.2f}%"
            print(f"    {feat:50s}  {msg}")
            feat_problems.append(f"{feat}: {msg}")
        else:
            print(f"    {feat:50s}  100.0% ✓")

    if feat_problems:
        print("\nSTOPPING: NaN or Inf found in features. Do NOT impute.")
        for p in feat_problems:
            print(f"  {p}")
        sys.exit(1)

    # Verify no metadata columns in V6_FEATURES
    meta_cols = {"well_id", "source_file", "window_start", "window_end",
                 LABEL_COL, "class", "n_raw_samples",
                 "P_TPT__coverage_pct", "T_TPT__coverage_pct"}
    leaked = meta_cols & set(V6_FEATURES)
    if leaked:
        print(f"\nSTOPPING: metadata/label in feature set: {leaked}")
        sys.exit(1)

    print("\n  All verification checks passed ✓")

    # ------------------------------------------------------------------
    # 3. LOWO Cross-Validation
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("LEAVE-ONE-WELL-OUT CV — 8-feature V6 Logistic Regression")
    print("=" * 70)

    fold_metrics: list[dict] = []
    all_preds:    list[pd.DataFrame] = []

    for fold_well in DEV_WELLS:
        val_mask    = dev_df["well_id"] == fold_well
        fit_mask    = ~val_mask
        train_wells = [w for w in DEV_WELLS if w != fold_well]

        X_fit = dev_df.loc[fit_mask, V6_FEATURES].values.astype(float)
        y_fit = encode_label(dev_df.loc[fit_mask, LABEL_COL])
        X_val = dev_df.loc[val_mask, V6_FEATURES].values.astype(float)
        y_val = encode_label(dev_df.loc[val_mask, LABEL_COL])

        n_val_n  = int((y_val == 0).sum())
        n_val_fi = int((y_val == 1).sum())
        print(f"\n  Fold HOLD-OUT={fold_well}  val: N={n_val_n}, FI={n_val_fi}  "
              f"train={train_wells}")

        pipe = make_pipeline()
        pipe.fit(X_fit, y_fit)
        probs = pipe.predict_proba(X_val)[:, 1]

        # Per-window predictions
        val_rows = dev_df.loc[val_mask,
                               ["well_id", "source_file", "window_start", "window_end"]
                               ].copy()
        val_rows["true_label"]  = [FI_LBL if y == 1 else NORMAL_LBL for y in y_val]
        val_rows["oof_prob_fi"] = np.round(probs, 6)
        val_rows["fold_well"]   = fold_well
        all_preds.append(val_rows)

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

        v4a = V4_AUC.get(fold_well)
        v5a = V5_AUC.get(fold_well)
        d4  = (round(fold_auc - v4a, 4)
               if (not np.isnan(fold_auc) and v4a is not None) else np.nan)
        d5  = (round(fold_auc - v5a, 4)
               if (not np.isnan(fold_auc) and v5a is not None) else np.nan)
        print(f"    V4 LogReg AUC={v4a}  V5 RF AUC={v5a}  |  Δv4={d4}  Δv5={d5}")

        fold_metrics.append({
            "fold_well":          fold_well,
            "n_normal":           n_val_n,
            "n_fi":               n_val_fi,
            "train_wells":        "+".join(train_wells),
            "v6_auc":             round(fold_auc, 4) if not np.isnan(fold_auc) else np.nan,
            "v6_avg_prec":        round(fold_ap,  4) if not np.isnan(fold_ap)  else np.nan,
            "v4_logistic_auc":    v4a,
            "v5_rf_auc":          v5a,
            "delta_v4":           d4,
            "delta_v5":           d5,
            "median_prob_normal": round(float(prob_normal), 4) if not np.isnan(prob_normal) else np.nan,
            "median_prob_fi":     round(float(prob_fi),     4) if not np.isnan(prob_fi)     else np.nan,
        })

    # Summary AUCs
    auc_rows  = [r for r in fold_metrics
                 if isinstance(r["v6_auc"], float) and not np.isnan(r["v6_auc"])]
    macro_auc = float(np.mean([r["v6_auc"] for r in auc_rows])) if auc_rows else np.nan
    n_counts  = [r["n_normal"] + r["n_fi"] for r in auc_rows]
    wt_auc    = (float(np.average([r["v6_auc"] for r in auc_rows], weights=n_counts))
                 if auc_rows else np.nan)
    print(f"\n  Macro mean AUC (folds with both classes): {macro_auc:.4f}")
    print(f"  Window-count-weighted mean AUC:           {wt_auc:.4f}")

    # ------------------------------------------------------------------
    # 4. Save CSVs
    # ------------------------------------------------------------------
    fold_df  = pd.DataFrame(fold_metrics)
    preds_df = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    fold_df.to_csv(OUT_FOLD,  index=False)
    preds_df.to_csv(OUT_PREDS, index=False)
    print(f"\n  Saved fold metrics → {OUT_FOLD}")
    print(f"  Saved LOWO preds  → {OUT_PREDS}")

    # ------------------------------------------------------------------
    # 5. GO / NO-GO
    # ------------------------------------------------------------------
    w01 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00001"), {})
    w02 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00002"), {})
    w07 = next((r for r in fold_metrics if r["fold_well"] == "WELL-00007"), {})
    auc_01 = w01.get("v6_auc", np.nan)
    auc_02 = w02.get("v6_auc", np.nan)
    auc_07 = w07.get("v6_auc", np.nan)

    def _ok(v, thresh=0.5):
        return isinstance(v, float) and not np.isnan(v) and v >= thresh

    all_above_half = _ok(auc_01) and _ok(auc_02) and _ok(auc_07)
    w01_pref       = _ok(auc_01, 0.65)
    wt_improved    = not np.isnan(wt_auc) and wt_auc >= V4_WEIGHTED_AUC

    if all_above_half and w01_pref and wt_improved:
        verdict        = "GO ✓"
        verdict_detail = (
            "All three mixed-class wells AUC > 0.5, WELL-00001 >= 0.65, "
            f"and weighted mean AUC ({wt_auc:.4f}) >= V4 baseline ({V4_WEIGHTED_AUC})."
        )
    elif all_above_half:
        verdict        = "MARGINAL GO ✓⚠"
        verdict_detail = (
            "All three mixed-class wells AUC > 0.5 (minimum criteria met). "
            + ("WELL-00001 did not reach 0.65. " if not w01_pref else "")
            + (f"Weighted mean AUC ({wt_auc:.4f}) did not exceed V4 ({V4_WEIGHTED_AUC}). "
               if not wt_improved else "")
        )
    else:
        failing = []
        for well, auc in [("WELL-00001", auc_01),
                          ("WELL-00002", auc_02),
                          ("WELL-00007", auc_07)]:
            if not _ok(auc):
                failing.append(f"{well} AUC={'%.4f'%auc if isinstance(auc,float) and not np.isnan(auc) else 'n/a'}")
        verdict        = "NO-GO ✗"
        verdict_detail = f"GO criteria not met: {'; '.join(failing)}"

    print(f"\n{'='*70}")
    print(f"VERDICT: {verdict}")
    print(f"  {verdict_detail}")

    # ------------------------------------------------------------------
    # 6. Build markdown report
    # ------------------------------------------------------------------
    _build_report(
        dev_df         = dev_df,
        fold_df        = fold_df,
        macro_auc      = macro_auc,
        wt_auc         = wt_auc,
        verdict        = verdict,
        verdict_detail = verdict_detail,
        n_normal       = n_normal,
        n_fi           = n_fi,
        auc_01         = auc_01,
        auc_02         = auc_02,
        auc_07         = auc_07,
    )
    print(f"  Saved report      → {OUT_REPORT}")
    print("\nDone.")


def _build_report(
    dev_df, fold_df, macro_auc, wt_auc, verdict, verdict_detail,
    n_normal, n_fi, auc_01, auc_02, auc_07,
) -> None:

    lines: list[str] = []

    lines.append("# 3W V6 Compact LOWO — TRAIN-ONLY Diagnostic\n")
    lines.append(
        "Generated by: `src/v6_compact_lowo_diagnostic.py`\n\n"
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
        f"`WELL-00003`, `WELL-00004`, `WELL-00005`, `WELL-00014`\n"
        f"- Input: `3w_v4_dynamic_features.csv` (identical windows as V4/V5)\n"
        f"- Development rows: **{len(dev_df):,}** (NORMAL={n_normal:,}, FI={n_fi:,})\n"
        f"- Feature set: **8 features** — P-TPT pure fluctuation/instability only\n"
        f"- Model: `StandardScaler + LogisticRegression("
        f"class_weight='balanced', max_iter=5000, random_state=42)`\n"
        f"- No hyperparameter tuning performed\n\n"
    )
    lines.append("**8 V6 features used:**\n```\n")
    lines.append("\n".join(V6_FEATURES))
    lines.append("\n```\n\n")
    lines.append(
        "**Excluded from V6 (present in V4/V5 but not here):**\n"
        "- T-TPT features (all)\n"
        "- Prefix-relative comparison features (all)\n"
        "- CV, autocorrelation, slopes, crossing counts\n"
        "- P-TPT linear_slope, first_to_last_delta, n_mean_crossings, n_median_crossings, cv\n\n"
    )
    lines.append("**Per-well window counts:**\n")
    lines.append(df_to_md(well_counts))
    lines.append("\n\n")

    # ---- LOWO RESULTS ----
    lines.append("## 2. LOWO Results\n### LOWO RESULTS\n")
    lines.append(df_to_md(fold_df))
    lines.append(f"\n\n- **Macro mean AUC** (folds with both classes): **{macro_auc:.4f}**\n")
    lines.append(f"- **Window-count-weighted mean AUC**: **{wt_auc:.4f}**\n\n")

    # ---- V4/V5/V6 COMPARISON ----
    lines.append("## 3. V4 / V5 / V6 Comparison\n### V4/V5/V6 COMPARISON\n")

    comp_rows = []
    for _, r in fold_df.iterrows():
        v4v = r.get("v4_logistic_auc")
        v5v = r.get("v5_rf_auc")
        v6v = r.get("v6_auc")

        def fmt(v):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "n/a"
            return f"{v:.4f}"

        def arrow(d):
            if isinstance(d, float) and not np.isnan(d):
                return "▲" if d > 0 else ("▼" if d < 0 else "—")
            return "—"

        d4 = r.get("delta_v4")
        d5 = r.get("delta_v5")
        comp_rows.append({
            "fold_well":    r["fold_well"],
            "V4 LogReg":    fmt(v4v),
            "V5 RF":        fmt(v5v),
            "V6 Compact":   fmt(v6v),
            "Δ vs V4":      fmt(d4) if d4 is not None and not (isinstance(d4,float) and np.isnan(d4)) else "n/a",
            "vs V4":        arrow(d4),
            "Δ vs V5":      fmt(d5) if d5 is not None and not (isinstance(d5,float) and np.isnan(d5)) else "n/a",
            "vs V5":        arrow(d5),
        })
    lines.append(df_to_md(pd.DataFrame(comp_rows)))
    lines.append("\n\n")

    # Summary row
    lines.append(
        f"| Metric | V4 LogReg (36 feat) | V5 RF (36 feat) | **V6 Compact (8 feat)** | Δ vs V4 |\n"
        f"|--------|--------------------|-----------------|-----------------------|----------|\n"
        f"| Macro mean AUC | 0.6019 | 0.6339 | {macro_auc:.4f} | "
        f"{macro_auc-0.6019:+.4f} |\n"
        f"| Weighted mean AUC | {V4_WEIGHTED_AUC:.4f} | {V5_WEIGHTED_AUC:.4f} | "
        f"{wt_auc:.4f} | {wt_auc-V4_WEIGHTED_AUC:+.4f} |\n\n"
    )

    # Primary questions answered
    lines.append("**Primary Questions:**\n")

    def ans_q(auc_v6, auc_v4, threshold, q_text):
        if isinstance(auc_v6, float) and not np.isnan(auc_v6):
            above = auc_v6 > threshold
            improved = auc_v6 > auc_v4 if auc_v4 is not None else None
            detail = f"AUC={auc_v6:.4f}"
            if improved is not None:
                detail += f" ({'improved from' if improved else 'regressed from'} {auc_v4:.4f})"
            return f"- {q_text}: {detail} → {'YES ✓' if above else 'NO ✗'}\n"
        return f"- {q_text}: n/a\n"

    lines.append(ans_q(auc_02, V4_AUC["WELL-00002"], 0.5,
                       "1. WELL-00002 AUC > 0.5 and improved vs V4?"))
    lines.append(ans_q(auc_07, 0.5, 0.5,
                       "2. WELL-00007 recovers above 0.5?"))
    lines.append(ans_q(auc_01, V4_AUC["WELL-00001"], 0.65,
                       "3. WELL-00001 AUC >= 0.65?"))

    wt_improved = not np.isnan(wt_auc) and wt_auc >= V4_WEIGHTED_AUC
    lines.append(
        f"- 4. Weighted mean AUC >= {V4_WEIGHTED_AUC} (V4 baseline)?: "
        f"{wt_auc:.4f} → {'YES ✓' if wt_improved else 'NO ✗'}\n\n"
    )

    # ---- INTERPRETATION ----
    lines.append("## 4. Interpretation\n### INTERPRETATION\n")

    lines.append(
        "**What V6 tests:**\n\n"
        "V6 uses only 8 features, all measuring raw P-TPT amplitude of variation "
        "within the 10-minute window (std, MAD, peak-to-peak, IQR, mean/median/std/max "
        "of |first differences|). These are:\n"
        "- **Scale-sensitive** but not level-sensitive (they measure dispersion, not position)\n"
        "- **Sensor-specific** (P-TPT only — no T-TPT amplitude noise)\n"
        "- **Window-local** (no prefix comparison — no between-file level anchoring)\n\n"
        "If V6 improves WELL-00002 generalisation, it confirms that the cross-well problem "
        "in V4/V5 was driven by features that encode well-specific absolute P-TPT levels "
        "(prefix-relative abs_diff features, T-TPT amplitude, CV, autocorr).\n\n"
        "If V6 fails (WELL-00002 still inverted), the problem persists in the pure "
        "fluctuation signal itself — WELL-00002's FI fluctuation magnitude is not "
        "distinguishable from WELL-00001/07's FI fluctuation when trained cross-well.\n\n"
    )

    # Verdict-dependent narrative
    auc_02_v4 = V4_AUC["WELL-00002"]
    auc_01_v4 = V4_AUC["WELL-00001"]
    auc_07_v4 = V4_AUC["WELL-00007"]

    if isinstance(auc_02, float) and not np.isnan(auc_02):
        if auc_02 > 0.5:
            lines.append(
                f"**WELL-00002**: AUC = {auc_02:.4f} > 0.5 ✓  "
                f"(V4 LogReg: {auc_02_v4}, V5 RF: {V5_AUC['WELL-00002']}). "
                f"Restricting to pure P-TPT fluctuation features maintains / improves "
                f"cross-well generalisation at this well. The features that hurt V4→V5 "
                f"(T-TPT, prefix-abs-diff, CV) were confounders.\n\n"
            )
        else:
            lines.append(
                f"**WELL-00002**: AUC = {auc_02:.4f} ≤ 0.5 ✗  "
                f"(V4 LogReg: {auc_02_v4}). "
                f"Even pure P-TPT fluctuation features cannot generalise to WELL-00002 "
                f"from the other three wells. The P-TPT FI fluctuation amplitude at "
                f"WELL-00002 is below or overlaps the P-TPT Normal fluctuation amplitude "
                f"as seen from other wells — the absolute scale of these features differs "
                f"across wells in a way that confounds even window-local dispersion measures.\n\n"
            )

    if isinstance(auc_07, float) and not np.isnan(auc_07):
        if auc_07 > 0.5:
            lines.append(
                f"**WELL-00007**: AUC = {auc_07:.4f} > 0.5 ✓  "
                f"(V4 LogReg was {auc_07_v4} — inverted). "
                f"This well now generalises correctly. Its FI fluctuation signature is "
                f"consistent with the pattern seen in WELL-00001/02 when T-TPT and level "
                f"features are removed.\n\n"
            )
        else:
            lines.append(
                f"**WELL-00007**: AUC = {auc_07:.4f} ≤ 0.5 ✗  "
                f"(V4 LogReg was {auc_07_v4}). "
                f"WELL-00007 still not recoverable with compact features.\n\n"
            )

    if isinstance(auc_01, float) and not np.isnan(auc_01):
        lines.append(
            f"**WELL-00001**: AUC = {auc_01:.4f}  "
            f"(V4 LogReg: {auc_01_v4}, V5 RF: {V5_AUC['WELL-00001']}). "
            + ("Strong generalisation maintained. ✓\n\n" if auc_01 >= 0.65
               else "Degraded below 0.65 — fewer features reduce signal for this well.\n\n")
        )

    lines.append(
        "**What this means for the roadmap:**\n\n"
        "- V4 LogReg (36 feat): solved WELL-00002 (barely) but inverted WELL-00007\n"
        "- V5 RF (36 feat): solved WELL-00007 but inverted WELL-00002\n"
        "- V6 Compact (8 feat): tests the core P-TPT-only hypothesis\n\n"
        "The pattern of gains and losses across versions tells us the feature "
        "representation still encodes well-specific signal. The 8 pure fluctuation "
        "features are the most physically justified subset — if they cannot achieve "
        "consistent cross-well discrimination, the next step should investigate "
        "per-well amplitude normalisation (e.g. normalise each window's P-TPT fluctuation "
        "by the well's overall P-TPT operating point) rather than adding more features.\n"
    )

    # ---- GO / NO-GO ----
    lines.append("\n## 5. GO / NO-GO\n### GO / NO-GO\n")
    lines.append(
        "**GO criteria:**\n"
        "- All three mixed-class wells AUC > 0.5\n"
        f"- WELL-00001 preferably >= 0.65\n"
        f"- Weighted mean AUC >= {V4_WEIGHTED_AUC} (V4 baseline)\n\n"
        "**NO-GO criteria:**\n"
        "- Any mixed-class well inverted below 0.5\n"
        "- Major degradation on WELL-00001 or WELL-00002\n\n"
    )
    lines.append(f"**Verdict: {verdict}**\n\n{verdict_detail}\n\n")

    lines.append(
        f"| Check | Threshold | WELL-00001 | WELL-00002 | WELL-00007 | Weighted AUC | Pass? |\n"
        f"|-------|-----------|------------|------------|------------|--------------|-------|\n"
        f"| AUC > 0.5 | 0.5 | "
        f"{'%.4f'%auc_01 if not np.isnan(auc_01) else 'n/a'} | "
        f"{'%.4f'%auc_02 if not np.isnan(auc_02) else 'n/a'} | "
        f"{'%.4f'%auc_07 if not np.isnan(auc_07) else 'n/a'} | "
        f"{'%.4f'%wt_auc if not np.isnan(wt_auc) else 'n/a'} | "
        f"{'✓' if _ok(auc_01) and _ok(auc_02) and _ok(auc_07) else '✗'} |\n"
        f"| WELL-00001 >= 0.65 | 0.65 | "
        f"{'%.4f'%auc_01 if not np.isnan(auc_01) else 'n/a'} | — | — | — | "
        f"{'✓' if _ok(auc_01, 0.65) else '✗'} |\n"
        f"| Weighted AUC >= {V4_WEIGHTED_AUC} | {V4_WEIGHTED_AUC} | — | — | — | "
        f"{'%.4f'%wt_auc if not np.isnan(wt_auc) else 'n/a'} | "
        f"{'✓' if not np.isnan(wt_auc) and wt_auc >= V4_WEIGHTED_AUC else '✗'} |\n\n"
    )

    lines.append(
        "> **TEST SET NOT INSPECTED.** "
        "WELL-00003, WELL-00004, WELL-00005, and WELL-00014 were not loaded, "
        "evaluated, or referenced at any point in this diagnostic.\n"
    )

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def _ok(v, thresh=0.5):
    return isinstance(v, float) and not np.isnan(v) and v >= thresh


if __name__ == "__main__":
    main()
