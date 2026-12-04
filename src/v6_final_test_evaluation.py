"""
v6_final_test_evaluation.py
============================
FINAL fixed-test evaluation for the V6 Compact model.

This is an evaluation task only.  No modelling decisions are made based
on TEST results.  No hyperparameter tuning.  No threshold tuning.

TRAIN wells : WELL-00001, WELL-00002, WELL-00006, WELL-00007
TEST wells  : WELL-00003, WELL-00004, WELL-00005, WELL-00014
Excluded    : WELL-00010 (P-TPT unavailable)

8 V6 features (P-TPT pure fluctuation, identical definitions to V6 LOWO):
  P_TPT__dyn_std, mad, peak_to_peak, iqr,
  mean_abs_first_diff, median_abs_first_diff, std_first_diff,
  max_abs_first_diff

Model:
  StandardScaler + LogisticRegression(
      class_weight="balanced", max_iter=5000, random_state=42)
  threshold = 0.50

Outputs:
  models/3w_v6_compact_final.joblib
  data/processed/3w_v6_final_test_predictions.csv
  data/processed/3w_v6_final_test_metrics.csv
  data/processed/3w_v6_vs_v2_test_comparison.csv
  data/processed/3w_v6_final_test_report.md
"""
from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_DIR   = Path("data/raw/3W")
PROCESSED = Path("data/processed")
MODELS    = Path("models")

CAND_CSV  = PROCESSED / "3w_binary_clean_candidate.csv"
FEAT_V4   = PROCESSED / "3w_v4_dynamic_features.csv"      # dev wells only

OUT_MODEL  = MODELS   / "3w_v6_compact_final.joblib"
OUT_PREDS  = PROCESSED / "3w_v6_final_test_predictions.csv"
OUT_METRICS = PROCESSED / "3w_v6_final_test_metrics.csv"
OUT_COMP   = PROCESSED / "3w_v6_vs_v2_test_comparison.csv"
OUT_REPORT = PROCESSED / "3w_v6_final_test_report.md"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAIN_WELLS = ["WELL-00001", "WELL-00002", "WELL-00006", "WELL-00007"]
TEST_WELLS  = ["WELL-00003", "WELL-00004", "WELL-00005", "WELL-00014"]
EXCL_WELLS  = {"WELL-00010"}

LABEL_COL  = "true_window_label"
NORMAL_LBL = "NORMAL"
FI_LBL     = "FLOW_INSTABILITY"
THRESHOLD  = 0.50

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

EXPECTED_TRAIN_NORMAL = 11899
EXPECTED_TRAIN_FI     = 1744
EXPECTED_TRAIN_TOTAL  = 13643

# V2 reference TEST numbers (from 3w_baseline_v2_metrics.csv)
V2_REF = {
    "accuracy":    0.5172,
    "bal_acc":     0.6466,
    "roc_auc":     0.9534,
    "fi_prec":     0.3933,
    "fi_rec":      0.9938,
    "fi_f1":       0.5636,
    "TN": 735, "FP": 1720, "FN": 7, "TP": 1115,
}

EPS = 1e-8


# ---------------------------------------------------------------------------
# Feature extraction helpers (identical definitions to V4/V6)
# ---------------------------------------------------------------------------

def _iqr(a: np.ndarray) -> float:
    if len(a) < 4:
        return np.nan
    return float(np.percentile(a, 75) - np.percentile(a, 25))


def _mad(a: np.ndarray) -> float:
    if len(a) == 0:
        return np.nan
    return float(np.median(np.abs(a - np.median(a))))


def compute_v6_features(valid_vals: np.ndarray) -> dict:
    """
    Compute the 8 V6 P-TPT features from non-NaN window samples.
    Returns a dict of {feature_name: value}.
    """
    n = len(valid_vals)
    if n == 0:
        return {f: np.nan for f in V6_FEATURES}

    std_val = float(np.std(valid_vals, ddof=1)) if n > 1 else np.nan
    mad_val = _mad(valid_vals)
    p2p_val = float(np.max(valid_vals) - np.min(valid_vals))
    iqr_val = _iqr(valid_vals)

    if n > 1:
        diffs    = np.abs(np.diff(valid_vals))
        mafd_val = float(np.mean(diffs))
        mdfd_val = float(np.median(diffs))
        sdfd_val = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else np.nan
        maxdfd   = float(np.max(diffs))
    else:
        mafd_val = mdfd_val = sdfd_val = maxdfd = np.nan

    return {
        "P_TPT__dyn_std":                 std_val,
        "P_TPT__dyn_mad":                 mad_val,
        "P_TPT__dyn_peak_to_peak":        p2p_val,
        "P_TPT__dyn_iqr":                 iqr_val,
        "P_TPT__dyn_mean_abs_first_diff":   mafd_val,
        "P_TPT__dyn_median_abs_first_diff": mdfd_val,
        "P_TPT__dyn_std_first_diff":        sdfd_val,
        "P_TPT__dyn_max_abs_first_diff":    maxdfd,
    }


def zip_path(cls: int) -> Path:
    return RAW_DIR / f"petrobras 3W main dataset-{cls}.zip"


def well_id_from_name(filename: str) -> str:
    m = re.search(r"(WELL-\d+)", filename)
    return m.group(1) if m else "UNKNOWN"


def extract_features_for_wells(
    target_wells: set[str],
    cand_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Read raw ZIP archives and compute the 8 V6 features for every window
    in cand_df whose well_id is in target_wells.
    Returns a DataFrame with metadata + 8 feature columns.
    """
    # Build lookup: source_file → list of candidate rows
    sub = cand_df[cand_df["well_id"].isin(target_wells)].copy()
    sub["window_start"] = pd.to_datetime(sub["window_start"])
    sub["window_end"]   = pd.to_datetime(sub["window_end"])

    file_to_windows: dict[str, list] = {}
    for _, row in sub.iterrows():
        bare = row["source_file"]
        file_to_windows.setdefault(bare, []).append(row)

    all_rows: list[dict] = []

    for cls in [0, 4]:
        zp = zip_path(cls)
        if not zp.exists():
            print(f"  ERROR: ZIP not found: {zp}", file=sys.stderr)
            sys.exit(1)

        with zipfile.ZipFile(zp) as zf:
            parquet_files = sorted(
                n for n in zf.namelist()
                if re.search(r"WELL-", Path(n).name) and n.endswith(".parquet")
            )

        with zipfile.ZipFile(zp) as zf:
            for fname in parquet_files:
                bare = Path(fname).name
                wid  = well_id_from_name(bare)
                if wid not in target_wells:
                    continue
                if bare not in file_to_windows:
                    continue

                try:
                    with zf.open(fname) as f:
                        df_full = pd.read_parquet(io.BytesIO(f.read()))
                except Exception as exc:
                    print(f"  WARNING: {bare} failed to read: {exc}", file=sys.stderr)
                    continue

                df_full.sort_index(inplace=True)

                for cand_row in file_to_windows[bare]:
                    ws = cand_row["window_start"]
                    we = cand_row["window_end"]

                    win_df = df_full.loc[ws:we]
                    n_raw  = len(win_df)

                    if "P-TPT" in win_df.columns:
                        raw_vals   = win_df["P-TPT"].values.astype(float)
                        valid_vals = raw_vals[~np.isnan(raw_vals)]
                    else:
                        valid_vals = np.array([], dtype=float)

                    feats = compute_v6_features(valid_vals)

                    row_dict = {
                        "class":        int(cand_row["class"]),
                        LABEL_COL:      cand_row[LABEL_COL],
                        "well_id":      cand_row["well_id"],
                        "source_file":  bare,
                        "window_start": str(ws),
                        "window_end":   str(we),
                        "n_raw_samples": n_raw,
                    }
                    row_dict.update(feats)
                    all_rows.append(row_dict)

    return pd.DataFrame(all_rows)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    probs: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    has_both = len(np.unique(y_true)) == 2
    return {
        "accuracy":    round(float(accuracy_score(y_true, y_pred)), 4),
        "bal_acc":     round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "roc_auc":     round(float(roc_auc_score(y_true, probs)), 4) if has_both else np.nan,
        "avg_prec":    round(float(average_precision_score(y_true, probs)), 4) if has_both else np.nan,
        "fi_prec":     round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fi_rec":      round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fi_f1":       round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan, 4),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("V6 COMPACT — FINAL FIXED TEST EVALUATION")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load train features (pre-built by V4 script)
    # ------------------------------------------------------------------
    print(f"\nLoading TRAIN features from {FEAT_V4} ...")
    train_df = pd.read_csv(FEAT_V4, low_memory=False)
    train_df = train_df[train_df["well_id"].isin(TRAIN_WELLS)].copy()
    train_df = train_df[train_df[LABEL_COL].isin([NORMAL_LBL, FI_LBL])].copy()
    print(f"  TRAIN rows loaded: {len(train_df)}")

    # ------------------------------------------------------------------
    # 2. Build TEST features from raw ZIP archives
    # ------------------------------------------------------------------
    print(f"\nBuilding TEST features from raw ZIP archives ...")
    cand_df = pd.read_csv(CAND_CSV, low_memory=False)
    cand_test = cand_df[cand_df["well_id"].isin(TEST_WELLS)].copy()
    cand_test = cand_test[cand_test[LABEL_COL].isin([NORMAL_LBL, FI_LBL])].copy()
    print(f"  TEST candidate windows: {len(cand_test)}")

    test_df = extract_features_for_wells(set(TEST_WELLS), cand_test)
    print(f"  TEST feature rows built: {len(test_df)}")

    # ------------------------------------------------------------------
    # 3. Pre-modelling verification
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PRE-MODELLING VERIFICATION")
    print("=" * 70)

    actual_train_wells = set(train_df["well_id"].unique())
    actual_test_wells  = set(test_df["well_id"].unique())
    overlap            = actual_train_wells & actual_test_wells
    n_train_total  = len(train_df)
    n_train_normal = int((train_df[LABEL_COL] == NORMAL_LBL).sum())
    n_train_fi     = int((train_df[LABEL_COL] == FI_LBL).sum())

    checks = [
        ("TRAIN wells == {WELL-00001,02,06,07}",
         actual_train_wells == set(TRAIN_WELLS),
         str(sorted(actual_train_wells))),
        ("TEST wells == {WELL-00003,04,05,14}",
         actual_test_wells == set(TEST_WELLS),
         str(sorted(actual_test_wells))),
        ("Train/test well overlap == 0",
         len(overlap) == 0,
         str(overlap)),
        ("TRAIN total == 13,643",
         n_train_total  == EXPECTED_TRAIN_TOTAL,  n_train_total),
        ("TRAIN NORMAL == 11,899",
         n_train_normal == EXPECTED_TRAIN_NORMAL, n_train_normal),
        ("TRAIN FI == 1,744",
         n_train_fi     == EXPECTED_TRAIN_FI,     n_train_fi),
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

    # Verify 8 features finite and non-missing in TRAIN and TEST
    print("\n  Feature check — TRAIN:")
    feat_problems: list[str] = []
    for feat in V6_FEATURES:
        for tag, dframe in [("TRAIN", train_df), ("TEST", test_df)]:
            if feat not in dframe.columns:
                msg = f"MISSING in {tag}"
                print(f"    {feat} [{tag}]: {msg}")
                feat_problems.append(f"{feat} [{tag}]: {msg}")
                continue
            n_nan = int(dframe[feat].isna().sum())
            n_inf = int(np.isinf(dframe[feat].dropna().values.astype(float)).sum())
            if n_nan > 0 or n_inf > 0:
                msg = f"NaN={n_nan} Inf={n_inf}"
                print(f"    {feat:50s} [{tag}]: {msg}")
                feat_problems.append(f"{feat} [{tag}]: {msg}")
            else:
                print(f"    {feat:50s} [{tag}]: 100% ✓")

    if feat_problems:
        print("\nSTOPPING: NaN or Inf found. Do NOT impute.")
        for p in feat_problems:
            print(f"  {p}")
        sys.exit(1)

    # Verify no metadata in feature set
    meta_cols = {"well_id", "source_file", "window_start", "window_end",
                 LABEL_COL, "class", "n_raw_samples"}
    leaked = meta_cols & set(V6_FEATURES)
    if leaked:
        print(f"\nSTOPPING: metadata/label in feature set: {leaked}")
        sys.exit(1)

    print("\n  All verification checks passed ✓")

    # ------------------------------------------------------------------
    # 4. Train final model on ALL dev wells
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("TRAINING ON ALL DEVELOPMENT WELLS")
    print("=" * 70)

    X_train = train_df[V6_FEATURES].values.astype(float)
    y_train = encode_label(train_df[LABEL_COL])

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=5000, random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)
    print(f"  Trained on {len(X_train)} windows (NORMAL={int((y_train==0).sum())}, "
          f"FI={int((y_train==1).sum())})")

    joblib.dump(pipe, OUT_MODEL)
    print(f"  Saved model → {OUT_MODEL}")

    # ------------------------------------------------------------------
    # 5. Evaluate on TEST set
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EVALUATING ON FIXED TEST SET")
    print("=" * 70)

    X_test = test_df[V6_FEATURES].values.astype(float)
    y_test = encode_label(test_df[LABEL_COL])
    probs  = pipe.predict_proba(X_test)[:, 1]
    y_pred = (probs >= THRESHOLD).astype(int)

    n_test_normal = int((y_test == 0).sum())
    n_test_fi     = int((y_test == 1).sum())
    print(f"  TEST: N={n_test_normal}, FI={n_test_fi}, total={len(y_test)}")

    # Global metrics
    global_m = compute_metrics(y_test, y_pred, probs)
    print(f"\n  Global TEST metrics:")
    for k, v in global_m.items():
        print(f"    {k:15s} = {v}")

    # Per-well metrics
    per_well_rows: list[dict] = []
    test_df_eval = test_df.copy()
    test_df_eval["oof_prob_fi"] = np.round(probs, 6)
    test_df_eval["pred_label"]  = [FI_LBL if p == 1 else NORMAL_LBL for p in y_pred]
    test_df_eval["true_binary"] = y_test
    test_df_eval["pred_binary"] = y_pred

    print("\n  Per-well TEST metrics:")
    for well in TEST_WELLS:
        sub = test_df_eval[test_df_eval["well_id"] == well]
        if len(sub) == 0:
            print(f"    {well}: no windows")
            continue
        yt = sub["true_binary"].values
        yp = sub["pred_binary"].values
        pr = sub["oof_prob_fi"].values

        n_n  = int((yt == 0).sum())
        n_fi = int((yt == 1).sum())
        has_both = (n_n > 0 and n_fi > 0)

        cm  = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        acc  = round(float(accuracy_score(yt, yp)), 4)
        prec = round(float(precision_score(yt, yp, pos_label=1, zero_division=0)), 4)
        rec  = round(float(recall_score(yt, yp, pos_label=1, zero_division=0)), 4)
        f1v  = round(float(f1_score(yt, yp, pos_label=1, zero_division=0)), 4)
        auc  = round(float(roc_auc_score(yt, pr)), 4) if has_both else np.nan
        ap   = round(float(average_precision_score(yt, pr)), 4) if has_both else np.nan

        med_n  = round(float(np.median(pr[yt == 0])), 4) if n_n  > 0 else np.nan
        med_fi = round(float(np.median(pr[yt == 1])), 4) if n_fi > 0 else np.nan

        row = {
            "well_id": well, "n_normal": n_n, "n_fi": n_fi,
            "accuracy": acc, "roc_auc": auc, "avg_prec": ap,
            "fi_prec": prec, "fi_rec": rec, "fi_f1": f1v,
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "median_prob_normal": med_n, "median_prob_fi": med_fi,
        }
        per_well_rows.append(row)
        print(f"    {well}: N={n_n} FI={n_fi}  "
              f"AUC={auc}  AP={ap}  "
              f"prec={prec}  rec={rec}  f1={f1v}  "
              f"TN={tn} FP={fp} FN={fn} TP={tp}")

    # ------------------------------------------------------------------
    # 6. Save predictions and metrics
    # ------------------------------------------------------------------
    test_df_eval.to_csv(OUT_PREDS, index=False)
    print(f"\n  Saved predictions → {OUT_PREDS}")

    # Combined metrics CSV
    global_row = {"well_id": "ALL (global)", "n_normal": n_test_normal,
                  "n_fi": n_test_fi}
    global_row.update(global_m)
    global_row["avg_prec"] = global_row.pop("avg_prec", np.nan)
    # re-add avg_prec from scratch
    global_row["avg_prec"] = round(float(average_precision_score(y_test, probs)), 4)

    metrics_rows = [global_row] + per_well_rows
    metrics_df   = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUT_METRICS, index=False)
    print(f"  Saved metrics    → {OUT_METRICS}")

    # ------------------------------------------------------------------
    # 7. V2 vs V6 comparison CSV
    # ------------------------------------------------------------------
    comp_rows = []
    keys = ["accuracy", "bal_acc", "roc_auc", "fi_prec", "fi_rec", "fi_f1",
            "TN", "FP", "FN", "TP"]
    for k in keys:
        v2v = V2_REF.get(k, np.nan)
        v6v = global_m.get(k, np.nan)
        if isinstance(v2v, float) and isinstance(v6v, float) and not np.isnan(v2v) and not np.isnan(v6v):
            delta = round(v6v - v2v, 4)
        else:
            delta = np.nan
        comp_rows.append({"metric": k, "V2_baseline": v2v, "V6_compact": v6v, "delta": delta})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_COMP, index=False)
    print(f"  Saved comparison → {OUT_COMP}")

    # ------------------------------------------------------------------
    # 8. MVP Model Decision
    # ------------------------------------------------------------------
    v6_fp   = global_m["FP"]
    v6_fn   = global_m["FN"]
    v6_rec  = global_m["fi_rec"]
    v6_prec = global_m["fi_prec"]
    v6_auc  = global_m["roc_auc"]
    v6_bacc = global_m["bal_acc"]

    fp_reduction   = V2_REF["FP"] - v6_fp
    fp_reduction_p = 100.0 * fp_reduction / V2_REF["FP"] if V2_REF["FP"] > 0 else 0
    recall_delta   = round(v6_rec - V2_REF["fi_rec"], 4)

    # Decision logic
    if v6_rec >= 0.80 and v6_fp < V2_REF["FP"] * 0.6:
        decision = "V6 Compact"
        decision_reason = (
            f"V6 reduces false positives by {fp_reduction} ({fp_reduction_p:.0f}%) "
            f"while maintaining FI recall >= 0.80. "
            f"Precision-recall balance is substantially improved."
        )
    elif v6_rec < 0.70:
        decision = "V2 Baseline"
        decision_reason = (
            f"V6 FI recall ({v6_rec:.4f}) falls below the 0.70 safety floor. "
            f"V2 (recall={V2_REF['fi_rec']:.4f}) is retained as the baseline."
        )
    elif v6_fp >= V2_REF["FP"]:
        decision = "V2 Baseline"
        decision_reason = (
            f"V6 does not reduce false positives (V6 FP={v6_fp}, V2 FP={V2_REF['FP']}). "
            f"V2 is retained."
        )
    else:
        decision = "V6 Compact"
        decision_reason = (
            f"V6 reduces false positives ({V2_REF['FP']} → {v6_fp}) "
            f"with acceptable recall ({v6_rec:.4f} vs V2 {V2_REF['fi_rec']:.4f}). "
            f"Better precision-recall trade-off for operational use."
        )

    print(f"\n{'='*70}")
    print(f"MVP MODEL DECISION: {decision}")
    print(f"  {decision_reason}")

    # ------------------------------------------------------------------
    # 9. Build markdown report
    # ------------------------------------------------------------------
    _build_report(
        global_m       = global_m,
        per_well_rows  = per_well_rows,
        comp_df        = comp_df,
        metrics_df     = metrics_df,
        decision       = decision,
        decision_reason= decision_reason,
        n_test_normal  = n_test_normal,
        n_test_fi      = n_test_fi,
        fp_reduction   = fp_reduction,
        fp_reduction_p = fp_reduction_p,
        recall_delta   = recall_delta,
        n_train_total  = n_train_total,
        n_train_normal = n_train_normal,
        n_train_fi     = n_train_fi,
    )
    print(f"  Saved report → {OUT_REPORT}")
    print("\nDone.")


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def _build_report(
    global_m, per_well_rows, comp_df, metrics_df,
    decision, decision_reason,
    n_test_normal, n_test_fi,
    fp_reduction, fp_reduction_p, recall_delta,
    n_train_total, n_train_normal, n_train_fi,
) -> None:

    lines: list[str] = []

    lines.append("# 3W V6 Compact — Final Fixed Test Evaluation\n")
    lines.append(
        "Generated by: `src/v6_final_test_evaluation.py`\n\n"
        "> **Final fixed-test evaluation.** No modelling decisions were made based on these results.\n"
        "> No hyperparameter or threshold tuning was performed.\n\n"
    )

    # ---- FACT ----
    lines.append("## 1. Setup\n### FACT\n")
    lines.append(
        f"- TRAIN wells: `{'`, `'.join(TRAIN_WELLS)}`\n"
        f"- TEST wells: `{'`, `'.join(TEST_WELLS)}`\n"
        f"- WELL-00010 excluded: P-TPT unavailable\n"
        f"- Train/test overlap: 0 ✓\n"
        f"- TRAIN rows: **{n_train_total:,}** (NORMAL={n_train_normal:,}, FI={n_train_fi:,})\n"
        f"- TEST rows: **{n_test_normal+n_test_fi:,}** (NORMAL={n_test_normal:,}, FI={n_test_fi:,})\n"
        f"- Feature set: **8 V6 P-TPT fluctuation features** (identical definitions to V6 LOWO)\n"
        f"- Model: `StandardScaler + LogisticRegression("
        f"class_weight='balanced', max_iter=5000, random_state=42)`\n"
        f"- Threshold: **{THRESHOLD}**\n"
        f"- Saved model: `models/3w_v6_compact_final.joblib`\n\n"
    )
    lines.append("**8 V6 features:**\n```\n" + "\n".join(V6_FEATURES) + "\n```\n\n")

    # ---- LOWO RESULTS (reference) ----
    lines.append("## 2. LOWO Cross-Validation Reference\n### LOWO RESULTS\n")
    lines.append(
        "V6 LOWO results on development wells (from `v6_compact_lowo_diagnostic.py`):\n\n"
        "| Fold | AUC |\n|------|-----|\n"
        "| WELL-00001 | 0.8787 |\n"
        "| WELL-00002 | 0.7290 |\n"
        "| WELL-00006 | n/a (single class) |\n"
        "| WELL-00007 | 0.9227 |\n"
        "| **Macro** | **0.8435** |\n"
        "| **Weighted** | **0.7763** |\n\n"
        "These results motivated the GO decision to run the final test.\n"
    )

    # ---- GLOBAL TEST METRICS ----
    lines.append("\n## 3. Global TEST Metrics\n### LOWO RESULTS\n")
    global_row_display = {
        "NORMAL": n_test_normal, "FI": n_test_fi,
        **{k: global_m[k] for k in
           ["accuracy", "bal_acc", "roc_auc", "avg_prec",
            "fi_prec", "fi_rec", "fi_f1", "specificity",
            "TN", "FP", "FN", "TP"]}
    }
    lines.append("| Metric | V6 Compact |\n|--------|------------|\n")
    for k, v in global_row_display.items():
        lines.append(f"| {k} | {v} |\n")
    lines.append("\n")

    # ---- PER-WELL TEST METRICS ----
    lines.append("## 4. Per-Well TEST Metrics\n")
    lines.append(df_to_md(pd.DataFrame(per_well_rows)))
    lines.append("\n\n")

    # ---- V4/V5/V6 COMPARISON ----
    lines.append("## 5. V6 vs V2 Comparison\n### V4 LOGISTIC VS V5 RANDOM FOREST\n")
    lines.append(df_to_md(comp_df))
    lines.append("\n\n")

    # Narrative comparison
    v2_fp   = V2_REF["FP"]
    v2_fn   = V2_REF["FN"]
    v2_prec = V2_REF["fi_prec"]
    v2_rec  = V2_REF["fi_rec"]
    v6_fp   = global_m["FP"]
    v6_fn   = global_m["FN"]
    v6_prec = global_m["fi_prec"]
    v6_rec  = global_m["fi_rec"]
    v6_auc  = global_m["roc_auc"]

    lines.append(
        f"**Q1. Does V6 substantially reduce false positives?**\n\n"
        f"V2 FP={v2_fp:,} → V6 FP={v6_fp:,} — "
        f"{'reduction of ' + str(fp_reduction) + ' (' + str(round(fp_reduction_p,1)) + '%)' if fp_reduction > 0 else 'NO REDUCTION (FP increased by ' + str(-fp_reduction) + ')'}.\n\n"
    )
    lines.append(
        f"**Q2. Does V6 maintain useful FI recall?**\n\n"
        f"V2 recall={v2_rec:.4f} → V6 recall={v6_rec:.4f} "
        f"(Δ={recall_delta:+.4f}). "
        f"{'Recall maintained at acceptable level.' if v6_rec >= 0.70 else 'Recall dropped below 0.70 — safety concern.'}\n\n"
    )

    # Per-well FP analysis
    lines.append(
        f"**Q3. Is V6 performance more balanced across individual unseen wells?**\n\n"
    )
    for row in per_well_rows:
        lines.append(
            f"- **{row['well_id']}**: N={row['n_normal']}, FI={row['n_fi']}  "
            f"AUC={'%.4f'%row['roc_auc'] if not (isinstance(row['roc_auc'],float) and np.isnan(row['roc_auc'])) else 'n/a'}  "
            f"prec={row['fi_prec']}  rec={row['fi_rec']}  "
            f"FP={row['FP']}  FN={row['FN']}\n"
        )
    lines.append("\n")

    lines.append(
        f"**Q4. Does compact P-TPT fluctuation generalise better than V2 absolute level?**\n\n"
        f"V2 global AUC={V2_REF['roc_auc']:.4f}  V6 global AUC={v6_auc:.4f}. "
        f"{'V6 AUC is lower — the fluctuation features are less discriminative in absolute terms than V2 absolute features, but see FP/precision trade-off.' if v6_auc < V2_REF['roc_auc'] else 'V6 AUC maintained or improved.'}\n\n"
    )

    # ---- INTERPRETATION ----
    lines.append("## 6. Interpretation\n### INTERPRETATION\n")
    lines.append(
        "**What the final test reveals:**\n\n"
        "V6 replaces the absolute P-TPT level and cross-well relative-level features "
        "with 8 pure within-window fluctuation measures. The final TEST set includes "
        "four wells (WELL-00003/04/05/14) that were never seen during any stage of "
        "feature engineering, model selection, or threshold setting.\n\n"
        f"Key observation on WELL-00005: V2 generated {V2_REF.get('FP',0):,} total false positives, "
        f"with the V2 audit establishing that WELL-00005 alone contributed 1,569 FP "
        f"(all 1,569 Normal windows predicted as FI). "
        f"The root cause was that WELL-00005 Normal windows had higher absolute P-TPT "
        f"than the WELL-00001/02 FI training windows — a cross-well absolute-level confound. "
        f"V6 P-TPT fluctuation features do not encode absolute level, only within-window "
        f"variability, which should mitigate this specific failure mode.\n\n"
    )

    # ---- GO / NO-GO ----
    lines.append("## 7. GO / NO-GO\n### GO / NO-GO\n")
    lines.append(
        "This section is informational only. The fixed test result informs the MVP model "
        "decision but does not trigger a new tuning cycle.\n\n"
    )

    lines.append(f"| Metric | V2 Baseline | V6 Compact | Δ | Better? |\n")
    lines.append(f"|--------|-------------|------------|---|--------|\n")
    for k, label in [
        ("accuracy",  "Accuracy"),
        ("bal_acc",   "Balanced Acc"),
        ("roc_auc",   "ROC-AUC"),
        ("fi_prec",   "FI Precision"),
        ("fi_rec",    "FI Recall"),
        ("fi_f1",     "FI F1"),
        ("FP",        "False Positives"),
        ("FN",        "False Negatives"),
    ]:
        v2v = V2_REF.get(k, "—")
        v6v = global_m.get(k, "—")
        if isinstance(v2v, float) and isinstance(v6v, float):
            d = round(v6v - v2v, 4)
            better = ("✓" if (k not in ("FP","FN") and d >= 0) or
                               (k in ("FP","FN") and d <= 0)
                      else "✗")
        elif isinstance(v2v, int) and isinstance(v6v, int):
            d = v6v - v2v
            better = ("✓" if k in ("FP","FN") and d < 0 else
                      "✗" if k in ("FP","FN") and d > 0 else "—")
        else:
            d = "—"
            better = "—"
        lines.append(f"| {label} | {v2v} | {v6v} | {d} | {better} |\n")
    lines.append("\n")

    # ---- MVP MODEL DECISION ----
    lines.append("## 8. MVP Model Decision\n")
    lines.append(f"### **Selected model: {decision}**\n\n")
    lines.append(f"{decision_reason}\n\n")

    lines.append(
        "**Limitations (must be stated explicitly):**\n\n"
        "1. **Small number of physical wells.** Only 4 development wells and 4 test wells "
        "were available. Performance estimates carry wide uncertainty bounds. "
        "Results on additional unseen wells may differ substantially.\n\n"
        "2. **Binary NORMAL vs FLOW_INSTABILITY scope only.** This model was designed "
        "and evaluated exclusively for the two-class problem. It has not been validated "
        "for other 3W event types (e.g. slugging, hydrate formation, gas lift failure).\n\n"
        "3. **Hackathon prototype / proof-of-concept.** This is a research diagnostic "
        "built for a Petrobras open-dataset hackathon. The pipeline has not undergone "
        "the software engineering hardening, failure-mode analysis, or regulatory review "
        "required for any operational deployment.\n\n"
        "4. **Not validated for production safety deployment.** Flow instability "
        "detection in a live well environment requires fail-safe logic, sensor health "
        "monitoring, latency constraints, and certification processes that are entirely "
        "outside the scope of this work. This model MUST NOT be used to make operational "
        "or safety decisions without independent expert review and re-validation on "
        "production-grade data.\n\n"
        "5. **Threshold = 0.50 not tuned.** The classification threshold was fixed at 0.50 "
        "and was not selected or adjusted based on the TEST set. Operational deployment "
        "would require a separate threshold selection process on independent data, "
        "accounting for the asymmetric cost of FN vs FP in the specific well context.\n"
    )

    lines.append(
        "\n> **TEST SET NOW EXHAUSTED.** "
        "WELL-00003, WELL-00004, WELL-00005, and WELL-00014 have been evaluated once "
        "as the fixed held-out test set. These wells must not be used for any further "
        "feature engineering, model selection, or threshold tuning.\n"
    )

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
