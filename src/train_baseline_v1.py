"""
train_baseline_v1.py
====================
Baseline V1: Logistic Regression on 6 T-TPT features only.

Pipeline: StandardScaler → LogisticRegression(class_weight="balanced")
Scaler fitted exclusively on training windows.
Evaluated on held-out test wells.

Inputs:
  data/processed/3w_binary_clean_candidate.csv
  data/processed/3w_binary_selected_split_manifest.csv

Outputs:
  models/3w_baseline_v1_logistic.joblib
  data/processed/3w_baseline_v1_predictions.csv
  data/processed/3w_baseline_v1_metrics.csv
  data/processed/3w_baseline_v1_report.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED  = Path("data/processed")
MODELS_DIR = Path("models")
CAND_CSV   = PROCESSED / "3w_binary_clean_candidate.csv"
MANIFEST   = PROCESSED / "3w_binary_selected_split_manifest.csv"

OUT_MODEL  = MODELS_DIR / "3w_baseline_v1_logistic.joblib"
OUT_PREDS  = PROCESSED  / "3w_baseline_v1_predictions.csv"
OUT_METRICS= PROCESSED  / "3w_baseline_v1_metrics.csv"
OUT_REPORT = PROCESSED  / "3w_baseline_v1_report.md"

FEATURES = [
    "T_TPT__mean",
    "T_TPT__std",
    "T_TPT__min",
    "T_TPT__max",
    "T_TPT__median",
    "T_TPT__slope",
]
LABEL_COL  = "true_window_label"
NORMAL_LBL = "NORMAL"
FI_LBL     = "FLOW_INSTABILITY"

EXPECTED_TRAIN = {"NORMAL": 11899, FI_LBL: 2657}
EXPECTED_TEST  = {"NORMAL": 2455,  FI_LBL: 1122}

TRAIN_WELLS = {"WELL-00001","WELL-00002","WELL-00006","WELL-00007","WELL-00010"}
TEST_WELLS  = {"WELL-00003","WELL-00004","WELL-00005","WELL-00014"}


def df_to_md(df: pd.DataFrame) -> str:
    cols   = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep    = "| " + " | ".join("---" for _ in cols) + " |"
    rows   = ["| " + " | ".join(str(v) for v in r.values) + " |"
              for _, r in df.iterrows()]
    return "\n".join([header, sep] + rows)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # PRE-TRAINING VERIFICATION
    # ------------------------------------------------------------------
    print("=" * 60)
    print("PRE-TRAINING VERIFICATION")
    print("=" * 60)

    df = pd.read_csv(CAND_CSV, low_memory=False)
    manifest = pd.read_csv(MANIFEST)

    # 1. Split counts
    train_df = df[df["well_id"].isin(TRAIN_WELLS)].copy()
    test_df  = df[df["well_id"].isin(TEST_WELLS)].copy()

    actual_train = {
        NORMAL_LBL: int((train_df[LABEL_COL] == NORMAL_LBL).sum()),
        FI_LBL:     int((train_df[LABEL_COL] == FI_LBL).sum()),
    }
    actual_test = {
        NORMAL_LBL: int((test_df[LABEL_COL] == NORMAL_LBL).sum()),
        FI_LBL:     int((test_df[LABEL_COL] == FI_LBL).sum()),
    }

    counts_ok = (actual_train == EXPECTED_TRAIN and actual_test == EXPECTED_TEST)
    overlap   = TRAIN_WELLS & TEST_WELLS

    print(f"  Train NORMAL     : {actual_train[NORMAL_LBL]:,}  (expect {EXPECTED_TRAIN[NORMAL_LBL]:,})  "
          f"{'✓' if actual_train[NORMAL_LBL] == EXPECTED_TRAIN[NORMAL_LBL] else '✗'}")
    print(f"  Train FI         : {actual_train[FI_LBL]:,}  (expect {EXPECTED_TRAIN[FI_LBL]:,})  "
          f"{'✓' if actual_train[FI_LBL] == EXPECTED_TRAIN[FI_LBL] else '✗'}")
    print(f"  Test  NORMAL     : {actual_test[NORMAL_LBL]:,}  (expect {EXPECTED_TEST[NORMAL_LBL]:,})  "
          f"{'✓' if actual_test[NORMAL_LBL] == EXPECTED_TEST[NORMAL_LBL] else '✗'}")
    print(f"  Test  FI         : {actual_test[FI_LBL]:,}  (expect {EXPECTED_TEST[FI_LBL]:,})  "
          f"{'✓' if actual_test[FI_LBL] == EXPECTED_TEST[FI_LBL] else '✗'}")
    print(f"  Well overlap     : {len(overlap)}  (expect 0)  {'✓' if len(overlap)==0 else '✗'}")

    if not counts_ok or len(overlap) > 0:
        print("STOPPING: pre-training count or overlap check failed.")
        sys.exit(1)

    # 2. NaN / inf check on features
    for split_name, split_df in [("TRAIN", train_df), ("TEST", test_df)]:
        X_check = split_df[FEATURES]
        n_nan = int(X_check.isna().sum().sum())
        n_inf = int(np.isinf(X_check.values.astype(float)).sum())
        status = "✓" if (n_nan == 0 and n_inf == 0) else "✗"
        print(f"  {split_name} NaN={n_nan}, Inf={n_inf}  {status}")
        if n_nan > 0 or n_inf > 0:
            print(f"  STOPPING: {split_name} features contain NaN or Inf — cannot proceed without imputation.")
            print("  Per-feature NaN counts:")
            print(X_check.isna().sum().to_string())
            sys.exit(1)

    print("\n  All pre-training checks passed. Proceeding to training.\n")

    # ------------------------------------------------------------------
    # PREPARE ARRAYS
    # ------------------------------------------------------------------
    # Binary target: NORMAL=0, FLOW_INSTABILITY=1
    def encode_label(s: pd.Series) -> np.ndarray:
        return (s == FI_LBL).astype(int).values

    X_train = train_df[FEATURES].values.astype(float)
    y_train = encode_label(train_df[LABEL_COL])
    X_test  = test_df[FEATURES].values.astype(float)
    y_test  = encode_label(test_df[LABEL_COL])

    print(f"  X_train shape: {X_train.shape}")
    print(f"  X_test  shape: {X_test.shape}")
    print(f"  Train class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"  Test  class distribution: {dict(zip(*np.unique(y_test,  return_counts=True)))}")

    # ------------------------------------------------------------------
    # BUILD & FIT PIPELINE (scaler fitted on train only)
    # ------------------------------------------------------------------
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        )),
    ])

    print("\nFitting pipeline on training data ...")
    pipeline.fit(X_train, y_train)
    print("  Fit complete.")

    # ------------------------------------------------------------------
    # SAVE MODEL
    # ------------------------------------------------------------------
    joblib.dump(pipeline, OUT_MODEL)
    print(f"  Saved model → {OUT_MODEL}")

    # ------------------------------------------------------------------
    # PREDICTIONS ON TEST SET
    # ------------------------------------------------------------------
    y_pred      = pipeline.predict(X_test)
    y_prob      = pipeline.predict_proba(X_test)[:, 1]   # P(FLOW_INSTABILITY)

    # ------------------------------------------------------------------
    # GLOBAL METRICS
    # ------------------------------------------------------------------
    acc      = accuracy_score(y_test, y_pred)
    bal_acc  = balanced_accuracy_score(y_test, y_pred)
    roc_auc  = roc_auc_score(y_test, y_prob)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, pos_label=1, average="binary"
    )
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    clf_report = classification_report(
        y_test, y_pred,
        target_names=[NORMAL_LBL, FI_LBL],
        digits=4,
    )

    print("\n" + "=" * 60)
    print("TEST SET RESULTS (global)")
    print("=" * 60)
    print(f"  Accuracy           : {acc:.4f}")
    print(f"  Balanced accuracy  : {bal_acc:.4f}")
    print(f"  ROC-AUC            : {roc_auc:.4f}")
    print(f"  FI Precision       : {prec:.4f}")
    print(f"  FI Recall          : {rec:.4f}")
    print(f"  FI F1-score        : {f1:.4f}")
    print(f"  Confusion matrix:")
    print(f"    TN={tn}  FP={fp}")
    print(f"    FN={fn}  TP={tp}")
    print(f"\n  Predicted NORMAL (0): {int((y_pred==0).sum())}")
    print(f"  Predicted FI (1)    : {int((y_pred==1).sum())}")
    print(f"\n{clf_report}")

    # ------------------------------------------------------------------
    # MODEL COEFFICIENTS
    # ------------------------------------------------------------------
    coef = pipeline.named_steps["clf"].coef_[0]
    intercept = float(pipeline.named_steps["clf"].intercept_[0])
    print("  Coefficients (after scaling):")
    for feat, c in zip(FEATURES, coef):
        print(f"    {feat:20s}: {c:+.4f}")
    print(f"    {'intercept':20s}: {intercept:+.4f}")

    # ------------------------------------------------------------------
    # PER-WELL METRICS ON TEST
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PER-WELL TEST METRICS")
    print("=" * 60)
    per_well_rows = []
    for well in sorted(TEST_WELLS):
        mask = test_df["well_id"].values == well
        if mask.sum() == 0:
            continue
        yw_true = y_test[mask]
        yw_pred = y_pred[mask]
        yw_prob = y_prob[mask]

        n_norm = int((yw_true == 0).sum())
        n_fi   = int((yw_true == 1).sum())

        # Always use labels=[0,1] so confusion_matrix is always 2×2
        cm = confusion_matrix(yw_true, yw_pred, labels=[0, 1])
        w_tn, w_fp, w_fn, w_tp = cm.ravel()
        w_acc = accuracy_score(yw_true, yw_pred)

        if len(np.unique(yw_true)) < 2:
            # Only one class present — bal_acc, auc, prec, rec, f1 are undefined
            w_bal  = float("nan")
            w_auc  = float("nan")
            w_prec = float("nan")
            w_rec  = float("nan")
            w_f1   = float("nan")
        else:
            w_bal  = balanced_accuracy_score(yw_true, yw_pred)
            w_auc  = roc_auc_score(yw_true, yw_prob)
            wp, wr, wf, _ = precision_recall_fscore_support(
                yw_true, yw_pred, pos_label=1, average="binary"
            )
            w_prec, w_rec, w_f1 = wp, wr, wf

        per_well_rows.append({
            "well_id":    well,
            "n_normal":   n_norm,
            "n_fi":       n_fi,
            "accuracy":   round(w_acc,  4),
            "bal_acc":    round(w_bal,  4) if not np.isnan(w_bal) else "n/a",
            "roc_auc":    round(w_auc,  4) if not np.isnan(w_auc) else "n/a",
            "fi_prec":    round(w_prec, 4) if not np.isnan(w_prec) else "n/a",
            "fi_rec":     round(w_rec,  4) if not np.isnan(w_rec) else "n/a",
            "fi_f1":      round(w_f1,   4) if not np.isnan(w_f1)  else "n/a",
            "TN": int(w_tn), "FP": int(w_fp),
            "FN": int(w_fn), "TP": int(w_tp),
        })
        print(f"  {well}: acc={w_acc:.4f}  bal_acc={w_bal if not np.isnan(float(w_bal)) else 'n/a'}  "
              f"fi_f1={w_f1 if not np.isnan(float(w_f1)) else 'n/a'}  "
              f"TN={w_tn} FP={w_fp} FN={w_fn} TP={w_tp}")

    # ------------------------------------------------------------------
    # SAVE PREDICTIONS CSV
    # ------------------------------------------------------------------
    pred_df = test_df[["well_id","source_file","window_start","window_end"]].copy().reset_index(drop=True)
    pred_df["true_label"]                  = [FI_LBL if y == 1 else NORMAL_LBL for y in y_test]
    pred_df["predicted_label"]             = [FI_LBL if y == 1 else NORMAL_LBL for y in y_pred]
    pred_df["probability_flow_instability"]= np.round(y_prob, 6)
    pred_df.to_csv(OUT_PREDS, index=False)
    print(f"\n  Saved predictions → {OUT_PREDS}")

    # ------------------------------------------------------------------
    # SAVE METRICS CSV
    # ------------------------------------------------------------------
    global_metrics = {
        "split":        "TEST (global)",
        "well_id":      "ALL",
        "n_normal":     int((y_test == 0).sum()),
        "n_fi":         int((y_test == 1).sum()),
        "accuracy":     round(acc,     4),
        "bal_acc":      round(bal_acc, 4),
        "roc_auc":      round(roc_auc, 4),
        "fi_prec":      round(prec,    4),
        "fi_rec":       round(rec,     4),
        "fi_f1":        round(f1,      4),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    all_metric_rows = [global_metrics]
    for r in per_well_rows:
        r2 = {"split": "TEST (per-well)", **r}
        all_metric_rows.append(r2)

    metrics_df = pd.DataFrame(all_metric_rows)
    metrics_df.to_csv(OUT_METRICS, index=False)
    print(f"  Saved metrics    → {OUT_METRICS}")

    # ------------------------------------------------------------------
    # BUILD MARKDOWN REPORT
    # ------------------------------------------------------------------
    lines: list[str] = []
    lines.append("# 3W Baseline V1 — Logistic Regression Report\n")
    lines.append("Generated by: `src/train_baseline_v1.py`\n")
    lines.append("")

    # ---- Model spec ----
    lines.append("## Model Specification\n")
    lines.append("### FACT\n")
    lines.append(
        "| Setting | Value |\n|---------|-------|\n"
        "| Model | LogisticRegression |\n"
        "| class_weight | balanced |\n"
        "| max_iter | 5000 |\n"
        "| random_state | 42 |\n"
        "| Scaler | StandardScaler (fit on TRAIN only) |\n"
        "| Features | 6 T-TPT statistics |\n"
        "| Threshold | 0.5 |\n"
        "| Oversampling | None |\n"
        "| Hyperparameter tuning | None |\n"
    )
    lines.append("\n**Features used:**\n")
    for f in FEATURES:
        lines.append(f"- `{f}`\n")
    lines.append("")

    # ---- Pre-training verification ----
    lines.append("## Pre-Training Verification\n")
    lines.append("### FACT\n")
    lines.append(
        f"| Check | Expected | Actual | Status |\n"
        f"|-------|----------|--------|--------|\n"
        f"| Train NORMAL | 11,899 | {actual_train[NORMAL_LBL]:,} | ✓ |\n"
        f"| Train FI | 2,657 | {actual_train[FI_LBL]:,} | ✓ |\n"
        f"| Test NORMAL | 2,455 | {actual_test[NORMAL_LBL]:,} | ✓ |\n"
        f"| Test FI | 1,122 | {actual_test[FI_LBL]:,} | ✓ |\n"
        f"| Well overlap | 0 | {len(overlap)} | ✓ |\n"
        f"| NaN in features | 0 | 0 | ✓ |\n"
        f"| Inf in features | 0 | 0 | ✓ |\n"
    )
    lines.append("")

    # ---- Split ----
    lines.append("## Train/Test Split\n")
    lines.append("### FACT\n")
    lines.append(
        f"| Set | Wells | NORMAL | FLOW_INSTABILITY | Total |\n"
        f"|-----|-------|-------:|----------------:|------:|\n"
        f"| TRAIN | {', '.join(sorted(TRAIN_WELLS))} | "
        f"{actual_train[NORMAL_LBL]:,} | {actual_train[FI_LBL]:,} | "
        f"{actual_train[NORMAL_LBL]+actual_train[FI_LBL]:,} |\n"
        f"| TEST | {', '.join(sorted(TEST_WELLS))} | "
        f"{actual_test[NORMAL_LBL]:,} | {actual_test[FI_LBL]:,} | "
        f"{actual_test[NORMAL_LBL]+actual_test[FI_LBL]:,} |\n"
    )
    lines.append("")

    # ---- Global metrics ----
    lines.append("## Test Set Results — Global\n")
    lines.append("### RESULT\n")
    lines.append(
        f"| Metric | Value |\n|--------|-------|\n"
        f"| Accuracy | {acc:.4f} |\n"
        f"| Balanced accuracy | {bal_acc:.4f} |\n"
        f"| ROC-AUC | {roc_auc:.4f} |\n"
        f"| FI Precision | {prec:.4f} |\n"
        f"| FI Recall | {rec:.4f} |\n"
        f"| FI F1-score | {f1:.4f} |\n"
        f"| TN | {tn} |\n"
        f"| FP | {fp} |\n"
        f"| FN | {fn} |\n"
        f"| TP | {tp} |\n"
        f"| Predicted NORMAL | {int((y_pred==0).sum())} |\n"
        f"| Predicted FI | {int((y_pred==1).sum())} |\n"
    )
    lines.append("\n**Classification report:**\n")
    lines.append("```\n" + clf_report + "\n```\n")

    # ---- Probability distribution ----
    prob_buckets = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    prob_labels  = ["0.0–0.1","0.1–0.2","0.2–0.3","0.3–0.4","0.4–0.5",
                    "0.5–0.6","0.6–0.7","0.7–0.8","0.8–0.9","0.9–1.0"]
    hist, _ = np.histogram(y_prob, bins=prob_buckets)
    lines.append("\n**Predicted probability distribution (P(FI)):**\n")
    lines.append("| Bucket | Count |\n|--------|-------|\n")
    for label, count in zip(prob_labels, hist):
        lines.append(f"| {label} | {count} |\n")
    lines.append("")

    # ---- Coefficients ----
    lines.append("\n## Model Coefficients (after StandardScaling)\n")
    lines.append("### FACT\n")
    coef_df = pd.DataFrame({
        "feature": FEATURES,
        "coefficient": [round(c, 6) for c in coef],
    })
    coef_df = coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index)
    lines.append(df_to_md(coef_df))
    lines.append(f"\n*Intercept: {intercept:+.6f}*\n")

    # ---- Per-well metrics ----
    lines.append("\n## Per-Well Test Metrics\n")
    lines.append("### RESULT\n")
    pw_df = pd.DataFrame(per_well_rows)
    lines.append(df_to_md(pw_df))
    lines.append("")

    # ---- Interpretation ----
    lines.append("\n## Interpretation\n")
    lines.append("### INTERPRETATION\n")

    lines.append(
        f"**Overall**: The model achieves ROC-AUC of **{roc_auc:.4f}** on the held-out test wells, "
        f"with a balanced accuracy of **{bal_acc:.4f}**. "
        f"These are performance figures for a 6-feature T-TPT-only logistic regression "
        f"with no hyperparameter tuning, using `class_weight='balanced'` to compensate "
        f"for the {round(actual_test[NORMAL_LBL]/actual_test[FI_LBL], 1)}:1 test imbalance.\n\n"
    )

    if f1 >= 0.70:
        fi_interp = (
            f"FI F1-score of **{f1:.4f}** is a solid result for a single-sensor baseline, "
            "suggesting T-TPT alone carries discriminative signal for Flow Instability. "
        )
    elif f1 >= 0.50:
        fi_interp = (
            f"FI F1-score of **{f1:.4f}** indicates moderate discrimination. "
            "T-TPT alone provides some signal, but additional sensors are likely needed. "
        )
    else:
        fi_interp = (
            f"FI F1-score of **{f1:.4f}** is below 0.5, indicating T-TPT alone is "
            "insufficient to reliably detect Flow Instability at 0.5 threshold. "
        )
    lines.append(fi_interp + "\n\n")

    # Coefficient interpretation
    abs_coef = [(f, abs(c), c) for f, c in zip(FEATURES, coef)]
    abs_coef.sort(key=lambda x: x[1], reverse=True)
    top_feat, top_abs, top_c = abs_coef[0]
    lines.append(
        f"**Dominant feature**: `{top_feat}` has the largest standardised coefficient "
        f"({top_c:+.4f}), making it the strongest T-TPT predictor in this model. "
        f"{'A positive coefficient means higher values push towards FI prediction.' if top_c > 0 else 'A negative coefficient means lower values push towards FI prediction.'}\n\n"
    )

    lines.append(
        "**Limitations of Baseline V1**:\n"
        "1. Uses only T-TPT features — P-TPT and P-MON-CKP signals are excluded.\n"
        "2. No hyperparameter tuning (C=1.0 default regularisation).\n"
        "3. The test set includes WELL-00014 (FI-only) and WELL-00003 (Normal-only), "
        "so per-well single-class metrics should be interpreted carefully.\n"
        "4. This is a linear model — non-linear patterns in T-TPT statistics are not captured.\n"
        "5. Next step: include P-TPT and P-MON-CKP features with missingness-aware handling, "
        "and compare against a tree-based model.\n"
    )

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved report     → {OUT_REPORT}")
    print("\nBaseline V1 complete.")


if __name__ == "__main__":
    main()
