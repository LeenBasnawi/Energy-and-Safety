"""
train_baseline_v2.py
====================
Baseline V2: Logistic Regression on 12 features — 6 P-TPT + 6 T-TPT statistics.

Key difference from V1:
  - Adds P-TPT features.
  - Removes training windows where P_TPT_missing == 1 (WELL-00010's 913 FI windows)
    so the scaler and model never see imputed/missing P-TPT values.
  - TEST set is unchanged — same 4 held-out wells as V1.

Pipeline: StandardScaler → LogisticRegression(class_weight="balanced")
Scaler fitted exclusively on training windows.

Inputs:
  data/processed/3w_binary_clean_candidate.csv
  data/processed/3w_binary_selected_split_manifest.csv
  data/processed/3w_baseline_v1_metrics.csv   (for comparison)

Outputs:
  models/3w_baseline_v2_logistic.joblib
  data/processed/3w_baseline_v2_predictions.csv
  data/processed/3w_baseline_v2_metrics.csv
  data/processed/3w_baseline_v2_report.md
  data/processed/3w_baseline_v1_vs_v2.csv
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

CAND_CSV    = PROCESSED / "3w_binary_clean_candidate.csv"
MANIFEST    = PROCESSED / "3w_binary_selected_split_manifest.csv"
V1_METRICS  = PROCESSED / "3w_baseline_v1_metrics.csv"

OUT_MODEL   = MODELS_DIR / "3w_baseline_v2_logistic.joblib"
OUT_PREDS   = PROCESSED  / "3w_baseline_v2_predictions.csv"
OUT_METRICS = PROCESSED  / "3w_baseline_v2_metrics.csv"
OUT_REPORT  = PROCESSED  / "3w_baseline_v2_report.md"
OUT_COMPARE = PROCESSED  / "3w_baseline_v1_vs_v2.csv"

FEATURES = [
    "P_TPT__mean", "P_TPT__std", "P_TPT__min",
    "P_TPT__max",  "P_TPT__median", "P_TPT__slope",
    "T_TPT__mean", "T_TPT__std", "T_TPT__min",
    "T_TPT__max",  "T_TPT__median", "T_TPT__slope",
]
LABEL_COL  = "true_window_label"
NORMAL_LBL = "NORMAL"
FI_LBL     = "FLOW_INSTABILITY"

TRAIN_WELLS = {"WELL-00001","WELL-00002","WELL-00006","WELL-00007","WELL-00010"}
TEST_WELLS  = {"WELL-00003","WELL-00004","WELL-00005","WELL-00014"}

EXPECTED_TRAIN = {NORMAL_LBL: 11899, FI_LBL: 1744}   # after P_TPT-missing removal
EXPECTED_TEST  = {NORMAL_LBL: 2455,  FI_LBL: 1122}


def encode_label(s: pd.Series) -> np.ndarray:
    return (s == FI_LBL).astype(int).values


def df_to_md(df: pd.DataFrame) -> str:
    cols   = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep    = "| " + " | ".join("---" for _ in cols) + " |"
    rows   = ["| " + " | ".join(str(v) for v in r.values) + " |"
              for _, r in df.iterrows()]
    return "\n".join([header, sep] + rows)


def per_well_metrics(well: str, yw_true: np.ndarray, yw_pred: np.ndarray,
                     yw_prob: np.ndarray) -> dict:
    n_norm = int((yw_true == 0).sum())
    n_fi   = int((yw_true == 1).sum())
    cm     = confusion_matrix(yw_true, yw_pred, labels=[0, 1])
    w_tn, w_fp, w_fn, w_tp = cm.ravel()
    w_acc  = accuracy_score(yw_true, yw_pred)
    if len(np.unique(yw_true)) < 2:
        w_bal = w_auc = w_prec = w_rec = w_f1 = float("nan")
    else:
        w_bal  = balanced_accuracy_score(yw_true, yw_pred)
        w_auc  = roc_auc_score(yw_true, yw_prob)
        wp, wr, wf, _ = precision_recall_fscore_support(
            yw_true, yw_pred, pos_label=1, average="binary")
        w_prec, w_rec, w_f1 = wp, wr, wf
    return {
        "well_id": well, "n_normal": n_norm, "n_fi": n_fi,
        "accuracy": round(w_acc,4),
        "bal_acc":  round(w_bal,4)  if not np.isnan(w_bal)  else "n/a",
        "roc_auc":  round(w_auc,4)  if not np.isnan(w_auc)  else "n/a",
        "fi_prec":  round(w_prec,4) if not np.isnan(w_prec) else "n/a",
        "fi_rec":   round(w_rec,4)  if not np.isnan(w_rec)  else "n/a",
        "fi_f1":    round(w_f1,4)   if not np.isnan(w_f1)   else "n/a",
        "TN": int(w_tn), "FP": int(w_fp), "FN": int(w_fn), "TP": int(w_tp),
    }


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

    # 1. Split by well, then filter training rows
    all_train = df[df["well_id"].isin(TRAIN_WELLS)].copy()
    test_df   = df[df["well_id"].isin(TEST_WELLS)].copy()

    # Remove P_TPT-missing windows from TRAIN only
    n_train_before = len(all_train)
    train_df = all_train[all_train["P_TPT_missing"] == 0].copy()
    n_removed = n_train_before - len(train_df)
    print(f"  TRAIN before P_TPT-missing removal : {n_train_before:,}")
    print(f"  P_TPT-missing windows removed      : {n_removed}")
    print(f"  TRAIN after removal                : {len(train_df):,}")

    # Verify counts
    actual_train = {
        NORMAL_LBL: int((train_df[LABEL_COL] == NORMAL_LBL).sum()),
        FI_LBL:     int((train_df[LABEL_COL] == FI_LBL).sum()),
    }
    actual_test = {
        NORMAL_LBL: int((test_df[LABEL_COL] == NORMAL_LBL).sum()),
        FI_LBL:     int((test_df[LABEL_COL] == FI_LBL).sum()),
    }

    test_ptpt_missing = int(test_df["P_TPT_missing"].sum())
    overlap = TRAIN_WELLS & TEST_WELLS

    checks = [
        ("Train NORMAL == 11899",   actual_train[NORMAL_LBL] == EXPECTED_TRAIN[NORMAL_LBL],
         f"actual={actual_train[NORMAL_LBL]}"),
        ("Train FI == 1744",        actual_train[FI_LBL] == EXPECTED_TRAIN[FI_LBL],
         f"actual={actual_train[FI_LBL]}"),
        ("Test  NORMAL == 2455",    actual_test[NORMAL_LBL] == EXPECTED_TEST[NORMAL_LBL],
         f"actual={actual_test[NORMAL_LBL]}"),
        ("Test  FI == 1122",        actual_test[FI_LBL] == EXPECTED_TEST[FI_LBL],
         f"actual={actual_test[FI_LBL]}"),
        ("Well overlap == 0",       len(overlap) == 0,  f"overlap={overlap}"),
        ("Test P_TPT_missing == 0", test_ptpt_missing == 0,
         f"actual={test_ptpt_missing}"),
    ]
    all_ok = True
    for desc, passed, detail in checks:
        mark = "✓" if passed else "✗"
        note = f"  ({detail})" if detail and not passed else ""
        print(f"  {mark}  {desc}{note}")
        if not passed:
            all_ok = False

    if not all_ok:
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
            print(f"  STOPPING: {split_name} features contain NaN or Inf — cannot proceed.")
            print("  Per-feature NaN counts:")
            print(X_check.isna().sum().to_string())
            sys.exit(1)

    print("\n  All pre-training checks passed. Proceeding to training.\n")

    # ------------------------------------------------------------------
    # PREPARE ARRAYS
    # ------------------------------------------------------------------
    X_train = train_df[FEATURES].values.astype(float)
    y_train = encode_label(train_df[LABEL_COL])
    X_test  = test_df[FEATURES].values.astype(float)
    y_test  = encode_label(test_df[LABEL_COL])

    print(f"  X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    print(f"  Train dist: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"  Test  dist: {dict(zip(*np.unique(y_test,  return_counts=True)))}")

    # ------------------------------------------------------------------
    # BUILD & FIT PIPELINE
    # ------------------------------------------------------------------
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(
            class_weight="balanced", max_iter=5000, random_state=42,
        )),
    ])
    print("\nFitting pipeline ...")
    pipeline.fit(X_train, y_train)
    print("  Fit complete.")
    joblib.dump(pipeline, OUT_MODEL)
    print(f"  Saved model → {OUT_MODEL}")

    # ------------------------------------------------------------------
    # PREDICTIONS
    # ------------------------------------------------------------------
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # ------------------------------------------------------------------
    # GLOBAL METRICS
    # ------------------------------------------------------------------
    acc      = accuracy_score(y_test, y_pred)
    bal_acc  = balanced_accuracy_score(y_test, y_pred)
    roc_auc  = roc_auc_score(y_test, y_prob)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, pos_label=1, average="binary")
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    clf_report = classification_report(
        y_test, y_pred,
        target_names=[NORMAL_LBL, FI_LBL], digits=4)

    print("\n" + "=" * 60)
    print("TEST SET RESULTS (global)")
    print("=" * 60)
    print(f"  Accuracy           : {acc:.4f}")
    print(f"  Balanced accuracy  : {bal_acc:.4f}")
    print(f"  ROC-AUC            : {roc_auc:.4f}")
    print(f"  FI Precision       : {prec:.4f}")
    print(f"  FI Recall          : {rec:.4f}")
    print(f"  FI F1-score        : {f1:.4f}")
    print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"  Predicted NORMAL: {int((y_pred==0).sum())}  FI: {int((y_pred==1).sum())}")
    print(f"\n{clf_report}")

    # Coefficients
    coef      = pipeline.named_steps["clf"].coef_[0]
    intercept = float(pipeline.named_steps["clf"].intercept_[0])
    print("  Coefficients (after scaling):")
    for feat, c in zip(FEATURES, coef):
        print(f"    {feat:20s}: {c:+.4f}")
    print(f"    {'intercept':20s}: {intercept:+.4f}")

    # Per-well metrics
    print("\n" + "=" * 60)
    print("PER-WELL TEST METRICS")
    print("=" * 60)
    per_well_rows = []
    test_arr = test_df["well_id"].values
    for well in sorted(TEST_WELLS):
        mask = test_arr == well
        if mask.sum() == 0:
            continue
        r = per_well_metrics(well, y_test[mask], y_pred[mask], y_prob[mask])
        per_well_rows.append(r)
        print(f"  {well}: acc={r['accuracy']}  bal_acc={r['bal_acc']}  "
              f"fi_f1={r['fi_f1']}  TN={r['TN']} FP={r['FP']} FN={r['FN']} TP={r['TP']}")

    # ------------------------------------------------------------------
    # SAVE PREDICTIONS
    # ------------------------------------------------------------------
    pred_df = test_df[["well_id","source_file","window_start","window_end"]].copy().reset_index(drop=True)
    pred_df["true_label"]                   = [FI_LBL if y==1 else NORMAL_LBL for y in y_test]
    pred_df["predicted_label"]              = [FI_LBL if y==1 else NORMAL_LBL for y in y_pred]
    pred_df["probability_flow_instability"] = np.round(y_prob, 6)
    pred_df.to_csv(OUT_PREDS, index=False)
    print(f"\n  Saved predictions → {OUT_PREDS}")

    # ------------------------------------------------------------------
    # SAVE METRICS
    # ------------------------------------------------------------------
    global_row = {
        "baseline": "V2", "split": "TEST (global)", "well_id": "ALL",
        "n_normal": int((y_test==0).sum()), "n_fi": int((y_test==1).sum()),
        "accuracy": round(acc,4), "bal_acc": round(bal_acc,4),
        "roc_auc":  round(roc_auc,4),
        "fi_prec":  round(prec,4), "fi_rec": round(rec,4), "fi_f1": round(f1,4),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    all_metrics = [global_row] + [{"baseline":"V2","split":"TEST (per-well)",**r}
                                   for r in per_well_rows]
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(OUT_METRICS, index=False)
    print(f"  Saved metrics    → {OUT_METRICS}")

    # ------------------------------------------------------------------
    # V1 vs V2 COMPARISON
    # ------------------------------------------------------------------
    v1_global = None
    v1_per_well = {}
    if V1_METRICS.exists():
        v1_df = pd.read_csv(V1_METRICS)
        # V1 metrics don't have a 'baseline' column — handle both formats
        if "baseline" not in v1_df.columns:
            v1_df["baseline"] = "V1"
        g = v1_df[v1_df["well_id"] == "ALL"]
        if len(g):
            v1_global = g.iloc[0].to_dict()
        for _, row in v1_df[v1_df["well_id"] != "ALL"].iterrows():
            v1_per_well[row["well_id"]] = row.to_dict()

    compare_rows = []
    # Global comparison
    num_metrics = ["accuracy","bal_acc","roc_auc","fi_prec","fi_rec","fi_f1","TN","FP","FN","TP"]
    if v1_global:
        for m in num_metrics:
            v1_val = v1_global.get(m, float("nan"))
            v2_val = global_row.get(m, float("nan"))
            try:
                delta = round(float(v2_val) - float(v1_val), 4)
            except (ValueError, TypeError):
                delta = "n/a"
            compare_rows.append({
                "scope": "global", "well_id": "ALL", "metric": m,
                "v1": v1_val, "v2": v2_val, "delta_v2_minus_v1": delta,
            })
    # Per-well comparison
    v2_per_well = {r["well_id"]: r for r in per_well_rows}
    for well in sorted(TEST_WELLS):
        v1r = v1_per_well.get(well, {})
        v2r = v2_per_well.get(well, {})
        for m in ["accuracy","bal_acc","roc_auc","fi_prec","fi_rec","fi_f1","TN","FP","FN","TP"]:
            v1_val = v1r.get(m, float("nan"))
            v2_val = v2r.get(m, float("nan"))
            try:
                delta = round(float(v2_val) - float(v1_val), 4)
            except (ValueError, TypeError):
                delta = "n/a"
            compare_rows.append({
                "scope": "per-well", "well_id": well, "metric": m,
                "v1": v1_val, "v2": v2_val, "delta_v2_minus_v1": delta,
            })

    compare_df = pd.DataFrame(compare_rows)
    compare_df.to_csv(OUT_COMPARE, index=False)
    print(f"  Saved comparison → {OUT_COMPARE}")

    # ------------------------------------------------------------------
    # BUILD MARKDOWN REPORT
    # ------------------------------------------------------------------
    lines: list[str] = []
    lines.append("# 3W Baseline V2 — P-TPT + T-TPT Logistic Regression Report\n")
    lines.append("Generated by: `src/train_baseline_v2.py`\n\n")

    # Model spec
    lines.append("## Model Specification\n### FACT\n")
    lines.append(
        "| Setting | Value |\n|---------|-------|\n"
        "| Model | LogisticRegression |\n"
        "| class_weight | balanced |\n"
        "| max_iter | 5000 |\n"
        "| random_state | 42 |\n"
        "| Scaler | StandardScaler (fit on TRAIN only) |\n"
        "| Features | 12 (6 P-TPT + 6 T-TPT statistics) |\n"
        "| Threshold | 0.5 |\n"
        "| Training rows removed | WELL-00010 windows where P_TPT_missing=1 "
        f"({n_removed} windows) |\n\n"
    )

    # Pre-training verification
    lines.append("## Pre-Training Verification\n### FACT\n")
    chk_rows = []
    for desc, passed, detail in checks:
        chk_rows.append({"check": desc, "status": "✓" if passed else "✗",
                         "detail": detail if not passed else "—"})
    chk_rows.append({"check": f"TRAIN NaN in features",
                     "status": "✓", "detail": "0"})
    chk_rows.append({"check": f"TEST  NaN in features",
                     "status": "✓", "detail": "0"})
    lines.append(df_to_md(pd.DataFrame(chk_rows)))
    lines.append("")

    # Split
    lines.append("\n## Train/Test Split After Removal\n### FACT\n")
    lines.append(
        f"| Set | NORMAL | FI | Total | Note |\n"
        f"|-----|-------:|---:|------:|------|\n"
        f"| TRAIN (original) | 11,899 | 2,657 | 14,556 | Before P_TPT filter |\n"
        f"| TRAIN (V2) | {actual_train[NORMAL_LBL]:,} | {actual_train[FI_LBL]:,} | "
        f"{actual_train[NORMAL_LBL]+actual_train[FI_LBL]:,} | After removing {n_removed} WELL-00010 FI rows |\n"
        f"| TEST | {actual_test[NORMAL_LBL]:,} | {actual_test[FI_LBL]:,} | "
        f"{actual_test[NORMAL_LBL]+actual_test[FI_LBL]:,} | Unchanged from V1 |\n\n"
    )

    # Global results
    lines.append("## Test Set Results — Global\n### RESULT\n")
    lines.append(
        f"| Metric | Value |\n|--------|-------|\n"
        f"| Accuracy | {acc:.4f} |\n"
        f"| Balanced accuracy | {bal_acc:.4f} |\n"
        f"| ROC-AUC | {roc_auc:.4f} |\n"
        f"| FI Precision | {prec:.4f} |\n"
        f"| FI Recall | {rec:.4f} |\n"
        f"| FI F1-score | {f1:.4f} |\n"
        f"| TN | {tn} |\n| FP | {fp} |\n| FN | {fn} |\n| TP | {tp} |\n"
        f"| Predicted NORMAL | {int((y_pred==0).sum())} |\n"
        f"| Predicted FI | {int((y_pred==1).sum())} |\n\n"
    )
    lines.append("**Classification report:**\n```\n" + clf_report + "```\n")

    # Probability distribution
    prob_buckets = [0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.01]
    prob_labels  = ["0.0–0.1","0.1–0.2","0.2–0.3","0.3–0.4","0.4–0.5",
                    "0.5–0.6","0.6–0.7","0.7–0.8","0.8–0.9","0.9–1.0"]
    hist, _ = np.histogram(y_prob, bins=prob_buckets)
    lines.append("\n**Predicted probability distribution P(FI):**\n")
    lines.append("| Bucket | Count |\n|--------|-------|\n")
    for lbl, cnt in zip(prob_labels, hist):
        lines.append(f"| {lbl} | {cnt} |\n")
    lines.append("")

    # Coefficients
    lines.append("\n## Model Coefficients (after StandardScaling)\n### FACT\n")
    coef_df = pd.DataFrame({"feature": FEATURES,
                             "coefficient": [round(c,6) for c in coef]})
    coef_df = coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index)
    lines.append(df_to_md(coef_df))
    lines.append(f"\n*Intercept: {intercept:+.6f}*\n")

    # Per-well metrics
    lines.append("\n## Per-Well Test Metrics\n### RESULT\n")
    lines.append(df_to_md(pd.DataFrame(per_well_rows)))
    lines.append("")

    # V1 vs V2 comparison
    lines.append("\n## Baseline V1 vs V2 Comparison\n### COMPARISON\n")
    if v1_global:
        v1_metrics_vals = {m: v1_global.get(m,"?") for m in num_metrics}
        v2_metrics_vals = {m: global_row.get(m,"?") for m in num_metrics}

        lines.append("**Global metrics:**\n")
        lines.append(
            "| Metric | V1 (T-TPT only) | V2 (P-TPT+T-TPT) | Δ (V2−V1) |\n"
            "|--------|-----------------|------------------|------------|\n"
        )
        highlight_metrics = ["accuracy","bal_acc","roc_auc","fi_prec","fi_rec","fi_f1","FP","FN"]
        for m in highlight_metrics:
            v1v = v1_metrics_vals.get(m,"?")
            v2v = v2_metrics_vals.get(m,"?")
            try:
                d = round(float(v2v) - float(v1v), 4)
                direction = "▲" if d > 0 else ("▼" if d < 0 else "—")
                # For FP/FN: lower is better so flip direction label
                if m in ("FP","FN"):
                    direction = "▼ (better)" if d < 0 else ("▲ (worse)" if d > 0 else "—")
                else:
                    direction = f"{direction} (better)" if (d > 0 and m != "fi_f1") or (d > 0) else (f"{direction} (worse)" if d < 0 else "—")
            except (ValueError, TypeError):
                d = "n/a"; direction = ""
            lines.append(f"| {m} | {v1v} | {v2v} | {d} {direction} |\n")
        lines.append("")

        lines.append("\n**Per-well FI F1 comparison:**\n")
        lines.append(
            "| Well | V1 fi_f1 | V2 fi_f1 | Δ | V1 FP | V2 FP | V1 FN | V2 FN |\n"
            "|------|---------|---------|---|-------|-------|-------|-------|\n"
        )
        for well in sorted(TEST_WELLS):
            v1r = v1_per_well.get(well, {})
            v2r = v2_per_well.get(well, {})
            v1f1 = v1r.get("fi_f1","?"); v2f1 = v2r.get("fi_f1","?")
            try:
                df1 = round(float(v2f1) - float(v1f1), 4)
            except (ValueError, TypeError):
                df1 = "n/a"
            lines.append(
                f"| {well} | {v1f1} | {v2f1} | {df1} | "
                f"{v1r.get('FP','?')} | {v2r.get('FP','?')} | "
                f"{v1r.get('FN','?')} | {v2r.get('FN','?')} |\n"
            )
        lines.append("")
    else:
        lines.append("*V1 metrics not found — comparison skipped.*\n")

    # Interpretation
    lines.append("\n## Interpretation\n### INTERPRETATION\n")
    if v1_global:
        v1_auc = float(v1_global.get("roc_auc", 0))
        v1_f1  = float(v1_global.get("fi_f1", 0))
        v1_fp  = int(v1_global.get("FP", 0))
        v1_fn  = int(v1_global.get("FN", 0))
        d_auc  = round(roc_auc - v1_auc, 4)
        d_f1   = round(f1 - v1_f1, 4)
        d_fp   = fp - v1_fp
        d_fn   = fn - v1_fn

        lines.append(
            f"**ROC-AUC change**: V1={v1_auc:.4f} → V2={roc_auc:.4f} "
            f"(Δ={d_auc:+.4f}). "
            f"{'Adding P-TPT improved discriminability.' if d_auc > 0 else 'Adding P-TPT did not improve AUC — P-TPT pressure may not add information beyond T-TPT alone on these wells.'}\n\n"
        )
        lines.append(
            f"**FI F1-score change**: V1={v1_f1:.4f} → V2={f1:.4f} "
            f"(Δ={d_f1:+.4f}). "
            f"{'P-TPT addition improved precision/recall balance for FI detection.' if d_f1 > 0 else 'FI F1 did not improve — the model may be using P-TPT as a well-identity signal rather than physics.'}\n\n"
        )
        lines.append(
            f"**False positives**: V1={v1_fp} → V2={fp} (Δ={d_fp:+d}). "
            f"**False negatives**: V1={v1_fn} → V2={fn} (Δ={d_fn:+d}).\n\n"
        )

    lines.append(
        "**Key structural observation**: The V2 training set has fewer FI windows "
        f"(1,744 vs 2,657 in V1) because WELL-00010's 913 FI windows were removed. "
        "This changes both the total class balance seen by the model and the coverage of "
        "FI patterns the scaler is calibrated on. Differences between V1 and V2 therefore "
        "reflect the combined effect of (a) adding P-TPT features and (b) removing "
        "WELL-00010 FI training data. These effects cannot be fully separated without "
        "a third run.\n\n"
        "**Next step**: Train a non-linear baseline (Random Forest or Gradient Boosting) "
        "on the same V2 feature set to test whether the linear decision boundary is "
        "limiting performance, or whether the sensor signal itself is insufficient for "
        "reliable well-generalisation.\n"
    )

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved report     → {OUT_REPORT}")
    print("\nBaseline V2 complete.")


if __name__ == "__main__":
    main()
