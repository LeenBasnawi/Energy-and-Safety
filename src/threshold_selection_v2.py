"""
threshold_selection_v2.py
=========================
TRAIN-ONLY threshold selection for Baseline V2.

Procedure
---------
1. Load V2 training rows (P_TPT_missing==0, wells 1/2/6/7/10 → after exclusion: 1/2/6/7).
2. Leave-One-Well-Out grouped CV: collect OOF probabilities on all TRAIN folds.
3. Sweep thresholds 0.05–0.95 in steps of 0.01; compute metrics on aggregated OOF.
4. Select threshold by: maximise FI F1 subject to FI recall ≥ 0.90.
5. Refit final pipeline on ALL V2 training rows.
6. Apply fixed threshold ONCE to TEST set.

No TEST labels are seen or used before final one-shot evaluation.

Outputs
-------
  data/processed/3w_v2_threshold_sweep_train_oof.csv
  data/processed/3w_v2_threshold_test_comparison.csv
  data/processed/3w_v2_threshold_report.md
  models/3w_baseline_v2_thresholded.joblib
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
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED  = Path("data/processed")
MODELS_DIR = Path("models")

CAND_CSV    = PROCESSED / "3w_binary_clean_candidate.csv"

OUT_SWEEP   = PROCESSED  / "3w_v2_threshold_sweep_train_oof.csv"
OUT_COMPARE = PROCESSED  / "3w_v2_threshold_test_comparison.csv"
OUT_REPORT  = PROCESSED  / "3w_v2_threshold_report.md"
OUT_MODEL   = MODELS_DIR / "3w_baseline_v2_thresholded.joblib"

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

# After removing P_TPT_missing==1, WELL-00010 drops out entirely
DEV_WELLS_EXPECTED = ["WELL-00001","WELL-00002","WELL-00006","WELL-00007"]

RECALL_FLOOR = 0.90
THRESHOLDS   = np.round(np.arange(0.05, 0.955, 0.01), 3)


def encode_label(s: pd.Series) -> np.ndarray:
    return (s == FI_LBL).astype(int).values


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(
            class_weight="balanced", max_iter=5000, random_state=42,
        )),
    ])


def threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, t: float) -> dict:
    y_pred = (y_prob >= t).astype(int)
    acc    = accuracy_score(y_true, y_pred)
    bal    = balanced_accuracy_score(y_true, y_pred)
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec   = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    if tp + fp == 0:
        pr = 0.0
    else:
        pr = tp / (tp + fp)
    if tp + fn == 0:
        rc = 0.0
    else:
        rc = tp / (tp + fn)
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
    j  = (rc + spec) - 1
    return dict(
        threshold=t,
        accuracy=round(acc,4), bal_acc=round(bal,4),
        fi_prec=round(pr,4), fi_rec=round(rc,4), fi_f1=round(f1,4),
        specificity=round(spec,4), youden_j=round(j,4),
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
    )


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
    # Load and partition data
    # ------------------------------------------------------------------
    df = pd.read_csv(CAND_CSV, low_memory=False)

    # V2 training population: train wells, P_TPT_missing==0
    train_all = df[df["well_id"].isin(TRAIN_WELLS)].copy()
    train_df  = train_all[train_all["P_TPT_missing"] == 0].copy()
    test_df   = df[df["well_id"].isin(TEST_WELLS)].copy()

    dev_wells = sorted(train_df["well_id"].unique())
    n_train   = len(train_df)

    print("=" * 60)
    print("DATA SUMMARY")
    print("=" * 60)
    print(f"  Dev wells (after P_TPT exclusion): {dev_wells}")
    print(f"  TRAIN rows: {n_train}  "
          f"(N={int((train_df[LABEL_COL]==NORMAL_LBL).sum())}  "
          f"FI={int((train_df[LABEL_COL]==FI_LBL).sum())})")
    print(f"  TEST  rows: {len(test_df)}  "
          f"(N={int((test_df[LABEL_COL]==NORMAL_LBL).sum())}  "
          f"FI={int((test_df[LABEL_COL]==FI_LBL).sum())})")

    # Verify dev wells match expectations
    if dev_wells != DEV_WELLS_EXPECTED:
        print(f"  WARNING: expected dev wells {DEV_WELLS_EXPECTED}, got {dev_wells}")

    # ------------------------------------------------------------------
    # Leave-One-Well-Out grouped CV — collect OOF probabilities
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("LEAVE-ONE-WELL-OUT GROUPED CV (TRAIN only)")
    print("=" * 60)

    oof_probs  = np.zeros(n_train)
    oof_true   = np.zeros(n_train, dtype=int)
    oof_well   = np.empty(n_train, dtype=object)
    train_idx  = train_df.index.to_numpy()

    for fold_well in dev_wells:
        val_mask  = train_df["well_id"].values == fold_well
        fit_mask  = ~val_mask

        n_val_fi = int((encode_label(train_df.loc[val_mask, LABEL_COL]) == 1).sum())
        n_val_n  = int((encode_label(train_df.loc[val_mask, LABEL_COL]) == 0).sum())

        print(f"\n  Fold HOLD-OUT={fold_well}  "
              f"(val: N={n_val_n}, FI={n_val_fi}  |  "
              f"train_wells={[w for w in dev_wells if w != fold_well]})")

        X_fit = train_df.loc[fit_mask, FEATURES].values.astype(float)
        y_fit = encode_label(train_df.loc[fit_mask, LABEL_COL])
        X_val = train_df.loc[val_mask, FEATURES].values.astype(float)
        y_val = encode_label(train_df.loc[val_mask, LABEL_COL])

        pipe = make_pipeline()
        pipe.fit(X_fit, y_fit)

        probs = pipe.predict_proba(X_val)[:, 1]

        # Store in OOF arrays (positional alignment)
        positions = np.where(val_mask)[0]
        oof_probs[positions] = probs
        oof_true[positions]  = y_val
        oof_well[positions]  = fold_well

        # Fold AUC if two classes present
        if len(np.unique(y_val)) == 2:
            fold_auc = roc_auc_score(y_val, probs)
            print(f"    Fold AUC = {fold_auc:.4f}")
        else:
            print(f"    Single class in validation — AUC not computed.")

    print(f"\n  OOF collection complete: {len(oof_probs)} probabilities")
    print(f"  OOF class distribution: "
          f"N={int((oof_true==0).sum())}  FI={int((oof_true==1).sum())}")
    global_oof_auc = roc_auc_score(oof_true, oof_probs)
    print(f"  OOF ROC-AUC (all folds combined): {global_oof_auc:.4f}")

    # ------------------------------------------------------------------
    # Threshold sweep on aggregated OOF
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("THRESHOLD SWEEP (aggregated OOF)")
    print("=" * 60)

    sweep_rows = []
    for t in THRESHOLDS:
        m = threshold_metrics(oof_true, oof_probs, t)
        sweep_rows.append(m)

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(OUT_SWEEP, index=False)
    print(f"  Saved sweep → {OUT_SWEEP}  ({len(sweep_df)} rows)")

    # ------------------------------------------------------------------
    # Select recommended threshold
    # ------------------------------------------------------------------
    # Primary: maximise fi_f1 subject to fi_rec >= RECALL_FLOOR
    eligible = sweep_df[sweep_df["fi_rec"] >= RECALL_FLOOR].copy()
    if eligible.empty:
        print(f"  WARNING: no threshold achieves recall >= {RECALL_FLOOR}. "
              "Relaxing to best recall row.")
        best_idx = sweep_df["fi_rec"].idxmax()
    else:
        # Sort: fi_f1 desc, fi_prec desc, specificity desc, threshold desc
        eligible = eligible.sort_values(
            ["fi_f1","fi_prec","specificity","threshold"],
            ascending=[False,False,False,False]
        )
        best_idx = eligible.index[0]

    selected      = sweep_df.loc[best_idx]
    selected_thr  = float(selected["threshold"])

    # Reference thresholds
    best_bal_idx  = sweep_df["bal_acc"].idxmax()
    best_j_idx    = sweep_df["youden_j"].idxmax()
    ref_05_idx    = sweep_df[(sweep_df["threshold"] - 0.5).abs() < 0.001].index[0]

    best_bal_thr  = float(sweep_df.loc[best_bal_idx,"threshold"])
    best_j_thr    = float(sweep_df.loc[best_j_idx,"threshold"])

    print(f"\n  Selected threshold (max FI-F1 s.t. recall≥{RECALL_FLOOR}): "
          f"{selected_thr:.2f}")
    print(f"  Max balanced-accuracy threshold : {best_bal_thr:.2f}")
    print(f"  Max Youden-J threshold          : {best_j_thr:.2f}")
    print(f"\n  Selected OOF metrics:")
    for k in ["fi_prec","fi_rec","fi_f1","bal_acc","specificity","TN","FP","FN","TP"]:
        print(f"    {k:15s}: {selected[k]}")

    # ------------------------------------------------------------------
    # Refit on ALL V2 training rows
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("REFIT ON ALL V2 TRAINING ROWS")
    print("=" * 60)
    X_train_all = train_df[FEATURES].values.astype(float)
    y_train_all = encode_label(train_df[LABEL_COL])
    final_pipe  = make_pipeline()
    final_pipe.fit(X_train_all, y_train_all)
    joblib.dump(final_pipe, OUT_MODEL)
    print(f"  Refitted pipeline saved → {OUT_MODEL}")

    # ------------------------------------------------------------------
    # ONE-SHOT TEST EVALUATION at two thresholds
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TEST SET — ONE-SHOT EVALUATION")
    print("=" * 60)
    X_test  = test_df[FEATURES].values.astype(float)
    y_test  = encode_label(test_df[LABEL_COL])
    y_prob_test = final_pipe.predict_proba(X_test)[:, 1]

    m_05  = threshold_metrics(y_test, y_prob_test, 0.50)
    m_sel = threshold_metrics(y_test, y_prob_test, selected_thr)

    print(f"\n  Threshold 0.50:")
    for k in ["accuracy","bal_acc","fi_prec","fi_rec","fi_f1","TN","FP","FN","TP"]:
        print(f"    {k:15s}: {m_05[k]}")
    print(f"\n  Threshold {selected_thr:.2f} (selected):")
    for k in ["accuracy","bal_acc","fi_prec","fi_rec","fi_f1","TN","FP","FN","TP"]:
        print(f"    {k:15s}: {m_sel[k]}")

    # Per-well at selected threshold
    print(f"\n  Per-well at threshold {selected_thr:.2f}:")
    pw_sel_rows = []
    tarr = test_df["well_id"].values
    for well in sorted(TEST_WELLS):
        mask   = tarr == well
        if not mask.any():
            continue
        yw_true = y_test[mask]
        yw_prob = y_prob_test[mask]
        yw_pred = (yw_prob >= selected_thr).astype(int)
        cm      = confusion_matrix(yw_true, yw_pred, labels=[0, 1])
        wtn, wfp, wfn, wtp = cm.ravel()
        w_acc  = accuracy_score(yw_true, yw_pred)
        if len(np.unique(yw_true)) < 2:
            w_bal = w_prec = w_rec = w_f1 = float("nan")
        else:
            w_bal  = balanced_accuracy_score(yw_true, yw_pred)
            wp, wr, wf, _ = precision_recall_fscore_support(
                yw_true, yw_pred, pos_label=1, average="binary")
            w_prec, w_rec, w_f1 = wp, wr, wf
        fmt = lambda v: round(v,4) if not np.isnan(v) else "n/a"
        pw_sel_rows.append({
            "well_id": well,
            "n_normal": int((yw_true==0).sum()), "n_fi": int((yw_true==1).sum()),
            "accuracy": round(w_acc,4),
            "bal_acc": fmt(w_bal), "fi_prec": fmt(w_prec),
            "fi_rec": fmt(w_rec), "fi_f1": fmt(w_f1),
            "TN":int(wtn),"FP":int(wfp),"FN":int(wfn),"TP":int(wtp),
        })
        print(f"    {well}: acc={round(w_acc,4)}  bal={fmt(w_bal)}  "
              f"fi_f1={fmt(w_f1)}  TN={wtn} FP={wfp} FN={wfn} TP={wtp}")

    # Save comparison
    cmp_rows = []
    metrics_to_compare = ["accuracy","bal_acc","fi_prec","fi_rec","fi_f1",
                          "specificity","TN","FP","FN","TP"]
    for m in metrics_to_compare:
        v50  = m_05[m]
        vsel = m_sel[m]
        try:
            delta = round(float(vsel) - float(v50), 4)
        except (TypeError, ValueError):
            delta = "n/a"
        cmp_rows.append({
            "metric":m, "threshold_0.50":v50,
            f"threshold_{selected_thr:.2f}":vsel,
            "delta": delta,
        })
    pd.DataFrame(cmp_rows).to_csv(OUT_COMPARE, index=False)
    print(f"\n  Saved comparison → {OUT_COMPARE}")

    # ------------------------------------------------------------------
    # MARKDOWN REPORT
    # ------------------------------------------------------------------
    lines: list[str] = []
    lines.append("# 3W Baseline V2 — Threshold Selection Report\n")
    lines.append(
        "Generated by: `src/threshold_selection_v2.py`\n\n"
        "> **Correction to previous statement**: An earlier report stated that "
        "'V2's near-zero FN count was entirely attributable to P-TPT.' This was "
        "imprecise. The correct interpretation is below.\n\n"
    )

    # Correction section first
    lines.append("## Correction to Previous Interpretation\n### INTERPRETATION\n")
    lines.append(
        "The near-zero FN count at threshold=0.5 in Baseline V2 was **not** "
        "entirely due to P-TPT discrimination. The three-way comparison (V1 → V1-Control → V2) "
        "revealed the following:\n\n"
        "- **Removing WELL-00010** from training (the P_TPT_missing filter) caused the "
        "T-TPT-only model (V1-Control) to collapse and predict **every** test window as "
        "FLOW_INSTABILITY (TN=0, FP=2,455, FN=0). This trivially produced FN=0 — "
        "not because the model was discriminating better, but because it was not "
        "discriminating at all.\n\n"
        "- **Adding P-TPT** then substantially improved **discrimination** (ROC-AUC: "
        "0.6069 → 0.9534), enabling the model to separate Normal from FI windows. "
        "V2's near-zero FN=7 at threshold=0.5 is a consequence of P-TPT's strong "
        "discriminative power — the high FI recall is achieved because the model "
        "actually learned a meaningful boundary, not because it predicted everything positive.\n\n"
        "- The correct attribution is therefore: removing WELL-00010 made the threshold=0.5 "
        "classifier fault-biased (all FI predictions); adding P-TPT introduced genuine "
        "discrimination that allowed a sensible boundary to form. The goal of this "
        "threshold-selection step is to find the boundary that best balances precision "
        "and recall using TRAIN data only.\n"
    )

    # Data setup
    lines.append("\n## Setup\n### FACT\n")
    lines.append(
        f"- V2 development wells (P_TPT_missing==0, TRAIN wells only): "
        f"`{'`, `'.join(dev_wells)}`\n"
        f"- WELL-00010 excluded: its 913 FI windows have P_TPT_missing=1\n"
        f"- Development set: **{n_train:,}** windows "
        f"(NORMAL={int((train_df[LABEL_COL]==NORMAL_LBL).sum()):,}, "
        f"FI={int((train_df[LABEL_COL]==FI_LBL).sum()):,})\n"
        f"- TEST set (held out, not used for threshold selection): "
        f"WELL-00003/04/05/14 — {len(test_df):,} windows\n"
        f"- CV strategy: Leave-One-Well-Out (4 folds)\n"
        f"- OOF ROC-AUC (all folds combined): **{global_oof_auc:.4f}**\n"
    )

    # OOF sweep (top rows near selected)
    lines.append("\n## Train OOF Threshold Sweep\n### TRAIN-ONLY THRESHOLD SELECTION\n")
    lines.append(
        f"Thresholds swept: 0.05 – 0.95 in steps of 0.01 ({len(sweep_df)} thresholds).\n"
        f"Selection rule: **maximise FI F1** subject to **FI recall ≥ {RECALL_FLOOR}**.\n"
        f"Tie-break: higher FI precision → higher specificity → higher threshold.\n\n"
    )

    # Show rows near selected threshold and reference thresholds
    ref_idxs = sorted(set([
        max(0, best_idx-3), max(0,best_idx-2), max(0,best_idx-1),
        best_idx,
        min(len(sweep_df)-1,best_idx+1),
        best_bal_idx, best_j_idx, ref_05_idx
    ]))
    sub_df = sweep_df.loc[ref_idxs].copy()
    sub_df["note"] = ""
    sub_df.loc[best_idx,  "note"] = "← SELECTED"
    sub_df.loc[best_bal_idx, "note"] = sub_df.loc[best_bal_idx,"note"] + " ← max bal_acc"
    sub_df.loc[best_j_idx,   "note"] = sub_df.loc[best_j_idx,"note"]   + " ← max Youden-J"
    sub_df.loc[ref_05_idx,   "note"] = sub_df.loc[ref_05_idx,"note"]   + " ← reference 0.50"
    lines.append(df_to_md(sub_df[["threshold","fi_prec","fi_rec","fi_f1",
                                   "bal_acc","specificity","FP","FN","note"]]))
    lines.append(f"\n*Full sweep saved to `3w_v2_threshold_sweep_train_oof.csv`.*\n")

    lines.append(f"\n**Selected threshold: {selected_thr:.2f}**\n")
    lines.append(
        f"- OOF FI Recall at {selected_thr:.2f}: **{float(selected['fi_rec']):.4f}** "
        f"(≥ {RECALL_FLOOR} ✓)\n"
        f"- OOF FI Precision: **{float(selected['fi_prec']):.4f}**\n"
        f"- OOF FI F1: **{float(selected['fi_f1']):.4f}**\n"
        f"- OOF Balanced accuracy: **{float(selected['bal_acc']):.4f}**\n"
        f"- OOF Specificity: **{float(selected['specificity']):.4f}**\n"
        f"- OOF FP={int(selected['FP'])}, FN={int(selected['FN'])}\n"
    )

    # Test results
    lines.append("\n## Held-Out TEST Results\n### HELD-OUT TEST RESULT\n")
    lines.append(
        "> The selected threshold was determined solely from TRAIN OOF predictions. "
        "The following TEST metrics were computed only once after threshold selection was final.\n\n"
    )

    lines.append(f"**Comparison at threshold 0.50 vs {selected_thr:.2f}:**\n")
    cmp_df_md = pd.read_csv(OUT_COMPARE)
    lines.append(df_to_md(cmp_df_md))
    lines.append("")

    lines.append(f"\n**Per-well TEST metrics at threshold {selected_thr:.2f}:**\n")
    lines.append(df_to_md(pd.DataFrame(pw_sel_rows)))
    lines.append("")

    # Interpretation
    lines.append("\n## Interpretation\n### INTERPRETATION\n")
    fp_change = int(m_sel["FP"]) - int(m_05["FP"])
    fn_change = int(m_sel["FN"]) - int(m_05["FN"])
    f1_change = round(float(m_sel["fi_f1"]) - float(m_05["fi_f1"]), 4)
    bal_change = round(float(m_sel["bal_acc"]) - float(m_05["bal_acc"]), 4)
    lines.append(
        f"Moving from threshold=0.50 to threshold={selected_thr:.2f}:\n\n"
        f"- **FP**: {m_05['FP']} → {m_sel['FP']} (Δ={fp_change:+d})\n"
        f"- **FN**: {m_05['FN']} → {m_sel['FN']} (Δ={fn_change:+d})\n"
        f"- **FI F1**: {m_05['fi_f1']} → {m_sel['fi_f1']} (Δ={f1_change:+.4f})\n"
        f"- **Balanced accuracy**: {m_05['bal_acc']} → {m_sel['bal_acc']} (Δ={bal_change:+.4f})\n\n"
    )
    lines.append(
        "The threshold selected on TRAIN OOF data moves the operating point to better "
        "trade false positives for false negatives according to the recall≥0.90 "
        "constraint. Any change in FI F1 or balanced accuracy on TEST reflects how "
        "well the TRAIN OOF threshold generalises to unseen wells.\n\n"
        "**Key point**: this threshold selection is entirely TRAIN-based. The TEST result "
        "is a single honest evaluation. It should not be used to adjust the threshold "
        "further — doing so would constitute threshold leakage.\n\n"
        "**Remaining challenge**: WELL-00005 continues to generate high false positives "
        "regardless of threshold. This is a sensor-pattern similarity problem "
        "(WELL-00005 Normal P-TPT variability resembles the FI training distribution). "
        "A non-linear model (Random Forest) may separate these better by learning "
        "interactions between P-TPT and T-TPT features.\n"
    )

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved report     → {OUT_REPORT}")
    print("\nThreshold selection complete.")


if __name__ == "__main__":
    main()
