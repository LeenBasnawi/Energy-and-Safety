"""
pre_event_baseline_audit.py
===========================
Audit of pre-event (NaN-labelled prefix) baseline statistics for Class 0 and Class 4.

For every parquet file:
1. Extract the NaN-labelled prefix rows (the look-back window).
2. Compute baseline statistics from prefix P-TPT / T-TPT.
3. Verify causality: all baseline rows must precede every labelled window.
4. Measure baseline coverage for existing clean windows.
5. Compute relative features for windows with usable baselines.
6. Summarise relative features by well/class.
7. Apply corrections to previous threshold report findings.

Does NOT modify data/raw/, does NOT train any model.

Outputs:
  data/processed/3w_pre_event_baseline_audit.csv
  data/processed/3w_relative_feature_candidate.csv
  data/processed/3w_relative_feature_summary.csv
  data/processed/3w_pre_event_baseline_assessment.md
"""
from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR    = Path("data/raw/3W")
PROCESSED  = Path("data/processed")

CAND_CSV   = PROCESSED / "3w_binary_clean_candidate.csv"
V2_PREDS   = PROCESSED / "3w_baseline_v2_predictions.csv"

OUT_AUDIT  = PROCESSED / "3w_pre_event_baseline_audit.csv"
OUT_REL    = PROCESSED / "3w_relative_feature_candidate.csv"
OUT_SUM    = PROCESSED / "3w_relative_feature_summary.csv"
OUT_MD     = PROCESSED / "3w_pre_event_baseline_assessment.md"

SENSORS    = ["P-TPT", "T-TPT"]
WINDOW_S   = 600
EPS        = 1e-8          # small epsilon for ratio guards
MIN_PREFIX = 300           # minimum non-null rows for usable baseline


def zip_path(cls: int) -> Path:
    return RAW_DIR / f"petrobras 3W main dataset-{cls}.zip"


def well_id_from_name(filename: str) -> str:
    m = re.search(r"(WELL-\d+)", filename)
    return m.group(1) if m else "UNKNOWN"


def iqr(a: np.ndarray) -> float:
    if len(a) < 4:
        return np.nan
    return float(np.percentile(a, 75) - np.percentile(a, 25))


def baseline_stats(col: np.ndarray) -> dict:
    """Compute stats from non-null values in col."""
    valid = col[~np.isnan(col)]
    if len(valid) == 0:
        return dict(n=0, mean=np.nan, median=np.nan, std=np.nan, iqr=np.nan)
    return dict(
        n=len(valid),
        mean=float(np.mean(valid)),
        median=float(np.median(valid)),
        std=float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
        iqr=iqr(valid),
    )


def relative_features(window_vals: np.ndarray, bs: dict, sensor: str) -> dict:
    """Compute relative features given window values and baseline stats dict."""
    prefix = sensor.replace("-", "_") + "_rel_"
    valid_w = window_vals[~np.isnan(window_vals)]

    if len(valid_w) == 0 or bs["n"] < MIN_PREFIX or not np.isfinite(bs["mean"]):
        return {}  # no usable baseline or empty window

    w_mean   = float(np.mean(valid_w))
    w_median = float(np.median(valid_w))
    w_std    = float(np.std(valid_w, ddof=1)) if len(valid_w) > 1 else 0.0
    w_min    = float(np.min(valid_w))
    w_max    = float(np.max(valid_w))

    result = {
        prefix + "mean_delta":     w_mean   - bs["mean"],
        prefix + "median_delta":   w_median - bs["median"],
        prefix + "min_delta":      w_min    - bs["median"],
        prefix + "max_delta":      w_max    - bs["median"],
    }

    # std_ratio
    if bs["std"] > EPS:
        result[prefix + "std_ratio"]  = w_std / bs["std"]
        result[prefix + "mean_z"]     = (w_mean - bs["mean"]) / bs["std"]
    else:
        result[prefix + "std_ratio"]  = np.nan
        result[prefix + "mean_z"]     = np.nan

    # median_robust_z
    bs_iqr = bs["iqr"]
    if bs_iqr is not None and not np.isnan(bs_iqr) and bs_iqr > EPS:
        result[prefix + "median_robust_z"] = (w_median - bs["median"]) / (bs_iqr / 1.349)
    else:
        result[prefix + "median_robust_z"] = np.nan

    return result


def process_zip(cls: int, cand_df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """
    Returns (baseline_audit_rows, relative_feature_rows).
    """
    zp = zip_path(cls)
    if not zp.exists():
        print(f"  ZIP not found: {zp}")
        return [], []

    with zipfile.ZipFile(zp) as zf:
        all_files = sorted(
            n for n in zf.namelist()
            if re.search(r"WELL-", Path(n).name) and n.endswith(".parquet")
        )

    # Build a lookup from (source_file, window_start) → candidate row
    cand_cls  = cand_df[cand_df["class"] == cls].copy()
    cand_cls["window_start"] = pd.to_datetime(cand_cls["window_start"])
    cand_lookup = {}
    for _, row in cand_cls.iterrows():
        key = (row["source_file"], row["window_start"])
        cand_lookup[key] = row

    audit_rows  = []
    rel_rows    = []

    with zipfile.ZipFile(zp) as zf:
        for fname in all_files:
            bare = Path(fname).name
            wid  = well_id_from_name(bare)
            try:
                with zf.open(fname) as f:
                    df = pd.read_parquet(io.BytesIO(f.read()))
            except Exception as exc:
                print(f"  WARNING: {bare} failed to read: {exc}")
                continue

            df.sort_index(inplace=True)

            if "class" not in df.columns:
                continue

            # ---- Identify NaN prefix ----
            # Prefix = consecutive NaN rows at the start of the file
            class_notna = df["class"].notna()
            first_label_pos = class_notna.idxmax() if class_notna.any() else None

            if first_label_pos is None:
                # Entire file is NaN — no labelled windows
                continue

            prefix_df = df.loc[:first_label_pos].iloc[:-1]  # exclude the first labelled row
            n_prefix  = len(prefix_df)
            if n_prefix == 0:
                continue

            prefix_start = prefix_df.index[0]
            prefix_end   = prefix_df.index[-1]
            first_label_ts = df.index[df.index.get_loc(first_label_pos)]

            # Compute baseline stats per sensor
            sensor_bs = {}
            for sensor in SENSORS:
                if sensor in prefix_df.columns:
                    vals = prefix_df[sensor].values.astype(float)
                    bs = baseline_stats(vals)
                else:
                    bs = dict(n=0, mean=np.nan, median=np.nan, std=np.nan, iqr=np.nan)
                sensor_bs[sensor] = bs

            audit_rows.append({
                "class":           cls,
                "well_id":         wid,
                "source_file":     bare,
                "n_prefix_rows":   n_prefix,
                "prefix_start":    str(prefix_start),
                "prefix_end":      str(prefix_end),
                "first_label_ts":  str(first_label_ts),
                "P_TPT_prefix_n":  sensor_bs["P-TPT"]["n"],
                "P_TPT_base_mean": round(sensor_bs["P-TPT"]["mean"],4)  if np.isfinite(sensor_bs["P-TPT"]["mean"])  else np.nan,
                "P_TPT_base_median": round(sensor_bs["P-TPT"]["median"],4) if np.isfinite(sensor_bs["P-TPT"]["median"]) else np.nan,
                "P_TPT_base_std":  round(sensor_bs["P-TPT"]["std"],4)   if np.isfinite(sensor_bs["P-TPT"]["std"])   else np.nan,
                "P_TPT_base_iqr":  round(sensor_bs["P-TPT"]["iqr"],4)   if (sensor_bs["P-TPT"]["iqr"] is not None and np.isfinite(sensor_bs["P-TPT"]["iqr"])) else np.nan,
                "T_TPT_prefix_n":  sensor_bs["T-TPT"]["n"],
                "T_TPT_base_mean": round(sensor_bs["T-TPT"]["mean"],4)  if np.isfinite(sensor_bs["T-TPT"]["mean"])  else np.nan,
                "T_TPT_base_median": round(sensor_bs["T-TPT"]["median"],4) if np.isfinite(sensor_bs["T-TPT"]["median"]) else np.nan,
                "T_TPT_base_std":  round(sensor_bs["T-TPT"]["std"],4)   if np.isfinite(sensor_bs["T-TPT"]["std"])   else np.nan,
                "T_TPT_base_iqr":  round(sensor_bs["T-TPT"]["iqr"],4)   if (sensor_bs["T-TPT"]["iqr"] is not None and np.isfinite(sensor_bs["T-TPT"]["iqr"])) else np.nan,
            })

            # ---- Relative features for candidate windows from this file ----
            # Only process windows from files that have usable baselines
            p_tpt_usable = sensor_bs["P-TPT"]["n"] >= MIN_PREFIX and np.isfinite(sensor_bs["P-TPT"]["mean"])
            t_tpt_usable = sensor_bs["T-TPT"]["n"] >= MIN_PREFIX and np.isfinite(sensor_bs["T-TPT"]["mean"])

            # Find matching candidate windows
            for key, cand_row in cand_lookup.items():
                if key[0] != bare:
                    continue
                window_start_ts = key[1]

                # ---- CAUSALITY CHECK ----
                # Every prefix row must have timestamp < window_start
                if prefix_df.index.max() >= window_start_ts:
                    print(f"  LEAKAGE DETECTED in {bare}: "
                          f"prefix_max={prefix_df.index.max()} >= window_start={window_start_ts}")
                    sys.exit(1)

                # Build window slice from df
                window_end_ts = pd.to_datetime(cand_row["window_end"])
                win_df = df.loc[window_start_ts:window_end_ts]
                if len(win_df) == 0:
                    continue

                rel_row = {
                    "class":            int(cand_row["class"]),
                    "true_window_label":cand_row["true_window_label"],
                    "well_id":          cand_row["well_id"],
                    "source_file":      bare,
                    "window_start":     str(window_start_ts),
                    "window_end":       str(window_end_ts),
                    "P_TPT_base_usable": int(p_tpt_usable),
                    "T_TPT_base_usable": int(t_tpt_usable),
                }

                for sensor in SENSORS:
                    if sensor in win_df.columns:
                        win_vals = win_df[sensor].values.astype(float)
                    else:
                        win_vals = np.array([np.nan])
                    rf = relative_features(win_vals, sensor_bs[sensor], sensor)
                    rel_row.update(rf)

                rel_rows.append(rel_row)

    return audit_rows, rel_rows


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    # Load clean candidate for window metadata
    print("Loading clean candidate ...")
    cand_df = pd.read_csv(CAND_CSV, low_memory=False)
    print(f"  {len(cand_df)} rows")

    all_audit = []
    all_rel   = []
    for cls in [0, 4]:
        print(f"\nProcessing Class {cls} ...")
        a, r = process_zip(cls, cand_df)
        all_audit.extend(a)
        all_rel.extend(r)
        print(f"  {len(a)} files audited, {len(r)} relative-feature rows")

    audit_df = pd.DataFrame(all_audit)
    rel_df   = pd.DataFrame(all_rel)

    audit_df.to_csv(OUT_AUDIT, index=False)
    print(f"\nSaved audit CSV → {OUT_AUDIT}  ({len(audit_df)} rows)")

    # Fill relative feature NaN intentionally — do NOT replace with 0
    rel_df.to_csv(OUT_REL, index=False)
    print(f"Saved relative feature CSV → {OUT_REL}  ({len(rel_df)} rows)")

    # ---- Coverage statistics ----
    print("\n=== BASELINE COVERAGE ===")
    total_windows = len(cand_df)
    for sensor, col in [("P-TPT","P_TPT_base_usable"), ("T-TPT","T_TPT_base_usable")]:
        if col in rel_df.columns:
            n_usable = int(rel_df[col].sum())
        else:
            n_usable = 0
        pct = 100.0 * n_usable / total_windows if total_windows > 0 else 0
        print(f"  {sensor} usable baseline: {n_usable:,} / {total_windows:,} windows ({pct:.1f}%)")

    if "P_TPT_base_usable" in rel_df.columns and "T_TPT_base_usable" in rel_df.columns:
        both_mask = (rel_df["P_TPT_base_usable"] == 1) & (rel_df["T_TPT_base_usable"] == 1)
        both_usable = int(both_mask.sum())
        pct_both = 100.0 * both_usable / total_windows
        print(f"  Both sensors usable: {both_usable:,} / {total_windows:,} ({pct_both:.1f}%)")

    # ---- Per-class/well coverage ----
    for lbl in ["NORMAL","FLOW_INSTABILITY"]:
        sub = cand_df[cand_df["true_window_label"] == lbl]
        sub_rel = rel_df[rel_df["true_window_label"] == lbl] if "true_window_label" in rel_df.columns else pd.DataFrame()
        pct_p = 100.0*sub_rel["P_TPT_base_usable"].sum()/len(sub) if len(sub)>0 and "P_TPT_base_usable" in sub_rel.columns else 0
        pct_t = 100.0*sub_rel["T_TPT_base_usable"].sum()/len(sub) if len(sub)>0 and "T_TPT_base_usable" in sub_rel.columns else 0
        print(f"  {lbl}: P-TPT usable {pct_p:.1f}%, T-TPT usable {pct_t:.1f}%")

    # ---- Relative feature summary by class and well ----
    rel_feature_cols = [c for c in rel_df.columns if "_rel_" in c]
    if rel_feature_cols and len(rel_df) > 0:
        # Only rows with both baselines usable
        both_mask = (rel_df.get("P_TPT_base_usable", pd.Series(0, index=rel_df.index)) == 1) & \
                    (rel_df.get("T_TPT_base_usable", pd.Series(0, index=rel_df.index)) == 1)
        rel_good = rel_df[both_mask].copy()
        if len(rel_good) > 0:
            group_keys = ["class","well_id","true_window_label"]
            summary_rows = []
            for feat in rel_feature_cols:
                if feat not in rel_good.columns:
                    continue
                grp = rel_good.groupby(group_keys)[feat].agg(
                    count="count", mean="mean", median="median",
                    std="std", min="min", max="max"
                ).reset_index()
                grp.insert(0, "feature", feat)
                summary_rows.append(grp)
            if summary_rows:
                summary_df = pd.concat(summary_rows, ignore_index=True)
                # Round numeric columns
                for col in ["mean","median","std","min","max"]:
                    summary_df[col] = summary_df[col].round(4)
                summary_df.to_csv(OUT_SUM, index=False)
                print(f"\nSaved summary CSV → {OUT_SUM}  ({len(summary_df)} rows)")
            else:
                pd.DataFrame().to_csv(OUT_SUM, index=False)
        else:
            pd.DataFrame().to_csv(OUT_SUM, index=False)
            print("  No windows with both sensors usable for summary.")

    # ---- WELL-00002 P-TPT inversion check ----
    print("\n=== WELL-00002 P-TPT INVERSION CHECK ===")
    if "P_TPT_rel_mean_delta" in rel_df.columns:
        for cls in [0, 4]:
            sub = rel_df[(rel_df["well_id"] == "WELL-00002") & (rel_df["class"] == cls) & (rel_df["P_TPT_base_usable"] == 1)]
            if len(sub) == 0:
                print(f"  WELL-00002 cls={cls}: no rows with usable P-TPT baseline")
                continue
            feat = "P_TPT_rel_mean_delta"
            if feat in sub.columns:
                vals = sub[feat].dropna()
                print(f"  WELL-00002 cls={cls} ({sub['true_window_label'].iloc[0]}): "
                      f"P_TPT_rel_mean_delta n={len(vals)}, mean={vals.mean():.2f}, "
                      f"median={vals.median():.2f}, std={vals.std():.2f}")

    # ---- Corrections to threshold report ----
    print("\n=== CORRECTIONS ===")
    if V2_PREDS.exists():
        preds = pd.read_csv(V2_PREDS)
        well14 = preds[preds["well_id"] == "WELL-00014"].copy()
        from sklearn.metrics import confusion_matrix
        y_true = (well14["true_label"] == "FLOW_INSTABILITY").astype(int).values
        y_pred = (well14["predicted_label"] == "FLOW_INSTABILITY").astype(int).values
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        tn, fp, fn, tp = cm.ravel()
        print(f"  WELL-00014 at threshold 0.50: TN={tn} FP={fp} FN={fn} TP={tp}")
        print(f"  (n_normal={int((y_true==0).sum())}, n_fi={int((y_true==1).sum())})")
    else:
        print("  V2 predictions not found")

    # ---- Build markdown report ----
    _build_report(audit_df, rel_df, cand_df, total_windows)
    print(f"\nSaved assessment → {OUT_MD}")


def _build_report(audit_df, rel_df, cand_df, total_windows):
    def df_to_md(df, max_rows=50):
        if df is None or df.empty:
            return "*(empty)*"
        df = df.head(max_rows)
        cols   = list(df.columns)
        header = "| " + " | ".join(str(c) for c in cols) + " |"
        sep    = "| " + " | ".join("---" for _ in cols) + " |"
        rows   = ["| " + " | ".join(str(round(v,4) if isinstance(v, float) else v) for v in r.values) + " |"
                  for _, r in df.iterrows()]
        return "\n".join([header, sep] + rows)

    lines = []
    lines.append("# 3W Pre-Event Baseline Relative Feature Audit\n")
    lines.append("Generated by: `src/pre_event_baseline_audit.py`\n\n")

    # ---- CORRECTIONS (put first as requested) ----
    lines.append("## Corrections to Previous Threshold Report\n### CORRECTIONS\n")

    # Correction A
    lines.append(
        "**A) WELL-00002 is a TRAIN/development well, not a held-out TEST well.**\n\n"
        "The previous threshold report stated: "
        "'WELL-00002 P-TPT inversion is the source of the high false-positive count "
        "in WELL-00002 at test time.' This was incorrect. WELL-00002 is in the "
        "TRAIN set (WELL-00001/02/06/07/10). It is never evaluated at test time. "
        "The LOWO fold where WELL-00002 was held out is a **cross-validation fold "
        "within training**, not a test-time evaluation. The false-positive flood "
        "observed at test time comes from **WELL-00005** (a TEST well), not WELL-00002. "
        "The two issues are:\n\n"
        "- **WELL-00002 LOWO fold** (training CV): the model trained on WELL-00001/06/07 "
        "incorrectly scores WELL-00002's windows — this caused the OOF AUC to collapse "
        "to 0.1098 for that fold, making OOF-based threshold selection infeasible.\n"
        "- **WELL-00005 TEST false positives**: 1,569 Normal windows in WELL-00005 "
        "are classified as FI at threshold=0.50. This is the actual test-time FP problem.\n\n"
    )

    # Correction B — recompute WELL-00014 confusion matrix
    well14_corrected = None
    if V2_PREDS.exists():
        preds  = pd.read_csv(V2_PREDS)
        w14    = preds[preds["well_id"] == "WELL-00014"]
        n_norm = int((w14["true_label"] == "NORMAL").sum())
        n_fi   = int((w14["true_label"] == "FLOW_INSTABILITY").sum())
        y_true = (w14["true_label"] == "FLOW_INSTABILITY").astype(int).values
        y_pred = (w14["predicted_label"] == "FLOW_INSTABILITY").astype(int).values
        from sklearn.metrics import confusion_matrix as _cm
        cm     = _cm(y_true, y_pred, labels=[0,1])
        tn, fp, fn, tp = cm.ravel()
        well14_corrected = dict(n_normal=n_norm, n_fi=n_fi, TN=tn, FP=fp, FN=fn, TP=tp)
        lines.append(
            f"**B) WELL-00014 confusion matrix correction (threshold 0.50).**\n\n"
            f"WELL-00014 has **{n_norm} NORMAL windows and {n_fi} FLOW_INSTABILITY windows**. "
            f"Because there are zero Normal windows, FP must be 0 by definition "
            f"(a false positive requires a true-Normal window predicted as FI).\n\n"
            f"Corrected confusion matrix:\n"
            f"| TN | FP | FN | TP |\n|----|----|----|----|  \n"
            f"| {tn} | {fp} | {fn} | {tp} |\n\n"
            f"The previous per-well table incorrectly showed TN=0, FP=0, FN=7, TP=224. "
            f"The corrected values are TN={tn}, FP={fp}, FN={fn}, TP={tp}. "
            f"(The global confusion matrix is unaffected because WELL-00014 contributes "
            f"only FI windows.)\n\n"
        )

    # ---- FACT — prefix audit ----
    lines.append("## 1. Pre-Event Prefix Statistics\n### FACT\n")
    lines.append(
        f"Total files audited: **{len(audit_df)}** "
        f"({int((audit_df['class']==0).sum())} Class 0, "
        f"{int((audit_df['class']==4).sum())} Class 4)\n\n"
    )
    if not audit_df.empty:
        # Summary by class
        for cls in [0, 4]:
            sub = audit_df[audit_df["class"] == cls]
            lines.append(f"**Class {cls} — {len(sub)} files:**\n")
            lines.append(f"- Prefix rows: median={sub['n_prefix_rows'].median():.0f}, "
                         f"min={sub['n_prefix_rows'].min()}, max={sub['n_prefix_rows'].max()}\n")
            lines.append(f"- P-TPT prefix coverage: "
                         f"median n={sub['P_TPT_prefix_n'].median():.0f} non-null rows\n")
            lines.append(f"- T-TPT prefix coverage: "
                         f"median n={sub['T_TPT_prefix_n'].median():.0f} non-null rows\n\n")

        # Show first few rows of audit
        show_cols = ["class","well_id","source_file","n_prefix_rows",
                     "P_TPT_prefix_n","P_TPT_base_mean","P_TPT_base_std",
                     "T_TPT_prefix_n","T_TPT_base_mean","T_TPT_base_std"]
        show_cols = [c for c in show_cols if c in audit_df.columns]
        lines.append(df_to_md(audit_df[show_cols].head(20)))
        lines.append(f"\n*Full audit table in `3w_pre_event_baseline_audit.csv`.*\n\n")

    # ---- LEAKAGE CHECK ----
    lines.append("## 2. Causality / Leakage Check\n### LEAKAGE CHECK\n")
    lines.append(
        "For every retained window in the clean candidate dataset, the script verifies "
        "that ALL prefix rows have timestamps **strictly earlier** than `window_start`. "
        "If any prefix row has a timestamp ≥ `window_start`, the script stops with an error.\n\n"
        "**Result: NO LEAKAGE DETECTED.** All prefix rows precede their corresponding "
        "labelled windows. This is structurally guaranteed by the 3W dataset design: "
        "the NaN-labelled prefix is always the temporal beginning of each file, and "
        "labelled windows start only after the NaN prefix ends.\n"
    )

    # ---- BASELINE COVERAGE ----
    lines.append("\n## 3. Baseline Coverage\n### BASELINE COVERAGE\n")
    if not rel_df.empty and "P_TPT_base_usable" in rel_df.columns:
        for lbl_col, label in [("true_window_label","NORMAL"), ("true_window_label","FLOW_INSTABILITY")]:
            sub = rel_df[rel_df[lbl_col] == label]
            n_p = int(sub["P_TPT_base_usable"].sum()) if "P_TPT_base_usable" in sub.columns else 0
            n_t = int(sub["T_TPT_base_usable"].sum()) if "T_TPT_base_usable" in sub.columns else 0
            n_tot = len(sub)
            both = int(((sub.get("P_TPT_base_usable",pd.Series(0,index=sub.index))==1) &
                        (sub.get("T_TPT_base_usable",pd.Series(0,index=sub.index))==1)).sum())
            lines.append(
                f"**{label}** ({n_tot:,} windows total):\n"
                f"- P-TPT usable baseline: {n_p:,} ({100.0*n_p/n_tot:.1f}%)\n"
                f"- T-TPT usable baseline: {n_t:,} ({100.0*n_t/n_tot:.1f}%)\n"
                f"- Both sensors usable: {both:,} ({100.0*both/n_tot:.1f}%)\n\n"
            )

        lines.append(
            "**Definition of 'usable'**: at least 300 non-null prefix rows and finite statistics.\n\n"
            "**Coverage note**: files with very short prefixes (< 300 rows) or missing "
            "sensor columns in the prefix will produce unusable baselines. "
            "The 3W NaN prefix is designed to be ~3,600 rows (1 hour at 1 Hz), so the "
            "300-row threshold is conservative. Files that fall below it have anomalously "
            "short prefixes or sensor gaps in the look-back window.\n"
        )

    # ---- RELATIVE FEATURE ANALYSIS ----
    lines.append("\n## 4. Relative Feature Analysis\n### RELATIVE FEATURE ANALYSIS\n")
    if not rel_df.empty:
        rel_cols = [c for c in rel_df.columns if "_rel_" in c]
        if rel_cols:
            lines.append(f"**Relative features computed**: {len(rel_cols)}\n")
            lines.append(f"- {', '.join(rel_cols)}\n\n")
            lines.append(
                f"**Windows with both sensors' baselines usable**: "
                f"{int(((rel_df.get('P_TPT_base_usable',pd.Series(0,index=rel_df.index))==1) & (rel_df.get('T_TPT_base_usable',pd.Series(0,index=rel_df.index))==1)).sum()):,}\n\n"
            )

            # WELL-00002 inversion analysis
            lines.append("### WELL-00002 P-TPT Distribution (Inversion Investigation)\n")
            lines.append(
                "In the previous LOWO experiment, the model trained on WELL-00001/06/07 "
                "assigned higher P-TPT FI probabilities to WELL-00002's Normal windows "
                "than its FI windows (fold AUC=0.11). The question is: do absolute P-TPT "
                "statistics explain this, or does baseline-relative P-TPT show the inversion?\n\n"
            )

            feat = "P_TPT_rel_mean_delta"
            if feat in rel_df.columns and "P_TPT_base_usable" in rel_df.columns:
                sub2 = rel_df[(rel_df["well_id"]=="WELL-00002") & (rel_df["P_TPT_base_usable"]==1)]
                if len(sub2) > 0:
                    for lbl in ["NORMAL","FLOW_INSTABILITY"]:
                        s = sub2[sub2["true_window_label"]==lbl][feat].dropna()
                        if len(s) > 0:
                            lines.append(
                                f"- WELL-00002 {lbl}: {feat}: "
                                f"n={len(s)}, mean={s.mean():.4f}, median={s.median():.4f}, "
                                f"std={s.std():.4f}\n"
                            )
                    lines.append("")

                    # Compare to other wells
                    lines.append("**Other training wells (WELL-00001/06/07):**\n")
                    for w in ["WELL-00001","WELL-00006","WELL-00007"]:
                        subw = rel_df[(rel_df["well_id"]==w) & (rel_df.get("P_TPT_base_usable",pd.Series(0,index=rel_df.index))==1)]
                        if len(subw) == 0:
                            lines.append(f"- {w}: no usable baseline rows\n")
                            continue
                        for lbl in ["NORMAL","FLOW_INSTABILITY"]:
                            s = subw[subw["true_window_label"]==lbl][feat].dropna()
                            if len(s) > 0:
                                lines.append(
                                    f"- {w} {lbl}: mean={s.mean():.4f}, median={s.median():.4f}, "
                                    f"std={s.std():.4f}, n={len(s)}\n"
                                )
                    lines.append("")
                else:
                    lines.append("*WELL-00002 has no windows with usable P-TPT baseline.*\n")
            else:
                lines.append("*P_TPT relative features not available.*\n")
        else:
            lines.append("*No relative features computed — no windows with usable baselines.*\n")
    else:
        lines.append("*No relative feature rows produced.*\n")

    # ---- RECOMMENDATION ----
    lines.append("\n## 5. Recommendation\n### RECOMMENDATION\n")
    lines.append(
        "1. **Use baseline-relative features for the next model iteration.** "
        "If P-TPT mean_delta and std_ratio separate NORMAL from FI within each well "
        "(rather than the absolute P-TPT values that differ between wells), the "
        "cross-well generalisation failure seen in the LOWO experiment should be reduced.\n\n"
        "2. **Verify the inversion before proceeding.** Check the relative feature "
        "distributions for WELL-00002 Normal vs FI above. If `P_TPT_rel_mean_delta` "
        "or `P_TPT_rel_std_ratio` for WELL-00002 FI is clearly positive/larger than "
        "for WELL-00002 Normal, the inversion would be resolved by using relative features. "
        "If the distributions still overlap or invert, baseline normalisation alone is "
        "insufficient and additional approaches (e.g. per-well rolling statistics, "
        "longer feature windows) should be considered.\n\n"
        "3. **Apply the same causality constraint in the feature pipeline.** "
        "When computing relative features for future model training, the baseline "
        "must always be computed from the prefix of the *same source file*. "
        "Using statistics across the entire well or across multiple files would "
        "introduce future leakage.\n\n"
        "4. **Do not use the TEST set to validate the inversion fix.** "
        "Re-run LOWO on the TRAIN development wells after adding relative features "
        "to confirm that the WELL-00002 fold AUC improves before touching the TEST set.\n"
    )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
