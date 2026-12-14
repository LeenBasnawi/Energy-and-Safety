"""Run python -m src.evaluate_model2_q1 from the project root. CV only."""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import PredefinedSplit
from threadpoolctl import threadpool_limits

from src.prepare_model2_baseline import DEST, LABELS, indexed
from src.evaluate_model2_baseline import metrics, predict_oof

ROOT = DEST.parent
OUT = ROOT / "q1_three_sensor_baseline"
CORE = ["P-TPT", "T-TPT", "P-MON-CKP"]
STATS = ["std", "range", "iqr", "slope", "first_diff_mean", "first_diff_std"]
FEATURES = [s + "__" + k for s in CORE for k in STATS]


def prepare():
    meta = indexed()
    quality = pd.read_csv(ROOT / "quality_policy/window_quality_states.csv")
    pd.testing.assert_frame_equal(quality[meta.columns], meta)
    varying = quality[CORE].eq("VARYING").sum(axis=1)
    keep = varying.ge(1)
    np.testing.assert_array_equal(quality.Q1, keep)
    np.testing.assert_array_equal(quality.varying, varying)
    table = pd.read_parquet(DEST / "features.parquet", columns=list(meta)+FEATURES)
    pd.testing.assert_frame_equal(table[meta.columns], meta)
    x = table.loc[keep, FEATURES].reset_index(drop=True)
    for col in FEATURES:
        expected = quality.loc[keep, col.split("__")[0]].ne("UNAVAILABLE")
        np.testing.assert_array_equal(x[col].notna(), expected)
    rows = meta[keep].reset_index(drop=True)
    counts = rows.groupby("target").well.agg(["size", "nunique"])
    if (x.shape != (22265, 18) or np.isinf(x).any().any() or rows.well.nunique() != 23
            or not rows.kind.eq("REAL").all() or not rows.target.eq(rows.raw_label).all()
            or ((varying == 1) & meta.target.eq(109)).sum() != 44):
        raise ValueError("Unexpected Q1 population")
    np.testing.assert_array_equal(counts.loc[LABELS], [[18186,23],[3766,7],[313,6]])
    print(counts, flush=True)
    return meta, keep, rows, x, varying[keep].reset_index(drop=True)


def summarize(pred, scheme, name):
    row, matrix = metrics(pred)
    keys = dict(scheme=scheme, model=name)
    wells = pd.DataFrame([dict(**keys, well=w, fold=g.fold.iloc[0], **metrics(g)[0])
                          for w, g in pred.groupby("well")])
    rates = wells.error_rate
    pooled = dict(**keys, **row, accuracy=1-row["error_rate"], fp109=matrix[:2,2].sum(),
                  missed109=matrix[2,:2].sum(), mean_well_error=rates.mean(),
                  sd_well_error=rates.std(), wells_over_50pct=(rates > .5).sum(),
                  worst_error=rates.max(), complete_failures=(rates == 1).sum())
    return pooled, wells, matrix


def main():
    meta, keep, rows, x, varying = prepare()
    OUT.mkdir(exist_ok=True)
    x.to_parquet(OUT / "features.parquet", index=False)
    comparisons, history, by_class, wells, strata, single = [], [], [], [], [], []
    for scheme, n in [("lowo",23), ("sgkf3",3)]:
        old = pd.read_csv(ROOT / "feature_diagnostic" / f"{scheme}_DYNAMIC_ONLY_predictions.csv")
        pd.testing.assert_frame_equal(old[meta.columns], meta)
        history.append(summarize(old, scheme, "DYNAMIC_ONLY")[0])
        ref = old[keep].reset_index(drop=True)
        if (ref.groupby("well").fold.nunique().max() != 1
                or set(ref.fold) != set(range(1,n+1))):
            raise ValueError("Bad reference folds")
        # Preserve original well assignments even after Q1 exclusion.
        split = PredefinedSplit(ref.fold.to_numpy()-1)
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            new = predict_oof(rows, x, split)
        pd.testing.assert_frame_equal(new.drop(columns="prediction"), ref.drop(columns="prediction"))
        new.assign(varying=varying, dynamic_only_prediction=ref.prediction).to_csv(
            OUT / f"{scheme}_predictions.csv", index=False)
        for name, pred in [("Q1", new), ("DYNAMIC_ONLY", ref)]:
            pooled, local, matrix = summarize(pred, scheme, name)
            comparisons.append(pooled)
            wells.append(local)
            if name == "Q1":
                pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
                    OUT / f"{scheme}_confusion.csv", index_label="actual")
            for label in LABELS:
                by_class.append(dict(scheme=scheme, model=name, label=label, **{
                    k: pooled[f"{k}_{label}"] for k in
                    ["precision","recall","f1","support","predicted"]}))
            for count, group in pred.groupby(varying):
                strata.append(dict(scheme=scheme, model=name, varying=count, **metrics(group)[0]))
            subset = pred[(varying == 1) & pred.target.eq(109)]
            for well, group in [("all",subset), *subset.groupby("well")]:
                single.append(dict(scheme=scheme, model=name, well=well, windows=len(group),
                                   recall=group.prediction.eq(109).mean(),
                                   **{f"pred_{k}":group.prediction.eq(k).sum() for k in LABELS}))
    scores = pd.DataFrame(comparisons)
    results = {"metrics": scores[scores.model == "Q1"], "matched_comparison": scores,
               "original_dynamic_only": pd.DataFrame(history),
               "per_class_metrics": pd.DataFrame(by_class),
               "per_well_metrics": pd.concat(wells, ignore_index=True),
               "quality_group_metrics": pd.DataFrame(strata),
               "single_varying_transient": pd.DataFrame(single)}
    lines = ["REAL 600-second classification. Q1 requires at least one VARYING target sensor.",
             "0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT. 71 excluded (59/12/0).",
             "Original well folds. Q1 trained on eligible training wells only. DYNAMIC_ONLY",
             "uses original predictions filtered for scoring, so training populations differ.",
             "Constants preserved. Fold-only median imputation, StandardScaler, balanced logistic",
             "regression (max_iter=3000). Trace and quality fields excluded. No final fit.",
             "Confusion rows actual, columns predicted. Undefined ratios blank. Sample SD across wells.",
             "Predictors", *FEATURES]
    for name, frame in results.items():
        frame.to_csv(OUT / (name+".csv"), index=False)
        lines.extend([name, frame.to_string(index=False)])
    (OUT / "summary.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
