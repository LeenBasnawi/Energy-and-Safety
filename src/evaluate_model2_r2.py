"""R2 only. Run python -m src.evaluate_model2_r2 from the project root."""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from src.prepare_model2_baseline import DEST, LABELS, SENSORS, indexed
from src.evaluate_model2_baseline import predict_oof, metrics
from src.evaluate_model2_r1 import OUT as R1, REF, COLUMNS

OUT = DEST.parent / "relative_r2"
STATS = ("std", "range", "iqr", "slope", "first_diff_mean", "first_diff_std")
DYNAMIC = [f"{s}__{stat}" for s in SENSORS for stat in STATS]


def prepare(meta):
    base = pd.read_parquet(DEST / "features.parquet")
    pd.testing.assert_frame_equal(base[meta.columns], meta)
    trace = pd.read_csv(R1 / "lowo_predictions.csv")
    pd.testing.assert_frame_equal(trace[meta.columns], meta)
    deltas = pd.read_parquet(R1 / "features.parquet")
    if list(deltas) != COLUMNS or not deltas.index.equals(meta.index):
        raise ValueError("R1 feature alignment mismatch")
    audit = pd.read_csv(DEST.parent / "historical_baseline_audit/history_availability.csv")
    audit = audit[audit.seconds == 600].reset_index(drop=True)
    pd.testing.assert_frame_equal(meta, audit[meta.columns])
    np.testing.assert_array_equal(deltas.count(axis=1), audit.n_delta)
    x = pd.concat([deltas, base[DYNAMIC]], axis=1).astype(float)
    if (x.shape != (22336, 35) or not x.columns.is_unique or set(x) & set(meta)
            or np.isinf(x.to_numpy()).any() or not meta.kind.eq("REAL").all()):
        raise ValueError("Invalid R2 feature table")
    return x


def eta(values, wells):
    total = ((values - values.mean()) ** 2).sum()
    residual = values - values.groupby(wells).transform("mean")
    return 1 - (residual ** 2).sum() / total if total else np.nan


def fingerprint(meta, x):
    # Descriptive only. Missingness never enters the model as a separate input.
    normal = meta.target == 0
    wells = meta.loc[normal, "well"]
    rows = []
    for col in x:
        v = x.loc[normal, col]
        rows.append(dict(feature=col, group="delta" if col in COLUMNS else "dynamic",
                         observed=v.count(), eta2=eta(v, wells),
                         missing_eta2=eta(v.isna().astype(float), wells)))
    fp = pd.DataFrame(rows)
    fp.to_csv(OUT / "fingerprint_comparison.csv", index=False)
    return pd.concat([fp, fp.assign(group="R2")]).groupby("group")[
        ["eta2", "missing_eta2"]].agg(["mean", "median", "max"])


def evaluate(meta, x):
    pooled, classes, wells = [], [], []
    for scheme, splitter in [("lowo", LeaveOneGroupOut()), ("sgkf3", StratifiedGroupKFold(3))]:
        pred = predict_oof(meta, x, splitter)
        old = pd.read_csv(R1 / f"{scheme}_predictions.csv")
        pd.testing.assert_frame_equal(pred.drop(columns="prediction"), old.drop(columns="prediction"))
        for name in ("ALL_40", "NO_VALID_RATIO", "LEVEL_ONLY", "DYNAMIC_ONLY"):
            old = pd.read_csv(REF / f"{scheme}_{name}_predictions.csv")
            pd.testing.assert_frame_equal(pred.drop(columns="prediction"), old.drop(columns="prediction"))
        pred.to_csv(OUT / f"{scheme}_predictions.csv", index=False)
        row, cm = metrics(pred)
        pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
            OUT / f"{scheme}_confusion.csv", index_label="actual")
        for label in LABELS:
            classes.append(dict(scheme=scheme, label=label, **{
                key: row[f"{key}_{label}"] for key in
                ("precision", "recall", "f1", "support", "predicted")}))
        local = [dict(scheme=scheme, well=w, fold=g.fold.iloc[0], **metrics(g)[0])
                 for w, g in pred.groupby("well")]
        wells.extend(local)
        rates = pd.DataFrame(local).error_rate
        pooled.append(dict(scheme=scheme, features="R2", accuracy=1-row["error_rate"],
                           mean_well_error=rates.mean(), sd_well_error=rates.std(),
                           wells_over_50pct=(rates > .5).sum(),
                           fp109=row["predicted_109"]-cm[2, 2], **row))
    scores = pd.DataFrame(pooled)
    per_class = pd.DataFrame(classes)
    per_well = pd.DataFrame(wells)
    for name, frame in [("metrics", scores), ("per_class_metrics", per_class),
                        ("per_well_metrics", per_well)]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    comparison = pd.concat([pd.read_csv(REF / "comparison_metrics.csv"), pd.read_csv(R1 / "metrics.csv"), scores])
    prior = pd.concat([pd.read_csv(REF / "per_well_metrics.csv"),
                       pd.read_csv(R1 / "per_well_metrics.csv").assign(features="R1"),
                       per_well.assign(features="R2")])
    worst = prior.groupby(["scheme", "features"]).error_rate.max().rename("worst_error")
    comparison = comparison.join(worst, on=["scheme", "features"])
    comparison.to_csv(OUT / "comparison.csv", index=False)
    cols = ["scheme","features","macro_f1","balanced_accuracy","accuracy","precision_109","f1_109","worst_error",
            "true0_pred4","true0_pred109","fp109","mean_well_error","sd_well_error","wells_over_50pct"]
    lines = ["R2 REAL 600s classification at window end. 0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT.",
             "Target mean [T,T+600) minus historical median [T-600,T), >=480 finite values each.",
             "Fold-only median imputation, StandardScaler, balanced logistic regression max_iter=3000.",
             "All prior well assignments verified. Only the five R1 deltas and 30 target-window dynamics were used.",
             "NORMAL between-well variance fractions per feature, observed and missingness separately.",
             "Unweighted feature summaries. These do not test nonlinear or joint well identification.",
             fingerprint(meta, x).to_string(), "Missing counts", x.isna().sum().to_string(), "Confusions: rows actual, columns predicted.",
             "Well SD uses sample denominator. Undefined metrics blank in CSV.",
             comparison[cols].sort_values("scheme").to_string(index=False),
             per_class.to_string(index=False), per_well.to_string(index=False)]
    (OUT / "summary.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    print(scores.to_string(index=False))


def main():
    meta = indexed()
    x = prepare(meta)
    OUT.mkdir(exist_ok=True)
    x.to_parquet(OUT / "features.parquet", index=False)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        evaluate(meta, x)


if __name__ == "__main__":
    main()
