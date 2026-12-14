"""Run python -m src.model2_feature_diagnostic from the project root."""
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from src.prepare_model2_baseline import DEST, FEATURES, LABELS, indexed
from src.evaluate_model2_baseline import predict_oof, metrics

OUT = DEST.parent / "feature_diagnostic"
SETS = {
    "ALL_40": FEATURES,
    "NO_VALID_RATIO": [f for f in FEATURES if not f.endswith("__valid_ratio")],
    "DYNAMIC_ONLY": [f for f in FEATURES if not f.endswith(("__valid_ratio", "__mean"))],
    "LEVEL_ONLY": [f for f in FEATURES if f.endswith("__mean")],
}


def distributions(table):
    # Descriptive statistics only. No pooled statistic enters the model.
    frames = []
    for scope in ["all", *LABELS]:
        part = table if scope == "all" else table[table.target == scope]
        groups = part.groupby("well")[FEATURES]
        stats = {"median": groups.median(), "iqr": groups.quantile(.75) - groups.quantile(.25),
                 "observed": groups.count(), "missing_fraction": groups.count().rsub(
                     groups.size(), axis=0).div(groups.size(), axis=0)}
        long = pd.concat({k: v.rename_axis(columns="feature").stack(dropna=False)
                          for k, v in stats.items()}, axis=1).reset_index()
        long["scope"] = scope
        frames.append(long)
    detail = pd.concat(frames, ignore_index=True)
    detail.to_csv(OUT / "well_distributions.csv", index=False)
    result = []
    for feature, group in detail.groupby("feature"):
        med = group.pivot(index="well", columns="scope", values="median")
        normal = group[group.scope == 0]
        base = table.loc[table.target == 0, ["well", feature]].dropna()
        values = base[feature]
        residual = values - base.groupby("well")[feature].transform("mean")
        total = ((values - values.mean()) ** 2).sum()
        between = med[0].quantile(.75) - med[0].quantile(.25)
        within = normal.iqr.median()
        row = dict(feature=feature, normal_wells=med[0].count(),
                   normal_between_iqr=between, normal_within_iqr=within,
                   ratio=between / within if within > 0 else np.nan,
                   normal_well_eta2=1 - (residual ** 2).sum() / total if total else np.nan,
                   normal_median_min=med[0].min(), normal_median_max=med[0].max(),
                   normal_missing_max=normal.missing_fraction.max())
        for label in [4, 109]:
            delta = (med[label] - med[0]).dropna()
            row.update({f"paired_{label}": len(delta), f"up_{label}": (delta > 0).sum(),
                        f"down_{label}": (delta < 0).sum(),
                        f"median_abs_shift_{label}": delta.abs().median()})
        result.append(row)
    frame = pd.DataFrame(result).sort_values("normal_well_eta2", ascending=False)
    frame.to_csv(OUT / "distribution_summary.csv", index=False)
    return frame


def main():
    OUT.mkdir(exist_ok=True)
    table = pd.read_parquet(DEST / "features.parquet")
    meta = indexed()
    pd.testing.assert_frame_equal(table[meta.columns], meta)
    if (list(map(len, SETS.values())) != [40, 35, 30, 5]
            or set(meta) & set(FEATURES) or np.isinf(table[FEATURES]).any().any()):
        raise ValueError("Invalid predictor set")
    comparison, classes, wells = [], [], []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for scheme, split in [("lowo", LeaveOneGroupOut()), ("sgkf3", StratifiedGroupKFold(3))]:
            old = pd.read_csv(DEST / f"{scheme}_predictions.csv")
            pd.testing.assert_frame_equal(old[meta.columns], meta)
            for name, columns in SETS.items():
                print(scheme, name, flush=True)
                pred = predict_oof(meta, table[columns].astype(float), split)
                if not pred.fold.equals(old.fold) or (name == "ALL_40" and
                                                       not pred.prediction.equals(old.prediction)):
                    raise ValueError("Baseline replication or partition mismatch")
                stem = f"{scheme}_{name}"
                pred.to_csv(OUT / f"{stem}_predictions.csv", index=False)
                pooled, matrix = metrics(pred)
                pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
                    OUT / f"{stem}_confusion.csv", index_label="actual")
                key = dict(scheme=scheme, features=name)
                for label in LABELS:
                    classes.append(dict(**key, label=label, **{
                        k: pooled[f"{k}_{label}"] for k in
                        ["support", "predicted", "precision", "recall", "f1"]}))
                local = [dict(**key, well=w, fold=g.fold.iloc[0], **metrics(g)[0])
                         for w, g in pred.groupby("well")]
                wells.extend(local)
                rates = pd.DataFrame(local).error_rate
                comparison.append(dict(**key, accuracy=1-pooled["error_rate"],
                                       mean_well_error=rates.mean(), sd_well_error=rates.std(),
                                       wells_over_50pct=(rates > .5).sum(),
                                       fp109=pooled["predicted_109"]-matrix[2, 2], **pooled))
    dist = distributions(table)
    scores = pd.DataFrame(comparison)
    by_well = pd.DataFrame(wells)
    scores.to_csv(OUT / "comparison_metrics.csv", index=False)
    by_well.to_csv(OUT / "per_well_metrics.csv", index=False)
    pd.DataFrame(classes).to_csv(OUT / "per_class_metrics.csv", index=False)
    focus = by_well[by_well.well.str[-2:].isin(["01","02","06","37","40","41","42"])]
    lines = ["REAL 600s | 0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT",
             "Same folds as baseline. ALL_40 reproduced both prediction vectors.",
             "Fold-only median imputation, scaling and balanced logistic regression (3000 max iterations).",
             "Confusion rows actual, columns predicted. Undefined ratios blank.",
             "Well error mean and sample SD give each well equal weight.",
             scores.to_string(index=False), focus.to_string(index=False),
             "Normal-only eta squared = fraction of observed window variance between wells.",
             "Between IQR of well medians vs median within-well IQR. Ratio blank for zero denominator.",
             "Shifts compare event and normal medians within matched wells, excluding missing pairs.",
             "Up/down exclude ties. Descriptive only, correlated windows and unequal well sizes.",
             dist.to_string(index=False), *[f"{k}: {v}" for k, v in SETS.items()]]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
