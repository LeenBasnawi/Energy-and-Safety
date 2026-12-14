"""REAL-only R3. Run python -m src.evaluate_model2_r3 from project root."""
import io
import warnings
import zipfile

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from src.prepare_model2_baseline import BASE, DEST, LABELS, SENSORS, indexed, extract_well_id
from src.evaluate_model2_baseline import predict_oof, metrics

from src.audit_model2_history import relative, NAMES
from src.evaluate_model2_r2 import eta, OUT as R2, R1

OUT = DEST.parent / "relative_r3"
REF = DEST.parent / "feature_diagnostic"
COLUMNS = [s + "__robust_historical_deviation" for s in SENSORS]


def robust(samples, t):
    if t < 600 or t + 600 > len(samples):
        raise ValueError("Incomplete time interval")
    history = samples[t-600:t]
    window = samples[t:t+600]
    result = np.full(5, np.nan)
    for j, (prior, current) in enumerate(zip(history.T, window.T)):
        current = current[np.isfinite(current)]
        if len(current) >= 480:
            # Only the robust component uses the supplied mean and historical quartiles.
            values = relative(prior, (current.mean(), np.nan, np.nan, np.nan))
            if values is not None:
                result[j] = values[NAMES.index("robust")]
    return result


def prepare(meta):
    if SENSORS != ["P-TPT", "P-PDG", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]:
        raise ValueError("Sensor list changed")
    x = np.full((len(meta), 5), np.nan)
    for archive, group in meta.groupby("archive"):
        print(archive, flush=True)
        with zipfile.ZipFile(BASE / archive) as source:
            for name, part in group.groupby("filename"):
                if not part.well.eq(extract_well_id(name)).all():
                    raise ValueError(name)
                frame = pd.read_parquet(io.BytesIO(source.read(name)), columns=SENSORS)
                samples = frame[SENSORS].to_numpy(dtype=float, na_value=np.nan)
                for row in part.itertuples():
                    t = row.offset
                    times = frame.index[t-600:t+600]
                    if (len(times) != 1200 or str(times[600]) != row.start_time
                            or not (np.diff(times) == np.timedelta64(1, "s")).all()):
                        raise ValueError("Time alignment mismatch")
                    x[row.Index] = robust(samples, t)
    audit = pd.read_csv(DEST.parent / "historical_baseline_audit/history_availability.csv")
    audit = audit[audit.seconds == 600].reset_index(drop=True)
    pd.testing.assert_frame_equal(meta, audit[meta.columns])
    np.testing.assert_array_equal(np.isfinite(x).sum(axis=1), audit.n_robust)
    if np.isinf(x).any():
        raise ValueError("Infinite R3 input")
    return pd.DataFrame(x, columns=COLUMNS)


def diagnostic(meta, x):
    # Diagnostic masks never enter predict_oof.
    absent = x.isna().set_axis(SENSORS, axis=1)
    normal = meta.target.eq(0)
    by_well = meta.loc[normal, "well"]
    rows = []
    for label in ["all", *LABELS]:
        subset = meta if label == "all" else meta[meta.target == label]
        for well, group in [("all", subset), *subset.groupby("well")]:
            mask = absent.loc[group.index]
            for sensor in ["all", *SENSORS]:
                cells = mask if sensor == "all" else mask[[sensor]]
                n = int(cells.to_numpy().sum())
                row = dict(target=label, well=well, sensor=sensor, windows=len(group),
                           missing=n, cells=cells.size, missing_pct=100*n/cells.size,
                           all_five_missing=int(mask.all(axis=1).sum()))
                if label == well == "all" and sensor != "all":
                    row["normal_missing_eta2"] = eta(absent.loc[normal, sensor].astype(float), by_well)
                    row["normal_value_eta2"] = eta(x.loc[normal, sensor + "__robust_historical_deviation"], by_well)
                rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "missingness_diagnostic.csv", index=False)
    return result[(result.well == "all") | ((result.target == "all") & (result.sensor == "all"))]


def evaluate(meta, x):
    pooled, classes, wells = [], [], []
    for scheme, splitter in [("lowo", LeaveOneGroupOut()), ("sgkf3", StratifiedGroupKFold(3))]:
        pred = predict_oof(meta, x, splitter)
        old = pd.read_csv(R2 / f"{scheme}_predictions.csv")
        pd.testing.assert_frame_equal(pred.drop(columns="prediction"), old.drop(columns="prediction"))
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
        pooled.append(dict(scheme=scheme, features="R3", accuracy=1-row["error_rate"],
                           mean_well_error=rates.mean(), sd_well_error=rates.std(),
                           wells_over_50pct=(rates > .5).sum(),
                           fp109=row["predicted_109"]-cm[2, 2], **row))
    scores = pd.DataFrame(pooled)
    per_class = pd.DataFrame(classes)
    per_well = pd.DataFrame(wells)
    for name, frame in [("metrics", scores), ("per_class_metrics", per_class),
                        ("per_well_metrics", per_well)]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    comparison = pd.concat([pd.read_csv(REF / "comparison_metrics.csv"), pd.read_csv(R1 / "metrics.csv"), pd.read_csv(R2 / "metrics.csv"), scores])
    prior = pd.concat([pd.read_csv(REF / "per_well_metrics.csv"),
                       pd.read_csv(R1 / "per_well_metrics.csv").assign(features="R1"),
                       pd.read_csv(R2 / "per_well_metrics.csv").assign(features="R2"),
                       per_well.assign(features="R3")])
    worst = prior.groupby(["scheme", "features"]).error_rate.max().rename("worst_error")
    comparison = comparison.join(worst, on=["scheme", "features"])
    comparison.to_csv(OUT / "comparison.csv", index=False)
    cols = ["scheme","features","macro_f1","balanced_accuracy","accuracy","precision_109","recall_109","f1_109","worst_error",
            "true0_pred4","true0_pred109","fp109","mean_well_error","sd_well_error","wells_over_50pct"]
    lines = ["R3 REAL 600s classification at window end. 0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT.",
             "Target mean [T,T+600) minus historical median [T-600,T), divided by historical IQR. Minimum 480 finite values each.",
             "Fold-only median imputation, StandardScaler, balanced logistic regression max_iter=3000.",
             "All prior well assignments verified. Five robust deviations only. Unsafe IQR left missing by audit_model2_history.relative.",
             "NORMAL between-well variance fractions per feature, observed and missingness separately.",
             "Missing percentages count sensor-window cells. Missingness is not an event label.",
             diagnostic(meta, x).to_string(), "Missing counts", x.isna().sum().to_string(), "Confusions: rows actual, columns predicted.",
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
