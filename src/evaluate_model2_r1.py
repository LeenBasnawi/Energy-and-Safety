"""REAL-only R1. Run python -m src.evaluate_model2_r1 from project root."""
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

OUT = DEST.parent / "relative_r1"
REF = DEST.parent / "feature_diagnostic"
COLUMNS = [s + "__relative_mean_delta" for s in SENSORS]


def delta(samples, t):
    if t < 600 or t + 600 > len(samples):
        raise ValueError("Incomplete time interval")
    history = samples[t-600:t]
    window = samples[t:t+600]
    result = np.full(5, np.nan)
    for j, (prior, current) in enumerate(zip(history.T, window.T)):
        prior = prior[np.isfinite(prior)]
        current = current[np.isfinite(current)]
        if len(prior) >= 480 and len(current) >= 480:
            result[j] = current.mean() - np.median(prior)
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
                    x[row.Index] = delta(samples, t)
    audit = pd.read_csv(DEST.parent / "historical_baseline_audit/history_availability.csv")
    audit = audit[audit.seconds == 600].reset_index(drop=True)
    pd.testing.assert_frame_equal(meta, audit[meta.columns])
    np.testing.assert_array_equal(np.isfinite(x).sum(axis=1), audit.n_delta)
    return pd.DataFrame(x, columns=COLUMNS)


def evaluate(meta, x):
    pooled, classes, wells = [], [], []
    for scheme, splitter in [("lowo", LeaveOneGroupOut()), ("sgkf3", StratifiedGroupKFold(3))]:
        pred = predict_oof(meta, x, splitter)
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
        pooled.append(dict(scheme=scheme, features="R1", accuracy=1-row["error_rate"],
                           mean_well_error=rates.mean(), sd_well_error=rates.std(),
                           wells_over_50pct=(rates > .5).sum(),
                           fp109=row["predicted_109"]-cm[2, 2], **row))
    scores = pd.DataFrame(pooled)
    per_class = pd.DataFrame(classes)
    per_well = pd.DataFrame(wells)
    for name, frame in [("metrics", scores), ("per_class_metrics", per_class),
                        ("per_well_metrics", per_well)]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    comparison = pd.concat([pd.read_csv(REF / "comparison_metrics.csv"), scores])
    cols = ["scheme","features","macro_f1","balanced_accuracy","accuracy","f1_109",
            "true0_pred4","true0_pred109","fp109","mean_well_error","sd_well_error","wells_over_50pct"]
    lines = ["R1 REAL 600s classification at window end. 0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT.",
             "Target mean [T,T+600) minus historical median [T-600,T), >=480 finite values each.",
             "Fold-only median imputation, StandardScaler, balanced logistic regression max_iter=3000.",
             "All prior well assignments verified. Four all-missing rows retained for fold imputation.",
             "Missing counts", x.isna().sum().to_string(), "Confusions: rows actual, columns predicted.",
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
