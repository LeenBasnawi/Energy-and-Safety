"""Diagnostic CV only. Run python -m src.evaluate_model2_baseline from project root."""
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.prepare_model2_baseline import DEST, FEATURES, LABELS, SENSORS, indexed


def predict_oof(meta, x, splitter):
    out = meta.copy()
    out["fold"] = -1
    out["prediction"] = -1
    for fold, (tr, va) in enumerate(splitter.split(x, meta.target, meta.well), 1):
        train, valid = meta.iloc[tr], meta.iloc[va]
        if (set(train.well) & set(valid.well) or set(train.target) != set(LABELS)
                or len(np.union1d(tr, va)) != len(meta) or out.loc[va, "fold"].ne(-1).any()
                or x.iloc[tr].isna().all().any()):
            raise ValueError(f"Invalid fold {fold}")
        pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(class_weight="balanced", max_iter=3000))
        pipeline.fit(x.iloc[tr], train.target)
        out.loc[va, "fold"] = fold
        out.loc[va, "prediction"] = pipeline.predict(x.iloc[va])
    if not out.prediction.isin(LABELS).all() or out.groupby("well").fold.nunique().max() != 1:
        raise ValueError("Incomplete held-out coverage")
    return out


def metrics(part):
    cm = confusion_matrix(part.target, part.prediction, labels=LABELS)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    correct = cm.diagonal()
    with np.errstate(invalid="ignore"):
        precision = correct / predicted
        recall = correct / support
        f1 = 2 * correct / (support + predicted)
    row = dict(windows=len(part), present="|".join(map(str, sorted(part.target.unique()))),
               errors=len(part) - cm.trace(), error_rate=1 - cm.trace() / len(part),
               balanced_accuracy=recall.mean() if support.min() else np.nan,
               macro_f1=f1.mean() if support.min() else np.nan)
    for i, label in enumerate(LABELS):
        for field, values in dict(support=support, predicted=predicted, precision=precision,
                                  recall=recall, f1=f1).items():
            row[f"{field}_{label}"] = values[i]
        for j, guess in enumerate(LABELS):
            row[f"true{label}_pred{guess}"] = cm[i, j]
    return row, cm


def report(name, out, lines):
    out.to_csv(DEST / f"{name}_predictions.csv", index=False)
    pooled, cm = metrics(out)
    matrix = pd.DataFrame(cm, index=LABELS, columns=LABELS)
    matrix.to_csv(DEST / f"{name}_confusion.csv", index_label="actual")
    wells = pd.DataFrame([dict(well=w, fold=g.fold.iloc[0], **metrics(g)[0])
                          for w, g in out.groupby("well")])
    wells["error_share"] = wells.errors / pooled["errors"] if pooled["errors"] else 0
    wells["window_share"] = wells.windows / len(out)
    wells.sort_values("error_rate", ascending=False, inplace=True)
    wells.to_csv(DEST / f"{name}_wells.csv", index=False)
    lines.extend([name, str(pd.Series(pooled).to_string()), matrix.to_string(),
                  "Wells by error rate",
                  wells[["well", "windows", "errors", "error_rate", "error_share",
                         "window_share"]].to_string(index=False),
                  "Transient-positive wells",
                  wells.loc[wells.support_109 > 0, ["well", "support_109", "predicted_109",
                            "precision_109", "recall_109", "f1_109"]].to_string(index=False),
                  "Mean recall over supporting wells",
                  wells[[f"recall_{k}" for k in LABELS]].mean().to_string()])
    return dict(scheme=name, **pooled)


def main():
    table = pd.read_parquet(DEST / "features.parquet")
    meta = indexed()
    pd.testing.assert_frame_equal(table[meta.columns], meta)
    if (SENSORS != ["P-TPT", "P-PDG", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]
            or len(set(FEATURES)) != 40 or set(meta.columns) & set(FEATURES)
            or list(table.columns) != list(meta.columns) + FEATURES):
        raise ValueError("Feature allowlist mismatch")
    x = table.loc[:, FEATURES].astype(float)
    if np.isinf(x.to_numpy()).any():
        raise ValueError("Infinite sensor features")
    lines = [f"REAL 600s | sklearn {sklearn.__version__} | 0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT",
             "Training-only median imputation, StandardScaler, LogisticRegression balanced, max_iter=3000.",
             "No resampling. Confusion rows true, columns predicted. Undefined ratios blank.",
             "Per-well macro scores blank if any class absent. F1 uses 2TP/(actual+predicted).",
             meta.target.value_counts().to_string(), meta.target.value_counts(normalize=True).to_string(),
             "Feature allowlist and missing counts", x.isna().sum().to_string()]
    print("\n".join(lines), flush=True)
    results = []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for name, method in [("lowo", LeaveOneGroupOut()), ("sgkf3", StratifiedGroupKFold(3))]:
            results.append(report(name, predict_oof(meta, x, method), lines))
    pd.DataFrame(results).to_csv(DEST / "metrics.csv", index=False)
    (DEST / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
