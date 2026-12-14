"""Run python -m src.evaluate_model2_class_weights. Diagnostic CV only."""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.model2_feature_diagnostic import SETS, OUT as REF
from src.prepare_model2_baseline import DEST, LABELS, indexed
from src.evaluate_model2_baseline import metrics

OUT = DEST.parent / "class_weight_sensitivity"
SENSORS = ["P-TPT", "P-PDG", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]
STATS = ["std", "range", "iqr", "slope", "first_diff_mean", "first_diff_std"]
FEATURES = [s+"__"+k for s in SENSORS for k in STATS]


def weights(regime, y):
    counts = y.value_counts().reindex(LABELS)
    if counts.isna().any() or (counts <= 0).any():
        raise ValueError("Missing training class")
    freq = counts / len(y)
    if regime == "W1":
        w = freq * 0 + 1
        parameter = None
    elif regime == "W2":
        w = 1 / (len(LABELS)*freq)
        parameter = "balanced"
    elif regime == "W3":
        w = 1 / np.sqrt(freq)
        w /= freq.dot(w)
        parameter = w.to_dict()
    else:
        raise ValueError(regime)
    np.testing.assert_allclose(y.map(w).mean(), 1.0, rtol=1e-12)
    return parameter, counts, w


def predict(meta, x, reference, scheme, regime, logs):
    folds = reference.fold
    expected = 23 if scheme == "lowo" else 3
    if (set(folds) != set(range(1, expected+1))
            or folds.groupby(meta.well).nunique().max() != 1):
        raise ValueError("Invalid well assignments")
    out = meta.assign(fold=folds, prediction=-1)
    for fold in range(1, expected+1):
        va = np.flatnonzero(folds == fold)
        tr = np.flatnonzero(folds != fold)
        if (set(meta.well.iloc[tr]) & set(meta.well.iloc[va])
                or x.iloc[tr].isna().all().any() or len(tr)+len(va) != len(meta)):
            raise ValueError("Invalid partition")
        y = meta.target.iloc[tr]
        param, counts, w = weights(regime, y)
        pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(class_weight=param, max_iter=3000))
        pipeline.fit(x.iloc[tr], y)
        out.loc[va,"prediction"] = pipeline.predict(x.iloc[va])
        for k in LABELS:
            logs.append(dict(scheme=scheme, regime=regime, fold=fold, label=k,
                             train_count=counts[k], train_size=len(y), weight=w[k]))
    if not out.prediction.isin(LABELS).all():
        raise ValueError("Incomplete predictions")
    if regime == "W2":
        pd.testing.assert_frame_equal(out, reference, check_exact=True)
        print(scheme, "W2 exact reproduction", len(out), flush=True)
    return out


def stats(part):
    row, cm = metrics(part)
    tp = int(cm[2,2])
    fp = int(cm[:2,2].sum())
    row.update(accuracy=1-row["error_rate"], tp109=tp, fp109=fp,
               missed109=int(cm[2,:2].sum()), fp_per_tp=fp/tp if tp else np.nan,
               pct_false109=100*fp/(tp+fp) if tp+fp else np.nan,
               fpr109=fp/cm[:2].sum() if cm[:2].sum() else np.nan)
    return row, cm


def report(predictions, logs):
    pooled, classes, wells = [], [], []
    for (scheme, regime), pred in sorted(predictions.items()):
        key = dict(scheme=scheme, regime=regime)
        stem = scheme+"_"+regime
        pred.to_csv(OUT/(stem+"_predictions.csv"), index=False)
        row, cm = stats(pred)
        pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/(stem+"_confusion.csv"),index_label="actual")
        local = pd.DataFrame([dict(**key, well=well, fold=part.fold.iloc[0], **stats(part)[0])
                              for well,part in pred.groupby("well")])
        wells.append(local)
        rates = local.error_rate
        pooled.append(dict(**key,**row,mean_well_error=rates.mean(),sd_well_error=rates.std(),
                           wells_over_50pct=(rates > .5).sum(), complete_failures=(rates == 1).sum(),
                           worst_error=rates.max(), worst_wells="|".join(local.well[rates==rates.max()])))
        for k in LABELS:
            classes.append(dict(**key,label=k,**{f:row[f"{f}_{k}"] for f in
                                                 ("support","predicted","precision","recall","f1")}))
    scores = pd.DataFrame(pooled)
    well = pd.concat(wells,ignore_index=True)
    trans = well.loc[well.support_109 > 0,["scheme","regime","well","support_109","tp109",
                                          "recall_109","fp109","true0_pred109","true4_pred109"]]
    fp = scores[["scheme","regime","true0_pred4","true0_pred109","true4_pred109","predicted_109",
                 "tp109","fp109","missed109","fp_per_tp","pct_false109","fpr109"]].copy()
    baseline = fp[fp.regime=="W2"].set_index("scheme").fp109
    fp["reduction_vs_W2"] = fp.scheme.map(baseline)-fp.fp109
    fp["reduction_pct"] = 100*fp.reduction_vs_W2/fp.scheme.map(baseline)
    frames = dict(metrics=scores,per_class_metrics=pd.DataFrame(classes),
                  false_positive_comparison=fp,transient_well_metrics=trans,
                  per_well_metrics=well,fold_weights=pd.DataFrame(logs))
    lines = ["REAL 600s DYNAMIC_ONLY. 0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT.",
             "W2 reproduced every saved prediction and fold in LOWO and SGKF-3 before W1/W3.",
             "Fold-only median imputation, scaling and logistic regression max_iter=3000.",
             "W1 None. W2 balanced. W3 inverse square root of training frequency divided by",
             "its training sample mean. Default predict, no threshold changes.",
             "Confusion rows true, columns predicted. Sample SD across 23 wells.",
             "fp_per_tp and pct_false109 use TP and predicted positives respectively.",
             "fpr109 uses all non-transient windows. Undefined metrics blank in CSV.",
             *FEATURES]
    for name,frame in frames.items():
        frame.to_csv(OUT/(name+".csv"),index=False)
        if name != "fold_weights":
            lines.extend([name,frame.to_string(index=False)])
    (OUT/"summary.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(scores.to_string(index=False))


def main():
    meta = indexed()
    data = pd.read_parquet(DEST/"features.parquet", columns=list(meta)+FEATURES)
    pd.testing.assert_frame_equal(meta,data[meta.columns])
    x = data[FEATURES].astype(float)
    if (FEATURES != SETS["DYNAMIC_ONLY"] or x.shape != (22336,30)
            or np.isinf(x).any().any() or not meta.kind.eq("REAL").all()):
        raise ValueError("Unexpected feature set or population")
    refs, predictions, logs = {}, {}, []
    for scheme in ("lowo","sgkf3"):
        ref = pd.read_csv(REF/f"{scheme}_DYNAMIC_ONLY_predictions.csv")
        pd.testing.assert_frame_equal(meta,ref[meta.columns])
        refs[scheme] = ref
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        for regime in ("W2","W1","W3"):
            for scheme,ref in refs.items():
                print(regime,scheme,flush=True)
                predictions[scheme,regime] = predict(meta,x,ref,scheme,regime,logs)
    OUT.mkdir(exist_ok=True)
    report(predictions,logs)


if __name__ == "__main__":
    main()
