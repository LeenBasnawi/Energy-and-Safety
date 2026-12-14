"""Run python -m src.evaluate_model2_random_forest from project root. No final fit."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src.evaluate_model2_class_weights import FEATURES, OUT as LR, weights, stats
from src.prepare_model2_baseline import DEST, indexed, LABELS
from src.model2_feature_diagnostic import SETS, OUT as REF

OUT = LR.parent / "random_forest_baseline"
SCHEMES = {"lowo": 23, "sgkf3": 3}
REGIMES = ("W1", "W2", "W3")


def run():
    meta = indexed()
    data = pd.read_parquet(DEST/"features.parquet", columns=list(meta)+FEATURES)
    pd.testing.assert_frame_equal(meta, data[meta.columns])
    x = data[FEATURES].astype(float)
    if (FEATURES != SETS["DYNAMIC_ONLY"] or x.shape != (22336,30)
            or np.isinf(x).any().any() or not meta.kind.eq("REAL").all()):
        raise ValueError("Unexpected feature set or population")
    OUT.mkdir(exist_ok=True)
    logs, importances = [], []
    for scheme, n in SCHEMES.items():
        original = pd.read_csv(REF/f"{scheme}_DYNAMIC_ONLY_predictions.csv")
        pd.testing.assert_frame_equal(meta, original[meta.columns])
        folds = original.fold
        if (set(folds) != set(range(1,n+1)) or folds.isna().any()
                or folds.groupby(meta.well).nunique().max() != 1):
            raise ValueError("Invalid saved folds")
        for regime in REGIMES:
            ref = pd.read_csv(LR/f"{scheme}_{regime}_predictions.csv")
            pd.testing.assert_frame_equal(original.drop(columns="prediction"), ref.drop(columns="prediction"))
            out = meta.assign(fold=folds, prediction=-1)
            for fold in range(1,n+1):
                tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                train, valid = meta.iloc[tr], meta.iloc[va]
                if (set(train.well) & set(valid.well) or x.iloc[tr].isna().all().any()
                        or len(tr)+len(va) != len(x)):
                    raise ValueError("Invalid partition")
                param, counts, w = weights(regime, train.target)
                model = make_pipeline(SimpleImputer(strategy="median"),
                    RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1,
                                           max_features="sqrt", class_weight=param))
                model.fit(x.iloc[tr], train.target)
                pred = model.predict(x)
                out.loc[va,"prediction"] = pred[va]
                key = dict(scheme=scheme, regime=regime, fold=fold)
                record = dict(**key, held_out="|".join(sorted(valid.well.unique())))
                for k in LABELS:
                    record[f"weight_{k}"] = w[k]
                for side, part, ix in [("train",train,tr), ("valid",valid,va)]:
                    scores = stats(part.assign(prediction=pred[ix]))[0]
                    for metric in ("accuracy","macro_f1","balanced_accuracy","windows","present",
                                   "support_0","support_4","support_109"):
                        record[f"{side}_{metric}"] = scores[metric]
                record["accuracy_gap"] = record["train_accuracy"]-record["valid_accuracy"]
                logs.append(record)
                importances.extend(dict(**key, feature=f, importance=v)
                                   for f,v in zip(FEATURES,model[-1].feature_importances_))
                print(scheme,regime,fold,round(record["train_accuracy"],4),
                      round(record["valid_accuracy"],4),flush=True)
            if not out.prediction.isin(LABELS).all():
                raise ValueError("Incomplete OOF predictions")
            out.to_csv(OUT/f"{scheme}_RF_{regime}_predictions.csv",index=False)
            pd.DataFrame(logs).to_csv(OUT/"fold_train_vs_validation.csv",index=False)
            pd.DataFrame(importances).to_csv(OUT/"fold_importance.csv",index=False)

def report():
    logs = pd.read_csv(OUT/"fold_train_vs_validation.csv")
    raw = pd.read_csv(OUT/"fold_importance.csv")
    keys = ["scheme","regime","fold"]
    if len(logs)!=78 or logs.duplicated(keys).any() or len(raw)!=78*30:
        raise ValueError("Incomplete run")
    np.testing.assert_allclose(raw.groupby(keys).importance.sum(),1)
    lr_weights = pd.read_csv(LR/"fold_weights.csv").pivot(index=keys,columns="label",values="weight")
    np.testing.assert_allclose(logs.set_index(keys).sort_index()[[f"weight_{k}" for k in LABELS]],
                               lr_weights.sort_index()[LABELS])
    diagnostic = pd.read_csv(LR.parent/"relative_r2/fingerprint_comparison.csv")
    importance = raw.groupby(["scheme","regime","feature"]).importance.agg(
        ["mean","std","min","max"]).reset_index().merge(diagnostic,on="feature",validate="many_to_one")
    importance["rank"] = importance.groupby(["scheme","regime"])["mean"].rank(
        ascending=False,method="min")
    importance.sort_values(["scheme","regime","rank"],inplace=True)
    reference = pd.read_csv(LR/"metrics.csv")
    lr_trans = pd.read_csv(LR/"transient_well_metrics.csv")
    pooled, classes, wells = [], [], []
    for scheme in SCHEMES:
        for regime in REGIMES:
            key = dict(scheme=scheme,regime=regime)
            stem = f"{scheme}_RF_{regime}"
            pred = pd.read_csv(OUT/(stem+"_predictions.csv"))
            prior = pd.read_csv(LR/f"{scheme}_{regime}_predictions.csv")
            pd.testing.assert_frame_equal(pred.drop(columns="prediction"),prior.drop(columns="prediction"))
            row, cm = stats(pred)
            pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(
                OUT/(stem+"_confusion.csv"),index_label="actual")
            local = pd.DataFrame([dict(**key,well=w,fold=g.fold.iloc[0],**stats(g)[0])
                                  for w,g in pred.groupby("well")])
            wells.append(local)
            rates = local.error_rate
            pooled.append(dict(**key,**row,mean_well_error=rates.mean(),sd_well_error=rates.std(),
                               wells_over_50pct=(rates>.5).sum(),complete_failures=(rates==1).sum(),
                               worst_error=rates.max(),worst_wells="|".join(local.well[rates==rates.max()]),
                               detected_wells=(local.tp109>0).sum()))
            for k in LABELS:
                classes.append(dict(**key,label=k,**{f:row[f"{f}_{k}"] for f in
                                                     ("support","predicted","precision","recall","f1")}))
    scores = pd.DataFrame(pooled)
    well = pd.concat(wells,ignore_index=True)
    trans = well.loc[well.support_109>0,["scheme","regime","well","support_109","tp109","recall_109",
                                        "fp109","true0_pred109","true4_pred109"]]
    fp = scores[["scheme","regime","true0_pred4","true0_pred109","true4_pred109","predicted_109",
                 "tp109","fp109","missed109","fp_per_tp","pct_false109","fpr109"]]
    pair = ["scheme","regime"]
    coverage = lr_trans.assign(hit=lr_trans.tp109>0).groupby(pair).hit.sum().rename("detected_wells")
    reference = reference.join(coverage,on=pair)
    comparison = scores.merge(reference,on=pair,suffixes=("_rf","_lr"),validate="one_to_one")
    for col in ["accuracy","balanced_accuracy","macro_f1","f1_4","precision_109","recall_109",
                "f1_109","fp109","detected_wells","mean_well_error","sd_well_error",
                "wells_over_50pct","complete_failures"]:
        comparison["delta_"+col] = comparison[col+"_rf"]-comparison[col+"_lr"]
    gap = logs.assign(near_perfect_poor=(logs.train_accuracy>=.99)&(logs.valid_accuracy<.5)).groupby(pair).agg(
        train_min=("train_accuracy","min"), train_mean=("train_accuracy","mean"),
        valid_mean=("valid_accuracy","mean"), valid_min=("valid_accuracy","min"),
        gap_mean=("accuracy_gap","mean"), flagged=("near_perfect_poor","sum"))
    frames = dict(metrics=scores,comparison_with_logistic=comparison,
                  per_class_metrics=pd.DataFrame(classes),per_well_metrics=well,
                  transient_well_metrics=trans,false_positive_comparison=fp,feature_importance=importance)
    lines = ["REAL 600-second event classification. 0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT.",
             "DYNAMIC_ONLY 30 features. Original folds. Training-fold median imputation.",
             "RandomForestClassifier: 300 trees, seed 42, n_jobs=-1, sqrt, other defaults.",
             "W1 None, W2 balanced, W3 normalized inverse sqrt training frequency.",
             "Matched LR results read from class_weight_sensitivity. Deltas = RF minus LR.",
             "Pooled held-out scores. Confusion rows actual, columns predicted.",
             "Well error SD is sample SD. Blank = undefined. Fold macro metrics require all classes.",
             "Unweighted fold means below. Flagged = train accuracy >=99% and validation <50%.",
             "These descriptive cutoffs never enter model decisions.",gap.to_string(),
             "Importances are mean impurity decreases across folds, not causal effects.",
             "eta2 and missing_eta2: prior NORMAL-only well association of values and missingness.",
             "Fold details in fold_train_vs_validation.csv and fold_importance.csv."]
    for name,frame in frames.items():
        frame.to_csv(OUT/(name+".csv"),index=False)
        lines.extend([name,frame.to_string(index=False)])
    lines.append("""Interpretation for this fixed cohort
Reject this RF configuration for further tuning on DYNAMIC_ONLY. W1 is the least weak
LOWO reference, but detects only 3/313 transients and 287/3778 flow windows. W2
detects no transients under either scheme. W3 detects one in each. All six RF results
fall below the 81.68% accuracy of always predicting NORMAL. Reductions in false positives
largely coincide with suppressing event predictions. Macro F1, balanced accuracy and
FLOW F1 trail matched LR in every comparison. The seven LOWO folds per regime with
training accuracy >=99% and validation accuracy <50% raise generalization concerns.
Missingness on P-TPT and T-TPT is strongly associated with well identity, and
T-TPT first-difference std has strong observed-value association. Impurity importance
cannot establish that these effects caused failure. This comparison does not rule out
every nonlinear approach. No final model was fitted.""")
    (OUT/"summary.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(gap.round(4).to_string())
    print(scores.round(5).to_string(index=False))


if __name__ == "__main__":
    run()
    report()
