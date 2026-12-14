"""REAL pairwise diagnostic. Run python -m src.audit_model2_pairwise_scope."""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, auc)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.evaluate_model2_class_weights import FEATURES, SETS, DEST, REF, indexed

OUT = DEST.parent / "pairwise_scope_audit"
PAIRS = [(0,4), (0,109), (4,109)]


def feasibility(d, a, b):
    row = dict(pair=f"{a}_vs_{b}", negative=a, positive=b, wells=d.well.nunique())
    sets = []
    for label, side in [(a,"negative"),(b,"positive")]:
        counts = d.loc[d.target==label,"well"].value_counts()
        sets.append(set(counts.index))
        row.update({side+"_windows":counts.sum(),side+"_wells":len(counts),
                    side+"_largest":counts.idxmax(),side+"_largest_n":counts.max(),
                    side+"_largest_share":counts.max()/counts.sum()})
    both = sorted(sets[0] & sets[1])
    row.update(paired_count=len(both),paired_wells="|".join(both),
               paired_replication=len(both)>1, lowo_possible=min(map(len,sets))>=2)
    return row,both


def score(d, a, b):
    cm = confusion_matrix(d.target,d.prediction,labels=[a,b])
    tn,fp,fn,tp = cm.ravel()
    row = dict(windows=len(d),tn=tn,fp=fp,fn=fn,tp=tp,
               error_rate=(fp+fn)/len(d),accuracy=(tp+tn)/len(d),
               positive_prevalence=(tp+fn)/len(d))
    for i,side in enumerate(["negative","positive"]):
        actual, guessed = cm[i].sum(),cm[:,i].sum()
        row[side+"_support"] = actual
        row[side+"_precision"] = cm[i,i]/guessed if guessed else np.nan
        row[side+"_recall"] = cm[i,i]/actual if actual else np.nan
        row[side+"_f1"] = 2*cm[i,i]/(actual+guessed) if actual+guessed else np.nan
    if d.target.nunique()==2:
        truth = d.target.eq(b)
        p,r,_ = precision_recall_curve(truth,d.positive_score)
        row.update(macro_f1=(row["positive_f1"]+row["negative_f1"])/2,
                   balanced_accuracy=(row["positive_recall"]+row["negative_recall"])/2,
                   roc_auc=roc_auc_score(truth,d.positive_score),
                   average_precision=average_precision_score(truth,d.positive_score),
                   pr_auc=auc(r,p))
    return row,cm


def evaluate(d,x,folds,scheme,a,b,fold_report):
    pair = f"{a}_vs_{b}"
    pred = d.assign(fold=folds,prediction=-1,positive_score=np.nan)
    if pred.fold.isna().any() or pred.groupby("well").fold.nunique().max()!=1:
        raise ValueError("Inconsistent saved assignments")
    for fold,valid in pred.groupby("fold"):
        tr = pred.index[pred.fold!=fold]
        va = valid.index
        y = d.loc[tr,"target"]
        if (set(y)!={a,b} or set(d.loc[tr,"well"]) & set(valid.well)
                or x.loc[tr].isna().all().any()):
            raise ValueError(f"Reject {pair} {scheme} {fold}")
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(class_weight="balanced",max_iter=3000))
        model.fit(x.loc[tr],y)
        pred.loc[va,"prediction"] = model.predict(x.loc[va])
        pred.loc[va,"positive_score"] = model.predict_proba(x.loc[va])[:,list(model.classes_).index(b)]
        fold_report.append(dict(pair=pair,scheme=scheme,fold=fold,train_a=(y==a).sum(),
                                train_b=(y==b).sum(),held_out="|".join(sorted(valid.well.unique())),
                                **score(pred.loc[va],a,b)[0]))
    if pred.positive_score.isna().any() or not pred.prediction.isin([a,b]).all():
        raise ValueError("Incomplete held-out predictions")
    stem = pair+"_"+scheme
    pred.to_csv(OUT/(stem+"_predictions.csv"),index=False)
    row,cm = score(pred,a,b)
    pd.DataFrame(cm,index=[a,b],columns=[a,b]).to_csv(OUT/(stem+"_confusion.csv"),index_label="actual")
    key = dict(pair=pair,scheme=scheme,negative=a,positive=b)
    local = pd.DataFrame([dict(**key,well=w,fold=g.fold.iloc[0],**score(g,a,b)[0])
                          for w,g in pred.groupby("well")])
    pos = local[local.positive_support>0]
    paired = local[(local.negative_support>0)&(local.positive_support>0)]
    aggregate = dict(**key,**row,detected_wells=(pos.tp>0).sum(),positive_wells=len(pos),
                     mean_well_recall=pos.positive_recall.mean(),mean_well_error=local.error_rate.mean(),
                     paired_mean_auc=paired.roc_auc.mean(),paired_mean_ba=paired.balanced_accuracy.mean(),
                     complete_failures="|".join(local.loc[local.accuracy==0,"well"]),
                     zero_recall_wells="|".join(pos.loc[pos.tp==0,"well"]),
                     top_two_detected_share=pos.tp.nlargest(2).sum()/pos.tp.sum() if pos.tp.sum() else np.nan,
                     top_two_support_share=pos.positive_support.nlargest(2).sum()/pos.positive_support.sum())
    return aggregate,local


def main():
    OUT.mkdir(exist_ok=True)
    meta = indexed()
    table = pd.read_parquet(DEST/"features.parquet",columns=list(meta)+FEATURES)
    pd.testing.assert_frame_equal(meta,table[meta.columns])
    x = table[FEATURES].astype(float)
    if FEATURES!=SETS["DYNAMIC_ONLY"] or x.shape!=(22336,30) or np.isinf(x).any().any():
        raise ValueError("Unexpected inputs")
    folds = {}
    for scheme in ["lowo","sgkf3"]:
        old = pd.read_csv(REF/f"{scheme}_DYNAMIC_ONLY_predictions.csv")
        pd.testing.assert_frame_equal(meta,old[meta.columns])
        folds[scheme] = old.fold
    inventory, pooled, local, details = [], [], [], []
    tasks = []
    for a,b in PAIRS:
        d = meta[meta.target.isin([a,b])]
        info,both = feasibility(d,a,b)
        inventory.append(info)
        tasks.append((a,b,d,both))
        for scheme,ids in folds.items():
            assignment = ids.loc[d.index]
            expected = len(d.well.unique()) if scheme=="lowo" else 3
            if (not info["lowo_possible"] or assignment.nunique()!=expected
                    or d.well.groupby(assignment).nunique().sum()!=d.well.nunique()
                    or any(d.loc[assignment!=f,"target"].nunique()!=2 for f in assignment.unique())):
                raise ValueError("Infeasible partition")
    pd.DataFrame(inventory).to_csv(OUT/"pairwise_feasibility.csv",index=False)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        for a,b,d,both in tasks:
            for scheme,ids in folds.items():
                row,groups = evaluate(d,x,ids.loc[d.index],scheme,a,b,details)
                print(row["pair"],scheme,row["macro_f1"],row["balanced_accuracy"],flush=True)
                pooled.append(row)
                local.append(groups)
    by_well = pd.concat(local,ignore_index=True)
    pd.DataFrame(pooled).to_csv(OUT/"pairwise_metrics.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"fold_metrics.csv",index=False)
    by_well.to_csv(OUT/"pairwise_per_well.csv",index=False)
    by_well[by_well.positive_support>0].to_csv(OUT/"event_well_coverage.csv",index=False)

def feature_effect(group, a, b, feature):
    v = group[["target",feature]].dropna()
    left = v.loc[v.target==a,feature]
    right = v.loc[v.target==b,feature]
    result = dict(n_a=len(left),n_b=len(right))
    if left.empty or right.empty:
        return dict(**result,median_a=np.nan,median_b=np.nan,difference=np.nan,
                    direction=np.nan,rank_effect=np.nan)
    diff = right.median()-left.median()
    # Signed rank-biserial effect in [-1,1], ties get half credit.
    rank = 2*roc_auc_score(v.target.eq(b),v[feature])-1
    return dict(**result,median_a=left.median(),median_b=right.median(),
                difference=diff,direction=np.sign(diff),rank_effect=rank)


def directions():
    data = pd.read_parquet(DEST/"features.parquet",columns=["target","well"]+FEATURES)
    records, summaries = [], []
    for a,b in PAIRS:
        d = data[data.target.isin([a,b])]
        _,both = feasibility(d,a,b)
        paired = d[d.well.isin(both)]
        for feature in FEATURES:
            key = dict(pair=f"{a}_vs_{b}",feature=feature)
            full = feature_effect(d,a,b,feature)
            restricted = feature_effect(paired,a,b,feature)
            local = pd.DataFrame([dict(**key,well=w,**feature_effect(g,a,b,feature))
                                  for w,g in paired.groupby("well")])
            signs = local.direction
            relation = signs*full["direction"]
            local["vs_global"] = np.select([signs.isna(),signs.eq(0),relation.gt(0),relation.lt(0)],
                                 ["missing","tie","same","opposite"],default="global tie")
            records.append(local)
            summaries.append(dict(**key,paired_wells=len(both),observed_wells=signs.count(),
                global_diff=full["difference"],global_rank=full["rank_effect"],
                paired_pool_diff=restricted["difference"],paired_pool_rank=restricted["rank_effect"],
                median_well_rank=local.rank_effect.median(),mean_well_rank=local.rank_effect.mean(),
                up=(signs>0).sum(),down=(signs<0).sum(),ties=(signs==0).sum(),missing=signs.isna().sum(),
                same=(relation>0).sum(),opposite=(relation<0).sum()))
    pd.concat(records,ignore_index=True).to_csv(OUT/"within_well_feature_directions.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUT/"feature_direction_summary.csv",index=False)

def report():
    def read(name):
        return pd.read_csv(OUT/(name+".csv"))
    pooled = read("pairwise_metrics")
    wells = read("pairwise_per_well")
    features = read("feature_direction_summary")
    decisions = [
        "Decision for this inventory: scope 4. Keep Model 2 diagnostic only.",
        "0 vs 4: B exploratory. P-TPT range, std and IQR rise in all six measurable paired wells.",
        "LOWO detects 6/2145 FLOW windows on 02 and 10 combined. Model 1 already covers this task.",
        "0 vs 109: B exploratory. Weakest event F1. 181 true vs 4077 false positives in LOWO.",
        "P-PDG IQR global rank effect 0.819 falls to 0.034 median within wells.",
        "4 vs 109: C not defensible for generalization. Highest pooled ranking, but only 14",
        "contains both. Its balanced accuracy changes from 0.436 to 0.790 with grouping.",
        "The three-class failure cannot be assigned to a single pair. Shelve that classifier.",
        "No supported hydrate-vs-rest use. No pooled non-hydrate model was fit. Raw 109",
        "means transient only. No claim about established hydrate or advance detection.",
        "Retain sensor-quality evidence and retrospective separability diagnostics.",
        "Revisit with additional independent real wells containing both events and normal periods.",
    ]
    notes = [
        "REAL usable 600s windows, raw labels preserved. Ordered pairs: first negative, second positive.",
        "Original LOWO and SGKF3 assignments restricted to the pair. Same 30 DYNAMIC_ONLY inputs.",
        "Training-fold median imputation and standardization, balanced logistic regression, max_iter=3000.",
        "No threshold changes. Confusion rows true, columns predicted, negative then positive.",
        "No model persisted. Fold_metrics contains held-out identities and training support.",
        "Pooled AUCs describe held-out score vectors only. Scores from different training folds",
        "need not share a common scale. Prefer within-well AUC and grouped sensitivity checks.",
        "PR area uses trapezoids. Average precision is also reported. Baseline is positive prevalence.",
        "Blank metrics are undefined. Single-class held-out wells have no within-well AUC.",
        "Paired mean scores give each shared well equal weight. No independent replication for 4 vs 109.",
        "Feature direction uses observed, non-imputed medians (second minus first) per paired well.",
        "Same/opposite compare to full pooled median direction. Ties and missing pairs count separately.",
        "Signed rank effect = 2*AUC-1 using raw feature as score, allowing ties. Global uses all",
        "eligible wells, paired_pool only shared wells, median_well_rank weights shared wells equally.",
        "Descriptive associations only. Repeated windows, files and well composition limit inference.",
    ]
    lines = decisions + notes
    for name in ["pairwise_feasibility","pairwise_metrics","event_well_coverage",
                 "pairwise_per_well","feature_direction_summary"]:
        lines.extend([name,read(name).to_string(index=False)])
    (OUT/"summary.txt").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
    directions()
    report()
