"""Read-only REAL sensor audit. Run python -m src.audit_model2_quality_policy."""
import io
import zipfile

import numpy as np
import pandas as pd

from src.prepare_model2_baseline import BASE, DEST, indexed, extract_well_id
from src.audit_model2_109_vs_9_separability import MIN_VALID_RATIO

ROOT = DEST.parent
OUT = ROOT / "quality_policy"
CORE = ["P-TPT", "T-TPT", "P-MON-CKP"]
STATS = ["mean", "std", "range", "iqr", "slope", "first_diff_mean", "first_diff_std"]
POLICIES = ["Q1", "Q2", "Q3", "Q4"]


def states(blocks):
    finite = np.isfinite(blocks)
    usable = finite.sum(axis=1) >= MIN_VALID_RATIO * 600
    v = np.where(finite[usable], blocks[usable], np.nan)
    result = np.full(len(blocks), "UNAVAILABLE", dtype=object)
    if usable.any():
        quartiles = np.nanpercentile(v, [25, 50, 75], axis=1)
        floor = 1e-6 * np.maximum(1., np.abs(quartiles).max(axis=0))
        result[usable] = np.where(np.nanstd(v, axis=1) <= floor, "CONSTANT", "VARYING")
    return result


def longest(values):
    # Break at all missing samples. A single observation is not a repeat.
    cuts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    lengths = np.diff(cuts)
    lengths[~np.isfinite(values[cuts[:-1]])] = 0
    j = lengths.argmax()
    if lengths[j] < 2:
        return 0, None, None
    return lengths[j], values[cuts[j]], cuts[j]


def collect(meta):
    rows, runs = [], []
    for archive, group in meta.groupby("archive"):
        print(archive, flush=True)
        with zipfile.ZipFile(BASE / archive) as source:
            for name, part in group.groupby("filename"):
                if not part.well.eq(extract_well_id(name)).all():
                    raise ValueError(name)
                frame = pd.read_parquet(io.BytesIO(source.read(name)), columns=CORE)
                part = part.sort_values("offset")
                offsets = part.offset.to_numpy()
                if min(offsets) < 600 or max(offsets)+600 > len(frame) or (offsets % 600).any():
                    raise ValueError("Alignment mismatch")
                result = part.copy()
                for t, stamp in zip(offsets, part.start_time):
                    if str(frame.index[t]) != stamp or not (
                            np.diff(frame.index[t-600:t+600]) == np.timedelta64(1, "s")).all():
                        raise ValueError("Timestamp mismatch")
                for s in CORE:
                    a = frame[s].to_numpy(dtype=float, na_value=np.nan)
                    b = a[:len(a)//600*600].reshape(-1, 600)
                    result[s] = states(b[offsets//600])
                    result[s+"_history"] = states(b[offsets//600-1])
                    for seq in np.split(offsets, np.flatnonzero(np.diff(offsets) != 600)+1):
                        start = seq[0]
                        n, value, pos = longest(a[start:seq[-1]+600])
                        runs.append(dict(well=part.well.iloc[0], sensor=s, archive=archive,
                                         filename=name, longest_seconds=n, fixed_value=value,
                                         run_start=str(frame.index[start+pos]) if n else None))
                rows.append(result)
    d = pd.concat(rows).sort_index()
    pd.testing.assert_frame_equal(d[meta.columns], meta)
    prior = pd.read_parquet(ROOT / "sensor_reliability/window_quality.parquet")
    for s in CORE:
        q = prior[prior.sensor == s].sort_values("row")
        np.testing.assert_array_equal(d[s], np.select([~q.usable, q.std_small],
                                                      ["UNAVAILABLE", "CONSTANT"], default="VARYING"))
        np.testing.assert_array_equal(d[s+"_history"].ne("UNAVAILABLE"), q.history_ok)
    d["usable_count"] = d[CORE].ne("UNAVAILABLE").sum(axis=1)
    d["varying"] = d[CORE].eq("VARYING").sum(axis=1)
    d["Q1"] = d.varying >= 1
    d["Q2"] = d.usable_count >= 2
    d["Q3"] = d.varying >= 2
    d["Q4"] = d.Q1 & d.Q2
    d.to_csv(OUT / "window_quality_states.csv", index=False)
    d[~d[POLICIES].all(axis=1)].to_csv(OUT / "excluded_windows.csv", index=False)
    runs = pd.DataFrame(runs)
    runs.loc[runs.groupby(["well","sensor"]).longest_seconds.idxmax()].to_csv(
        OUT / "longest_runs.csv", index=False)
    print(d[POLICIES].sum(), flush=True)
    return d

def eta(x, group):
    x = x.astype(float)
    total = ((x-x.mean())**2).sum()
    return 1-((x-x.groupby(group).transform("mean"))**2).sum()/total if total else np.nan


def retention(d):
    overall, classes, wells = [], [], []
    for p in POLICIES:
        keep = d[p]
        normal = d.target.eq(0)
        info = dict(policy=p, retained=keep.sum(), excluded=(~keep).sum(),
                    pct=100*keep.mean(), wells=d.loc[keep,"well"].nunique(),
                    well_eta2=eta(keep,d.well), normal_well_eta2=eta(keep[normal],d.well[normal]),
                    class_eta2=eta(keep,d.target), no_varying=(keep & d.varying.eq(0)).sum(),
                    one_varying=(keep & d.varying.eq(1)).sum())
        for label in ["all",0,4,109]:
            part = d if label == "all" else d[d.target == label]
            counts = part.groupby("well")[p].agg(["size","sum"])
            lost = counts.index[counts["sum"] == 0]
            info[f"lost_{label}"] = "|".join(lost)
            info[f"wells_{label}"] = len(counts)-len(lost)
            if label != "all":
                classes.append(dict(policy=p,target=label,total=len(part),retained=part[p].sum(),
                    pct=100*part[p].mean(), share_pct=100*part[p].sum()/keep.sum(),
                    wells=len(counts)-len(lost),lost="|".join(lost)))
            for w,n,k in counts.itertuples():
                wells.append(dict(policy=p,well=w,target=label,total=n,retained=k,
                                  excluded=n-k,pct=100*k/n))
        overall.append(info)
    for name, data in [("policy_comparison",overall),("per_class_retention",classes),
                       ("per_well_retention",wells)]:
        pd.DataFrame(data).to_csv(OUT/(name+".csv"),index=False)
    return pd.DataFrame(overall), pd.DataFrame(classes)


def availability(d):
    cols = [s+"__"+stat for s in CORE for stat in STATS]
    table = pd.read_parquet(DEST/"features.parquet",columns=cols)
    meta = indexed()
    pd.testing.assert_frame_equal(pd.read_parquet(DEST/"features.parquet",
                                  columns=list(meta)), meta)
    observed = np.isfinite(table)
    varying = observed.copy()
    for s in CORE:
        for stat in STATS:
            col = s+"__"+stat
            np.testing.assert_array_equal(observed[col], d[s].ne("UNAVAILABLE"))
            varying[col] &= d[s].eq("VARYING")
    frames = []
    for p in POLICIES:
        for label in ["all",0,4,109]:
            part = d if label == "all" else d[d.target == label]
            for well, group in [("all",part), *part.groupby("well")]:
                ix = group.index[group[p]]
                n = len(ix)
                count = observed.loc[ix].sum().to_numpy()
                active = varying.loc[ix].sum().to_numpy()
                frames.append(pd.DataFrame(dict(policy=p,target=label,well=well,windows=n,
                    feature=cols,available=count,available_pct=100*count/n if n else np.nan,
                    varying_source=active,varying_source_pct=100*active/n if n else np.nan,
                    majority_imputed=(count*2 < n) if n else np.nan)))
    result = pd.concat(frames,ignore_index=True)
    result.to_csv(OUT/"feature_availability.csv",index=False)
    return result[(result.target=="all") & (result.well=="all")]


def errors(d, meta):
    paths = {name: ROOT/"feature_diagnostic"/f"lowo_{name}_predictions.csv"
             for name in ("ALL_40","NO_VALID_RATIO","LEVEL_ONLY","DYNAMIC_ONLY")}
    paths.update({f"R{i}":ROOT/f"relative_r{i}"/"lowo_predictions.csv" for i in (1,2,3)})
    rates = pd.DataFrame(index=d.index)
    for name,path in paths.items():
        old = pd.read_csv(path)
        pd.testing.assert_frame_equal(old[meta.columns],meta)
        rates[name] = old.prediction.ne(old.target)
    fixed = []
    for w,g in d.groupby("well"):
        for s in CORE:
            i = g.index[g[s].eq("CONSTANT")]
            j = g.index[g[s].eq("VARYING")]
            row = dict(well=w,sensor=s,windows=len(g),constant=len(i),varying=len(j),
                       unavailable=len(g)-len(i)-len(j),constant_pct=100*len(i)/len(g),
                       constant_usable_pct=100*len(i)/(len(i)+len(j)) if len(i)+len(j) else np.nan,
                       history_constant_pct=100*g[s+"_history"].eq("CONSTANT").mean())
            for name in rates:
                for group, ix in [("all",g.index),("constant",i),("varying",j)]:
                    row[name+"_"+group+"_error_pct"] = 100*rates.loc[ix,name].mean()
            fixed.append(row)
    fixed = pd.DataFrame(fixed).merge(pd.read_csv(OUT/"longest_runs.csv"),
                                      on=["well","sensor"],validate="one_to_one")
    fixed.to_csv(OUT/"fixed_value_diagnostic.csv",index=False)
    by_state = rates.groupby([d.well,d.target,d.varying]).mean()*100
    by_state["windows"] = d.groupby(["well","target","varying"]).size()
    by_state.to_csv(OUT/"prior_lowo_error_by_state.csv")
    return fixed


def report(d,meta):
    pd.testing.assert_frame_equal(d[meta.columns],meta)
    policies, classes = retention(d)
    features = availability(d)
    fixed = errors(d,meta)
    lines = ["REAL target windows only. 0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT.",
             "Targets [T,T+600) and same-file histories [T-600,T), one sample per second.",
             "UNAVAILABLE if <480 finite. CONSTANT if usable and population std <= 1e-6 times",
             "max(1, absolute Q1, median and Q3 magnitudes). VARYING otherwise. Flags only.",
             "Q1 >=1 varying. Q2 >=2 usable. Q3 >=2 varying. Q4 Q1 and Q2. Target states only.",
             "Eta squared measures between-group share of binary retention variance.",
             "Availability counts finite existing features. Varying-source counts are stricter.",
             "Rates undefined for empty groups. Majority imputed means more than half missing.",
             "Longest run = consecutive equal finite samples within contiguous eligible target",
             "windows in one file. Fixed values do not establish faults. Prior LOWO errors are",
             "descriptive on original folds only. No filtering, fitting or imputation performed.",
             "Decision A for this inventory: Q1 retains 22,265 windows and all event wells.",
             "Q2 allows 71 windows without variation. Q2/Q4 lose WELL-00033. Q3 loses all",
             "transients on 40 and 41. Q1 has 2,756 single-varying windows, 1,714 rely on P-MON-CKP.",
             "No mandatory individual sensor. Keep P-TPT, T-TPT and P-MON-CKP in the panel.",
             "For a controlled baseline consider std, range, iqr, slope, first_diff_mean and",
             "first_diff_std. Avoid absolute levels, coverage and state flags as predictors.",
             "Preserve constant observations as flagged. Impute unavailable values only using",
             "training-fold medians. Report excluded and single-varying windows separately.",
             "No feature family is majority missing overall, but whole wells lack some channels.",
             "Q1 reduces retention bias, not necessarily fingerprinting or classification errors.",
             policies.to_string(index=False),classes.to_string(index=False),
             features.to_string(index=False),fixed.to_string(index=False)]
    (OUT/"summary.txt").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    OUT.mkdir(exist_ok=True)
    meta = indexed()
    report(collect(meta),meta)


if __name__ == "__main__":
    main()
