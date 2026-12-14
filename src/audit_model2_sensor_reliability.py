"""REAL sensor audit only. Run python -m src.audit_model2_sensor_reliability."""
import io
import itertools
import warnings
import zipfile

import numpy as np
import pandas as pd

from src.prepare_model2_baseline import BASE, DEST, SENSORS, indexed, extract_well_id
from src.audit_model2_109_vs_9_separability import MIN_VALID_RATIO

ROOT = DEST.parent
OUT = ROOT / "sensor_reliability"
CAUSES = ["all_null", "target_insufficient", "history_insufficient", "unsafe_iqr", "other_numeric"]


def inspect(samples, offsets):
    # Each row of blocks is one 600-second interval for a single sensor.
    blocks = samples[:len(samples)//600*600].reshape(-1, 600)
    t = offsets // 600
    h = t - 1
    finite = np.isfinite(blocks)
    count = finite.sum(axis=1)
    values = np.where(finite, blocks, np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
        lo, med, hi = np.nanpercentile(values, [25, 50, 75], axis=1)
        std = np.nanstd(values, axis=1)
        lower = np.nanmin(values, axis=1)
        upper = np.nanmax(values, axis=1)
    # Vectorized equivalent of audit_model2_history.relative. Also a descriptive
    # near-flat screen for target std, not a physical sensor resolution.
    floor = 1e-6 * np.maximum.reduce([np.ones_like(lo), abs(lo), abs(med), abs(hi)])
    iqr = hi-lo
    valid = count >= MIN_VALID_RATIO * 600
    paired = valid[t] & valid[h]
    unsafe = iqr[h] <= floor[h]
    cause = np.select([(count[t] == 0) | (count[h] == 0), ~valid[t], ~valid[h],
                       unsafe, ~np.isfinite(iqr[h])], CAUSES, default="available")
    return pd.DataFrame(dict(
        target_valid=count[t], history_valid=count[h], usable=valid[t], paired=paired,
        r3=cause == "available", cause=cause,
        constant=valid[t] & (lower[t] == upper[t]),
        near_constant=valid[t] & (upper[t] > lower[t]) & (std[t] <= floor[t]),
        std_zero=valid[t] & (std[t] == 0), std_small=valid[t] & (std[t] <= floor[t]),
        history_ok=valid[h], iqr_zero=valid[h] & (iqr[h] == 0),
        iqr_small=valid[h] & unsafe, low=lower[t], high=upper[t], median=med[t],
        repeated=((blocks[:, 1:] == blocks[:, :-1]) & finite[:, 1:]).sum(axis=1)[t],
        adjacent=(finite[:, 1:] & finite[:, :-1]).sum(axis=1)[t],
        negative=(blocks[t] < 0).sum(axis=1), zeros=(blocks[t] == 0).sum(axis=1),
        infinite=np.isinf(blocks[t]).sum(axis=1)))


def collect(meta):
    frames = []
    for archive, group in meta.groupby("archive"):
        print(archive, flush=True)
        with zipfile.ZipFile(BASE / archive) as source:
            for name, part in group.groupby("filename"):
                if not part.well.eq(extract_well_id(name)).all():
                    raise ValueError(name)
                frame = pd.read_parquet(io.BytesIO(source.read(name)), columns=SENSORS)
                offsets = part.offset.to_numpy()
                if (min(offsets) < 600 or max(offsets)+600 > len(frame)
                        or (offsets % 600).any()):
                    raise ValueError("Window alignment")
                for t, start in zip(offsets, part.start_time):
                    if str(frame.index[t]) != start or not (
                            np.diff(frame.index[t-600:t+600]) == np.timedelta64(1, "s")).all():
                        raise ValueError("Timestamp mismatch")
                for s in SENSORS:
                    q = inspect(frame[s].to_numpy(dtype=float, na_value=np.nan), offsets)
                    frames.append(q.assign(sensor=s, row=part.index.to_numpy()))
    data = pd.concat(frames, ignore_index=True).join(meta[["target", "well"]], on="row")
    r3 = pd.read_parquet(ROOT / "relative_r3/features.parquet")
    pred = pd.read_csv(ROOT / "relative_r3/lowo_predictions.csv")
    pd.testing.assert_frame_equal(pred[meta.columns], meta)
    for s in SENSORS:
        q = data[data.sensor == s].sort_values("row")
        np.testing.assert_array_equal(q.r3, r3[s+"__robust_historical_deviation"].notna())
    data[data.cause != "available"][["row", "well", "target", "sensor", "target_valid",
                                      "history_valid", "cause"]].join(
        meta[["archive", "filename", "offset", "start_time"]], on="row").to_csv(
            OUT / "unavailable_r3.csv", index=False)
    print(data.cause.value_counts(), flush=True)
    return data

def pct(n, d):
    return 100*n/d if d else np.nan


def quality(q):
    n = len(q)
    valid = q.usable.sum()
    hist = q.history_ok.sum()
    fixed = q.loc[q.constant, "median"].value_counts()
    med = q.loc[q.usable, "median"].quantile([.01, .25, .5, .75, .99])
    return dict(windows=n, target_usable_pct=pct(valid,n),
                raw_target_missing_pct=pct(600*n-q.target_valid.sum(),600*n),
                raw_history_missing_pct=pct(600*n-q.history_valid.sum(),600*n),
                target_null=(q.target_valid == 0).sum(), history_null=(q.history_valid == 0).sum(),
                target_insufficient=n-valid, history_insufficient=n-hist,
                paired_pct=100*q.paired.mean(), r3_pct=100*q.r3.mean(),
                constant_pct=pct(q.constant.sum(),valid),
                near_constant_pct=pct(q.near_constant.sum(),valid),
                std_zero_pct=pct((q.std_zero | q.constant).sum(),valid), std_small_pct=pct(q.std_small.sum(),valid),
                hist_iqr_zero_pct=pct(q.iqr_zero.sum(),hist),
                hist_iqr_small_pct=pct(q.iqr_small.sum(),hist),
                repeated_adjacent_pct=pct(q.repeated.sum(),q.adjacent.sum()),
                top_fixed=fixed.index[0] if len(fixed) else np.nan,
                top_fixed_windows=fixed.iloc[0] if len(fixed) else 0,
                raw_min=q.low.min(), raw_max=q.high.max(), negative_samples=q.negative.sum(),
                zero_samples=q.zeros.sum(), infinite_samples=q.infinite.sum(),
                median_p01=med.iloc[0], median_q25=med.iloc[1], median_p50=med.iloc[2],
                median_q75=med.iloc[3], median_p99=med.iloc[4])


def eta(x, wells):
    x = x.astype(float)
    total = ((x-x.mean())**2).sum()
    return 1-((x-x.groupby(wells).transform("mean"))**2).sum()/total if total else np.nan


def summarize(meta, data):
    coverage, causes, well_rows, class_rows = [], [], [], []
    for s, part in data.groupby("sensor"):
        for label in ["all", 0, 4, 109]:
            sub = part if label == "all" else part[part.target == label]
            rates = sub.groupby("well").usable.mean()
            keys = dict(sensor=s, target=label)
            coverage.append(dict(**keys, windows=len(sub), usable=sub.usable.sum(),
                usable_pct=100*sub.usable.mean(), wells=len(rates), any_wells=(rates > 0).sum(),
                wells80=(rates >= .8).sum(), wells90=(rates >= .9).sum(), wells95=(rates >= .95).sum(),
                paired_pct=100*sub.paired.mean(), r3_pct=100*sub.r3.mean()))
            for well, q in [("all", sub), *sub.groupby("well")]:
                tag = dict(**keys, well=well)
                result = dict(**tag, **quality(q))
                (class_rows if well == "all" else well_rows).append(result)
                missing = (~q.r3).sum()
                counts = q.cause.value_counts()
                for cause in CAUSES:
                    count = counts.get(cause, 0)
                    causes.append(dict(**tag, cause=cause, windows=len(q), unavailable=missing,
                                       count=count, pct_unavailable=pct(count,missing),
                                       pct_windows=pct(count,len(q))))
    for name, rows in [("sensor_coverage", coverage), ("missingness_root_cause", causes),
                       ("per_well_sensor_quality", well_rows), ("per_class_sensor_quality", class_rows)]:
        pd.DataFrame(rows).to_csv(OUT / (name+".csv"), index=False)
    normal = meta.target == 0
    old = pd.read_csv(ROOT / "feature_diagnostic/distribution_summary.csv").set_index("feature")
    subs, fingerprints, partial = [], [], []
    for criterion in ["usable", "paired", "r3", "variable"]:
        if criterion == "variable":
            data["variable"] = data.usable & ~data.std_small
        avail = data.pivot(index="row", columns="sensor", values=criterion)
        for size in [1, 3, 4, 5]:
            for sensors in itertools.combinations(SENSORS, size):
                key = dict(criterion=criterion, sensors="|".join(sensors), size=size)
                flags = avail[list(sensors)]
                keep = flags.all(axis=1)
                if size == 3 and criterion in ["usable", "variable"]:
                    # Additional coverage-only sensitivity checks, no predictive flags.
                    for needed in (1, 2):
                        alternative = flags.sum(axis=1) >= needed
                        sample = meta[alternative]
                        entry = dict(**key, minimum=needed, retained=len(sample),
                                     wells=sample.well.nunique(),
                                     eta2_normal=eta(alternative[normal], meta.loc[normal,"well"]))
                        for label in [0,4,109]:
                            hits = sample[sample.target == label]
                            entry[f"n_{label}"] = len(hits)
                            entry[f"wells_{label}"] = hits.well.nunique()
                        partial.append(entry)
                wells = meta.loc[normal,"well"]
                fp = dict(**key, eta2_normal=eta(keep[normal], wells),
                          eta2_all=eta(keep,meta.well),
                          mean_sensor_eta2=np.mean([eta(flags.loc[normal,s], wells) for s in sensors]),
                          pattern_count=flags[normal].drop_duplicates().shape[0])
                if size == 1:
                    fp["previous_valid_ratio_eta2"] = old.loc[sensors[0]+"__valid_ratio","normal_well_eta2"]
                fingerprints.append(fp)
                if size == 1:
                    continue
                entry = dict(**fp, retained=keep.sum(), retained_pct=100*keep.mean(),
                             wells=meta.loc[keep,"well"].nunique())
                for label in [0,4,109]:
                    positive = meta.target.eq(label)
                    hits = keep & positive
                    rates = keep[positive].groupby(meta.loc[positive,"well"]).mean()
                    entry.update({f"n_{label}":hits.sum(), f"share_{label}":pct(hits.sum(),keep.sum()),
                                  f"retained_pct_{label}":100*keep[positive].mean(),
                                  f"wells_{label}":(rates > 0).sum(), f"wells80_{label}":(rates >= .8).sum(),
                                  f"lost_{label}":"|".join(rates[rates == 0].index)})
                subs.append(entry)
    pd.DataFrame(partial).to_csv(OUT / "partial_coverage.csv", index=False)
    subsets = pd.DataFrame(subs)
    subsets.to_csv(OUT / "subset_feasibility.csv", index=False)
    pd.DataFrame(fingerprints).to_csv(OUT / "well_fingerprint.csv", index=False)
    lines = ["REAL 600s windows. Raw sample rates refer to indexed intervals, not entire source files.",
             "Usable = >=480 finite target samples. Paired also requires >=480 history samples.",
             "R3 also requires safe historical IQR. Variable = usable and target std above screen.",
             "All subset members must qualify together. No windows were removed from source data.",
             "Any well = at least one qualifying window. wells80/90/95 require that fraction of indexed windows.",
             "Cause priority: either interval all-null, target shortfall, history shortfall, unsafe IQR, other.",
             "Quality shortfalls include all-null and overlap. Constant/near rates use usable windows.",
             "Near constant excludes exact constants. std_small includes zero. IQR rates use valid histories.",
             "Screen = 1e-6 x max(1, abs Q1, abs median, abs Q3) on the relevant interval.",
             "Numerical screen only. Negative, zero or repeated values alone do not establish a fault.",
             "Percentiles summarize usable target medians. Fixed value is mode among exact constant windows.",
             "Eta squared = fraction of availability variance between wells. NORMAL controls class mix.",
             "Undefined if invariant. Aggregate complete-case masks may hide individual sensor patterns.",
             "Assessment for the audited 22,336-window inventory",
             "Retain T-TPT. Retain P-TPT and P-MON-CKP with caution. Drop P-PDG and T-JUS-CKP",
             "from the next core experiment. P-PDG has 10,878 constant zero windows.",
             "Best four for coverage and quality exclude P-PDG. T-JUS-CKP is useful on 40",
             "but absent on 02 and 10. No complete subset covers more than five FLOW wells.",
             "Prefer P-TPT, T-TPT, P-MON-CKP as a partial panel. Two usable retain 22,078",
             "windows and every event well. Two varying retain only four transient wells.",
             "One varying retains 22,265 windows and all event wells. Examine dependence on",
             "single channels and fixed readings before revisiting longer history. Defer R4.",
             "No reading was recoded and no classifier fitted. See partial_coverage.csv.",
             pd.DataFrame(coverage).to_string(index=False), subsets.to_string(index=False)]
    (OUT / "summary.txt").write_text("\n".join(lines)+"\n", encoding="utf8")


def main():
    OUT.mkdir(exist_ok=True)
    meta = indexed()
    data = collect(meta)
    data.to_parquet(OUT / "window_quality.parquet", index=False)
    summarize(meta, data)


if __name__ == "__main__":
    main()
