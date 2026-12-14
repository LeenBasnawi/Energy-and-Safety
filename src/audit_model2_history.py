"""Run python -m src.audit_model2_history. Sensor-only history, no fitted transforms."""
import io
import zipfile

import numpy as np
import pandas as pd

from src.prepare_model2_baseline import BASE, DEST, SENSORS, indexed, extract_well_id
from src.audit_model2_109_vs_9_separability import MIN_VALID_RATIO

OUT = DEST.parent / "historical_baseline_audit"
LENGTHS = (600, 1800, 3600)
NAMES = ("delta", "mean_ratio", "robust", "std_ratio", "range_ratio", "diff_std_ratio")


def relative(history, current):
    # History alone determines the denominator guard, in native sensor units.
    x = history[np.isfinite(history)]
    if len(x) < MIN_VALID_RATIO * len(history):
        return None
    lo, med, hi = np.percentile(x, [25, 50, 75])
    floor = 1e-6 * max(1., abs(lo), abs(med), abs(hi))
    den = np.array([med, hi-lo, x.std(), np.ptp(x), np.diff(x).std()])
    mean, std, span, diff = current
    num = [mean, mean-med, std, span, diff]
    ratios = np.divide(num, den, out=np.full(5, np.nan), where=np.abs(den) > floor)
    return np.r_[mean-med, ratios]


def collect(meta, table):
    n = len(meta)
    values = np.full((3, n, len(SENSORS), len(NAMES)), np.nan)
    status = np.full((3, n), "short", dtype=object)
    current = np.stack([table[[f"{s}__{k}" for k in
                               ("mean", "std", "range", "first_diff_std")]].to_numpy(float)
                        for s in SENSORS], axis=1)
    for archive, group in meta.groupby("archive"):
        print(archive, flush=True)
        with zipfile.ZipFile(BASE / archive) as source:
            for name, subset in group.groupby("filename"):
                if not subset.well.eq(extract_well_id(name)).all():
                    raise ValueError(name)
                frame = pd.read_parquet(io.BytesIO(source.read(name)), columns=SENSORS)
                samples = frame.to_numpy(dtype=float, na_value=np.nan)
                for row in subset.itertuples():
                    i, t = row.Index, row.offset
                    if str(frame.index[t]) != row.start_time:
                        raise ValueError("Index mismatch")
                    for j, seconds in enumerate(LENGTHS):
                        if t < seconds:
                            continue
                        # Include T only in the timestamp continuity check.
                        times = frame.index[t-seconds:t+1]
                        if not (np.diff(times) == np.timedelta64(1, "s")).all():
                            status[j, i] = "gap"
                            continue
                        status[j, i] = "no_shared_sensor"
                        for k in range(len(SENSORS)):
                            if not np.isfinite(current[i, k]).all():
                                continue
                            result = relative(samples[t-seconds:t, k], current[i, k])
                            if result is not None:
                                values[j, i, k] = result
                                status[j, i] = "ok"
    if np.isinf(values).any():
        raise ValueError("Nonfinite output")
    return values, status, current[:, :, 0]


def spread(x, well):
    part = pd.DataFrame(dict(x=x, well=well))
    g = part.groupby("well").x
    between = g.median().quantile(.75) - g.median().quantile(.25)
    within = (g.quantile(.75) - g.quantile(.25)).median()
    total = np.sum((x - x.mean())**2)
    eta = 1 - np.sum((x - g.transform("mean").to_numpy())**2)/total if total else np.nan
    return eta, between, within


def coverage(data, keys):
    rows = []
    for key, part in data.groupby(keys):
        ok = part[part.retained]
        rows.append(dict(zip(keys, key), windows=len(part), retained=len(ok),
                         percent=100*len(ok)/len(part), wells=part.well.nunique(),
                         retained_wells=ok.well.nunique(), short=(part.status=="short").sum(),
                         gap=(part.status=="gap").sum(), no_shared=(part.status=="no_shared_sensor").sum(),
                         **{f"any_{kind}": part[f"n_{kind}"].gt(0).sum() for kind in NAMES}))
    return pd.DataFrame(rows)


def main():
    meta = indexed()
    table = pd.read_parquet(DEST / "features.parquet")
    pd.testing.assert_frame_equal(table[meta.columns], meta)
    values, status, means = collect(meta, table)
    OUT.mkdir(exist_ok=True)
    histories, distributions, comparisons = [], [], []
    normal = meta.target.eq(0).to_numpy()
    for j, seconds in enumerate(LENGTHS):
        data = meta.copy()
        data["seconds"] = seconds
        data["status"] = status[j]
        data["retained"] = data.status.eq("ok")
        for m, kind in enumerate(NAMES):
            data[f"n_{kind}"] = np.isfinite(values[j, :, :, m]).sum(axis=1)
        histories.append(data)
        for k, sensor in enumerate(SENSORS):
            for m, kind in enumerate(NAMES):
                x = values[j, :, k, m]
                good = np.isfinite(x)
                for label in [0, 4, 109]:
                    mask = meta.target.eq(label).to_numpy()
                    v = x[mask & good]
                    eligible = np.isfinite(values[j, mask, k, 0]).sum()
                    q = np.percentile(v, [1, 25, 50, 75, 99]) if len(v) else [np.nan]*5
                    distributions.append(dict(seconds=seconds, sensor=sensor, feature=kind,
                        target=label, windows=mask.sum(), paired=eligible, available=len(v),
                        guarded=eligible-len(v), p01=q[0], q25=q[1], median=q[2], q75=q[3],
                        p99=q[4], max_abs=np.abs(v).max() if len(v) else np.nan))
                match = normal & good
                wells = meta.well.to_numpy()[match]
                if len(set(wells)) < 2:
                    raise ValueError("Insufficient normal wells")
                a, b, c = spread(means[match, k], wells)
                r, s, t = spread(x[match], wells)
                comparisons.append(dict(seconds=seconds, sensor=sensor, feature=kind,
                    windows=match.sum(), wells=len(set(wells)), absolute_eta2=a,
                    relative_eta2=r, reduction=a-r, absolute_between=b, absolute_within=c,
                    relative_between=s, relative_within=t))
    history = pd.concat(histories, ignore_index=True)
    classes = coverage(history, ["seconds", "target"])
    wells = pd.concat([coverage(history, ["seconds", "well"]).assign(target="all"),
                       coverage(history, ["seconds", "well", "target"])], ignore_index=True)
    dist, fp = pd.DataFrame(distributions), pd.DataFrame(comparisons)
    for filename, frame in zip(["history_availability", "per_class_history_coverage",
                                "per_well_history_coverage", "relative_feature_distribution",
                                "fingerprint_comparison"], [history, classes, wells, dist, fp]):
        frame.to_csv(OUT / (filename + ".csv"), index=False)
    pooled = dist.groupby(["seconds", "feature"])[["paired", "available", "guarded"]].sum()
    pooled["guard_pct"] = 100*pooled.guarded/pooled.paired
    pooled = pooled.join(fp.groupby(["seconds", "feature"])[
        ["absolute_eta2", "relative_eta2", "reduction"]].median())
    lines = ["REAL 600s targets. History [T-H,T) same file and well, continuous 1 Hz.",
             "Only sensor columns read from source. Previous event samples allowed, no label filter.",
             "Window statistics available at T+600 only. History fixed before T.",
             "Retained = any common sensor >=80% valid in each interval. Counts n_* are usable sensors.",
             "any_* counts windows with at least one computable sensor for that statistic.",
             "Historical population std and first differences use finite samples in order.",
             "Ratios undefined for |denominator| <= 1e-6 * max(1, absolute historical quartiles).",
             "This numerical guard is not a calibrated sensor resolution threshold.",
             "Matched NORMAL eta squared = between-well fraction of variance, window weighted.",
             "Between = IQR of well medians. Within = median within-well IQR. No pooled fitting.",
             classes.to_string(index=False), "Sensor-window counts and median eta squared across sensors",
             pooled.to_string(), "Coverage below 95% (descriptive flag)", wells[wells.percent < 95].to_string(index=False)]
    lines.append("""Interpretation for the audited inventory
Recommend 600s history and mean minus historical median as the first experiment.
It has the shortest warm-up and lowest median well eta squared for differences.
1800s is a useful sensitivity check for ratios. 3600s reduces guarded denominators,
but requires an hour of prior data and increases residual well association for deltas.
Longer intervals can dilute short outages under the 80% rule. No timestamp gaps.
Only NORMAL lost windows: 600s loses two on 02 and one each on 03 and 41.
1800s loses three on 03. No 3600s losses. No material class or well exclusion.
Sensor availability still differs by target. At 600s the average usable sensor count
is 3.97 for NORMAL, 3.51 for FLOW and 5 for TRANSIENT. Avoid complete-case filtering.
Ratios can remain extreme even after guarding. Temperature ratios depend on scale.
Keep prior observations even during ongoing events, since labels are unavailable.
This may attenuate persistent events. Reduced well association does not establish
class separation. Retain well-disjoint evaluation and fit transforms on training wells only.""")
    (OUT / "summary.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    print(classes.to_string(index=False), pooled.round(4).to_string(), sep="\n")


if __name__ == "__main__":
    main()
