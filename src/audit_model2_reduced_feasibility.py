"""Run python -m src.audit_model2_reduced_feasibility. No estimator is fitted."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold

from src.audit_model2_feasibility import ROOT, support

LABELS = ["0", "4", "109"]


def designs(data):
    # Six transient wells set the upper bound for complete validation coverage.
    for k in range(2, 7):
        for method in (StratifiedGroupKFold, GroupKFold):
            yield f"{method.__name__}-{k}", method(k).split(data, data.target, data.well)
    yield "Leave-One-Well-Out", LeaveOneGroupOut().split(data, data.target, data.well)


def check(data, name, splits, lines):
    lines.append(f"\n{name}")
    seen = np.zeros(len(data), dtype=int)
    rejected = incomplete = 0
    for i, (tr, va) in enumerate(splits, 1):
        train, valid = data.iloc[tr], data.iloc[va]
        if (set(train.well) & set(valid.well) or len(tr) + len(va) != len(data)
                or len(np.union1d(tr, va)) != len(data)):
            raise ValueError(f"Invalid partition in {name} fold {i}")
        seen[va] += 1
        left, missing = support(train, LABELS, "reduced")
        right, absent = support(valid, LABELS, "reduced")
        rejected += bool(missing)
        incomplete += bool(absent)
        lines.extend([
            f"Fold {i} held out {', '.join(sorted(valid.well.unique()))}",
            f"  Train {left} | " + (f"REJECT missing {missing}" if missing else "complete"),
            f"  Valid {right} | missing {absent}",
        ])
    if not np.all(seen == 1):
        raise ValueError("Each window must be held out exactly once")
    verdict = "REJECT" if rejected else ("pool predictions" if incomplete else "complete")
    summary = f"{name} rejected={rejected}/{i} incomplete validation={incomplete}/{i} {verdict}"
    lines.append(summary)
    print(summary)
    return rejected == 0


def main():
    data = pd.read_parquet(ROOT / "window_index.parquet", filters=[
        ("kind", "==", "REAL"), ("usable", "==", True), ("regular", "==", True),
        ("raw_label", "in", [0, 4, 109]),
    ])
    if data.well.isna().any() or data.duplicated(["archive", "filename", "offset"]).any():
        raise ValueError("Unknown well or duplicated source window")
    data["target"] = data.raw_label.astype(str)
    counts = pd.crosstab(data.well, data.target).reindex(columns=LABELS, fill_value=0)
    if counts.sum().tolist() != [18245, 3778, 313] or (counts > 0).sum().tolist() != [23, 7, 6]:
        raise ValueError("Recheck current class balance before using this recommendation")
    lines = [
        f"Reduced REAL 600s audit | sklearn {sklearn.__version__} | window_index.parquet",
        "Regular usable windows only. 0 NORMAL, 4 FLOW_INSTABILITY, 109 HYDRATE_TRANSIENT.",
        "Support = windows/unique wells. Train contains every well outside the held-out list.",
        "No shuffle. Reject entire design for any missing training class. No training.",
        support(data, LABELS, "reduced")[0], counts.to_string(),
    ]
    for name, splits in designs(data):
        accepted = check(data, name, splits, lines)
    if name != "Leave-One-Well-Out" or not accepted:
        raise ValueError("Reassess primary design")
    lines.extend([
        "\nRecommended primary design: Leave-One-Well-Out, 23 folds.",
        "Each fit would retain 22 normal wells, at least 6 flow and 5 transient wells.",
        "Maximizes training well diversity and avoids dependence on arbitrary well pairings.",
        "Fit preprocessing only on training wells. Fix modeling choices before evaluation",
        "or tune inside separate grouped inner folds. Keep the outer well unseen.",
        "Pool one held-out prediction per window, using fixed label order 0, 4, 109.",
        "Report confusion counts (true rows), per-class precision, recall and F1,",
        "macro-F1 and balanced accuracy (mean recall) from pooled predictions.",
        "Flag undefined precision if a class is never predicted. Report zero F1 for",
        "a completely missed supported class. Never average incomplete fold macro scores.",
        "Interpret as window-weighted cross-well estimates on this cohort only.",
        "Show per-well confusion counts and class recall where supported, plus mean",
        "recall over positive wells per class. Windows within wells are correlated.",
        "Only six transient wells, with 240/313 windows from wells 42 and 14.",
        "No independent test, established hydrate detection or early-warning claim.",
    ])
    (ROOT / "reduced_feasibility.txt").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
