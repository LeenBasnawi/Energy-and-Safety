"""Audit existing REAL window support only. Run python -m src.audit_model2_feasibility."""
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1] / "data/processed/model2"
TARGETS = {"A": ["0", "3", "4", "9"],
           "B": ["0", "3", "4", "HYDRATE"],
           "C": ["0", "3", "4", "109", "9"]}


def paired_split(groups):
    """Separate both scarce pairs, then balance total windows by whole well."""
    sides = [{"WELL-00001", "WELL-00042"}, {"WELL-00014", "WELL-00016"}]
    counts = groups.value_counts().to_dict()
    if not set.union(*sides) <= counts.keys():
        raise ValueError("Revisit paired design after well inventory change")
    for well in sorted(counts, key=lambda w: (-counts[w], w)):
        if not any(well in side for side in sides):
            min(sides, key=lambda side: sum(counts[w] for w in side)).add(well)
    for side in sides:
        mask = groups.isin(side)
        yield np.flatnonzero(~mask), np.flatnonzero(mask)


def candidates(data):
    for k in (2, 3, 5):
        for splitter in (GroupKFold(k), StratifiedGroupKFold(k)):
            yield f"{type(splitter).__name__}-{k}", splitter.split(
                data, data.target, data.well)
    yield "Leave-One-Well-Out", LeaveOneGroupOut().split(data, data.target, data.well)
    yield "Paired-2", paired_split(data.well)


def support(part, labels, strategy):
    counts = part.groupby("target").well.agg(["size", "nunique"]).reindex(
        labels, fill_value=0)
    fields = [f"{label}={n}/{w}" for label, n, w in counts.itertuples()]
    if strategy == "B":
        for raw in (9, 109):
            wells = part.loc[part.raw_label == raw, "well"]
            fields.append(f"raw{raw}={len(wells)}/{wells.nunique()}")
    return " ".join(fields), counts.index[counts["size"] == 0].tolist()


def audit(real, strategy, labels, emit):
    data = real.copy()
    data["target"] = data.raw_label.astype(str)
    if strategy == "A":
        data = data[data.raw_label != 109].copy()
    if strategy == "B":
        data.loc[data.raw_label.isin([9, 109]), "target"] = "HYDRATE"
    if set(data.target) != set(labels):
        raise ValueError(f"Unexpected or absent class in {strategy}")
    emit(f"\nSTRATEGY {strategy}, {len(data)} windows, {data.well.nunique()} wells")
    for label in labels:
        counts = data.loc[data.target == label, "well"].value_counts()
        share = counts.max() / counts.sum()
        flags = (" TWO WELLS" if len(counts) == 2 else "")
        if share >= .80:
            flags += " SEVERE DOMINANCE"
        emit(f"{label} windows={counts.sum()} wells={len(counts)} largest={share:.2%}"
             f"{flags} {counts.to_dict()}")
    for name, folds in candidates(data):
        seen = np.zeros(len(data), dtype=int)
        rejected = incomplete = 0
        emit(f"\n{name}")
        for i, (tr, va) in enumerate(folds, 1):
            train, valid = data.iloc[tr], data.iloc[va]
            if (set(train.well) & set(valid.well) or
                    len(np.union1d(tr, va)) != len(data)):
                raise ValueError("Invalid well partition")
            seen[va] += 1
            left, missing = support(train, labels, strategy)
            right, absent = support(valid, labels, strategy)
            rejected += bool(missing)
            incomplete += bool(absent)
            status = f"REJECT missing train {missing}" if missing else "train complete"
            emit(f"{i} {status}, missing validation {absent}, held out "
                 + ",".join(sorted(valid.well.unique())))
            emit(f"  train {left}\n  valid {right}")
        if not np.all(seen == 1):
            raise ValueError("Missing or repeated out-of-fold rows")
        verdict = ("REJECT design" if rejected else
                   "pooled diagnostic only" if incomplete else "complete diagnostic only")
        summary = (f"{strategy} {name} folds={i} rejected={rejected} "
                   f"incomplete_validation={incomplete} => {verdict}")
        print(summary)
        emit(summary)


def main():
    index = pd.read_parquet(ROOT / "window_index.parquet")
    real = index.loc[index.kind.eq("REAL") & index.regular & index.usable].copy()
    if real.well.isna().any() or real.duplicated(["archive", "filename", "offset"]).any():
        raise ValueError("Missing real well or duplicate window")
    if real.raw_label.value_counts().to_dict() != {0: 18245, 3: 920, 4: 3778, 9: 27, 109: 313}:
        raise ValueError("Reconcile with class_balance.txt before using this assessment")
    lines = [
        f"window_index.parquet | sklearn {sklearn.__version__} | REAL regular usable 600s only",
        "A excludes 109. B groups 9 and 109. C keeps both. No classifier fitted.",
        "Fold entries = windows/unique wells. Training uses all remaining wells.",
        "Severe dominance flag = >=80% of class windows from one well (audit heuristic).",
        "Unshuffled 2 folds test full coverage, 3 and 5 test broader partitions.",
        "Paired-2 separates 1/14 and 42/16 then greedily balances window counts.",
    ]
    raw = {k: real.loc[real.raw_label == k, "well"].value_counts() for k in (9, 109)}
    a, b = set(raw[9].index), set(raw[109].index)
    lines.extend([f"raw {k} {v.to_dict()}" for k, v in raw.items()])
    lines.append(f"B union={len(a | b)}, raw 9 subset of 109={a <= b}, overlap={sorted(a & b)}")
    for strategy, labels in TARGETS.items():
        audit(real, strategy, labels, lines.append)
    lines.extend([
        "\nInterpretation for this inventory",
        "All full strategies are diagnostic only. None supports a robust all-class macro-F1.",
        "Class 3 has two wells. Holding out 14 leaves only 29 examples on well 1.",
        "A and C also depend on two raw 9 wells. Holding out 42 leaves two examples.",
        "B broadens hydrate support but 313/340 are transient. It cannot validate established",
        "hydrate detection or establish physiological equivalence. Report phases separately.",
        "More than two disjoint validation folds cannot each contain class 3.",
        "Reject an entire design if any training fold misses a target. Never skip such folds.",
        "For accepted designs pool held-out predictions once per window with all fixed labels,",
        "show per-well results and avoid averaging incomplete fold macro-F1. Dominant wells",
        "still drive pooled metrics. Different target definitions preclude a direct ranking.",
    ])
    (ROOT / "evaluation_feasibility.txt").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
