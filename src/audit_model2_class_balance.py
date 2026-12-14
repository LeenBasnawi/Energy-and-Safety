"""Read-only 3W audit. Run from root with python -m src.audit_model2_class_balance."""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.audit_model2_labels import BASE, CLASSES, classify_file_kind
from src.audit_model2_109_vs_9_separability import (
    SENSORS, WINDOW_SIZE, STEP_SIZE, MIN_VALID_RATIO, extract_well_id,
)

LABELS = [*CLASSES, 109]
OUT = Path("data/processed/model2")


def windows(frame):
    labels = frame["class"].to_numpy(dtype=float, na_value=np.nan)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Expected timestamp index")
    for start in range(0, len(frame) - WINDOW_SIZE + 1, STEP_SIZE):
        end = start + WINDOW_SIZE
        block = labels[start:end]
        if block[0] not in LABELS or not np.all(block == block[0]):
            continue
        regular = (np.diff(frame.index[start:end]) == np.timedelta64(1, "s")).all()
        coverage = frame.iloc[start:end].count() / WINDOW_SIZE
        yield start, int(block[0]), regular, (coverage[SENSORS] >= MIN_VALID_RATIO).any()


def records():
    for cls in CLASSES:
        path = BASE / f"petrobras 3W main dataset-{cls}.zip"
        print(path, flush=True)
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                kind = classify_file_kind(name)
                if not kind or not name.endswith(".parquet"):
                    continue
                frame = pd.read_parquet(io.BytesIO(archive.read(name)),
                                        columns=["class", *SENSORS])
                for start, label, regular, usable in windows(frame):
                    yield dict(archive=path.name, filename=name, kind=kind,
                               well=extract_well_id(name), raw_label=label,
                               offset=start, start_time=str(frame.index[start]),
                               regular=regular, usable=usable)


def summarize(data, report):
    print("600 samples, step 600. Require 1 Hz. Usable = any candidate sensor >=80% present.",
          file=report)
    for kind in ["REAL", "SIMULATED"]:
        part = data[data.kind == kind]
        print(kind, "pure blocks", len(part), "irregular", (~part.regular).sum(), file=report)
        for label in LABELS:
            rows = part[part.raw_label == label]
            good = rows[rows.regular]
            usable = good[good.usable]
            wells = usable.well.nunique()
            status = ("not applicable" if kind != "REAL" else
                      "impossible" if wells < 2 else
                      "two-well diagnostic only" if wells == 2 else "group CV possible")
            print(label, "pure", len(rows), "600s", len(good), "files",
                  good[["archive", "filename"]].drop_duplicates().shape[0],
                  "real wells", good.well.nunique(),
                  "share", f"{len(good)/max(1,part.regular.sum()):.2%}",
                  "usable", len(usable), "usable wells", wells, status,
                  usable.well.value_counts().to_dict(), file=report)


def main():
    data = pd.DataFrame(records())
    OUT.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUT / "window_index.parquet", index=False)
    with (OUT / "class_balance.txt").open("w", encoding="utf8") as report:
        summarize(data, report)


if __name__ == "__main__":
    main()
