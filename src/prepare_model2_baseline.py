"""Rebuild the REAL baseline table. Run python -m src.prepare_model2_baseline."""
import io
import zipfile

import numpy as np
import pandas as pd

from src.audit_model2_class_balance import BASE, OUT, SENSORS, WINDOW_SIZE, extract_well_id
from src.audit_model2_109_vs_9_separability import summarize_sensor

DEST = OUT / "baseline_0_4_109"
LABELS = [0, 4, 109]
STATS = ["valid_ratio", "mean", "std", "range", "iqr", "slope",
         "first_diff_mean", "first_diff_std"]
FEATURES = [f"{sensor}__{metric}" for sensor in SENSORS for metric in STATS]


def indexed():
    rows = pd.read_parquet(OUT / "window_index.parquet", filters=[
        ("kind", "==", "REAL"), ("regular", "==", True), ("usable", "==", True),
        ("raw_label", "in", LABELS),
    ]).reset_index(drop=True)
    if (rows.raw_label.value_counts().to_dict() != {0: 18245, 4: 3778, 109: 313}
            or rows.well.nunique() != 23 or rows.well.isna().any()
            or rows.duplicated(["archive", "filename", "offset"]).any()
            or not rows.kind.eq("REAL").all()):
        raise ValueError("Unexpected REAL window inventory")
    rows["target"] = rows.raw_label.astype(int)
    return rows


def main():
    rows = indexed()
    records = {}
    for archive, group in rows.groupby("archive"):
        print(archive, len(group), flush=True)
        with zipfile.ZipFile(BASE / archive) as source:
            for name, subset in group.groupby("filename"):
                if not subset.well.eq(extract_well_id(name)).all():
                    raise ValueError(name)
                frame = pd.read_parquet(io.BytesIO(source.read(name)),
                                        columns=SENSORS + ["class"])
                for row in subset.itertuples():
                    block = frame.iloc[row.offset:row.offset + WINDOW_SIZE]
                    if (len(block) != 600 or not block["class"].eq(row.raw_label).fillna(False).all()
                            or str(block.index[0]) != row.start_time
                            or not (np.diff(block.index) == np.timedelta64(1, "s")).all()):
                        raise ValueError(f"Index mismatch {name} {row.offset}")
                    records[row.Index] = {
                        f"{s}__{k}": v for s in SENSORS
                        for k, v in summarize_sensor(block[s]).items()
                    }
    values = pd.DataFrame.from_dict(records, orient="index").sort_index()
    if (list(values) != FEATURES or not values.index.equals(rows.index)
            or values.filter(like="__valid_ratio").max(axis=1).lt(.8).any()):
        raise ValueError("Unexpected feature table")
    DEST.mkdir(parents=True, exist_ok=True)
    rows.join(values).to_parquet(DEST / "features.parquet", index=False)
    print(values.shape, flush=True)


if __name__ == "__main__":
    main()
