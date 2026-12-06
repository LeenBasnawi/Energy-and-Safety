from __future__ import annotations

import io
import pathlib
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd


ARCHIVE = pathlib.Path(
    "data/raw/3W/petrobras 3W main dataset-9.zip"
)

SENSORS = [
    "P-TPT",
    "P-PDG",
    "T-TPT",
    "P-MON-CKP",
    "T-JUS-CKP",
]

WINDOW_SECONDS = 600


def classify_file_kind(filename: str) -> str | None:
    name = pathlib.PurePosixPath(filename).name.upper()

    if name.startswith("WELL-"):
        return "REAL"

    if name.startswith("SIMULATED_"):
        return "SIMULATED"

    return None


def normalize_label(value) -> str:
    if pd.isna(value):
        return "NA"

    try:
        number = float(value)

        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass

    return str(value)


def find_transition_indices(
    labels: list[str],
) -> list[tuple[int, str, str]]:
    transitions = []

    for i in range(1, len(labels)):
        previous_label = labels[i - 1]
        current_label = labels[i]

        if previous_label != current_label:
            transitions.append(
                (i, previous_label, current_label)
            )

    return transitions


def calculate_slope(values: np.ndarray) -> float:
    if len(values) < 2:
        return np.nan

    x = np.arange(len(values), dtype=float)

    slope, _ = np.polyfit(
        x,
        values.astype(float),
        1,
    )

    return float(slope)


def summarize_window(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
) -> dict[str, dict[str, float]]:
    result = {}

    window = df.iloc[start_idx:end_idx]

    for sensor in SENSORS:
        series = pd.to_numeric(
            window[sensor],
            errors="coerce",
        ).dropna()

        if series.empty:
            result[sensor] = {
                "count": 0,
                "mean": np.nan,
                "std": np.nan,
                "median": np.nan,
                "min": np.nan,
                "max": np.nan,
                "range": np.nan,
                "iqr": np.nan,
                "slope": np.nan,
                "first_diff_mean": np.nan,
                "first_diff_std": np.nan,
            }
            continue

        values = series.to_numpy(dtype=float)

        diffs = np.diff(values)

        q25 = float(np.percentile(values, 25))
        q75 = float(np.percentile(values, 75))

        result[sensor] = {
            "count": int(len(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "range": float(np.max(values) - np.min(values)),
            "iqr": float(q75 - q25),
            "slope": calculate_slope(values),
            "first_diff_mean": (
                float(np.mean(diffs))
                if len(diffs) > 0
                else np.nan
            ),
            "first_diff_std": (
                float(np.std(diffs))
                if len(diffs) > 0
                else np.nan
            ),
        }

    return result


def aggregate_metric(
    records: list[dict],
    sensor: str,
    metric: str,
) -> tuple[int, float, float, float, float] | None:
    before_values = []
    after_values = []
    deltas = []

    for record in records:
        before_value = record["before"][sensor][metric]
        after_value = record["after"][sensor][metric]

        if np.isnan(before_value) or np.isnan(after_value):
            continue

        before_values.append(before_value)
        after_values.append(after_value)
        deltas.append(after_value - before_value)

    if not deltas:
        return None

    return (
        len(deltas),
        float(np.median(before_values)),
        float(np.median(after_values)),
        float(np.median(deltas)),
        float(np.mean(deltas)),
    )


def aggregate_transition_records(
    records: list[dict],
    transition_name: str,
) -> None:
    print("\n" + "=" * 80)
    print(f"AGGREGATE: {transition_name}")
    print(f"TRANSITION COUNT: {len(records)}")

    if not records:
        return

    metrics = [
        "mean",
        "std",
        "range",
        "iqr",
        "slope",
        "first_diff_mean",
        "first_diff_std",
    ]

    for sensor in SENSORS:
        print(f"\n{sensor}")

        for metric in metrics:
            summary = aggregate_metric(
                records=records,
                sensor=sensor,
                metric=metric,
            )

            if summary is None:
                print(f"  {metric}: no valid paired windows")
                continue

            (
                count,
                median_before,
                median_after,
                median_delta,
                mean_delta,
            ) = summary

            print(
                f"  {metric}: "
                f"n={count} | "
                f"median_before={median_before:.6f} | "
                f"median_after={median_after:.6f} | "
                f"median_delta={median_delta:.6f} | "
                f"mean_delta={mean_delta:.6f}"
            )


def main() -> None:
    print("MODEL 2 — CLASS 9 TRANSITION FEATURE AUDIT")
    print(
        f"Window size: {WINDOW_SECONDS} seconds "
        "before and after each transition"
    )
    print(
        "Metrics: mean, std, range, IQR, slope, "
        "first-difference mean/std"
    )
    print("Read-only audit. No preprocessing or training.")

    if not ARCHIVE.exists():
        print(f"ERROR: archive not found: {ARCHIVE}")
        return

    records_by_kind_and_transition = defaultdict(list)

    with zipfile.ZipFile(ARCHIVE) as z:
        parquet_files = [
            name
            for name in z.namelist()
            if name.lower().endswith(".parquet")
        ]

        for name in parquet_files:
            kind = classify_file_kind(name)

            if kind is None:
                continue

            df = pd.read_parquet(
                io.BytesIO(z.read(name)),
                columns=SENSORS + ["class"],
            )

            if not isinstance(df.index, pd.DatetimeIndex):
                print(
                    "WARNING: timestamp index missing:",
                    pathlib.PurePosixPath(name).name,
                )
                continue

            labels = [
                normalize_label(value)
                for value in df["class"]
            ]

            transitions = find_transition_indices(labels)

            for idx, from_label, to_label in transitions:
                transition_key = f"{from_label}->{to_label}"

                if transition_key not in {
                    "0->109",
                    "109->9",
                }:
                    continue

                before_start = max(
                    0,
                    idx - WINDOW_SECONDS,
                )
                before_end = idx

                after_start = idx
                after_end = min(
                    len(df),
                    idx + WINDOW_SECONDS,
                )

                before_summary = summarize_window(
                    df,
                    before_start,
                    before_end,
                )

                after_summary = summarize_window(
                    df,
                    after_start,
                    after_end,
                )

                record = {
                    "filename": pathlib.PurePosixPath(name).name,
                    "kind": kind,
                    "from_label": from_label,
                    "to_label": to_label,
                    "transition_time": df.index[idx],
                    "before": before_summary,
                    "after": after_summary,
                }

                records_by_kind_and_transition[
                    (kind, transition_key)
                ].append(record)

    for key in [
        ("REAL", "0->109"),
        ("REAL", "109->9"),
        ("SIMULATED", "0->109"),
        ("SIMULATED", "109->9"),
    ]:
        kind, transition = key

        aggregate_transition_records(
            records=records_by_kind_and_transition[key],
            transition_name=f"{kind} {transition}",
        )


if __name__ == "__main__":
    main()