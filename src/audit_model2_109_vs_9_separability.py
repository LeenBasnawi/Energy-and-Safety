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

WINDOW_SIZE = 600
STEP_SIZE = 600
MIN_VALID_RATIO = 0.80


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


def extract_well_id(filename: str) -> str | None:
    name = pathlib.PurePosixPath(filename).name

    if not name.upper().startswith("WELL-"):
        return None

    return name.split("_")[0]


def calculate_slope(values: np.ndarray) -> float:
    if len(values) < 2:
        return np.nan

    x = np.arange(
        len(values),
        dtype=float,
    )

    slope, _ = np.polyfit(
        x,
        values.astype(float),
        1,
    )

    return float(slope)


def summarize_sensor(
    series: pd.Series,
) -> dict[str, float]:
    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    valid_ratio = float(
        numeric.notna().mean()
    )

    valid = numeric.dropna()

    if (
        valid_ratio < MIN_VALID_RATIO
        or len(valid) < 2
    ):
        return {
            "valid_ratio": valid_ratio,
            "mean": np.nan,
            "std": np.nan,
            "range": np.nan,
            "iqr": np.nan,
            "slope": np.nan,
            "first_diff_mean": np.nan,
            "first_diff_std": np.nan,
        }

    values = valid.to_numpy(
        dtype=float
    )

    diffs = np.diff(values)

    q25 = float(
        np.percentile(values, 25)
    )

    q75 = float(
        np.percentile(values, 75)
    )

    return {
        "valid_ratio": valid_ratio,
        "mean": float(
            np.mean(values)
        ),
        "std": float(
            np.std(values)
        ),
        "range": float(
            np.max(values)
            - np.min(values)
        ),
        "iqr": float(
            q75 - q25
        ),
        "slope": calculate_slope(
            values
        ),
        "first_diff_mean": float(
            np.mean(diffs)
        ),
        "first_diff_std": float(
            np.std(diffs)
        ),
    }


def window_label(
    labels: list[str],
) -> str | None:
    unique = set(labels)

    if unique == {"109"}:
        return "109"

    if unique == {"9"}:
        return "9"

    return None


def build_windows(
    df: pd.DataFrame,
    filename: str,
    well_id: str,
) -> list[dict]:
    labels = [
        normalize_label(value)
        for value in df["class"]
    ]

    records = []

    for start in range(
        0,
        len(df) - WINDOW_SIZE + 1,
        STEP_SIZE,
    ):
        end = start + WINDOW_SIZE

        target = window_label(
            labels[start:end]
        )

        if target not in {
            "109",
            "9",
        }:
            continue

        window = df.iloc[
            start:end
        ]

        features = {}

        for sensor in SENSORS:
            sensor_stats = (
                summarize_sensor(
                    window[sensor]
                )
            )

            for (
                metric,
                value,
            ) in sensor_stats.items():
                features[
                    f"{sensor}__{metric}"
                ] = value

        records.append(
            {
                "filename": filename,
                "well_id": well_id,
                "label": target,
                "start_time": (
                    window.index[0]
                ),
                "end_time": (
                    window.index[-1]
                ),
                **features,
            }
        )

    return records


def robust_effect_size(
    values_109: np.ndarray,
    values_9: np.ndarray,
) -> float:
    median_109 = np.median(
        values_109
    )

    median_9 = np.median(
        values_9
    )

    combined = np.concatenate(
        [
            values_109,
            values_9,
        ]
    )

    q25 = np.percentile(
        combined,
        25,
    )

    q75 = np.percentile(
        combined,
        75,
    )

    iqr = q75 - q25

    if iqr == 0:
        return np.nan

    return float(
        (
            median_9
            - median_109
        )
        / iqr
    )


def print_global_summary(
    windows_df: pd.DataFrame,
) -> None:
    print(
        "\n"
        + "=" * 80
    )

    print(
        "GLOBAL REAL 109 VS 9 "
        "WINDOW SUMMARY"
    )

    counts = (
        windows_df["label"]
        .value_counts()
    )

    print(
        "\nWINDOW COUNTS"
    )

    for (
        label,
        count,
    ) in counts.items():
        print(
            f"{label}: {count}"
        )

    print(
        "\nUNIQUE WELLS PER LABEL"
    )

    for label in [
        "109",
        "9",
    ]:
        wells = windows_df.loc[
            windows_df[
                "label"
            ]
            == label,
            "well_id",
        ].nunique()

        print(
            f"{label}: {wells}"
        )

    feature_columns = [
        column
        for column
        in windows_df.columns
        if "__" in column
        and not column.endswith(
            "__valid_ratio"
        )
    ]

    results = []

    for feature in (
        feature_columns
    ):
        values_109 = (
            pd.to_numeric(
                windows_df.loc[
                    windows_df[
                        "label"
                    ]
                    == "109",
                    feature,
                ],
                errors="coerce",
            )
            .dropna()
            .to_numpy()
        )

        values_9 = (
            pd.to_numeric(
                windows_df.loc[
                    windows_df[
                        "label"
                    ]
                    == "9",
                    feature,
                ],
                errors="coerce",
            )
            .dropna()
            .to_numpy()
        )

        if (
            len(values_109) == 0
            or len(values_9) == 0
        ):
            continue

        effect = (
            robust_effect_size(
                values_109,
                values_9,
            )
        )

        results.append(
            {
                "feature": (
                    feature
                ),
                "n109": len(
                    values_109
                ),
                "n9": len(
                    values_9
                ),
                "median_109": (
                    float(
                        np.median(
                            values_109
                        )
                    )
                ),
                "median_9": (
                    float(
                        np.median(
                            values_9
                        )
                    )
                ),
                "effect": effect,
            }
        )

    results.sort(
        key=lambda x: (
            -abs(
                x["effect"]
            )
            if not np.isnan(
                x["effect"]
            )
            else float(
                "inf"
            )
        )
    )

    print(
        "\nTOP GLOBAL "
        "FEATURE SEPARATION"
    )

    print(
        "Effect = "
        "(median_9 - median_109) "
        "/ combined IQR"
    )

    for result in (
        results[:20]
    ):
        print(
            f"{result['feature']} | "
            f"n109="
            f"{result['n109']} | "
            f"n9="
            f"{result['n9']} | "
            f"median_109="
            f"{result['median_109']:.6f} | "
            f"median_9="
            f"{result['median_9']:.6f} | "
            f"effect="
            f"{result['effect']:.6f}"
        )


def print_within_well_summary(
    windows_df: pd.DataFrame,
) -> None:
    print(
        "\n"
        + "=" * 80
    )

    print(
        "WITHIN-WELL REAL "
        "109 VS 9 SUMMARY"
    )

    grouped = defaultdict(
        list
    )

    feature_columns = [
        column
        for column
        in windows_df.columns
        if "__" in column
        and not column.endswith(
            "__valid_ratio"
        )
    ]

    eligible_wells = []

    for (
        well_id,
        group,
    ) in windows_df.groupby(
        "well_id"
    ):
        labels_present = set(
            group["label"]
        )

        if {
            "109",
            "9",
        }.issubset(
            labels_present
        ):
            eligible_wells.append(
                well_id
            )

    print(
        "WELLS WITH BOTH "
        "109 AND 9 WINDOWS:",
        len(
            eligible_wells
        ),
    )

    print(
        "WELLS:",
        ", ".join(
            eligible_wells
        ),
    )

    for well_id in (
        eligible_wells
    ):
        group = windows_df[
            windows_df[
                "well_id"
            ]
            == well_id
        ]

        print(
            "\n"
            + "-" * 80
        )

        print(
            well_id
        )

        count_109 = int(
            (
                group["label"]
                == "109"
            ).sum()
        )

        count_9 = int(
            (
                group["label"]
                == "9"
            ).sum()
        )

        print(
            f"109 windows="
            f"{count_109} | "
            f"9 windows="
            f"{count_9}"
        )

        for feature in (
            feature_columns
        ):
            values_109 = (
                pd.to_numeric(
                    group.loc[
                        group[
                            "label"
                        ]
                        == "109",
                        feature,
                    ],
                    errors=(
                        "coerce"
                    ),
                )
                .dropna()
                .to_numpy()
            )

            values_9 = (
                pd.to_numeric(
                    group.loc[
                        group[
                            "label"
                        ]
                        == "9",
                        feature,
                    ],
                    errors=(
                        "coerce"
                    ),
                )
                .dropna()
                .to_numpy()
            )

            if (
                len(
                    values_109
                )
                == 0
                or len(
                    values_9
                )
                == 0
            ):
                continue

            effect = (
                robust_effect_size(
                    values_109,
                    values_9,
                )
            )

            if np.isnan(
                effect
            ):
                continue

            grouped[
                feature
            ].append(
                effect
            )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "CROSS-WELL "
        "CONSISTENCY"
    )

    summary = []

    for (
        feature,
        effects,
    ) in grouped.items():
        effects_array = (
            np.array(
                effects,
                dtype=float,
            )
        )

        positive = int(
            np.sum(
                effects_array
                > 0
            )
        )

        negative = int(
            np.sum(
                effects_array
                < 0
            )
        )

        median_effect = (
            float(
                np.median(
                    effects_array
                )
            )
        )

        summary.append(
            {
                "feature": (
                    feature
                ),
                "wells": len(
                    effects
                ),
                "positive": (
                    positive
                ),
                "negative": (
                    negative
                ),
                "median_effect": (
                    median_effect
                ),
            }
        )

    summary.sort(
        key=lambda x: -abs(
            x[
                "median_effect"
            ]
        )
    )

    for item in (
        summary[:20]
    ):
        print(
            f"{item['feature']} | "
            f"wells="
            f"{item['wells']} | "
            f"positive="
            f"{item['positive']} | "
            f"negative="
            f"{item['negative']} | "
            f"median_effect="
            f"{item['median_effect']:.6f}"
        )


def main() -> None:
    print(
        "MODEL 2 — REAL CLASS 9: "
        "109 VS 9 SEPARABILITY AUDIT"
    )

    print(
        f"Window size="
        f"{WINDOW_SIZE}s | "
        f"step="
        f"{STEP_SIZE}s | "
        f"minimum valid sensor "
        f"ratio="
        f"{MIN_VALID_RATIO:.0%}"
    )

    print(
        "Read-only audit. "
        "No preprocessing "
        "or training."
    )

    if not ARCHIVE.exists():
        print(
            "ERROR: archive "
            "not found: "
            f"{ARCHIVE}"
        )
        return

    records = []

    with zipfile.ZipFile(
        ARCHIVE
    ) as z:
        parquet_files = [
            name
            for name
            in z.namelist()
            if name.lower().endswith(
                ".parquet"
            )
            and (
                pathlib.PurePosixPath(
                    name
                )
                .name
                .upper()
                .startswith(
                    "WELL-"
                )
            )
        ]

        for name in (
            parquet_files
        ):
            filename = (
                pathlib.PurePosixPath(
                    name
                ).name
            )

            well_id = (
                extract_well_id(
                    name
                )
            )

            if well_id is None:
                continue

            df = pd.read_parquet(
                io.BytesIO(
                    z.read(name)
                ),
                columns=(
                    SENSORS
                    + ["class"]
                ),
            )

            if not isinstance(
                df.index,
                pd.DatetimeIndex,
            ):
                continue

            records.extend(
                build_windows(
                    df=df,
                    filename=(
                        filename
                    ),
                    well_id=(
                        well_id
                    ),
                )
            )

    if not records:
        print(
            "No eligible "
            "109 or 9 "
            "windows found."
        )
        return

    windows_df = (
        pd.DataFrame(
            records
        )
    )

    print_global_summary(
        windows_df
    )

    print_within_well_summary(
        windows_df
    )


if __name__ == "__main__":
    main()