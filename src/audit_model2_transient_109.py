from __future__ import annotations

import io
import pathlib
import statistics
import zipfile
from collections import Counter

import pandas as pd


ARCHIVE = pathlib.Path(
    "data/raw/3W/petrobras 3W main dataset-9.zip"
)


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


def compress_sequence(labels: list[str]) -> list[str]:
    if not labels:
        return []

    result = [labels[0]]

    for label in labels[1:]:
        if label != result[-1]:
            result.append(label)

    return result


def find_109_segments(
    labels: list[str],
    timestamps: pd.DatetimeIndex,
) -> list[dict]:
    segments = []
    start_idx = None

    for i, label in enumerate(labels):
        if label == "109" and start_idx is None:
            start_idx = i

        is_last_row = i == len(labels) - 1

        if start_idx is not None:
            segment_ends = label != "109" or is_last_row

            if segment_ends:
                if label == "109" and is_last_row:
                    end_idx = i
                else:
                    end_idx = i - 1

                row_count = end_idx - start_idx + 1

                start_time = timestamps[start_idx]
                end_time = timestamps[end_idx]

                if row_count > 1:
                    elapsed_seconds = (
                        end_time - start_time
                    ).total_seconds()

                    median_step = (
                        timestamps[start_idx + 1 : end_idx + 1]
                        .to_series()
                        .diff()
                        .dropna()
                        .dt.total_seconds()
                        .median()
                    )

                    if pd.isna(median_step):
                        median_step = 1.0

                    estimated_duration_seconds = (
                        elapsed_seconds + median_step
                    )
                else:
                    estimated_duration_seconds = 1.0

                next_label = (
                    labels[end_idx + 1]
                    if end_idx + 1 < len(labels)
                    else None
                )

                segments.append(
                    {
                        "start_idx": start_idx,
                        "end_idx": end_idx,
                        "rows": row_count,
                        "start_time": start_time,
                        "end_time": end_time,
                        "duration_seconds": float(
                            estimated_duration_seconds
                        ),
                        "next_label": next_label,
                    }
                )

                start_idx = None

    return segments


def print_summary(kind: str, records: list[dict]) -> None:
    print("\n" + "=" * 80)
    print(kind)

    files_with_109 = len(records)

    print(f"FILES WITH 109: {files_with_109}")

    if not records:
        return

    durations = [
        record["total_109_seconds"]
        for record in records
    ]

    print("\n109 DURATION SUMMARY")
    print(f"MIN: {min(durations):.0f} sec")
    print(f"MAX: {max(durations):.0f} sec")
    print(f"MEAN: {statistics.mean(durations):.2f} sec")
    print(f"MEDIAN: {statistics.median(durations):.2f} sec")

    outcome_counts = Counter(
        record["outcome"]
        for record in records
    )

    print("\nOUTCOME AFTER 109")

    for outcome, count in outcome_counts.items():
        print(f"{outcome}: {count} files")

    print("\nPER-FILE DETAILS")

    for record in records:
        print(
            f"{record['filename']} | "
            f"sequence={record['sequence']} | "
            f"109_rows={record['total_109_rows']} | "
            f"109_duration={record['total_109_seconds']:.0f}s | "
            f"segments={record['segment_count']} | "
            f"outcome={record['outcome']}"
        )


def main() -> None:
    print("MODEL 2 — CLASS 9 TRANSIENT 109 AUDIT")
    print("Read-only audit. No preprocessing or training.")

    if not ARCHIVE.exists():
        print(f"ERROR: archive not found: {ARCHIVE}")
        return

    records = {
        "REAL": [],
        "SIMULATED": [],
    }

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
                columns=["class"],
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

            if "109" not in labels:
                continue

            sequence = compress_sequence(labels)

            segments = find_109_segments(
                labels=labels,
                timestamps=df.index,
            )

            total_rows = sum(
                segment["rows"]
                for segment in segments
            )

            total_seconds = sum(
                segment["duration_seconds"]
                for segment in segments
            )

            reaches_9 = "9" in labels

            if reaches_9:
                outcome = "REACHES_9"
            else:
                outcome = "ENDS_WITHOUT_9"

            records[kind].append(
                {
                    "filename": pathlib.PurePosixPath(name).name,
                    "sequence": " -> ".join(sequence),
                    "total_109_rows": total_rows,
                    "total_109_seconds": total_seconds,
                    "segment_count": len(segments),
                    "outcome": outcome,
                }
            )

    print_summary("REAL", records["REAL"])
    print_summary("SIMULATED", records["SIMULATED"])


if __name__ == "__main__":
    main()