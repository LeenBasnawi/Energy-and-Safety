from __future__ import annotations

import io
import pathlib
import zipfile
from collections import Counter

import pandas as pd


BASE = pathlib.Path("data/raw/3W")
CLASSES = [0, 3, 4, 9]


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


def compress_sequence(series: pd.Series) -> list[str]:
    labels = [normalize_label(value) for value in series]

    if not labels:
        return []

    sequence = [labels[0]]

    for label in labels[1:]:
        if label != sequence[-1]:
            sequence.append(label)

    return sequence


def audit_class(cls: int) -> None:
    archive = BASE / f"petrobras 3W main dataset-{cls}.zip"

    print("\n" + "=" * 80)
    print(f"CLASS {cls}")
    print(f"ARCHIVE: {archive}")

    if not archive.exists():
        print("ERROR: archive not found")
        return

    file_counts = {
        "REAL": 0,
        "SIMULATED": 0,
    }

    label_counts = {
        "REAL": Counter(),
        "SIMULATED": Counter(),
    }

    sequence_counts = {
        "REAL": Counter(),
        "SIMULATED": Counter(),
    }

    class9_real_files_with_9 = []
    class9_real_files_with_109_without_9 = []
    class9_real_files_without_109_or_9 = []

    with zipfile.ZipFile(archive) as z:
        parquet_files = [
            name
            for name in z.namelist()
            if name.lower().endswith(".parquet")
        ]

        for name in parquet_files:
            kind = classify_file_kind(name)

            if kind is None:
                continue

            file_counts[kind] += 1

            df = pd.read_parquet(
                io.BytesIO(z.read(name)),
                columns=["class"],
            )

            series = df["class"]

            normalized = [
                normalize_label(value)
                for value in series
            ]

            label_counts[kind].update(normalized)

            sequence = compress_sequence(series)
            sequence_text = " -> ".join(sequence)

            sequence_counts[kind][sequence_text] += 1

            if cls == 9 and kind == "REAL":
                labels_present = set(normalized)

                filename = pathlib.PurePosixPath(name).name

                if "9" in labels_present:
                    class9_real_files_with_9.append(
                        (filename, sequence_text)
                    )
                elif "109" in labels_present:
                    class9_real_files_with_109_without_9.append(
                        (filename, sequence_text)
                    )
                else:
                    class9_real_files_without_109_or_9.append(
                        (filename, sequence_text)
                    )

    for kind in ["REAL", "SIMULATED"]:
        print(f"\n{kind} FILES: {file_counts[kind]}")

        print("LABEL COUNTS:")
        for label, count in label_counts[kind].most_common():
            print(f"  {label}: {count}")

        print("SEQUENCE PATTERNS:")
        if sequence_counts[kind]:
            for sequence, count in sequence_counts[kind].most_common():
                print(f"  {count} files: {sequence}")
        else:
            print("  None")

    if cls == 9:
        print("\nCLASS 9 REAL FILE GROUPS")

        print(
            "FILES THAT REACH LABEL 9:",
            len(class9_real_files_with_9),
        )

        for filename, sequence in class9_real_files_with_9:
            print(f"  {filename}: {sequence}")

        print(
            "\nFILES WITH 109 BUT NO 9:",
            len(class9_real_files_with_109_without_9),
        )

        for filename, sequence in class9_real_files_with_109_without_9:
            print(f"  {filename}: {sequence}")

        print(
            "\nFILES WITH NEITHER 109 NOR 9:",
            len(class9_real_files_without_109_or_9),
        )

        for filename, sequence in class9_real_files_without_109_or_9:
            print(f"  {filename}: {sequence}")


def main() -> None:
    print("MODEL 2 LABEL AUDIT")
    print("Read-only audit. No preprocessing or training.")

    for cls in CLASSES:
        audit_class(cls)


if __name__ == "__main__":
    main()