from __future__ import annotations

import io
import pathlib
import zipfile
from collections import defaultdict

import pandas as pd


BASE = pathlib.Path("data/raw/3W")
CLASSES = [0, 3, 4, 9]

SENSORS = [
    "P-TPT",
    "P-PDG",
    "T-TPT",
    "P-MON-CKP",
    "T-JUS-CKP",
]


def classify_file_kind(filename: str) -> str | None:
    name = pathlib.PurePosixPath(filename).name.upper()

    if name.startswith("WELL-"):
        return "REAL"

    if name.startswith("SIMULATED_"):
        return "SIMULATED"

    return None


def extract_well_id(filename: str) -> str | None:
    name = pathlib.PurePosixPath(filename).name

    if not name.upper().startswith("WELL-"):
        return None

    return name.split("_")[0]


def audit_class(cls: int) -> None:
    archive = BASE / f"petrobras 3W main dataset-{cls}.zip"

    print("\n" + "=" * 80)
    print(f"CLASS {cls}")
    print(f"ARCHIVE: {archive}")

    if not archive.exists():
        print("ERROR: archive not found")
        return

    file_stats = {
        "REAL": {
            sensor: {
                "files_present": 0,
                "total_rows": 0,
                "valid_rows": 0,
                "all_null_files": 0,
            }
            for sensor in SENSORS
        },
        "SIMULATED": {
            sensor: {
                "files_present": 0,
                "total_rows": 0,
                "valid_rows": 0,
                "all_null_files": 0,
            }
            for sensor in SENSORS
        },
    }

    group_totals = {
        "REAL": 0,
        "SIMULATED": 0,
    }

    well_coverage: dict[str, dict[str, bool]] = defaultdict(
        lambda: {sensor: False for sensor in SENSORS}
    )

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

            group_totals[kind] += 1

            well_id = extract_well_id(name)

            # Register every real well even if all candidate sensors are null.
            if kind == "REAL" and well_id is not None:
                _ = well_coverage[well_id]

            df = pd.read_parquet(
                io.BytesIO(z.read(name)),
                columns=SENSORS,
            )

            for sensor in SENSORS:
                series = df[sensor]

                stats = file_stats[kind][sensor]

                stats["files_present"] += 1
                stats["total_rows"] += len(series)

                valid_count = int(series.notna().sum())
                stats["valid_rows"] += valid_count

                if valid_count == 0:
                    stats["all_null_files"] += 1

                if kind == "REAL" and well_id is not None and valid_count > 0:
                    well_coverage[well_id][sensor] = True

    for kind in ["REAL", "SIMULATED"]:
        print(f"\n{kind} FILES: {group_totals[kind]}")

        for sensor in SENSORS:
            stats = file_stats[kind][sensor]

            total_rows = stats["total_rows"]
            valid_rows = stats["valid_rows"]
            missing_rows = total_rows - valid_rows

            valid_pct = (
                valid_rows / total_rows * 100
                if total_rows
                else 0.0
            )

            print(
                f"{sensor}: "
                f"valid={valid_rows}/{total_rows} "
                f"({valid_pct:.2f}%) | "
                f"missing={missing_rows} | "
                f"all-null files={stats['all_null_files']}"
            )

    print("\nREAL WELL COVERAGE")
    print("UNIQUE REAL WELLS:", len(well_coverage))

    for sensor in SENSORS:
        present = sum(
            1
            for values in well_coverage.values()
            if values[sensor]
        )

        total = len(well_coverage)

        pct = (
            present / total * 100
            if total
            else 0.0
        )

        print(
            f"{sensor}: "
            f"{present}/{total} wells "
            f"({pct:.1f}%)"
        )


def main() -> None:
    print("MODEL 2 SENSOR COVERAGE AUDIT")
    print("Read-only audit. No preprocessing or training.")

    for cls in CLASSES:
        audit_class(cls)


if __name__ == "__main__":
    main()