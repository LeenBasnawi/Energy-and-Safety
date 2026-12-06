"""
download_3w_classes.py
======================
Downloads Class 3 (Severe Slugging) and Class 9 (Hydrate in Service Line)
parquet files from the official Petrobras 3W GitHub repository and packs
them into ZIP archives matching the naming convention of the existing archives.

Output
------
  data/raw/3W/petrobras 3W main dataset-3.zip
  data/raw/3W/petrobras 3W main dataset-9.zip

Constraints
-----------
- data/raw/ is never modified in-place for existing archives.
- Downloads via raw.githubusercontent.com (official source).
- ZIP format matches existing archives: flat parquet files, no subdirectory prefix.
- Written to a .tmp file first; renamed only after the class completes successfully.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RAW_DIR = Path("data/raw/3W")
GITHUB_API = "https://api.github.com/repos/petrobras/3W/contents/dataset/{cls}"
GITHUB_RAW = "https://raw.githubusercontent.com/petrobras/3W/main/dataset/{cls}/{fname}"
CLASSES = [3, 9]
ARCHIVE_PATTERN = "petrobras 3W main dataset-{cls}.zip"

HEADERS = {"User-Agent": "Mozilla/5.0 (Energy-and-Safety hackathon project)"}


def _get_file_list(cls: int) -> list[dict]:
    url = GITHUB_API.format(cls=cls)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def _download_file(cls: int, fname: str, retries: int = 3) -> bytes:
    url = GITHUB_RAW.format(cls=cls, fname=fname)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(
                    f"Failed to download {fname} after {retries} attempts: {exc}"
                ) from exc
            wait = 2 ** attempt
            print(
                f"  WARNING: attempt {attempt} failed for {fname} — retrying in {wait}s",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError("unreachable")


def download_class(cls: int) -> None:
    out_path = RAW_DIR / ARCHIVE_PATTERN.format(cls=cls)
    tmp_path = RAW_DIR / f"petrobras 3W main dataset-{cls}.zip.tmp"

    if out_path.exists():
        print(f"  Archive already exists: {out_path}  (skipping download)", flush=True)
        return

    print(f"\n=== Class {cls} ===", flush=True)
    items = _get_file_list(cls)
    parquet_files = [f for f in items if f["name"].endswith(".parquet")]
    real = [f for f in parquet_files if f["name"].startswith("WELL-")]
    sim  = [f for f in parquet_files if f["name"].startswith("SIMULATED")]
    total = len(parquet_files)
    print(
        f"  Files to download: {total}  (real={len(real)}, simulated={len(sim)})",
        flush=True,
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Remove any stale temp file from a previous interrupted run
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        with zipfile.ZipFile(
            tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as zf:
            for idx, f in enumerate(parquet_files, 1):
                fname = f["name"]
                data = _download_file(cls, fname)
                zf.writestr(fname, data)
                print(
                    f"  [{idx}/{total}] {fname}  ({len(data):,} bytes)",
                    flush=True,
                )

    except Exception as exc:
        # Remove incomplete temp file; do not leave a partial ZIP
        if tmp_path.exists():
            tmp_path.unlink()
            print(f"  Removed incomplete temp file: {tmp_path}", flush=True)
        print(f"  ERROR during class {cls} download: {exc}", flush=True)
        raise

    # Rename temp → final only after full success
    tmp_path.rename(out_path)
    print(
        f"  Saved → {out_path}  ({out_path.stat().st_size:,} bytes)",
        flush=True,
    )


def main() -> None:
    for cls in CLASSES:
        download_class(cls)
    print("\nAll downloads complete.", flush=True)


if __name__ == "__main__":
    main()
