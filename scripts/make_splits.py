"""Save the Project 3 benchmark split assignments using the C++ runner."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from fetch_uci import DATASETS, OUT as TABLES, ROOT, staged_file

HOLDOUT = {"census": "0.1", "covertype": "0.1", "poker": "0.05"}


def main() -> None:
    exe = "dataset_info.exe" if os.name == "nt" else "dataset_info"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="DATASET", help="UCI table names (default: all 13)")
    parser.add_argument("--binary", type=Path, default=ROOT / "bin" / exe, help="path to dataset_info")
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"build dataset_info first or pass --binary (missing {binary})")

    names = args.datasets or list(DATASETS)
    for name in names:
        if name not in DATASETS:
            parser.error(f"unknown dataset {name!r}")
        if not (TABLES / f"{name}.csv").is_file():
            parser.error(f"missing {name}.csv. Run python scripts/fetch_uci.py {name}")

    out = ROOT / "data" / "splits"
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        table = TABLES / f"{name}.csv"
        path = out / f"{name}.folds"
        split_args = ["--holdout", HOLDOUT[name]] if name in HOLDOUT else ["--folds", "10"]
        with staged_file(path) as staged:
            subprocess.run(
                [str(binary), str(table), "--quiet", "--seed", "327", *split_args, "--dump-folds", str(staged)],
                check=True,
            )
        print(f"{path.relative_to(ROOT)} ({' '.join(split_args)})")


if __name__ == "__main__":
    main()
