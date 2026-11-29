"""Nested FNN tuning and a same-split Project 2 baseline comparison for one dataset."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
from tempfile import TemporaryDirectory

from fetch_uci import ROOT
from make_splits import HOLDOUT

BASELINES = {
    "Decision tree (gain)": ("dtree", ["--measure", "gain"]),
    "Naive Bayes": ("nbayes", []),
    "kNN (k=5)": ("knn", ["--k", "5"]),
    "Logistic regression": ("logreg", []),
}


def run_json(command):
    output = subprocess.check_output(command, text=True)
    return json.loads(output)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pooled_scores(folds):
    totals = [sum(cells) for cells in zip(*(row["confusion"] for row in folds), strict=True)]
    classes = math.isqrt(len(totals))
    if classes * classes != len(totals) or sum(totals) != sum(row["test_rows"] for row in folds):
        raise ValueError("inconsistent outer-fold confusion matrices")
    f1 = []
    for c in range(classes):
        actual = sum(totals[c * classes:(c + 1) * classes])
        predicted = sum(totals[c::classes])
        if actual + predicted:
            f1.append(2 * totals[c * classes + c] / (actual + predicted))
    return {
        "accuracy": statistics.mean(row["test_correct"] / row["test_rows"] for row in folds),
        "pooled_accuracy": sum(totals[::classes + 1]) / sum(totals),
        "macro_f1": statistics.mean(f1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["tictactoe", "letter", "covertype"])
    parser.add_argument("--fnn-dir", required=True, type=Path, help="directory containing fnn_sweep")
    parser.add_argument("--baseline-dir", required=True, type=Path, help="directory of Project 2 CPU binaries")
    args = parser.parse_args()
    ext = ".exe" if os.name == "nt" else ""
    binary = args.fnn_dir.resolve() / ("fnn_sweep" + ext)
    table = ROOT / "data" / "uci" / (args.dataset + ".csv")
    split = ROOT / "data" / "splits" / (args.dataset + ".folds")
    is_holdout = args.dataset in HOLDOUT
    count = 2 if is_holdout else 10
    baseline_split = ["--holdout", HOLDOUT[args.dataset]] if is_holdout else ["--folds", "10"]
    saved_ids = split.read_text().splitlines()
    out = ROOT / "results" / "accuracy" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as workdir:
        work = Path(workdir)
        scores = []
        for name, (algorithm, options) in BASELINES.items():
            exe = args.baseline_dir.resolve() / (algorithm + "_cpu" + ext)
            ids = work / (algorithm + ".folds")
            report = run_json([exe, table, "--seed", "327", *baseline_split, *options, "--json", "--dump-folds", ids])
            if ids.read_text().splitlines() != saved_ids:
                raise ValueError(f"{name} used different split assignments")
            scores.append({"classifier": name, **{k: report[k] for k in ("accuracy", "pooled_accuracy", "macro_f1")}})
        folds, epochs = [], []
        for fold in ([1] if is_holdout else range(count)):
            print(f"{args.dataset}: tuning outer fold {fold}", flush=True)
            curve = work / "curve.csv"
            row = run_json([binary, table, "--load-folds", split, "--folds", str(count), "--test-fold", str(fold),
                            "--epochs", "20", "--history", curve])
            with curve.open(newline="") as f:
                history = list(csv.DictReader(f))
            if len(history) != 27 * 20 or row["test_rows"] != saved_ids.count(str(fold)):
                raise ValueError("incomplete sweep")
            folds.append(row)
            epochs.extend(history)
        scores.insert(0, {"classifier": "FNN (CUDA)", **pooled_scores(folds)})
        write_csv(work / "epochs.csv", epochs)
        write_csv(work / "folds.csv", [{**r, "confusion": json.dumps(r["confusion"])} for r in folds])
        write_csv(work / "comparison.csv", scores)
        protocol = f"{HOLDOUT[args.dataset]} test fraction" if is_holdout else "10 stratified outer folds"
        lines = [f"# {args.dataset} accuracy", "",
                 f"{len(saved_ids):,} records, {protocol}, seed 327. FNN ran on {folds[0]['device_name']}.", "",
                 "| Classifier | Mean fold accuracy | Pooled macro-F1 |", "|---|---:|---:|"]
        lines.extend(f"| {r['classifier']} | {r['accuracy']:.2%} | {r['macro_f1']:.4f} |" for r in scores)
        lines += ["", "Each outer training set supplied a stratified 20% validation split (seed 328). "
                  "All 27 FNN configurations ran for 20 epochs. Validation accuracy selected the configuration "
                  "and epoch, with lower validation cross-entropy breaking ties. Each winner was refit on "
                  "the full outer training set. All four baseline fold assignments matched the saved IDs.",
                  "", "[Epoch history](epochs.csv) · [Selected settings by fold](folds.csv) · "
                  "[Comparison CSV](comparison.csv)", "",
                  f"Input CSV SHA-256 `{hashlib.sha256(table.read_bytes()).hexdigest()}`", "",
                  f"Split file SHA-256 `{hashlib.sha256(split.read_bytes()).hexdigest()}`"]
        (work / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for filename in ("epochs.csv", "folds.csv", "comparison.csv", "summary.md"):
            (work / filename).replace(out / filename)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
