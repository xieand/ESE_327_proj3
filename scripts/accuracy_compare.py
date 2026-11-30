"""Finish the Stage 5 comparison using the three representative nested sweeps."""
import argparse
import csv
import hashlib
import itertools
import math
import os
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from accuracy_sweep import ACCURACY_DIR as OUT
from accuracy_sweep import BASELINES, MACHINE_DIR, SWEEP_DIR, baseline_scores, run_json, write_csv
from fetch_uci import ROOT, staged_file
from make_splits import HOLDOUT

DATASETS = ("votes", "tictactoe", "splice", "chess", "mushroom", "nursery", "letter",
            "krkopt", "adult", "connect4", "census", "covertype", "poker")
REPRESENTATIVE = ("tictactoe", "letter", "covertype")
TRANSFER = [name for name in DATASETS if name not in REPRESENTATIVE]
BASELINE_FILE = ROOT / "build" / "stage5-baselines.csv"
CLASSIFIERS = ("FNN (CUDA)", *BASELINES)
METRICS = ("accuracy", "pooled_accuracy", "macro_f1")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def inputs(name):
    table = ROOT / "data" / "uci" / f"{name}.csv"
    split = ROOT / "data" / "splits" / f"{name}.folds"
    ids = split.read_text().splitlines()
    if name in HOLDOUT:
        expected_ids = {"0", "1"}
    else:
        expected_ids = {str(i) for i in range(10)}
    if set(ids) != expected_ids:
        raise ValueError(f"{name}: missing or invalid split IDs")
    info = {"dataset": name, "records": len(ids), "tested": ids.count("1") if name in HOLDOUT else len(ids),
            "split": f"holdout {HOLDOUT[name]}" if name in HOLDOUT else "10-fold", "seed": 327,
            "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
            "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest()}
    return table, split, ids, info


def prepare_baselines(directory, jobs):
    def measure(name):
        table, _, ids, info = inputs(name)
        with TemporaryDirectory() as tmp:
            rows = baseline_scores(directory, name, table, ids, Path(tmp))
        print(f"{name}: verified all four baseline splits", flush=True)
        return [{**info, **row} for row in rows]

    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(itertools.chain.from_iterable(pool.map(measure, TRANSFER)))
    with staged_file(BASELINE_FILE) as staged:
        write_csv(staged, rows)


def select_settings():
    # Each dataset contributes one mean for each candidate, regardless of its
    # number of outer folds or records. Only inner validation data enters here.
    candidates = list(itertools.product((16, 64, 128), (0.01, 0.05, 0.1), (32, 128, 512), range(1, 21)))
    scores = {params: [] for params in candidates}
    for name in REPRESENTATIVE:
        expected_folds = {1} if name in HOLDOUT else set(range(10))
        by_setting = {params: {} for params in candidates}
        for r in read_csv(SWEEP_DIR / name / "epochs.csv"):
            params = int(r["hidden"]), float(r["lr"]), int(r["batch_size"]), int(r["epoch"])
            fold = int(r["fold"])
            acc = int(r["validation_correct"]) / int(r["validation_rows"])
            loss = float(r["validation_loss"])
            if fold in by_setting[params] or not 0 <= acc <= 1 or not math.isfinite(loss) or loss < 0:
                raise ValueError(f"{name}: invalid validation record")
            by_setting[params][fold] = (acc, loss)
        for params, folds in by_setting.items():
            if folds.keys() != expected_folds:
                raise ValueError(f"{name}: incomplete curve for {params}")
            scores[params].append(tuple(map(statistics.mean, zip(*folds.values()))))
    ranked = []
    for (width, lr, batch, epoch), dataset_scores in scores.items():
        acc, loss = map(statistics.mean, zip(*dataset_scores))
        row = {"hidden": width, "lr": lr, "batch_size": batch, "epochs": epoch,
               "mean_validation_accuracy": acc, "mean_validation_loss": loss}
        for name, (accuracy, loss) in zip(REPRESENTATIVE, dataset_scores, strict=True):
            row[f"{name}_accuracy"] = accuracy
            row[f"{name}_loss"] = loss
        ranked.append(row)
    return sorted(ranked, key=lambda r: (-r["mean_validation_accuracy"], r["mean_validation_loss"]))


def finish(directory):
    ranked = select_settings()
    winner = ranked[0]
    exe = directory.resolve() / ("fnn_gpu.exe" if os.name == "nt" else "fnn_gpu")
    baselines = read_csv(BASELINE_FILE)
    comparison, manifest = [], []
    for name in DATASETS:
        table, split, _, info = inputs(name)
        manifest.append(info)
        if name in REPRESENTATIVE:
            folds = read_csv(SWEEP_DIR / name / "folds.csv")
            if any(f[key] != info[key] for f in folds for key in ("table_sha256", "split_sha256")):
                raise ValueError(f"{name}: sweep used different inputs")
            rows = read_csv(SWEEP_DIR / name / "comparison.csv")
        else:
            rows = [r for r in baselines if r["dataset"] == name]
            if len(rows) != 4 or any(r[k] != str(v) for r in rows for k, v in info.items()):
                raise ValueError(f"{name}: missing or stale baseline results")
            mode = ["--holdout", HOLDOUT[name]] if name in HOLDOUT else ["--folds", "10"]
            print(f"{name}: evaluating selected FNN", flush=True)
            report = run_json([exe, table, "--load-folds", split, *mode, "--seed", "327",
                               "--hidden", str(winner["hidden"]), "--lr", str(winner["lr"]),
                               "--batch-size", str(winner["batch_size"]), "--epochs", str(winner["epochs"]), "--json"])
            if (report["split_source"] != "file" or report["records"] != info["records"] or report["device"] != "gpu"
                    or report["folds"] != (1 if name in HOLDOUT else 10)):
                raise ValueError(f"{name}: FNN evaluation protocol mismatch")
            rows = [{"classifier": CLASSIFIERS[0], **report}, *rows]
        if [r["classifier"] for r in rows] != list(CLASSIFIERS):
            raise ValueError(f"{name}: incomplete comparison")
        for r in rows:
            metrics = {key: float(r[key]) for key in METRICS}
            if not all(0 <= v <= 1 for v in metrics.values()):
                raise ValueError(f"{name}: invalid metric")
            comparison.append({"dataset": name, "classifier": r["classifier"], **metrics})
    for filename, rows in (("selection.csv", ranked), ("accuracy.csv", comparison), ("splits.csv", manifest)):
        with staged_file(OUT / filename) as staged:
            write_csv(staged, rows)
    if (OUT / "metadata.json").is_file():
        from summarize import summarize
        summarize(MACHINE_DIR)
    else:
        print(f"wrote {OUT}; run scripts/benchmark.py --out {MACHINE_DIR} to add timing and the summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("baselines", help="measure the four baselines for the ten transfer datasets")
    prep.add_argument("--baseline-dir", required=True, type=Path)
    prep.add_argument("--jobs", type=int, default=1, help="number of datasets evaluated in parallel")
    final = commands.add_parser("finish", help="select transferable FNN settings and produce the comparison")
    final.add_argument("--fnn-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "baselines":
        prepare_baselines(args.baseline_dir, args.jobs)
    else:
        finish(args.fnn_dir)
