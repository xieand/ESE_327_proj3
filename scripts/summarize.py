"""Build bench.csv, summary.md and the figures for one machine from its raw/ results."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from accuracy_compare import DATASETS, REPRESENTATIVE
from fetch_uci import staged_file

# accuracy.csv label -> (config, label used in tables and figures)
CLASSIFIERS = {
    "FNN (CUDA)": ("fnn", "FNN"),
    "Decision tree (gain)": ("dtree_gain", "decision tree (gain)"),
    "Naive Bayes": ("nbayes", "naive Bayes"),
    "kNN (k=5)": ("knn", "kNN (k=5)"),
    "Logistic regression": ("logreg", "logistic regression"),
}
LABELS = dict(CLASSIFIERS.values())
FIELDS = ("dataset", "records", "attributes", "classes", "experiment", "config", "classifier", "device",
          "split", "folds", "hidden", "lr", "batch_size", "epochs", "train_rows", "test_rows", "updates",
          "repeats", "accuracy", "pooled_accuracy", "macro_f1", "train_ms", "predict_ms", "read_ms",
          "peak_host_mb", "peak_device_mb", "peak_board_mb", "device_name")
PRIMARY_BATCH = 128


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with staged_file(path) as staged:
        with staged.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def ms(value):
    value = float(value)
    if value < 10:
        return f"{value:.2f}"
    return f"{value:.1f}" if value < 100 else f"{value:,.0f}"


def speedup(cpu, gpu):
    ratio = float(cpu) / float(gpu)
    if ratio < 1:
        return f"{ratio:.2f}×"
    return f"{ratio:.1f}×" if ratio < 10 else f"{ratio:.0f}×"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


# ----------------------------------------------------------------------------- bench.csv

def timing_rows(runs, metadata):
    """One row per (dataset, batch size, device): median times and peak memory over the repeats."""
    groups = {}
    for r in runs:
        groups.setdefault((r["dataset"], int(r["batch_size"]), r["device"]), []).append(r)
    rows = []
    for (dataset, batch, device), group in groups.items():
        first = group[0]
        if len({(r["accuracy"], r["macro_f1"]) for r in group}) != 1:
            raise ValueError(f"{dataset} batch {batch} {device}: repeats disagree on accuracy")
        board = [float(r["peak_board_mib"]) for r in group if r["peak_board_mib"]]
        rows.append({
            "dataset": dataset, "records": first["records"], "attributes": first["attributes"],
            "classes": first["classes"], "experiment": "timing", "config": f"fnn_b{batch}",
            "classifier": LABELS["fnn"], "device": device, "split": first["split"], "folds": first["folds"],
            "hidden": metadata["hidden"], "lr": metadata["learning_rate"], "batch_size": batch,
            "epochs": metadata["epochs"], "train_rows": first["train_rows"], "test_rows": first["test_rows"],
            "updates": first["updates"], "repeats": len(group), "accuracy": first["accuracy"],
            "pooled_accuracy": first["pooled_accuracy"], "macro_f1": first["macro_f1"],
            **{k: statistics.median(float(r[k]) for r in group) for k in ("train_ms", "predict_ms", "read_ms")},
            "peak_host_mb": max(float(r["peak_host_mb"]) for r in group),
            "peak_device_mb": max(float(r["peak_device_mb"]) for r in group),
            "peak_board_mb": max(board) if board else "",
            "device_name": first["device_name"] or metadata["cpu"],
        })
    return rows


def accuracy_rows(raw, metadata, shapes):
    manifest = {r["dataset"]: r for r in read_csv(raw / "splits.csv")}
    shared = read_csv(raw / "selection.csv")[0]
    rows = []
    for r in read_csv(raw / "accuracy.csv"):
        config, label = CLASSIFIERS[r["classifier"]]
        entry = manifest[r["dataset"]]
        holdout = entry["split"].startswith("holdout")
        fnn = config == "fnn"
        # The representatives pick their FNN settings separately in every outer fold (raw/sweeps/).
        settings = fnn and r["dataset"] not in REPRESENTATIVE
        rows.append({
            "dataset": r["dataset"], "records": entry["records"], **shapes.get(r["dataset"], {}),
            "experiment": "accuracy", "config": config, "classifier": label, "device": "gpu" if fnn else "cpu",
            "split": "holdout" if holdout else "kfold", "folds": 1 if holdout else 10,
            **({"hidden": shared["hidden"], "lr": shared["lr"], "batch_size": shared["batch_size"],
                "epochs": shared["epochs"]} if settings else {}),
            "test_rows": entry["tested"] if holdout else "",
            "accuracy": r["accuracy"], "pooled_accuracy": r["pooled_accuracy"], "macro_f1": r["macro_f1"],
            "device_name": metadata.get("gpu", "") if fnn else metadata.get("cpu", ""),
        })
    return rows


def build_bench(raw, metadata):
    timing = timing_rows(read_csv(raw / "timing_runs.csv"), metadata) if (raw / "timing_runs.csv").is_file() else []
    shapes = {r["dataset"]: {"attributes": r["attributes"], "classes": r["classes"]} for r in timing}
    accuracy = accuracy_rows(raw, metadata, shapes) if (raw / "accuracy.csv").is_file() else []
    order = {name: i for i, name in enumerate(DATASETS)}
    configs = [c for c, _ in CLASSIFIERS.values()]

    def key(r):
        if r["experiment"] == "accuracy":
            return order[r["dataset"]], 0, configs.index(r["config"]), 0, r["device"]
        batch = int(r["batch_size"])
        return order[r["dataset"]], 1, batch != PRIMARY_BATCH, batch, r["device"]
    return sorted(accuracy + timing, key=key)


# ----------------------------------------------------------------------------- summary.md

def machine_line(metadata):
    parts = []
    if "board" in metadata:
        parts.append(metadata["board"])
    parts.append(f"CPU: {metadata['cpu']}")
    gpu = metadata.get("gpu", "")
    if "nvidia_smi" in metadata:
        _, driver, cc = (s.strip() for s in metadata["nvidia_smi"].split(","))
        gpu += f" (CC {cc}, driver {driver})"
    parts.append(f"GPU: {gpu}")
    c = metadata["compilers"]
    parts.append(f"{c['CXX']['ID']} {c['CXX']['VERSION']}, CUDA {c['CUDA']['VERSION']}, "
                 f"{metadata['cmake']['CMAKE_BUILD_TYPE']} sm_{metadata['cmake']['CMAKE_CUDA_ARCHITECTURES']}")
    if "power_mode" in metadata:
        parts.append(" ".join(metadata["power_mode"].split()))
    return " · ".join(parts)


def accuracy_section(bench, raw):
    rows = [r for r in bench if r["experiment"] == "accuracy"]
    if not rows:
        return []
    names = [n for n in DATASETS if any(r["dataset"] == n for r in rows)]
    labels = list(LABELS.values())
    lines = ["## Accuracy (%) and macro-F1, same saved splits for every classifier", "",
             "Mean fold accuracy and macro-F1 pooled over all test rows. Stratified 10-fold cross-validation "
             "with seed 327; *: one stratified holdout split (10% of census and covertype, 5% of poker). "
             "Bold marks the best classifier on the dataset.", ""]

    def grid(metric, fmt):
        out = []
        for name in names:
            group = {r["classifier"]: r for r in rows if r["dataset"] == name}
            shown = [fmt(float(group[label][metric])) for label in labels]
            best = max(shown, key=float)
            first = group[labels[0]]
            out.append([name + ("*" if first["split"] == "holdout" else ""), f"{int(first['records']):,}",
                        *(f"**{s}**" if s == best else s for s in shown)])
        return out

    lines += ["Accuracy (%):", ""]
    lines += table(["dataset", "records", *labels], grid("accuracy", lambda v: f"{100 * v:.1f}"))
    lines += ["", "Macro-F1:", ""]
    lines += table(["dataset", "records", *labels], grid("macro_f1", lambda v: f"{v:.3f}"))

    ranking = read_csv(raw / "selection.csv")
    shared = ranking[0]
    lines += ["", "## FNN hyperparameters", "",
              f"Nested sweep on {', '.join(REPRESENTATIVE)}: every outer training split holds out a stratified 20% "
              "validation set and tries 27 settings (hidden 16, 64, 128; learning rate 0.01, 0.05, 0.1; "
              "batch 32, 128, 512) for 20 epochs. The setting and epoch with the best validation accuracy "
              "(then lowest cross-entropy) is refit on the whole outer training split.", "",
              f"The other ten datasets use the setting with the best validation accuracy averaged over the three "
              f"representatives (each weighted equally): hidden {shared['hidden']}, learning rate {shared['lr']}, "
              f"batch {shared['batch_size']}, {shared['epochs']} epochs, "
              f"{100 * float(shared['mean_validation_accuracy']):.2f}% validation accuracy.", "",
              "Setting chosen in each outer fold:", ""]
    fold_rows = []
    for name in REPRESENTATIVE:
        for f in read_csv(raw / "sweeps" / name / "folds.csv"):
            fold_rows.append([name, f["fold"], f["hidden"], f["lr"], f["batch_size"], f["epochs"],
                              f"{100 * float(f['validation_accuracy']):.1f}",
                              f"{100 * int(f['test_correct']) / int(f['test_rows']):.1f}"])
    lines += table(["dataset", "outer fold", "hidden", "lr", "batch", "epochs", "validation %", "test %"],
                   fold_rows)
    return lines + [""]


def timing_section(bench, metadata):
    rows = [r for r in bench if r["experiment"] == "timing"]
    if not rows:
        return []
    get = {(r["dataset"], int(r["batch_size"]), r["device"]): r for r in rows}
    names = [n for n in DATASETS if (n, PRIMARY_BATCH, "cpu") in get]
    lines = ["## Time per fold (ms): CPU vs GPU, batch 128", "",
             f"One fold (fold 0, or the holdout split), hidden {metadata['hidden']}, learning rate "
             f"{metadata['learning_rate']}, {metadata['epochs']} epochs. Median of {metadata['repeats']} fresh "
             "processes per device; both devices use the same rows, seed, batch order and number of updates. "
             "Times include feature encoding and host-device transfers, and exclude reading the CSV.", ""]
    body = []
    for n in names:
        c, g = get[n, PRIMARY_BATCH, "cpu"], get[n, PRIMARY_BATCH, "gpu"]
        body.append([n, f"{int(c['train_rows']):,}", f"{int(c['test_rows']):,}",
                     ms(c["train_ms"]), ms(g["train_ms"]), speedup(c["train_ms"], g["train_ms"]),
                     ms(c["predict_ms"]), ms(g["predict_ms"]), speedup(c["predict_ms"], g["predict_ms"])])
    lines += table(["dataset", "train rows", "test rows", "CPU train", "GPU train", "speedup",
                    "CPU predict", "GPU predict", "speedup"], body)

    swept = [n for n in names if any(d == n and b != PRIMARY_BATCH for d, b, _ in get)]
    if swept:
        lines += ["", "## Batch size", "",
                  "Same rows and epochs; a larger batch means fewer, larger updates.", ""]
        body = []
        for n in swept:
            for b in sorted({b for d, b, _ in get if d == n}):
                c, g = get[n, b, "cpu"], get[n, b, "gpu"]
                body.append([n, b, f"{int(c['updates']):,}", ms(c["train_ms"]), ms(g["train_ms"]),
                             speedup(c["train_ms"], g["train_ms"]), f"{float(g['peak_device_mb']):.2f}"])
        lines += table(["dataset", "batch", "updates", "CPU train", "GPU train", "speedup", "GPU device MB"], body)

    board = any(r["peak_board_mb"] != "" for r in rows)
    lines += ["", "## Peak memory (MB)", "",
              "Host: peak resident memory of the process (includes the loaded table and, for the GPU program, "
              "the CUDA runtime). Device: peak GPU memory allocated by the CUDA program."
              + (" Board: peak used RAM of the whole board while the process ran." if board else ""), ""]
    body = []
    for n in names:
        c, g = get[n, PRIMARY_BATCH, "cpu"], get[n, PRIMARY_BATCH, "gpu"]
        row = [n, f"{float(c['peak_host_mb']):.0f}", f"{float(g['peak_host_mb']):.0f}",
               f"{float(g['peak_device_mb']):.2f}"]
        if board:
            row += [f"{float(c['peak_board_mb']):,.0f}", f"{float(g['peak_board_mb']):,.0f}"]
        body.append(row)
    header = ["dataset", "CPU host", "GPU host", "GPU device"] + (["CPU board", "GPU board"] if board else [])
    return lines + table(header, body) + [""]


def write_summary(out, bench, metadata):
    lines = ["# Benchmark summary", "", machine_line(metadata), ""]
    lines += accuracy_section(bench, out / "raw")
    lines += timing_section(bench, metadata)
    lines += ["Every row of these tables is in `bench.csv`; the per-repeat timings, the sweep curves and the "
              "split hashes are in `raw/`."]
    with staged_file(out / "summary.md") as staged:
        staged.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- figures

def plot_accuracy(plt, bench, path):
    rows = [r for r in bench if r["experiment"] == "accuracy"]
    names = [n for n in DATASETS if any(r["dataset"] == n for r in rows)]
    labels = list(LABELS.values())
    get = {(r["dataset"], r["classifier"]): r for r in rows}
    acc = [[100 * float(get[n, c]["accuracy"]) for c in labels] for n in names]
    gap = [[v - max(row) for v in row] for row in acc]

    fig, ax = plt.subplots(figsize=(10, 7.5))
    im = ax.imshow(gap, cmap="RdYlGn", vmin=-25, vmax=0, aspect="auto")
    for i, row in enumerate(acc):
        best = f"{max(row):.1f}"
        for j, v in enumerate(row):
            text = f"{v:.1f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    fontweight="bold" if text == best else "normal")
    ax.set_xticks(range(len(labels)), [l.replace(" (", "\n(") for l in labels], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)), [f"{n}{'*' if get[n, labels[0]]['split'] == 'holdout' else ''}  "
                                      f"({int(get[n, labels[0]]['records']):,})" for n in names], fontsize=9)
    ax.set_title("Accuracy (%), same saved splits for every classifier (*: holdout split)", pad=12)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("points below the best classifier on the dataset")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_speedup(plt, bench, path, title):
    get = {(r["dataset"], r["device"]): r for r in bench
           if r["experiment"] == "timing" and int(r["batch_size"]) == PRIMARY_BATCH}
    names = [n for n in DATASETS if (n, "cpu") in get]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    width = 0.38
    top = 1
    for k, (phase, color) in enumerate((("train", "tab:blue"), ("predict", "tab:orange"))):
        values = [float(get[n, "cpu"][f"{phase}_ms"]) / float(get[n, "gpu"][f"{phase}_ms"]) for n in names]
        top = max(top, *values)
        xs = [i + (k - 0.5) * width for i in range(len(names))]
        ax.bar(xs, values, width, color=color, label="training" if phase == "train" else "prediction")
        for x, v in zip(xs, values):
            ax.text(x, v * 1.04, f"{v:.2f}" if v < 1 else f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_yscale("log", base=2)
    top = 2 ** math.ceil(math.log2(top * 1.3))
    ticks = [2 ** e for e in range(-2, int(math.log2(top)) + 1)]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_ylim(0.25, top)
    ax.axhline(1, color="black", linewidth=1)
    ax.set_xticks(range(len(names)), [f"{n}\n{int(get[n, 'cpu']['records']):,}" for n in names], fontsize=8)
    ax.set_ylabel("CPU time / GPU time")
    ax.set_title(title)
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_batch_size(plt, bench, path):
    rows = [r for r in bench if r["experiment"] == "timing"]
    swept = [n for n in DATASETS if any(r["dataset"] == n and int(r["batch_size"]) != PRIMARY_BATCH for r in rows)]
    if not swept:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for n, color in zip(swept, ("tab:blue", "tab:red", "tab:green", "tab:purple")):
        for device, style in (("cpu", "--"), ("gpu", "-")):
            pts = sorted((int(r["batch_size"]), float(r["train_ms"])) for r in rows
                         if r["dataset"] == n and r["device"] == device)
            left.plot(*zip(*pts), style, marker="o", color=color, label=f"{n} {device.upper()}")
        pts = sorted((int(r["batch_size"]), float(r["peak_device_mb"])) for r in rows
                     if r["dataset"] == n and r["device"] == "gpu")
        right.plot(*zip(*pts), "-", marker="o", color=color, label=n)
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_xticks([32, 128, 512], ["32", "128", "512"])
        ax.set_xlabel("batch size")
        ax.grid(which="both", alpha=0.3)
        ax.legend(fontsize=8)
    left.set_yscale("log")
    left.set_ylabel("training time per fold (ms)")
    left.set_title("training time (dashed: CPU, solid: GPU)")
    right.set_ylabel("MB")
    right.set_title("peak GPU memory allocated")
    fig.suptitle("Effect of batch size: same rows and epochs, fewer and larger updates")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_tuning(plt, raw, path):
    ranking = read_csv(raw / "selection.csv")
    shared = ranking[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for batch, color in zip(("32", "128", "512"), ("tab:blue", "tab:orange", "tab:green")):
        pts = sorted((int(r["epochs"]), float(r["mean_validation_accuracy"]), float(r["mean_validation_loss"]))
                     for r in ranking if r["hidden"] == shared["hidden"] and r["lr"] == shared["lr"]
                     and r["batch_size"] == batch)
        epochs, acc, loss = zip(*pts)
        left.plot(epochs, [100 * a for a in acc], marker="o", markersize=3, color=color, label=f"batch {batch}")
        right.plot(epochs, loss, marker="o", markersize=3, color=color, label=f"batch {batch}")
    e = int(shared["epochs"])
    left.plot(e, 100 * float(shared["mean_validation_accuracy"]), "k*", markersize=12, label="selected")
    right.plot(e, float(shared["mean_validation_loss"]), "k*", markersize=12, label="selected")
    left.set_ylabel("validation accuracy (%)")
    right.set_ylabel("validation cross-entropy")
    for ax in (left, right):
        ax.set_xlabel("epoch")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Inner validation, hidden {shared['hidden']}, learning rate {shared['lr']}: "
                 f"mean of {', '.join(REPRESENTATIVE)} (each weighted equally)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_plots(out, bench, metadata):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping the figures", file=sys.stderr)
        return
    if any(r["experiment"] == "accuracy" for r in bench):
        plot_accuracy(plt, bench, out / "accuracy.png")
        plot_tuning(plt, out / "raw", out / "tuning.png")
    if any(r["experiment"] == "timing" for r in bench):
        plot_speedup(plt, bench, out / "speedup.png",
                     f"FNN GPU speedup per fold, batch {PRIMARY_BATCH}, {metadata.get('gpu', 'GPU')} "
                     "(datasets ordered by size; above 1 the GPU is faster)")
        plot_batch_size(plt, bench, out / "batch_size.png")


def summarize(out, plots=True):
    out = Path(out)
    metadata = json.loads((out / "raw" / "metadata.json").read_text(encoding="utf-8"))
    bench = build_bench(out / "raw", metadata)
    write_csv(out / "bench.csv", bench)
    write_summary(out, bench, metadata)
    if plots:
        write_plots(out, bench, metadata)
    print(out / "summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("machine_dir", type=Path, help="e.g. results/rtx3060ti")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    summarize(args.machine_dir, plots=not args.no_plots)


if __name__ == "__main__":
    main()
