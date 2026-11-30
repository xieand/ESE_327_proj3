"""Draw results/overview.png: FNN GPU speedup per dataset on each machine, from their bench.csv files."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from accuracy_compare import DATASETS
from fetch_uci import ROOT
from summarize import PRIMARY_BATCH

COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red")


def load(machine_dir):
    with (machine_dir / "bench.csv").open(newline="", encoding="utf-8") as f:
        return {(r["dataset"], r["device"]): r for r in csv.DictReader(f)
                if r["experiment"] == "timing" and int(r["batch_size"]) == PRIMARY_BATCH}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("machines", nargs="+", type=Path, help="e.g. results/rtx3060ti results/jetson-orin-nano")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "overview.png")
    args = parser.parse_args()
    data = {m.name: load(m) for m in args.machines}
    names = [n for n in DATASETS if all((n, "cpu") in d for d in data.values())]
    records = {n: int(next(iter(data.values()))[n, "cpu"]["records"]) for n in names}

    speedups = {(machine, phase): [float(rows[n, "cpu"][f"{phase}_ms"]) / float(rows[n, "gpu"][f"{phase}_ms"])
                                   for n in names]
                for machine, rows in data.items() for phase in ("train", "predict")}
    top = 2 ** math.ceil(math.log2(max(max(v) for v in speedups.values()) * 1.3))
    ticks = [2 ** e for e in range(-2, int(math.log2(top)) + 1)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(names) + 1.8), sharey=True)
    height = 0.8 / len(data)
    for ax, (phase, title) in zip(axes, (("train", "training"), ("predict", "prediction"))):
        for k, machine in enumerate(data):
            values = speedups[machine, phase]
            ys = [i - (k - (len(data) - 1) / 2) * height for i in range(len(names))]
            ax.barh(ys, values, height, color=COLORS[k % len(COLORS)], label=machine)
            for y, v in zip(ys, values):
                ax.text(v * 1.03, y, f"{v:.2f}×" if v < 1 else f"{v:.1f}×", va="center", fontsize=7)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
        ax.set_xlim(0.25, top)
        ax.axvline(1, color="black", linewidth=1)
        ax.grid(axis="x", alpha=0.3)
        ax.set_title(title)
        ax.set_xlabel("speedup = CPU time / GPU time (log scale, >1 means GPU faster)")
    axes[0].set_yticks(range(len(names)), [f"{n}  ({records[n]:,})" for n in names])
    axes[1].legend(loc="lower right")
    fig.suptitle(f"FNN: CUDA vs sequential C++, one fold, batch {PRIMARY_BATCH}, 5 epochs")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(args.out)


if __name__ == "__main__":
    main()
