"""Render the US Letter report from the retained project results."""

import argparse
import csv
import html
import json
import os
from pathlib import Path
import shutil
from string import Template
import subprocess
from tempfile import TemporaryDirectory


REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "results"
DESKTOP = RESULTS / "rtx3060ti"
REPRESENTATIVES = ("tictactoe", "letter", "covertype")
DISPLAY_NAMES = {"tictactoe": "Tic-tac-toe", "krkopt": "KRKOPT", "connect4": "Connect4"}
CLASSIFIERS = ("fnn", "dtree_gain", "nbayes", "knn", "logreg")
PLATFORMS = (
    ("rtx3060ti", "Windows desktop · RTX 3060 Ti"),
    ("jetson-orin-nano", "Jetson Orin Nano"),
)


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def label(dataset):
    return html.escape(DISPLAY_NAMES.get(dataset, dataset.capitalize()))


def cells(values, css_class=""):
    attr = f' class="{css_class}"' if css_class else ""
    return f'<tr{attr}><th scope="row">{values[0]}</th>' + "".join(
        f"<td>{value}</td>" for value in values[1:]
    ) + "</tr>"


def comparison_table(bench):
    accuracy = [item for item in bench if item["experiment"] == "accuracy"]
    datasets = list(dict.fromkeys(item["dataset"] for item in accuracy))
    scores = {(item["dataset"], item["config"]): item for item in accuracy}
    if len(datasets) != 13 or len(scores) != 65:
        raise ValueError("Expected the 13-dataset, five-classifier comparison")
    table = []
    for dataset in datasets:
        results = [scores[dataset, classifier] for classifier in CLASSIFIERS]
        accuracy = [float(item["accuracy"]) for item in results]
        f1 = [float(item["macro_f1"]) for item in results]
        best_accuracy, best_f1 = max(accuracy), max(f1)
        scores_by_classifier = []
        for acc, score in zip(accuracy, f1, strict=True):
            acc_label = f"{100 * acc:.2f}"
            f1_label = f"{score:.3f}"
            if acc == best_accuracy:
                acc_label = f"<strong>{acc_label}</strong>"
            if score == best_f1:
                f1_label = f"<strong>{f1_label}</strong>"
            scores_by_classifier.append(f"{acc_label} / {f1_label}")
        table.append(cells([label(dataset), *scores_by_classifier], "holdout" if dataset == "census" else ""))
    return "\n".join(table)


def tuning_tables(raw):
    ranking = rows(raw / "selection.csv")
    if len(ranking) != 27 * 20:
        raise ValueError("Expected 20 epochs for each of 27 configurations")
    best_rows = []
    for dataset in REPRESENTATIVES:
        accuracy_key, loss_key = f"{dataset}_accuracy", f"{dataset}_loss"
        best = min(ranking, key=lambda item: (
            -float(item[accuracy_key]), float(item[loss_key]), int(item["hidden"]),
            float(item["lr"]), int(item["batch_size"]), int(item["epochs"]),
        ))
        best_rows.append(cells([
            label(dataset), best["hidden"], best["lr"], best["batch_size"], best["epochs"],
            f'{float(best[accuracy_key]):.2%}', f'{float(best[loss_key]):.4f}',
        ]))

    trajectory = {(item["batch_size"], item["epochs"]): item for item in ranking
                  if item["hidden"] == "128" and item["lr"] == "0.1"}
    trajectory_rows = []
    for batch in ("32", "128", "512"):
        values = [batch]
        for epoch in ("1", "5", "10", "20"):
            entry = trajectory[batch, epoch]
            values.append(f'{100 * float(entry["mean_validation_accuracy"]):.2f} / '
                          f'{float(entry["mean_validation_loss"]):.4f}')
        trajectory_rows.append(cells(values))
    winner = ranking[0]
    return {
        "sweep": "\n".join(best_rows),
        "trajectory": "\n".join(trajectory_rows),
        "shared": (f'{winner["hidden"]} hidden units, learning rate {winner["lr"]}, '
                   f'batch size {winner["batch_size"]}, and {winner["epochs"]} epochs'),
        "shared_accuracy": f'{float(winner["mean_validation_accuracy"]):.2%}',
        "shared_loss": f'{float(winner["mean_validation_loss"]):.4f}',
    }


def metric(item, key, digits):
    value = item[key]
    return f"{float(value):,.{digits}f}" if value else "—"


def pair(item, key, digits):
    return f'{metric(item, f"cpu_{key}", digits)} / {metric(item, f"gpu_{key}", digits)}'


def timing_table(primary, board_ram):
    headings = ["Dataset", "Load<br>ms", "Fit<br>ms", "Predict<br>ms", "Speedup<br>fit / predict",
                "Host peak<br>MiB", "GPU alloc.<br>MiB"]
    if board_ram:
        headings.append("Board RAM<br>MiB")
    body = []
    for item in primary:
        values = [label(item["dataset"]), pair(item, "read_ms", 2), pair(item, "train_ms", 2),
                  pair(item, "predict_ms", 2),
                  f'{metric(item, "train_speedup", 2)} / {metric(item, "predict_speedup", 2)}',
                  pair(item, "peak_host_mib", 1), metric(item, "gpu_peak_device_mib", 3)]
        if board_ram:
            values.append(pair(item, "peak_board_mib", 1))
        body.append(cells(values))
    return make_table("Primary CPU and CUDA measurements", headings, body)


def make_table(title, headings, body):
    header = "".join(f'<th scope="col">{value}</th>' for value in headings)
    return (f'<table class="compact timing" aria-label="{title}">'
            f'<thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table>')


def batch_table(records):
    extra = {item["dataset"] for item in records if item["batch_size"] != "128"}
    batch_rows = sorted((item for item in records if item["dataset"] in extra),
                        key=lambda item: (item["dataset"], int(item["batch_size"])))
    if not batch_rows:
        return ""
    body = [cells([
        label(item["dataset"]), item["batch_size"], f'{float(item["updates"]):,.0f}',
        pair(item, "train_ms", 2), metric(item, "train_speedup", 2),
        metric(item, "gpu_peak_device_mib", 3),
    ]) for item in batch_rows]
    headings = ["Dataset", "Batch", "Updates", "Fit ms (CPU / GPU)", "Fit speedup", "GPU alloc. MiB"]
    return '<h3>Batch-size measurements</h3>' + make_table("Measured effects of batch size", headings, body)


def timing_notes(primary, records):
    best = max(primary, key=lambda item: float(item["train_speedup"]))
    smallest = min(primary, key=lambda item: float(item["train_rows"]))
    faster_fit = sum(float(item["train_speedup"]) > 1 for item in primary)
    faster_predict = sum(float(item["predict_speedup"]) > 1 for item in primary)
    notes = (f'CUDA fit was faster on {faster_fit} of {len(primary)} datasets and prediction on '
             f'{faster_predict}. The highest fit speedup was {metric(best, "train_speedup", 2)}× '
             f'on {label(best["dataset"])}. On {label(smallest["dataset"])}, the smallest fit, '
             f'CUDA took {metric(smallest, "gpu_train_ms", 2)} ms and the CPU took '
             f'{metric(smallest, "cpu_train_ms", 2)} ms.')
    batch = {item["batch_size"]: item for item in records if item["dataset"] == "covertype"}
    if {"32", "512"}.issubset(batch):
        low, high = batch["32"], batch["512"]
        notes += (f' On covertype, raising batch size from 32 to 512 changed CUDA fit time from '
                  f'{metric(low, "gpu_train_ms", 2)} to {metric(high, "gpu_train_ms", 2)} ms and '
                  f'explicit allocation from {metric(low, "gpu_peak_device_mib", 3)} to '
                  f'{metric(high, "gpu_peak_device_mib", 3)} MiB.')
    return notes


def platform_details(metadata):
    cmake = metadata["cmake"]
    compilers = metadata["compilers"]
    components = [metadata["os"], metadata["cpu"], metadata["gpu"],
                  f'{compilers["CXX"]["ID"]} {compilers["CXX"]["VERSION"]}',
                  f'CUDA {compilers["CUDA"]["VERSION"]}',
                  f'{cmake["CMAKE_GENERATOR"]} {cmake["CMAKE_BUILD_TYPE"]} '
                  f'(sm_{cmake["CMAKE_CUDA_ARCHITECTURES"]})']
    if "nvidia_smi" in metadata:
        components.insert(3, f'driver {metadata["nvidia_smi"].split(",")[1].strip()}')
    if "board" in metadata:
        components = [metadata["board"], metadata["jetpack"], metadata["l4t"], metadata["power_mode"], *components]
    return html.escape(" · ".join(" ".join(item.split()) for item in components))


def paired_timing(bench):
    """Join the CPU and GPU rows of each timing scenario into one record."""
    pairs = {}
    for item in bench:
        if item["experiment"] != "timing":
            continue
        record = pairs.setdefault((item["dataset"], item["batch_size"]), {
            "dataset": item["dataset"], "batch_size": item["batch_size"],
            "updates": item["updates"], "train_rows": item["train_rows"]})
        device = item["device"]
        for key in ("read_ms", "train_ms", "predict_ms"):
            record[f"{device}_{key}"] = item[key]
        record[f"{device}_peak_host_mib"] = item["peak_host_mb"]
        record[f"{device}_peak_board_mib"] = item["peak_board_mb"]
        if device == "gpu":
            record["gpu_peak_device_mib"] = item["peak_device_mb"]
    for record in pairs.values():
        for phase in ("train", "predict"):
            record[f"{phase}_speedup"] = str(float(record[f"cpu_{phase}_ms"]) / float(record[f"gpu_{phase}_ms"]))
    return list(pairs.values())


def timing_sections(datasets):
    expected = {(dataset, "128") for dataset in datasets}
    expected.update((dataset, batch) for dataset in ("letter", "covertype") for batch in ("32", "512"))
    sections = []
    for slug, title in PLATFORMS:
        path = RESULTS / slug / "bench.csv"
        if not path.is_file():
            continue
        records = paired_timing(rows(path))
        indexed = {(item["dataset"], item["batch_size"]): item for item in records}
        if indexed.keys() != expected or len(records) != len(expected):
            raise ValueError(f"Expected all 17 timing scenarios in {path}")
        primary = [indexed[dataset, "128"] for dataset in datasets]
        metadata = json.loads((path.parent / "raw" / "metadata.json").read_text(encoding="utf-8"))
        board_ram = metadata["target"] == "jetson"
        if board_ram and any(not item[key] for item in records for key in ("cpu_peak_board_mib", "gpu_peak_board_mib")):
            raise ValueError(f"Missing Jetson board RAM measurements in {path}")
        page = 5 + len(sections)
        sections.append(f'''<section class="sheet">
          <p class="label">CPU and CUDA timing</p>
          <h2>{title}</h2>
          <p class="fine">{platform_details(metadata)}</p>
          <p class="fine">Width {metadata["hidden"]}, learning rate {metadata["learning_rate"]},
             {metadata["epochs"]} epochs, primary batch 128. Paired entries show CPU / CUDA.
             Times are medians and memory figures are maxima from {metadata["repeats"]} repetitions.</p>
          {timing_table(primary, board_ram)}
          {batch_table(records)}
          <p>{timing_notes(primary, records)}</p>
          <p class="source">Evidence in <code>results/{slug}/</code>.
             <a href="../results/{slug}/summary.md">Benchmark summary</a> ·
             <a href="../results/{slug}/bench.csv">bench.csv</a> ·
             <a href="../results/{slug}/raw/timing_runs.csv">Raw runs</a> ·
             <a href="../results/{slug}/raw/metadata.json">Platform and run metadata</a></p>
          <footer><span>ESE 327 · Project 3</span><span>{page}</span></footer>
        </section>''')
    return "\n".join(sections), 5 + len(sections)


def find_browser():
    for name in ("chrome", "chromium", "chromium-browser", "msedge"):
        executable = shutil.which(name)
        if executable:
            return executable
    candidates = (
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    )
    return next((str(path) for path in candidates if path.is_file()), None)


def print_pdf(browser, source, output):
    with TemporaryDirectory(prefix="ese327-report-") as profile:
        subprocess.run([
            browser, "--headless", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}",
            "--no-pdf-header-footer", f"--print-to-pdf={output}", source.as_uri(),
        ], check=True, timeout=60)
    with output.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError(f"Expected a PDF at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true", help="write HTML without invoking a browser")
    parser.add_argument("--browser", help="path to Chrome, Chromium, or Edge")
    args = parser.parse_args()
    browser = args.browser or find_browser()
    if not args.html_only and not browser:
        parser.error("Install Chrome, Chromium, or Edge, supply --browser, or use --html-only")

    bench = rows(DESKTOP / "bench.csv")
    datasets = list(dict.fromkeys(item["dataset"] for item in bench if item["experiment"] == "accuracy"))
    timing, last_page = timing_sections(datasets)
    jetson_status = ""
    if not (RESULTS / "jetson-orin-nano/bench.csv").is_file():
        jetson_status = ('<p class="aside"><strong>Jetson measurements pending.</strong> '
                         'Confirm the board model, JetPack, CUDA, compiler flags and power mode before '
                         'running native parity and collecting the timing and RAM measurements.</p>')
    template = Template((REPORT / "report.template.html").read_text(encoding="utf-8"))
    output = REPORT / "ese327-project3.html"
    output.write_text(template.substitute(
        **tuning_tables(DESKTOP / "raw"), accuracy=comparison_table(bench),
        timing=timing, jetson_status=jetson_status, last_page=last_page,
    ), encoding="utf-8", newline="\n")
    print(output)
    if not args.html_only:
        pdf = output.with_suffix(".pdf")
        print_pdf(browser, output, pdf)
        print(pdf)


if __name__ == "__main__":
    main()
