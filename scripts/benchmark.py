"""Measure matched CPU and CUDA FNN runs on 13 saved evaluation splits."""
import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from accuracy_compare import OUT as ACCURACY
from accuracy_compare import DATASETS, inputs, read_csv
from accuracy_sweep import write_csv
from fetch_uci import staged_file
from make_splits import HOLDOUT
from summarize import summarize

SEED, HIDDEN, LEARNING_RATE, EPOCHS = 327, 128, "0.1", 5
PRIMARY_BATCH = 128
EXTRA_BATCHES = {"letter": (32, 512), "covertype": (32, 512)}
BOARD_INTERVAL_S = 0.02
EXE = ".exe" if os.name == "nt" else ""


def command(args):
    return subprocess.run([str(arg) for arg in args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def probe(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10,
                                encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e), False
    return (result.stdout + result.stderr).strip(), result.returncode == 0


def system_info(build, target, repeats):
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    config = dict(re.findall(r"^(CMAKE_(?:BUILD_TYPE|CUDA_ARCHITECTURES|GENERATOR|(?:CXX|CUDA)_FLAGS(?:_RELEASE)?)):[^=]+=(.*)$", cache, re.M))
    if config.get("CMAKE_BUILD_TYPE") != "Release":
        raise ValueError("use a CMake Release build directory with a single-config generator")
    compilers = {}
    for lang in ("CXX", "CUDA"):
        sources = sorted((build / "CMakeFiles").glob(f"*/CMake{lang}Compiler.cmake"), key=lambda p: p.stat().st_mtime)
        if not sources:
            raise ValueError(f"missing CMake {lang} compiler information")
        info = sources[-1].read_text(encoding="utf-8")
        compilers[lang] = dict(re.findall(rf'set\(CMAKE_{lang}_COMPILER_(ID|VERSION) "([^"]+)"\)', info))

    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    else:
        cpu = platform.processor() or platform.machine()
    info = {"utc": datetime.now(timezone.utc).isoformat(), "target": target,
            "os": platform.platform(), "cpu": cpu, "compilers": compilers, "cmake": config,
            "repeats": repeats, "seed": SEED, "hidden": HIDDEN,
            "learning_rate": float(LEARNING_RATE), "epochs": EPOCHS, "primary_batch_size": PRIMARY_BATCH,
            "cv_test_fold": 0}
    if target == "jetson":
        model_file = Path("/proc/device-tree/model")
        info["board"] = model_file.read_text().rstrip("\x00\n") if model_file.is_file() else ""
        if "orin nano" not in info["board"].lower():
            raise ValueError(f"expected a Jetson Orin Nano, detected {info['board'] or 'no device-tree model'}")
        for name, args in (("jetpack", ("dpkg-query", "-W", "nvidia-jetpack")),
                           ("l4t", ("dpkg-query", "-W", "nvidia-l4t-core")),
                           ("power_mode", ("/usr/sbin/nvpmodel", "-q")),
                           ("clocks", ("/usr/bin/jetson_clocks", "--show"))):
            value, ok = probe(*args)
            if not ok and name in ("power_mode", "clocks"):
                value, ok = probe("sudo", "-n", *args)
            if name == "power_mode" and not ok:
                raise ValueError(f"cannot read the Jetson power mode: {value}")
            info[name] = value if ok else f"unavailable ({value})"
        info["board_ram_sampling"] = {"interval_ms": BOARD_INTERVAL_S * 1000,
                                      "usage": "(/proc/meminfo MemTotal - MemAvailable) / 1024 KiB per MiB"}
    else:
        output, ok = probe("nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader")
        if ok:
            info["nvidia_smi"] = output
    return info


def board_ram_mib():
    text = Path("/proc/meminfo").read_text()
    fields = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d+) kB$", text, re.M))
    return (int(fields["MemTotal"]) - int(fields["MemAvailable"])) / 1024


def measure(argv, monitor_board):
    if not monitor_board:
        return command(argv), None, None, 0

    baseline = board_ram_mib()
    done = threading.Event()

    def sample(process):
        peak, samples = None, 0
        while process.poll() is None:
            used = board_ram_mib()
            peak = used if peak is None else max(peak, used)
            samples += 1
            if done.wait(BOARD_INTERVAL_S):
                break
        return peak, samples

    with subprocess.Popen([str(arg) for arg in argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace") as process, ThreadPoolExecutor(1) as sampler:
        measurement = sampler.submit(sample, process)
        try:
            stdout, stderr = process.communicate()
        finally:
            done.set()
        peak, samples = measurement.result()
    return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr), baseline, peak, samples


def get_result(argv, device, expected, monitor_board):
    process, baseline, peak, samples = measure(argv, monitor_board)
    if process.returncode:
        raise RuntimeError(f"{argv[0].name} returned {process.returncode}: {process.stderr.strip()}")
    if process.stderr.strip():
        print(f"{argv[0].name}: {process.stderr.strip()}", file=sys.stderr, flush=True)
    try:
        report = json.loads(process.stdout)
    except ValueError as e:
        raise RuntimeError(f"{argv[0].name} did not produce JSON: {process.stdout!r}") from e
    for field, value in {**expected, "device": device}.items():
        if report.get(field) != value:
            raise ValueError(f"{argv[0].name}: expected {field}={value!r}, got {report.get(field)!r}")
    for field in ("read_ms", "train_ms", "predict_ms", "peak_host_mb", "peak_device_mb"):
        if not math.isfinite(report[field]) or report[field] < 0:
            raise ValueError(f"{argv[0].name}: invalid {field}={report[field]}")
    report.update(board_baseline_mib=baseline, peak_board_mib=peak, board_samples=samples)
    return report


def write_results(out, info, validation, runs):
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with staged_file(raw / "timing_runs.csv") as staged:
        write_csv(staged, runs)
    for name, body in (("metadata.json", json.dumps(info, indent=2) + "\n"), ("cuda_parity.txt", validation)):
        with staged_file(raw / name) as staged:
            staged.write_text(body, encoding="utf-8")
    summarize(out)


def benchmark(build, target, repeats, names, out):
    info = system_info(build, target, repeats)
    validation = command([build / f"test_fnn_gpu{EXE}", "--verbose"])
    if validation.returncode or not validation.stdout.rstrip().endswith("FNN CUDA parity checks passed"):
        raise RuntimeError(f"native CUDA parity did not pass:\n{validation.stdout}{validation.stderr}")
    manifest = {row["dataset"]: row for row in read_csv(ACCURACY / "splits.csv")}
    runs = []
    for index, name in enumerate(names):
        table, split, ids, entry = inputs(name)
        if any(str(value) != manifest[name][key] for key, value in entry.items()):
            raise ValueError(f"{name}: table or split differs from the accuracy run")
        holdout = name in HOLDOUT
        mode = ["--holdout", HOLDOUT[name]] if holdout else ["--test-fold", "0"]
        test_rows = ids.count("1" if holdout else "0")
        train_rows = entry["records"] - test_rows
        for batch in (PRIMARY_BATCH, *EXTRA_BATCHES.get(name, ())):
            print(f"{name:10s} batch {batch:3d}  ({train_rows:,} train, {test_rows:,} test)", flush=True)
            options = [table, "--load-folds", split, *mode, "--seed", SEED, "--hidden", HIDDEN,
                       "--lr", LEARNING_RATE, "--epochs", EPOCHS, "--batch-size", batch,
                       "--warmup-rows", batch, "--json"]
            expected = {"dataset": name, "records": entry["records"], "split": "holdout" if holdout else "kfold",
                        "split_source": "file", "seed": SEED, "folds": 1,
                        "train_rows": train_rows, "test_rows": test_rows, "warmup_rows": batch,
                        "updates": ((train_rows + batch - 1) // batch) * EPOCHS}
            if not holdout:
                expected["test_fold"] = 0
            group = []
            for repeat in range(1, repeats + 1):
                pair = {}
                devices = ("cpu", "gpu") if (index + repeat) % 2 else ("gpu", "cpu")
                for device in devices:
                    label = {"dataset": name, "batch_size": batch, "repeat": repeat}
                    result = get_result([build / f"fnn_{device}{EXE}", *options], device,
                                        expected, target == "jetson")
                    pair[device] = {**label, **result}
                for key in ("attributes", "classes", "features", "parameters", "options"):
                    if pair["cpu"][key] != pair["gpu"][key]:
                        raise ValueError(f"{name}: CPU and GPU disagree on {key}")
                info["gpu"] = pair["gpu"]["device_name"]
                group.extend(pair[d] for d in ("cpu", "gpu"))
            runs.extend(group)

    # Keep the raw CSV rectangular across CV and holdout rows.
    for run in runs:
        run.setdefault("test_fold", "")
    write_results(out, info, validation.stdout, runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="DATASET", help="default: all 13")
    parser.add_argument("--build-dir", type=Path, required=True, help="native CUDA CMake Release build")
    parser.add_argument("--target", choices=("desktop", "jetson"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    names = args.datasets or DATASETS
    if args.repeats < 1 or len(set(names)) != len(names) or any(name not in DATASETS for name in names):
        parser.error("supply unique benchmark dataset names and a positive repeat count")
    benchmark(args.build_dir.resolve(), args.target, args.repeats, names, args.out)


if __name__ == "__main__":
    main()
