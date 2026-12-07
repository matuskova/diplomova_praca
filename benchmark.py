"""
Runtime and memory benchmark of the CN methods at several data sizes.

Runs bench_worker.py once per (method, size, repeat), each time in a fresh process, and measures:
  - wall-clock and CPU time per stage (load, dataset, fit)      -> reported by the worker
  - peak memory (RAM) per stage, worker + all its child processes -> sampled here every SAMPLE_EVERY_S

Results are appended to a CSV after every run. If the benchmark stops (crash, logout, timeout), just start it
again: runs already in the CSV are skipped.

nohup python benchmark.py > benchmark.out 2>&1 &
"""

import json
import os
import subprocess
import sys
import threading
import time

import matplotlib.pyplot as plt
import pandas as pd
import psutil

from settings import *

METHODS = ["cc", "kmeans_weighted", "cne", "spatial_lda"]
SIZES = [10_000, 50_000, 100_000, 250_000, None]      # target number of cells; None -> all cells
REPEATS_SMALL = 3                                       # repeats for every size except the full data
REPEATS_FULL = 1                                        # repeats on all cells
SKIP = []                                               # e.g. [("spatial_lda", None)] to skip a slow combination

THREADS = 4                       # threads for NumPy/BLAS/OpenMP in every run (keep equal to N_PROCESSES)
SAMPLE_EVERY_S = 0.2              # how often memory is sampled
TIMEOUT_H = 12                    # a run taking longer than this is stopped and recorded as "timeout"

LABELS = {"cc": "k-means (standard)", "kmeans_weighted": "k-means (dist.-weighted)",
          "cne": "CNE", "spatial_lda": "Spatial-LDA"}
OUT = COMPARISON_OUT_DIR / "benchmark"
RESULTS_CSV = OUT / f"benchmark_results_n_cns={N_CNS}.csv"
WORKER = Path(__file__).with_name("bench_worker.py")
COLUMNS = ["method", "target_cells", "repeat", "status", "n_cells", "n_images",
           "load_wall_s", "load_cpu_s", "dataset_wall_s", "dataset_cpu_s", "fit_wall_s", "fit_cpu_s",
           "load_peak_mb", "dataset_peak_mb", "fit_peak_mb", "rss_before_fit_mb", "overall_peak_mb",
           "worker_peak_mb", "largest_child_peak_mb", "total_wall_s"]


def total_rss(proc):
    """RAM in use by the process and all its children, in bytes."""
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.Error:
        return 0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


def run_once(method, size, repeat):
    """One fresh worker process; returns a dict with the measurements."""
    size_arg = "all" if size is None else str(size)
    log_path = OUT / "logs" / f"{method}_{size_arg}_rep{repeat}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[var] = str(THREADS)

    popen = subprocess.Popen([sys.executable, str(WORKER), method, size_arg], cwd=WORKER.parent, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    proc = psutil.Process(popen.pid)
    state = {"stage": "start", "result": None}
    peaks = {}

    def read_output():                       # runs in a thread: logs the worker's output, follows its stages
        with open(log_path, "w", encoding="utf-8") as log:
            for line in popen.stdout:
                log.write(line)
                if line.startswith("BENCH_STAGE "):
                    state["stage"] = line.split()[1]
                elif line.startswith("BENCH_RESULT "):
                    state["result"] = json.loads(line[len("BENCH_RESULT "):])

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()

    t0 = time.perf_counter()
    status = "ok"
    while popen.poll() is None:
        rss = total_rss(proc)
        peaks[state["stage"]] = max(peaks.get(state["stage"], 0), rss)
        if time.perf_counter() - t0 > TIMEOUT_H * 3600:
            for p in [proc] + proc.children(recursive=True):
                try:
                    p.kill()
                except psutil.Error:
                    pass
            status = "timeout"
            break
        time.sleep(SAMPLE_EVERY_S)
    popen.wait()
    reader.join(timeout=10)
    total_wall = time.perf_counter() - t0

    if status == "ok" and (popen.returncode != 0 or state["result"] is None):
        status = f"error (exit code {popen.returncode}, see {log_path.name})"

    row = {"method": method, "target_cells": "all" if size is None else size, "repeat": repeat,
           "status": status, "total_wall_s": round(total_wall, 3)}
    row.update(state["result"] or {})
    row.update({f"{s}_peak_mb": round(v / 2**20, 1) for s, v in peaks.items() if s in ("load", "dataset", "fit")})
    row["overall_peak_mb"] = round(max(peaks.values(), default=0) / 2**20, 1)
    return row


def planned_runs():
    """All (method, size, repeat), with the methods alternating so that server load affects them equally."""
    runs = []
    for size in SIZES:
        for repeat in range(1, (REPEATS_FULL if size is None else REPEATS_SMALL) + 1):
            for method in METHODS:
                if (method, size) not in SKIP:
                    runs.append((method, size, repeat))
    return runs


def already_done():
    if not RESULTS_CSV.exists():
        return set()
    done = pd.read_csv(RESULTS_CSV, dtype={"target_cells": str})
    done = done[done["status"].isin(["ok", "timeout"])]            # failed runs are tried again
    return {(r.method, r.target_cells, int(r.repeat)) for r in done.itertuples()}


def plot(results):
    """Fit time and fit peak memory against the number of cells (median over repeats, log-log axes)."""
    ok = results[results["status"] == "ok"].copy()
    if ok.empty:
        return
    # peak memory of the run: the sampled sum over all processes (needed for Spatial-LDA's workers), or the
    # exact OS-recorded peak of the worker process (catches short peaks the sampling misses) - whichever is larger
    ok["peak_mb"] = ok[["overall_peak_mb", "worker_peak_mb"]].max(axis=1)
    summary = ok.groupby(["method", "target_cells"]).agg(
        n_cells=("n_cells", "median"), fit_wall_s=("fit_wall_s", "median"),
        fit_cpu_s=("fit_cpu_s", "median"), peak_mb=("peak_mb", "median"),
        repeats=("repeat", "count")).reset_index()
    summary.round(3).to_csv(OUT / f"benchmark_summary_n_cns={N_CNS}.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for column, ax, label in [("fit_wall_s", axes[0], "fit time, wall-clock [s]"),
                              ("fit_cpu_s", axes[1], "fit time, CPU [s]"),
                              ("peak_mb", axes[2], "peak memory [MB]")]:
        for method in METHODS:
            d = summary[summary["method"] == method].sort_values("n_cells")
            if len(d):
                ax.plot(d["n_cells"], d[column], marker="o", label=LABELS[method])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("number of cells")
        ax.set_ylabel(label)
        ax.grid(True, which="both", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Runtime and memory of CN methods (K = {N_CNS}, {THREADS} threads)")
    fig.tight_layout()
    path = OUT / f"plot_benchmark_n_cns={N_CNS}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    done = already_done()
    runs = [r for r in planned_runs() if (r[0], "all" if r[1] is None else str(r[1]), r[2]) not in done]
    print(f"{len(runs)} runs to do ({len(done)} already in {RESULTS_CSV.name})")
    print(f"machine: {psutil.cpu_count(logical=False)} cores ({psutil.cpu_count()} logical), "
          f"{psutil.virtual_memory().total / 2**30:.0f} GB RAM, current CPU load {psutil.cpu_percent(1):.0f} %")

    for i, (method, size, repeat) in enumerate(runs, 1):
        label = "all" if size is None else f"{size:,}"
        print(f"[{i}/{len(runs)}] {method}, {label} cells, repeat {repeat} ...", end=" ", flush=True)
        row = run_once(method, size, repeat)
        print(f"{row['status']}, fit {row.get('fit_wall_s', '-')} s, peak {row['overall_peak_mb']} MB")
        pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(RESULTS_CSV, mode="a", header=not RESULTS_CSV.exists(), index=False)

    if RESULTS_CSV.exists():
        plot(pd.read_csv(RESULTS_CSV, dtype={"target_cells": str}))


if __name__ == "__main__":
    main()
