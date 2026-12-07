"""
Benchmark worker: runs ONE method ONCE on ONE data size and reports its time per stage.
Started by benchmark.py in a fresh process - you don't run this file yourself.

    python bench_worker.py <method> <target_cells or "all">

Stages: load (h5ad -> table), dataset (CNTools Dataset), fit (the CN method itself).
Memory is measured from outside by benchmark.py; this script only announces which stage is running.
"""

import json
import sys
import time

import numpy as np
import psutil

import cne                       # reuses load_table, read_input, make_identifier
from settings import *

IMAGE_ORDER_SEED = 0             # fixed order in which images are added -> the same subset for every method


def stage(name):
    """Tell benchmark.py which stage starts now (it attributes memory samples to stages)."""
    print(f"BENCH_STAGE {name}", flush=True)


def cpu_seconds():
    """CPU time of this process + its child processes (children: Linux only; on Windows only this process)."""
    me = psutil.Process()
    t = me.cpu_times()
    total = t.user + t.system + getattr(t, "children_user", 0.0) + getattr(t, "children_system", 0.0)
    for child in me.children(recursive=True):          # children that are still alive
        try:
            c = child.cpu_times()
            total += c.user + c.system
        except psutil.Error:
            pass
    return total


def os_peaks_mb():
    """Peak RAM as recorded by the operating system (exact, no sampling), for the whole run.
    worker: this process only.  largest_child: the single largest child process (Linux only)."""
    peaks = {}
    if sys.platform.startswith("linux"):
        import resource
        peaks["worker_peak_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)      # KB -> MB
        children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        peaks["largest_child_peak_mb"] = round(children, 1) if children else None
    elif sys.platform == "win32":
        peaks["worker_peak_mb"] = round(psutil.Process().memory_info().peak_wset / 2**20, 1)
    return peaks


def subsample_images(df, target):
    """Whole images in a fixed random order, added until at least `target` cells (None -> all)."""
    if target is None:
        return df
    sizes = df.groupby(["Sample", "Image"], sort=False).size()
    order = sizes.index[np.random.default_rng(IMAGE_ORDER_SEED).permutation(len(sizes))]
    chosen, n = [], 0
    for key in order:
        chosen.append(key)
        n += sizes[key]
        if n >= target:
            break
    keys = df.set_index(["Sample", "Image"]).index
    return df[keys.isin(chosen)]


def fit(method, ds):
    if method == "spatial_lda":
        from cntools.identification.Spatial_LDA import Spatial_LDA
        np.random.seed(SEED)
        return Spatial_LDA(n_cns=N_CNS, eps=EPS, b=B, n_processes=N_PROCESSES, seed=SEED).fit(ds)
    cne.METHOD = method
    return cne.make_identifier(N_CNS).fit(ds)


def main():
    method, target = sys.argv[1], sys.argv[2]
    target = None if target == "all" else int(target)
    from cntools.datasets import Dataset

    result = {"method": method, "target_cells": target if target else "all"}
    timings = {}

    def timed(name, func):
        stage(name)
        w0, c0 = time.perf_counter(), cpu_seconds()
        out = func()
        timings[f"{name}_wall_s"] = round(time.perf_counter() - w0, 3)
        timings[f"{name}_cpu_s"] = round(cpu_seconds() - c0, 3)
        return out

    def load():
        cne.IMAGES_TO_USE = None                       # the benchmark chooses the images itself
        _, obs, xy = cne.read_input()
        return subsample_images(cne.load_table(obs, xy), target)

    df = timed("load", load)
    result["n_cells"] = len(df)
    result["n_images"] = int(df.groupby(["Sample", "Image"]).ngroups)

    ds = timed("dataset", lambda: Dataset(df, ct_order=None))
    result["rss_before_fit_mb"] = round(psutil.Process().memory_info().rss / 2**20, 1)
    timed("fit", lambda: fit(method, ds))
    stage("done")

    result.update(timings)
    result.update(os_peaks_mb())
    print("BENCH_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
