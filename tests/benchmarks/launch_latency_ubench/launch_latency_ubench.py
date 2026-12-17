#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernel launch-latency microbenchmark comparing numba-cuda vs numba-cuda-mlir.

Usage:
    python launch_latency_ubench.py
    python launch_latency_ubench.py --save before.json
    python launch_latency_ubench.py --compare before.json after.json

A single sample of a launch loop varies by a few percent run to run, which is
the same size as the difference a change to the launch path usually makes. Each
benchmark is therefore sampled REPS times and reported as a median with the
observed spread, and --save writes the samples out so two builds can be
compared with --compare rather than by eye.

Each sample times a short burst rather than a long loop. A loop long enough to
fill the pending-launch queue measures how fast the GPU retires kernels, not
how fast the host submits them, and would report a flat line no matter what
happened to the launch path.
"""

import argparse
import json
import statistics
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

GRID = (1,)
BLOCK = (1,)
WARMUP = 500
# A back-to-back launch loop stops measuring the host once it is long enough:
# past a few thousand iterations the queue stays full and every path converges
# on the rate the GPU retires kernels, which on an H100 is about 1.8 us for an
# empty one. A burst well under that keeps the host the thing being timed. The
# sample count makes up the lost precision.
BURST = 256
REPS = 15

# Scalar and array arguments are marshalled by different paths, and the cost of
# each grows differently with the argument count, so the set covers both alone
# and mixed.
KERNEL_NAMES = [
    "empty",
    "1_array_arg",
    "4_array_args",
    "16_array_args",
    "1_array_1_scalar",
    "16_scalar_args",
    "256_scalar_args",
]


# ---------------------------------------------------------------------------
# Kernel builders
# ---------------------------------------------------------------------------


def _build_empty_kernel(cuda):
    @cuda.jit("void()")
    def kernel():
        pass

    return kernel[GRID, BLOCK], ()


def _build_1_array_arg_kernel(cuda):
    @cuda.jit("void(float32[::1])")
    def kernel(arr):
        pass

    buf = cuda.device_array(1, dtype=np.float32)
    return kernel[GRID, BLOCK], (buf,)


def _build_array_and_scalar_kernel(cuda):
    @cuda.jit("void(float32[::1], float32)")
    def kernel(arr, scalar):
        pass

    buf = cuda.device_array(1, dtype=np.float32)
    return kernel[GRID, BLOCK], (buf, np.float32(1.5))


def _build_multi_scalar_kernel(cuda, n):
    sig = "void(" + ", ".join(["float32"] * n) + ")"
    params = ", ".join(f"a{i}" for i in range(n))
    ns = {}
    exec(f"def kernel({params}):\n    pass\n", ns)  # noqa: S102
    kernel = cuda.jit(sig)(ns["kernel"])
    args = tuple(np.float32(i) for i in range(n))
    return kernel[GRID, BLOCK], args


def _build_multi_array_kernel(cuda, n):
    sig = "void(" + ", ".join(["float32[::1]"] * n) + ")"
    params = ", ".join(f"a{i}" for i in range(n))
    ns = {}
    exec(f"def kernel({params}):\n    pass\n", ns)  # noqa: S102
    kernel = cuda.jit(sig)(ns["kernel"])
    args = tuple(cuda.device_array(1, dtype=np.float32) for _ in range(n))
    return kernel[GRID, BLOCK], args


def setup(cuda):
    kernels = {
        "empty": _build_empty_kernel(cuda),
        "1_array_arg": _build_1_array_arg_kernel(cuda),
        "4_array_args": _build_multi_array_kernel(cuda, 4),
        "16_array_args": _build_multi_array_kernel(cuda, 16),
        "1_array_1_scalar": _build_array_and_scalar_kernel(cuda),
        "16_scalar_args": _build_multi_scalar_kernel(cuda, 16),
        "256_scalar_args": _build_multi_scalar_kernel(cuda, 256),
    }
    for configured_kernel, args in kernels.values():
        configured_kernel(*args)
    cuda.synchronize()
    return kernels


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def measure(cuda, configured_kernel, args):
    for _ in range(WARMUP):
        configured_kernel(*args)
    cuda.synchronize()

    # Drain before timing so the burst starts against an empty queue.
    t0 = time.perf_counter()
    for _ in range(BURST):
        configured_kernel(*args)
    elapsed = time.perf_counter() - t0
    cuda.synchronize()
    return elapsed / BURST * 1e9


def bench(cuda):
    """Return {name: [sample_ns, ...]}, REPS samples per benchmark."""
    kernels = setup(cuda)
    samples = {name: [] for name in KERNEL_NAMES}
    for _ in range(REPS):
        for name in KERNEL_NAMES:
            configured_kernel, args = kernels[name]
            samples[name].append(measure(cuda, configured_kernel, args))
    return samples


def summarize(samples):
    return {
        name: {
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
            "samples": values,
        }
        for name, values in samples.items()
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def report(nc_results, mlir_results):
    sep = "-" * 98
    print(sep)
    print(
        f"{'Benchmark':<24} | {'numba_cuda (ns)':>16} | {'numba_cuda_mlir (ns)':>21} "
        f"| {'Speedup':>9} | {'mlir spread':>11}"
    )
    print(sep)
    for name in KERNEL_NAMES:
        n = nc_results[name]["median"]
        m = mlir_results[name]
        spread = m["max"] - m["min"]
        print(
            f"{'launch_' + name:<24} | {n:>16.1f} | {m['median']:>21.1f} "
            f"| {n / m['median']:>8.2f}x | {spread:>10.1f}"
        )
    print(sep)


def compare(before_path, after_path):
    """Print the change between two saved runs, flagging anything inside the noise."""
    with open(before_path) as f:
        before = json.load(f)["numba_cuda_mlir"]
    with open(after_path) as f:
        after = json.load(f)["numba_cuda_mlir"]

    sep = "-" * 82
    print(sep)
    print(f"{'Benchmark':<24} | {'before (ns)':>12} | {'after (ns)':>12} | {'change':>8} | note")
    print(sep)
    for name in before:
        if name not in after:
            continue
        b, a = before[name], after[name]
        delta = a["median"] - b["median"]
        # A difference smaller than either run's own spread is not a result.
        noise = max(b["max"] - b["min"], a["max"] - a["min"])
        note = "within run-to-run spread" if abs(delta) < noise else ""
        print(
            f"{'launch_' + name:<24} | {b['median']:>12.1f} | {a['median']:>12.1f} "
            f"| {delta / b['median'] * 100:>+7.1f}% | {note}"
        )
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", metavar="PATH", help="write the samples to PATH as JSON")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BEFORE", "AFTER"),
        help="print the change between two saved runs and exit",
    )
    args = parser.parse_args()

    if args.compare:
        compare(*args.compare)
        return

    import numba.cuda as nc_cuda

    from numba_cuda_mlir import cuda as mlir_cuda

    nc_results = summarize(bench(nc_cuda))
    mlir_results = summarize(bench(mlir_cuda))
    report(nc_results, mlir_results)

    if args.save:
        with open(args.save, "w") as f:
            json.dump({"numba_cuda": nc_results, "numba_cuda_mlir": mlir_results}, f, indent=2)
        print(f"saved to {args.save}")


if __name__ == "__main__":
    main()
