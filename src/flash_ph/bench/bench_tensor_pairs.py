"""Time complete CUDA Rips graph construction with and without INT8 screening.

    python -m flash_ph.bench.bench_tensor_pairs
    python -m flash_ph.bench.bench_tensor_pairs --points gist.npy --cutoff 0.3

Supply a two-dimensional array with the desired preprocessing already applied.
The timings include spatial sorting, edge lengths, filtration sorting and CSR.
"""
from __future__ import annotations

import argparse
import statistics
import time
from unittest.mock import patch

import numpy as np
import torch

from flash_ph import edges
from flash_ph.rips import rips_filtration


def measure(points, cutoff, repeats):
    # Warm up the kernels first. Copy one result to the CPU for the parity check.
    result = tuple(t.cpu() for t in rips_filtration(points, cutoff)[:-1])
    times, peaks = [], []
    for _ in range(repeats):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        graph = rips_filtration(points, cutoff)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        peaks.append(torch.cuda.max_memory_allocated() / 2**30)
        del graph
    return result, statistics.median(times), max(peaks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points")
    parser.add_argument("--cutoff", type=float)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or (args.points and args.cutoff is None):
        parser.error("choose at least one repeat and supply --cutoff with --points")
    if args.points:
        x = torch.as_tensor(np.load(args.points, mmap_mode="c"), device="cuda", dtype=torch.float32)
        cutoff = args.cutoff
    else:
        x = torch.randn(16_384, 512, generator=torch.Generator().manual_seed(0)).cuda() / 512**.5
        cutoff = 1.28 if args.cutoff is None else args.cutoff
    print(torch.cuda.get_device_name(), tuple(x.shape), f"cutoff {cutoff:g}", flush=True)
    with patch.object(edges, "_TENSOR_POINTS", len(x) + 1):
        expected, baseline, peak = measure(x, cutoff, args.repeats)
    print(f"Float32 screen  {baseline:.4f} s  {peak:.2f} GiB", flush=True)
    ordinary, fallback = edges._float_tiles, False

    def track_fallback(*args):
        # Retaining the call arguments would keep sorted clouds alive across trials.
        nonlocal fallback
        fallback = True
        return ordinary(*args)

    with patch.object(edges, "_float_tiles", track_fallback):
        actual, elapsed, peak = measure(x, cutoff, args.repeats)
    label = "Float fallback" if fallback else "INT8 screen"
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    print(f"{label:16}{elapsed:.4f} s  {peak:.2f} GiB")
    print(f"{len(actual[0]):,} edges, identical lengths and CSR, {baseline / elapsed:.2f}x")


if __name__ == "__main__":
    main()
