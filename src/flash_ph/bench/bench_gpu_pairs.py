"""Measure CUDA pair and interval queries after warm-up on fixed inputs."""
from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import torch

from flash_ph import rips_apparent_pairs, rips_persistence, rips_persistence_pairs


def _measure(query, repeats):
    query()
    torch.cuda.synchronize()
    elapsed, peaks = [], []
    for _ in range(repeats):
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        start = perf_counter()
        output = query()
        torch.cuda.synchronize()
        elapsed.append((perf_counter() - start) * 1000)
        peaks.append(torch.cuda.max_memory_allocated() - baseline)
        del output
    return median(elapsed), max(peaks) / 2**20


def _cases(n):
    points = torch.randn(n, 3, generator=torch.Generator().manual_seed(123))
    yield "line", torch.arange(n, dtype=torch.float32)[:, None], float(n)
    yield "gaussian", points, 20.
    yield "sphere", torch.nn.functional.normalize(points), 1.73


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--intervals-only", action="store_true")
    args = parser.parse_args()
    if args.points < 1 or args.repeats < 1:
        parser.error("points and repeats must be positive")
    if not torch.cuda.is_available():
        parser.error("this benchmark needs an NVIDIA GPU and CUDA-enabled PyTorch")
    print(torch.cuda.get_device_name(), torch.__version__)
    print("case query median_ms peak_extra_MiB")
    for name, cpu, threshold in _cases(args.points):
        x = cpu.cuda()
        queries = [("intervals", lambda: rips_persistence(x, threshold, 2, backend="gpu"))]
        if not args.intervals_only:
            queries.extend([
                ("apparent", lambda: rips_apparent_pairs(x, threshold, 2)),
                ("pairs", lambda: rips_persistence_pairs(x, threshold, 2)),
            ])
        for label, query in queries:
            ms, mib = _measure(query, args.repeats)
            print(name, label, f"{ms:.3f}", f"{mib:.2f}", flush=True)


if __name__ == "__main__":
    main()
