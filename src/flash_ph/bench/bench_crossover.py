"""Compare CPU, hybrid and CUDA H2 diagrams on nested Clifford torus samples."""
from __future__ import annotations

import argparse
import math
from statistics import median
from time import perf_counter

import torch

from flash_ph import rips_persistence
from flash_ph._limits import H2_TILE_ROWS
from flash_ph.bench.parity import check_parity
from flash_ph.rips import rips_filtration


def _cutoff(points, density):
    """Pick a cutoff between adjacent distances. Ties may change the density."""
    if density == 1:
        return math.inf
    distances = torch.pdist(points)
    count = round(len(distances) * density)
    if count == 0:
        return 0.
    if count == len(distances):
        return math.inf
    lo = distances.kthvalue(count).values.item()
    hi = distances.kthvalue(count + 1).values.item()
    return (lo + hi) / 2


def _tile_stats(n, edges, tile_rows=H2_TILE_ROWS):
    """Predict explicit H2 tile sizes independently on the CPU, in edge order."""
    adjacent = [0] * n
    total = start = peak = tiles = 0
    for i, j in edges:
        link = adjacent[i] & adjacent[j]
        root = link & -link
        if link and (link ^ root) & ~adjacent[root.bit_length() - 1]:
            end = total + link.bit_count()
            # A target in [total, end) starts a tile at this link's first row.
            if total + (-total % tile_rows) < end:
                peak = max(peak, total - start)
                start = total
                tiles += 1
            total = end
        adjacent[i] |= 1 << j
        adjacent[j] |= 1 << i
    return total, tiles, max(peak, total - start)


def _counts(points, cutoff, *, tile_stats=False):
    """Count cliques once by increasing vertex ID, outside the timed region."""
    graph = rips_filtration(points, cutoff)
    forward = [0] * len(points)
    edges = list(zip(graph.edge_i.tolist(), graph.edge_j.tolist()))
    for i, j in edges:
        forward[i] |= 1 << j
    triangles = tetrahedra = 0
    for i, j in edges:
        common = forward[i] & forward[j]
        triangles += common.bit_count()
        while common:
            bit = common & -common
            common ^= bit
            tetrahedra += (common & forward[bit.bit_length() - 1]).bit_count()
    counts = len(edges), triangles, tetrahedra
    if tile_stats:
        counts += _tile_stats(len(points), edges)
    return counts


def _measure(x, cutoff, backend, repeats, reference):
    def query():
        return rips_persistence(x, cutoff, max_dim=2, backend=backend)

    warm = query()
    if reference is None:
        reference = warm
    else:
        check_parity(warm, reference, backend)
    del warm
    times, peak = [], 0
    for _ in range(repeats):
        if x.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
        start = perf_counter()
        diagrams = query()
        if x.is_cuda:
            torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
        if x.is_cuda:
            peak = max(peak, torch.cuda.max_memory_allocated() - baseline)
        check_parity(diagrams, reference, backend)
        del diagrams
    return reference, median(times), peak / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, nargs="+", default=[64, 128, 256, 512])
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--density", type=float, default=0.23)
    scale.add_argument("--cutoff", type=float)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--tile-stats", action="store_true",
                        help="Predict explicit CUDA triangle tile sizes on the CPU")
    args = parser.parse_args()
    if min(args.points) < 2 or max(args.points) >= 65536 or args.repeats < 1:
        parser.error("H2 needs 2 to 65,535 points here and at least one repetition")
    if not 0 < args.density <= 1 or (args.cutoff is not None and not (args.cutoff >= 0)):
        parser.error("density must be in (0, 1] and cutoff must be nonnegative")
    if not args.cpu_only and not torch.cuda.is_available():
        parser.error("CUDA required for a comparison. Use --cpu-only for baseline counts.")
    if not args.cpu_only:
        print(torch.cuda.get_device_name(), torch.__version__)
    angles = torch.rand(max(args.points), 2, generator=torch.Generator().manual_seed(args.seed))
    angles *= 2 * torch.pi
    torus = torch.cat([angles.cos(), angles.sin()], 1) / math.sqrt(2)
    extra = " active_triangles tiles max_tile_rows" if args.tile_stats else ""
    print(f"n cutoff density edges triangles tetrahedra{extra} backend median_ms extra_cuda_MiB")
    for n in args.points:
        x = torus[:n]
        cutoff = _cutoff(x, args.density) if args.cutoff is None else args.cutoff
        counts = _counts(x, cutoff, tile_stats=args.tile_stats)
        row = f"{n} {cutoff:.9g} {counts[0] / math.comb(n, 2):.5f} " + " ".join(map(str, counts))
        reference, ms, _ = _measure(x, cutoff, "auto", args.repeats, None)
        print(row, "cpu", f"{ms:.3f}", "-", flush=True)
        if args.cpu_only:
            continue
        cuda = x.cuda()
        for backend in ("auto", "gpu"):
            try:
                _, ms, mib = _measure(cuda, cutoff, backend, args.repeats, reference)
                print(row, backend, f"{ms:.3f}", f"{mib:.2f}", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(row, backend, "OOM", "-", flush=True)
        del cuda


if __name__ == "__main__":
    main()
