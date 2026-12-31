"""Vietoris-Rips filtration in the order of the input points.

Edges come from Triton tiles on CUDA (``edges.py``) or an upper-triangle scan on CPU.
They are sorted by length, then colex, and stored with a per-vertex adjacency.
Automatic diagrams on CUDA use the lists in ``graph.py`` instead.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor


def _validate_cutoff(value: float, name: str = "max_edge_length") -> float:
    # NumPy scalars would otherwise square and compare in their own precision.
    value = float(value)
    # Positive infinity requests all finite edges. NaN selects none silently.
    if not value >= 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _as_points(points) -> Tensor:
    """Convert and check coordinates at the precision used by the kernels."""
    from_numpy = isinstance(points, np.ndarray)
    if from_numpy:
        if points.dtype.kind not in "biuf":
            raise ValueError("points must have real coordinates")
        # PyTorch cannot share reversed arrays, and some types not at all.
        with np.errstate(over="ignore"):
            points = torch.from_numpy(np.array(points, dtype=np.float32, order="C"))
    if not isinstance(points, Tensor):
        raise TypeError("points must be a NumPy array or PyTorch tensor")
    if points.ndim != 2 or points.shape[1] == 0:
        raise ValueError(f"points must have shape (n, d) with d >= 1, got {tuple(points.shape)}")
    if points.is_complex():
        raise ValueError("points must have real coordinates")
    points = points.float()
    if not torch.isfinite(points).all():
        raise ValueError("points must have finite float32 coordinates")
    return points.cuda() if from_numpy and torch.cuda.is_available() else points


# Points that estimate the number of close pairs in each projection of a CPU scan.
_SCAN_SAMPLE = 2048


class RipsFiltration(NamedTuple):
    """Result of Rips filtration construction.

    All edge arrays are sorted by filtration order (length, then colex).
    """
    edge_i: Tensor        # (E,) int32 — source vertices (i < j)
    edge_j: Tensor        # (E,) int32 — target vertices (i < j)
    edge_dist: Tensor     # (E,) float32 — edge lengths, rounded once from float64
    vert_adj_ptr: Tensor  # (n+1,) int32 — CSR row pointers
    vert_adj_idx: Tensor  # (2E,) int32 — neighbor vertex indices
    vert_adj_rank: Tensor # (2E,) int32 — edge_rank per adjacency entry
    n: int                # number of original points


def _edge_vertices(filt: RipsFiltration, ranks: Tensor) -> Tensor:
    ranks = ranks.long()
    return torch.stack((filt.edge_i[ranks], filt.edge_j[ranks]), dim=1)


def _filtration_order(dist: Tensor, edge_i: Tensor, edge_j: Tensor) -> Tensor:
    """Permutation that sorts edges by length, then by colex index."""
    dist, order = dist.sort(stable=True)
    starts = torch.ones_like(dist, dtype=torch.bool)
    torch.ne(dist[1:], dist[:-1], out=starts[1:])
    # Only edges that share their length need the second key.
    tied = ~starts
    tied[:-1] |= ~starts[1:]
    at = tied.nonzero()[:, 0]
    if len(at):
        run = starts.cumsum(0)[at]
        edge = order[at]
        j = edge_j[edge].long()
        by = (j * (j - 1) // 2 + edge_i[edge]).argsort()
        by = by[run[by].argsort(stable=True)]
        order[at] = edge[by]
    return order


def _build_vertex_csr(edge_i: Tensor, edge_j: Tensor, n: int) -> tuple[Tensor, Tensor, Tensor]:
    """Per-vertex adjacency (row pointers, neighbors, edge ranks) of sorted edges.

    Within each row, entries are sorted by neighbor vertex index.
    """
    ends = torch.stack((edge_i, edge_j), dim=1).flatten()
    # Shorter keys take fewer passes. The offset keeps their order.
    key = (ends - 32768).short() if n <= 1 << 16 else ends
    # Entries 2e and 2e + 1 are the ends of edge e. Swapping the ends of a list
    # sorted by vertex gives one sorted by neighbor.
    order = key.argsort(stable=True) ^ 1
    order = order[key[order].argsort(stable=True)]
    ptr = torch.zeros(n + 1, dtype=torch.int32, device=ends.device)
    ptr[1:] = ends.bincount(minlength=n).cumsum(0)
    return ptr, ends[order ^ 1], (order >> 1).int()


def sorted_edges(
    points: Tensor, max_edge_length: float, *, max_edges: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Edges (i, j, length) with i < j in filtration order."""
    if points.is_cuda:
        from flash_ph.edges import edge_list

        with torch.cuda.device(points.device):
            i, j, dist = edge_list(points.float(), max_edge_length, max_edges)
    else:
        i, j, dist = _cpu_edge_enumerate(
            points.float(), len(points), max_edge_length, max_edges=max_edges)
        # Finite float32 points can be farther apart than float32 can express.
        if max_edge_length > torch.finfo(torch.float32).max and dist.isinf().any():
            raise OverflowError("Rips edge lengths exceed float32")
    order = _filtration_order(dist, i, j)
    return i[order], j[order], dist[order]


@torch.no_grad()
def rips_filtration(
    points: Tensor,
    max_edge_length: float,
    *, max_edges: int | None = None,
) -> RipsFiltration:
    """Construct a Vietoris-Rips filtration on the device of the points.

    Lengths are computed and compared with the cutoff in float64, then rounded
    to float32. The CPU and CUDA give the same result.

    Parameters
    ----------
    points : (n, d) Tensor
        Point cloud coordinates (any d >= 1).
    max_edge_length : float
        Maximum edge length (strict < inequality). Must keep graph sparse.
    max_edges : int, optional
        Edge budget for callers with a bounded simplex count.

    Returns
    -------
    RipsFiltration
        Named tuple with sorted edges and per-vertex CSR adjacency.
    """
    max_edge_length = _validate_cutoff(max_edge_length)
    n = len(points)
    i, j, dist = sorted_edges(points, max_edge_length, max_edges=max_edges)
    return RipsFiltration(i, j, dist, *_build_vertex_csr(i, j, n), n)


def _scan_order(x: np.ndarray, cutoff: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Order points along a projection in which few pairs are close.

    Returns the order, the sorted projection and a window. Pairs that are farther
    apart than the window in the projection are not below the cutoff.

    The widest axis is the default. Points on its normal planes, such as two sides
    of a square, all share one value. Sample up to five axes and both diagonals
    of the widest two. Their estimated pair counts affect the cost only.
    """
    n, d = x.shape
    span = np.ptp(x, axis=0)
    first = int(span.argmax())
    key, window = x[:, first], cutoff
    if d > 1:
        span[first] = -1.0
        second = int(span.argmax())
        a, b = key, x[:, second]
        # The difference of a sum of two coordinates is at most sqrt(2) times the
        # distance. Twice the cutoff leaves room for relative rounding errors, and
        # the last term for those of sums at large offsets.
        scale = float(np.abs(a).max() + np.abs(b).max())
        diagonal = 2 * cutoff + 4 * np.finfo(np.float64).eps * scale
        sample = slice(None)
        if n > _SCAN_SAMPLE:
            sample = np.random.default_rng(0).integers(n, size=_SCAN_SAMPLE)
        u, v = a[sample], b[sample]

        def close_pairs(values, width):
            values = np.sort(values)
            ends = np.searchsorted(values, values + width, side="right")
            return int(ends.sum()) - len(values) * (len(values) + 1) // 2

        axes = [first, second]
        counts = [close_pairs(u, cutoff), close_pairs(v, cutoff)]
        plus, minus = close_pairs(u + v, diagonal), close_pairs(u - v, diagonal)
        # Parallel lines can be constant on both widest axes. Try up to three
        # more axes only if the original four projections are still crowded.
        if min(plus, minus, *counts) >= 64:
            span[second] = -1.0
            for _ in range(min(3, d - 2)):
                axis = int(span.argmax())
                if span[axis] <= cutoff:
                    break
                axes.append(axis)
                counts.append(close_pairs(x[sample, axis], cutoff))
                span[axis] = -1.0

        best = int(np.argmin(counts))
        if counts[0] >= 64 and 4 * min(counts[best], plus, minus) < counts[0]:
            if counts[best] <= min(plus, minus):
                key = x[:, axes[best]]
            else:
                key = a + b if plus <= minus else a - b
                window = diagonal
    index = key.argsort(kind="stable").astype(np.int32)
    return index, key[index], window


def _cpu_edge_enumerate(
    pts: Tensor, n: int, max_edge_length: float, *, max_edges: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Scan the upper triangle, pruning by one projection for short cutoffs."""
    if n < 2 or max_edge_length == 0:
        empty = pts.new_empty(0, dtype=torch.int32)
        return empty, empty.clone(), pts.new_empty(0)
    if max_edges is not None and max_edges < 0:
        raise ValueError("max_edges must be non-negative")
    pairs = n * (n - 1) // 2
    limit = pairs if max_edges is None else min(pairs, int(max_edges))

    def check(edges):
        if edges > limit:
            raise MemoryError("Rips graph exceeds max_simplices")
        if 2 * edges > torch.iinfo(torch.int32).max:
            raise OverflowError("Rips graph has too many edges for int32 offsets")

    if max_edge_length == float("inf"):
        check(pairs)
    x = pts.detach().double().contiguous().numpy()
    if n < 256:
        # Avoid compiling another kernel for a small, one-off query.
        i, j = np.triu_indices(n, 1)
        squared = np.zeros(len(i))
        for coord in x.T:
            squared += np.square(coord[i] - coord[j])
        length = np.sqrt(squared)
        keep = length < max_edge_length
        check(np.count_nonzero(keep))
        return (torch.from_numpy(i[keep].astype(np.int32)),
                torch.from_numpy(j[keep].astype(np.int32)),
                torch.from_numpy(length[keep]).float())

    from flash_ph._numba_utils import _distance_batch

    # When the cutoff spans most of the cloud, keep the sequential access
    # pattern. A projection is useful for short cutoffs.
    index, key, window = None, np.empty(0), max_edge_length
    if 4 * max_edge_length < np.ptp(x, axis=0).max():
        index, key, window = _scan_order(x, max_edge_length)
        x = x[index]

    # Stop at the edge budget, even for a dense input. Scratch is bounded
    # independently of the number of potential pairs.
    capacity = min(1 << 18, pairs, limit + 1)
    i, j, count = 0, 1, 0
    parts = []
    while i < n - 1:
        u, v = np.empty((2, capacity), np.int32)
        dist = np.empty(capacity, np.float32)
        used, i, j = _distance_batch(
            x, key, window, max_edge_length, i, j, u, v, dist)
        count += used
        check(count)
        if used:
            parts.append((u[:used], v[:used], dist[:used]))
        capacity = min(capacity, limit + 1 - count)
    if not parts:
        empty = pts.new_empty(0, dtype=torch.int32)
        return empty, empty.clone(), pts.new_empty(0)
    u, v, dist = (np.concatenate(col) for col in zip(*parts))
    del parts
    if index is not None:
        a, b = index[u], index[v]
        u, v = np.minimum(a, b), np.maximum(a, b)
        del a, b
        order = np.lexsort((v, u))
        u, v, dist = u[order], v[order], dist[order]
    return torch.from_numpy(u), torch.from_numpy(v), torch.from_numpy(dist)
