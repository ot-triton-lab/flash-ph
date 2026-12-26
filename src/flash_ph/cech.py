"""Exact Čech persistent homology (H0 + H1) on CUDA.

The value of a simplex is the radius of its minimum enclosing ball. Edges with
a point inside their ball and obtuse triangles are removed by a discrete gradient
(Bjerkevik, Giunti, Schenfisch and Scolamiero 2026). A triangle is also dropped
if three triangles of smaller value through a fourth point have the same boundary.
CUDA applies these tests to all simplices. The small boundary matrix that remains
is reduced on the CPU by the reducer shared with Rips H1.

Internally all values are squared ball diameters in float64.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
from torch import Tensor

from flash_ph.boruvka import spanning_forest
from flash_ph.persistence import _sort_diagram
from flash_ph.rips import _as_points

# Relative margin of "clearly" inside or obtuse. A simplex within it is kept,
# which is always exact and only costs time.
_MARGIN = 1e-10

# Larger clouds avoid the distance matrix. A finite radius makes that cheap.
_DENSE_POINTS = 5000
_DENSE_POINTS_WITH_RADIUS = 2000


def _squared_distances(points: Tensor) -> Tensor:
    D = points.new_zeros((len(points),) * 2, dtype=torch.float64)
    for x in points.double().unbind(1):
        delta = x[:, None] - x[None, :]
        D.addcmul_(delta, delta)
    return D


def _ball_values(longest: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Squared ball diameters of non-obtuse triangles from squared sides.

    This form does not cancel for thin triangles. The clamp keeps every triangle
    at or above its longest edge, also for right angles and repeated points.
    """
    low, high = torch.minimum(a, b), torch.maximum(a, b)
    t = (high - longest) + low
    value = 2 * low * high * longest / (2 * low * high - t * t / 2)
    value = torch.where(t > 0, value, longest)
    return torch.maximum(longest, value.nan_to_num(0.0))


def _odd(entries: Tensor) -> Tensor:
    """Cancel equal entries in pairs."""
    entries, count = entries.unique(return_counts=True)
    return entries[count % 2 == 1]


def _bands(D: Tensor, value: Tensor):
    """Yield (edge positions, float32 matrix) such that the kernels resolve each edge.

    ``value`` are ascending positive edge values. Almost always one matrix serves all edges.
    Only edges about 1e24 times shorter than the longest one need another scale.
    Entries far beyond the band saturate. No test on its edges depends on them.
    """
    from flash_ph.kernels.cech import FAR, FLOOR, PEAK

    end = len(value)
    while end:
        top = float(value[end - 1])
        start = int(torch.searchsorted(value, top * (2 * FLOOR / PEAK), right=True))
        matrix = (D / max(top, torch.finfo(torch.float64).tiny) * PEAK).clamp_max(FAR)
        yield slice(start, end), matrix.float()
        end = start


def _critical_simplices(D: Tensor, cutoff: float):
    """Sorted pairs, their gradient, and needed triangles below ``cutoff``.

    Returns edge endpoints and values in filtration order, the inner point per
    edge (-1 if critical), the edge rank matrix, and per triangle its three edge
    ranks and its value, in filtration order.
    """
    from flash_ph.kernels.cech import needed_triangles, pair_witnesses, triangle_candidates

    n, device = len(D), D.device
    i, j = torch.triu_indices(n, n, 1, dtype=torch.int32, device=device)
    value = D[i, j]
    keep = value < cutoff
    value, order = value[keep].sort(stable=True)
    i, j = i[keep][order], j[keep][order]
    E = value.numel()
    _check_capacity(E)
    # Pairs at or above the cutoff rank after all others.
    rank = torch.full((n, n), E, dtype=torch.int32, device=device)
    rank[i, j] = rank[j, i] = torch.arange(E, dtype=torch.int32, device=device)

    inner = torch.empty(E, dtype=torch.int32, device=device)
    edges, thirds = [inner[:0].long()], [inner[:0]]
    for band, single in _bands(D, value):
        code = pair_witnesses(single)[i[band], j[band]]
        longest = code >= -1
        inner[band] = torch.where(longest, code, -2 - code)
        edge = longest.nonzero()[:, 0] + band.start
        # Programs that run together then read the same matrix rows.
        edge = edge[(i[edge].long() * n + j[edge]).argsort()]
        position, r = triangle_candidates(single, i[edge], j[edge])
        edge = edge[position]
        keep = needed_triangles(single, i[edge], j[edge], r)
        edges.append(edge[keep])
        thirds.append(r[keep])
        del single
    edge, r = torch.cat(edges), torch.cat(thirds)
    # Float64 confirms every inner point and searches those that are not clear.
    m = inner.clamp_min(0)
    clear = (inner >= 0) & (D[i, m] + D[j, m] < value * (1 - _MARGIN))
    for part in (~clear).nonzero()[:, 0].split(max(1, (1 << 25) // n)):
        low, at = (D[i[part]] + D[j[part]]).min(1)
        inner[part] = torch.where(low < value[part] * (1 - _MARGIN), at, -1).int()
    # Ranks break ties, so each triangle comes from exactly one longest edge.
    sides = torch.stack((edge, rank[i[edge], r], rank[j[edge], r]))
    keep = (sides[1] < edge) & (sides[2] < edge)
    sides = sides[:, keep]
    keep = value[sides[1]] + value[sides[2]] >= value[sides[0]] * (1 - _MARGIN)
    sides = sides[:, keep]
    ball = _ball_values(*value[sides])
    keep = ball < cutoff
    ball, order = ball[keep].sort(stable=True)
    return i, j, value, inner, rank, sides[:, keep][:, order], ball


def _critical_boundary(i, j, inner, rank, sides):
    """Boundary of critical triangles as sorted keys ``triangle * E + edge``.

    The gradient replaces an edge pq by pm and mq, where m is inside its ball.
    Both are shorter, so repeating this ends at critical edges only.
    """
    E = i.numel()
    m = inner.clamp_min(0)
    first, second = rank[i, m].long(), rank[j, m].long()
    triangle = torch.arange(sides.shape[1], device=i.device) * E
    active = (triangle + sides).flatten()
    done = [active[:0]]
    while active.numel():
        edge = active % E
        moves = inner[edge] >= 0
        done.append(active[~moves])
        base, edge = (active - edge)[moves], edge[moves]
        active = _odd(torch.cat((base + first[edge], base + second[edge])))
    return _odd(torch.cat(done))


def _check_capacity(edges: int, triangles: int = 0) -> None:
    """Edge and triangle ranks are int32, their products int64."""
    if max(edges, triangles) >= 1 << 31 or edges * triangles >= 1 << 63:
        raise OverflowError(
            f"Čech complex too large: {edges} edges and {triangles} triangles remain")


def _h1_bars(births, values, boundary, E, ball):
    """Pair ``births`` (edge ranks, ascending) by cohomology over Z/2."""
    from flash_ph._bit_tree import reduce_columns

    B, T, device = births.numel(), ball.numel(), births.device
    column = torch.full((E,), -1, dtype=torch.long, device=device)
    column[births] = torch.arange(B, device=device)
    # Forest edges are paired in H0, so their rows can be dropped.
    index = column[boundary % E]
    keep = index >= 0
    entries = (index[keep] * T + (boundary // E)[keep]).sort().values
    index, rows = entries // max(T, 1), entries % max(T, 1)
    offsets = torch.searchsorted(entries, torch.arange(B + 1, device=device) * T)

    # Apparent pairs: the earliest coface of an edge has it as latest face.
    latest = torch.full((T,), -1, dtype=torch.long, device=device)
    latest.scatter_reduce_(0, rows, index, reduce="amax")
    start = offsets[:-1]
    first = torch.full((B,), -1, dtype=torch.long, device=device)
    some = offsets[1:] > start
    first[some] = rows[start[some]]
    apparent = some & (latest[first.clamp_min(0)] == torch.arange(B, device=device)) \
        if T else some
    owner = torch.full((T,), -1, dtype=torch.long, device=device)
    owner[first[apparent]] = apparent.nonzero()[:, 0]
    rest = (~apparent).nonzero()[:, 0].flip(0)
    pivots, status = reduce_columns(
        rest.cpu().numpy(), offsets.cpu().numpy(), rows.int().cpu().numpy(),
        owner.cpu().numpy(), np.iinfo(np.int64).max, np.iinfo(np.int64).max,
    )
    if status:
        raise MemoryError("Čech H1 reduction exceeded its storage limit")
    first[rest] = torch.from_numpy(pivots).to(device)
    deaths = torch.full_like(values, torch.inf)
    deaths[first >= 0] = ball[first[first >= 0]]
    return torch.stack((values, deaths), dim=1)


def _radii(squared_diameters: Tensor) -> Tensor:
    return (squared_diameters.sqrt() / 2).float()


@contextmanager
def _full_precision():
    """Error bounds of matrix products assume float32 without TF32 or autocast."""
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast("cuda", enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(precision)


@torch.no_grad()
def cech_persistence(
    points, max_radius: float = float("inf"), max_dim: int = 1,
) -> list[Tensor]:
    """Exact Čech persistent homology (H0 + H1) over Z/2 on CUDA.

    A simplex enters at the radius of its minimum enclosing ball. This is the
    filtration of the union of balls of that radius around the points.
    Values are radii, so an edge enters at half its length. ``rips_persistence``
    uses the full edge length instead.

    Parameters
    ----------
    points : (n, d) array-like
        Point cloud coordinates. NumPy arrays are moved to CUDA.
    max_radius : float
        Maximum radius (strict < inequality). Default: no limit.
    max_dim : int
        0 (H0 only) or 1 (H0 + H1). Default 1.

    Returns
    -------
    list[Tensor]
        [H0_diagram, H1_diagram], each (K, 2) float32, sorted by (birth, death).
        Classes alive at ``max_radius`` have death ``inf``. H1 bars whose
        endpoints agree in float32 are omitted.

    Notes
    -----
    Above 2,000 points with a radius or 5,000 without, pairs are searched from
    coordinates without n x n storage, see ``cech_stream``. Smaller clouds, and up
    to 16,000 points if most pairs stay relevant, use dense matrices of about 20
    bytes per ordered pair, more while sorting. Both give the same diagrams. The
    search is slow for large unbounded clouds of high intrinsic dimension.

    Squared lengths are float64 sums. Simplices whose exact values differ by less
    than their rounding error count as tied, also at the cutoff. Lengths below about
    1e-24 of the extent or radius are resolved up to 16,000 distinct points, above
    that they raise ``OverflowError``.
    """
    if not max_radius >= 0:
        raise ValueError(f"max_radius must be non-negative, got {max_radius}")
    if max_dim not in (0, 1):
        raise ValueError(f"max_dim must be 0 or 1, got {max_dim}")
    points = _as_points(points)
    if not points.is_cuda:
        raise RuntimeError("cech_persistence requires CUDA")
    n = len(points)
    cutoff = 4 * float(max_radius) ** 2
    with torch.cuda.device(points.device), _full_precision():
        h0 = points.new_zeros((n, 2), dtype=torch.float32)
        h0[:, 1] = torch.inf
        if n < 2 or cutoff == 0:
            return [h0] + [h0[:0].clone()] * max_dim

        if max_dim == 0:
            from flash_ph.persistence import rips_persistence

            h0 = rips_persistence(points, 2 * float(max_radius), max_dim=0)[0]
            return [h0 / 2]

        # Repeated points only add zero H0 bars, but would give very many simplices.
        points = points.unique(dim=0)
        repeats, n = n - len(points), len(points)
        h0[:repeats, 1] = 0
        if n < 2:
            return [h0, h0[:0].clone()]
        # Constant coordinates do not matter, but could spoil the scaling.
        points = points[:, points.amax(0) > points.amin(0)]

        limit = _DENSE_POINTS if cutoff == float("inf") else _DENSE_POINTS_WITH_RADIUS
        if n > limit:
            from flash_ph.cech_stream import stream_diagrams

            result = stream_diagrams(points, float(max_radius))
            if result is not None:
                h0[repeats:] = result[0]
                h1 = result[1]
                return [h0, _sort_diagram(h1[h1[:, 1] > h1[:, 0]])]

        D = _squared_distances(points)
        i, j, value, inner, rank, sides, ball = _critical_simplices(D, cutoff)
        del D
        critical = (inner < 0).nonzero()[:, 0]
        # Every edge of the minimum spanning forest is critical.
        forest = critical[spanning_forest(i[critical], j[critical], n)]
        h0[repeats:repeats + forest.numel(), 1] = _radii(value[forest])

        positive = inner < 0
        positive[forest] = False
        births = positive.nonzero()[:, 0]
        if not births.numel():
            return [h0, h0[:0].clone()]
        _check_capacity(i.numel(), ball.numel())
        boundary = _critical_boundary(i, j, inner, rank, sides)
        h1 = _radii(_h1_bars(births, value[births], boundary, i.numel(), ball))
        return [h0, _sort_diagram(h1[h1[:, 1] > h1[:, 0]])]
