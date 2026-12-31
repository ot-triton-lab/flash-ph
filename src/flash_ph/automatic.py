"""Shared entry point and H0-only path for automatic Rips and Čech diagrams."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from flash_ph import edges, planner
from flash_ph.boruvka import spanning_forest
from flash_ph.edges import pair_squares
from flash_ph.h1 import h0_h1, unbounded_rips_3d
from flash_ph.late import Late
from flash_ph.planner import Strategy

# Fewer points than this are inexpensive even with one distant point.
_MOST_FAR = 64
# Amortize a spatial subdivision over a large graph.
_CECH_MIN = planner.COVER_MIN


def _h0(late: Late) -> Tensor:
    """Values at which components merge, ascending."""
    points, n, kind = late.points, late.n, late.kind

    def below(limit):
        """The pairs with squares below a limit in ascending order, and their values."""
        i, j = edges.tile_pairs(planner.tiles(points, limit))
        square, order = pair_squares(points, i, j, limit).sort(stable=True)
        order = order[square < math.inf]
        return torch.stack((i, j), 1)[order], kind.value(square[:len(order)])

    def merges(ends, value):
        return value[spanning_forest(*ends.T.contiguous(), n)]

    if n * (n - 1) // 2 > planner.TRIAL_PAIRS:
        # If the shortest pairs connect all points, no other one matters.
        limit = planner.LengthSample(points, late.cutoff).quantile(planner.first_size(n))
        found = merges(*below(limit))
        if limit == late.cutoff or len(found) == n - 1:
            return found
    limit, tail, square, _, graph = planner.initial_graph(late)
    if graph is None:
        ends, value = below(limit)
    else:
        # Already sorted, and marked pairs from the limit on have no length.
        ends, value = graph.ends(slice(len(graph.length))), graph.length
    return merges(torch.cat((ends, tail)), torch.cat((value, kind.value(square))))


def _outlier(kind, points: Tensor) -> tuple[Tensor, Tensor] | None:
    """The other points, and the value at which a very distant one joins them.

    Let all points but one be within b of a point c, and that one at distance a > 3b. The others
    form a simplex before any edge to it. In a Rips filtration, its link is then always a
    simplex, too, so it only changes H0. In a Čech filtration, all simplices with it have
    diameters from a - b to a + 2b, and it only changes H0 if these have the same radius
    in float32.
    """
    # Promote before subtracting. Opposite finite float32 coordinates can
    # otherwise make a finite distance infinite and fake an isolated point.
    centre = points[:3].median(0).values.double()
    distance = torch.linalg.vector_norm(points - centre, dim=1, dtype=torch.float64)
    (a, b), (far, _) = distance.topk(2)
    if not a > 5 * b:
        return None
    others = torch.arange(len(points), device=points.device, dtype=torch.int32)
    others = others[others != far]
    square = pair_squares(points, others.new_full(others.shape, int(far)), others)
    last = (square.amax().sqrt() + 3 * b) ** 2 * (1 + 1e-12)
    if not kind.lune and kind.unit(last) > kind.unit(square.amin()):
        return None
    return points[others], kind.unit(kind.value(square.amin(0, keepdim=True)))


def _cech_prefix(late: Late, max_dim: int):
    """Try one graph through the last empty support ball. Keep Late intact for retries."""
    from flash_ph import h1
    from flash_ph._cech_cover import prefix_limit
    from flash_ph.graph import build

    points = late.points
    # Reserve workspace beyond the planner's per-edge allowance. Count
    # marked pairs before allocating the graph, including ambiguous ones.
    budget = min(128 * late.n, 7 * planner.edge_budget(points) // 8)
    if budget < 64 * late.n:
        return None
    limit = prefix_limit(points)
    if limit is None:
        return None
    tiles, count, _ = edges.near_tiles(points, limit, budget)
    if count > budget:
        return None
    graph = build(tiles, points, lambda i, j: late.kind.lengths(points, i, j, limit))
    del tiles
    tail = graph.order.new_empty((0, 2))
    later = graph.length.new_empty(0)
    if max_dim == 2:
        from flash_ph import h2

        result = h2._reduce(graph, limit, late.until(limit), tail, later)
    else:
        search = late.kind.search(graph, limit, len(graph.length) + 1)
        pairs = h1.pair_edges(graph, tail, later, search)
        result = pairs.merges, h1.intervals(pairs.birth, pairs.killer, pairs.value)
    if len(result[0]) != late.n - 1 or any(bars[:, 1].isinf().any() for bars in result[1:]):
        return None
    return result


def _solve(late: Late, max_dim: int, *, replay: bool, unbounded: bool,
           has_outliers: bool, prefer_prefix: bool) -> tuple[Tensor, ...]:
    """Execute the selected strategy and fall back on the original request."""
    from flash_ph import h2

    plan = planner.strategy(
        late, max_dim, unbounded=unbounded, replay=replay, has_outliers=has_outliers,
        prefer_prefix=prefer_prefix, cech_min=_CECH_MIN, rips_min=h2._COVER_MIN)
    if plan is Strategy.REPLAY:
        from flash_ph.rips_replay import solve

        return solve(late)
    if plan is Strategy.H0:
        return (_h0(late),)
    if plan is Strategy.WIDE_RIPS_H1:
        return unbounded_rips_3d(late)
    if plan is Strategy.CECH_COVER:
        try:
            result = _cech_prefix(late, max_dim)
        except (MemoryError, OverflowError, torch.cuda.OutOfMemoryError):
            # Release the optional graph before the planner checks free memory.
            pass
        else:
            if result is not None:
                return result
    if max_dim == 1:
        return h0_h1(late)
    return h2.solve(late, plan)


def diagrams(
    kind, points: Tensor, cutoff: float, max_dim: int = 1, *, replay=False, prefer_prefix=False,
) -> list[Tensor]:
    """Sorted diagrams, keeping only bars of positive length above H0.

    ``cutoff`` is the square of a length.
    """
    n = len(points)
    # Repeated points only add bars of length zero, but would give very many simplices.
    # Otherwise the points keep their order.
    distinct = points.unique(dim=0) if cutoff else points
    points = distinct if len(distinct) < n else points
    h0 = points.new_zeros((n, 2))
    h0[:, 1] = torch.inf
    repeats = n - len(points)
    h0[:repeats, 1] = 0
    if n - repeats < 2 or not cutoff:
        return [h0] + [h0[:0].clone() for _ in range(max_dim)]
    unbounded = cutoff == math.inf
    # All squared values are below twice that of the diagonal of a box around the points.
    if not replay and cutoff < math.inf and cutoff > 4 * float(
            (points.amax(0).double() - points.amin(0)).square().sum()):
        cutoff = math.inf
    far = []
    while not replay and cutoff == math.inf and len(points) > _MOST_FAR and (
            found := _outlier(kind, points)):
        points, value = found
        far.insert(0, value)
    # Axes on which all points agree add nothing to the lengths.
    points = points[:, (points != points[0]).any(0)].contiguous()
    if len(points) ** 2 // 2 > planner.TRIAL_PAIRS:
        points = points[edges.spatial_order(points)].contiguous()
    late = Late(kind, points, cutoff)
    try:
        merges, *found = _solve(late, max_dim, replay=replay, unbounded=unbounded,
                                has_outliers=bool(far), prefer_prefix=prefer_prefix)
    except torch.cuda.OutOfMemoryError as error:
        raise MemoryError("The diagrams need more memory, please set a smaller cutoff") from error
    merges = torch.cat((kind.unit(merges), *far))
    h0[repeats:repeats + len(merges), 1] = merges
    lost, higher = merges.isinf().any(), []
    for value in found:
        bars = kind.unit(value)
        lost = lost | bars[:, 0].isinf().any() | (bars.isinf() & value.isfinite()).any()
        bars = bars[bars[:, 0] < bars[:, 1]]
        bars = bars[bars[:, 1].argsort(stable=True)]
        higher.append(bars[bars[:, 0].argsort(stable=True)])
    if lost:
        raise OverflowError("some values of the diagrams exceed float32")
    return [h0, *higher]
