"""Common execution of the optional three-dimensional geometric certificates.

Only the sufficient squared edge limit is shared at the graph interface.
Čech bounds empty support balls. Rips requires a cover of the entire box.
See sections 3.7 and 3.8 of ALGORITHM.md for the separate proofs.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import torch
from torch import Tensor

from flash_ph import edges, planner
from flash_ph.graph import Graph, build
from flash_ph.late import Late


class Budget(NamedTuple):
    """Limits on marked pairs per site and the allowed share of the edge budget."""

    minimum: int
    maximum: int
    numerator: int
    denominator: int

    def capacity(self, n: int, available: int) -> int:
        share = self.numerator * available // self.denominator
        return min(self.maximum * n, share)


_CECH = Budget(64, 128, 7, 8)
_RIPS = Budget(128, 320, 3, 4)
Reducer = Callable[[Graph, Late], tuple[Tensor, ...]]


def _limit(late: Late) -> float | None:
    """Get a strict squared diameter (Čech) or squared edge limit (Rips)."""
    if late.kind.lune:
        from flash_ph._rips_cover import prefix_limit

        return prefix_limit(late.points.detach().cpu().numpy())
    from flash_ph._cech_cover import prefix_limit

    return prefix_limit(late.points)


def _attempt(late: Late, reduce: Reducer) -> tuple[Tensor, ...] | None:
    budget = _RIPS if late.kind.lune else _CECH
    points = late.points
    capacity = budget.capacity(late.n, planner.edge_budget(points))
    if capacity < budget.minimum * late.n:
        return None

    limit = _limit(late)
    if limit is None:
        return None
    # Include ambiguous marks in the budget before expanding the tiles.
    tiles, count, _ = edges.near_tiles(points, limit, capacity)
    if count > capacity:
        return None
    graph = build(tiles, points, lambda i, j: late.kind.lengths(points, i, j, limit))
    del tiles
    result = reduce(graph, late.until(limit))
    # The bound rules out later births. Also require one component and
    # no surviving higher classes before returning an unbounded diagram.
    if len(result[0]) != late.n - 1 or any(bars[:, 1].isinf().any() for bars in result[1:]):
        return None
    return result


def try_prefix(late: Late, reduce: Reducer) -> tuple[Tensor, ...] | None:
    """Return complete diagrams or decline, leaving the original request intact.

    Keep the graph and any failed allocation in the inner frame. The caller
    can recompute its free-memory budget as soon as this function returns.
    """
    try:
        return _attempt(late, reduce)
    except (MemoryError, OverflowError, torch.cuda.OutOfMemoryError):
        return None
