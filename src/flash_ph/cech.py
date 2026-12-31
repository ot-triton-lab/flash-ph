"""Exact Čech persistent homology through H2 on CUDA.

The value of a simplex is the radius of its minimum enclosing ball. Edges with
a point inside their ball and obtuse triangles are removed by a discrete gradient
(Bjerkevik, Giunti, Schenfisch and Scolamiero 2026). A triangle is also dropped
if three triangles of smaller value through a fourth point have the same boundary.
This module applies these tests in the neighbour lists of a graph, and ``h1.py`` has
the rest, which it shares with Rips. H2 needs more triangles, see ``cech_h2.py``.

Internally all values are squared ball diameters in float64.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from flash_ph import edges
from flash_ph.cech_geometry import ball_values, margin, radius
from flash_ph.edges import pair_squares
from flash_ph.geometry import CellSearch
from flash_ph.graph import Graph
from flash_ph.h1 import Search
from flash_ph.kernels import cech as kernels
from flash_ph.kernels import late as late_kernels
from flash_ph import late as shared
from flash_ph.late import MAX_AXES, Late, coordinate_error, emit

# Points tried as fourth points before each third point decides its own triangle. If they
# leave more than ``_MOST`` triangles on an edge, float64 decides.
_CENTRAL = 3
_MOST = 8
# Late pairs from which float64 first rules out most of them.
_MANY = 1 << 16
# Squares that differ by more than this factor need separate scales in float32.
_BAND = 2.0 ** -90
_FAR = 2.0 ** 60


def _settle(graph: Graph, faces: Tensor, begin: int, end: int, limit: float) -> Tensor:
    """Fill ``faces`` for edges ``begin`` to ``end`` and return their needed triangles.

    Triangles are rows of edges, the longest one first. A few may not be needed, or
    have the value of the limit.
    """
    device, squares = faces.device, graph.length
    d, count = graph.points.shape[1], end - begin
    longest = math.sqrt(float(squares[end - 1]))
    scale = 4.0 ** -math.frexp(longest)[1]
    scaled = squares.new_full((len(graph.order),), _FAR, dtype=torch.float32)
    scaled[:len(squares)] = (squares * scale).clamp_max(_FAR)
    cut = min(limit * scale, _FAR)
    lookup = graph.lookup()

    x, *_ = edges.screened(graph.points, longest)
    if d <= MAX_AXES and x.dtype == torch.float32:
        rows = graph.order.new_empty((count, 4))
        found = torch.zeros(1, dtype=torch.int64, device=device)
        kernels.nearby_witnesses[(graph.n,)](
            x, scaled, graph.near, graph.near_rank, *lookup, faces, rows, found, count,
            graph.n, d, begin, end, cut, coordinate_error(d), num_warps=1,
            LOOKUP=len(graph.table) > 0)
        rows = graph.shorter(rows[:int(found)])
    else:
        rank = graph.order
        rows = graph.rows(((rank >= begin) & (rank < end)).nonzero()[:, 0])

    near_square, by_vertex = scaled[graph.near_rank], scaled[graph.rank]

    # Each marked unordered pair occurs once. Count even the marks that
    # failed the cutoff, since both directed slots are still present.
    full = 2 * len(graph.order) == graph.n * (graph.n - 1)

    def triangles(rows, **options):
        launches = list(graph.by_width(rows))

        def launch(out, found, capacity):
            for order, width in launches:
                kernels.lens[(len(order),)](
                    order, rows, scaled, graph.near, graph.near_rank, near_square, by_vertex,
                    exact[1:], *lookup, faces, found, out, capacity, cut, CENTRAL=_CENTRAL,
                    MOST=_MOST, FULL_ROWS=full, **options, **width)
        return emit(launch, 3, device, max(1 << 16, len(rows)))

    exact = torch.cat((squares.new_tensor([margin(d)]), squares))
    out = triangles(rows, EXACT=False)
    unclear = faces[begin:end, 0] == -3
    if unclear.any():
        out = out[faces[out[:, 0].long(), 0] != -3]
        rows = graph.rows(graph.place[unclear.nonzero()[:, 0] + begin])
        out = torch.cat((out, triangles(rows, EXACT=True, enable_fp_fusion=False)))
    return out


class Cech:
    """Rules of a Čech filtration for ``h1.py``. Values are squared diameters."""

    lune, capped = False, True
    most, further, shortest = 1 / 3, 1.25, 0.75 - 1e-9

    @staticmethod
    def value(square: Tensor) -> Tensor:
        return square

    @staticmethod
    def lengths(points: Tensor, i: Tensor, j: Tensor, cutoff: float = math.inf) -> Tensor:
        return pair_squares(points, i, j, cutoff)

    @staticmethod
    def square(value: float) -> float:
        return value

    @staticmethod
    def unit(square: Tensor) -> Tensor:
        return radius(square)

    @staticmethod
    def is_witness(late: Late, i: Tensor, j: Tensor, m: Tensor) -> Tensor:
        """Whether m is clearly inside the ball of ij."""
        total = pair_squares(late.points, i, m) + pair_squares(late.points, j, m)
        return total < pair_squares(late.points, i, j) * (1 - margin(late.d))

    @staticmethod
    def search(graph: Graph, limit: float, rows: int) -> Search:
        squares = graph.length
        faces = graph.order.new_empty((rows, 2))
        parts, end = [graph.order.new_empty((0, 3))], len(squares)
        while end:
            # Nearly always all edges at once. Much shorter ones would underflow.
            begin = int(torch.searchsorted(squares, float(squares[end - 1]) * _BAND, right=True))
            parts.append(_settle(graph, faces, begin, end, limit))
            end = begin
        triangles = torch.cat(parts)
        triangles = triangles[(triangles[:, 0].long() << 32 | triangles[:, 1]).argsort()]
        # Ranks break ties, so each triangle comes from exactly one longest edge.
        triangles = triangles[triangles[:, 2] < triangles[:, 0]]
        sides = squares[triangles.T]
        ball = ball_values(*sides)
        clear = 1 - margin(graph.points.shape[1])
        keep = (sides[1] + sides[2] >= sides[0] * clear) & (ball < limit)
        ball, order = ball[keep].sort(stable=True)
        return Search(faces, triangles[keep][order], ball)

    @staticmethod
    def tetrahedra(graph: Graph, ends: Tensor, limit: float, size: int) -> CellSearch:
        from flash_ph.cech_h2 import search

        return search(graph, ends, limit, size)

    @staticmethod
    def settle(late: Late, pairs: Tensor) -> Tensor:
        """Pairs that a few points near their middle do not rule out as longest edges.

        This is the rule of ``kernels/late.py`` in float64, which also tells balls apart
        that are nearly equal, as for points on a circle.
        """
        if late.cutoff == math.inf or len(pairs) < _MANY:
            return pairs
        near, error = late.witnesses(pairs, stop=True), margin(late.d)
        done, pairs, near = pairs[near < 0], pairs[near >= 0], near[near >= 0]
        for step in (0, 1, -1, 2, -2, 4, -4, 8, -8):
            p, q = pairs.T.contiguous()
            s = (near + step).clamp(0, late.n - 1)
            L, a, b = (pair_squares(late.points, *ends) for ends in ((p, q), (p, s), (q, s)))
            depth = (L - a - b) / (2 * L)
            off = (0.25 - depth - ((a - b) / L) ** 2 / 4).clamp_min(0)
            wide = (late.cutoff / L * (1 + error) - 1).clamp(0, 1 / 3)
            sure = depth - error
            left = (sure <= 0) | (sure * sure <= wide * (off + error))
            pairs, near = pairs[left], near[left]
        return torch.cat((done, pairs))

    @staticmethod
    def late_triangles(late: Late, pairs: Tensor, inner: bool = False) -> tuple[Tensor, Tensor]:
        """Needed triangles whose longest edge is one of some pairs.

        Returns their corners, with the ends of the pair first, and the values. With
        ``inner``, only points inside its ball rule out a triangle.
        """
        p, q = pairs.T.contiguous()
        clear, points = margin(late.d), late.points.T.contiguous()
        cut = min(late.cutoff * late.scale ** 2 * (1 + late.margin), 1e18)
        limits = p.new_tensor([late.cutoff, 1 - clear], dtype=torch.float64)
        options = dict(INNER=inner, SIZE=shared._SIZE, num_warps=1, enable_fp_fusion=False)
        out = emit(lambda *out: len(p) and late_kernels.late_triangles[(len(p),)](
            late.x, points, *late.blocks(), p, q, *out, *late.sizes(), cut, limits, late.error,
            late.margin, K=4, **options), 2, p.device, most=shared.MOST_TRIANGLES)
        pair, r = out.T.contiguous()
        p, q = p[pair.long()], q[pair.long()]
        ball = ball_values(*(pair_squares(late.points, *ends)
                              for ends in ((p, q), (p, r), (q, r))))
        covered = torch.zeros_like(p)
        if len(p):
            late_kernels.redundant[(len(p),)](
                late.x, points if inner else late.x, *late.blocks(), p, q, r, covered,
                *late.sizes(), late.margin, 16 * clear, **options)
        left = covered == 0
        if inner:
            # Faces with an inner point have smaller balls, but may be rounded up to the cutoff.
            left |= ball >= late.cutoff * (1 - clear)
        return torch.stack((p, q, r), 1)[left], ball[left]

    @staticmethod
    def critical_triangles(late: Late, pairs: Tensor) -> tuple[Tensor, Tensor]:
        """Those that may end an H1 class or start an H2 class.

        Three earlier triangles with the same boundary only show that a triangle ends no class.
        Together with it, they are the boundary of a tetrahedron, which may be an H2 birth.
        """
        return Cech.late_triangles(late, pairs, inner=True)
