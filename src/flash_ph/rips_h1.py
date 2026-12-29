"""Critical edges and triangles of a Rips filtration, for H0 and H1 (``h1.py``).

The link of edge ab holds the common neighbours of a and b by earlier edges,
joined by the earlier edges among them.

1. An edge with an empty link joins two components or starts an H1 class.
2. Any other edge ab is paired with a first triangle abx at the same value, for
   any vertex x of its link. In later boundaries, ax and xb can replace ab.
3. If the link is connected, every other triangle at ab has a boundary that is
   a sum of earlier ones, and ends nothing. In general one critical triangle
   per further component is enough (Koyama, Mémoli, Robins and Turner,
   arXiv:2307.16333, Theorem 4.1).

The gradient flow in ``h1.py`` repeats step 2, as in the distilled filtration of
Koyama, Robins and Turner (arXiv:2412.07805).
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
import triton

from flash_ph.edges import free_bytes, lengths, pair_squares, squared
from flash_ph.graph import Graph
from flash_ph.h1 import Search
from flash_ph.kernels import critical as kernels
from flash_ph.kernels import late as late_kernels
from flash_ph import late as shared
from flash_ph.late import MAX_AXES, Late, TooMany, emit

# Largest share of the links that a search from coordinates may leave open.
_LEFT = 1 / 2
# Dense graphs: most points, edges per point of the first graph, fewest edges times the degree
# by which they are too dense for lists, growth between the graphs whose bits are compared, and
# how many graphs or bytes are held at once.
_BIT_POINTS = 32_768
_BIT_FIRST = 16
_BIT_WORK = 1 << 26
_BIT_RATIO = 1.04
_BIT_GRAPHS = 160
_BIT_BYTES = 1 << 32
# Points that a search among all points may mark in one link, and links whose parts may be
# searched again one by one.
_MARKED = 8
_UNSURE = 1000


def _add_bits(bits: Tensor, graph: Tensor, i: Tensor, j: Tensor) -> None:
    """Set entries (i, j) and (j, i) of the bit matrix of each edge's graph."""
    _, n, words = bits.shape
    # Slices keep the three input vectors as views, including in the last chunk.
    chunk = 1 << 24
    for start in range(0, len(i), chunk):
        part = slice(start, start + chunk)
        g, u, v = graph[part], i[part], j[part]
        for row, column in ((u, v), (v, u)):
            bit = (torch.ones_like(column) << (column & 31)).int()
            bits.view(-1).index_add_(0, (g * n + row) * words + (column >> 5), bit)


def bit_rows(graph: Graph):
    """Adjacency matrices of growing parts of a graph, as rows of bits.

    Yields ranks of edges, the number of the last matrix without each of them,
    and the matrices. The next one has the edge and at most 4% more edges.
    """
    n, end, device = graph.n, len(graph.length), graph.length.device
    words, first = (n + 31) // 32, min(_BIT_FIRST * n, end)
    graphs = math.ceil(math.log(end / first) / math.log(_BIT_RATIO))
    bounds = [0, first] + [round(first * (end / first) ** (g / graphs))
                           for g in range(1, graphs + 1)]
    held = min(_BIT_GRAPHS, max(1, _BIT_BYTES // (4 * n * words)))
    base = None
    for g in range(0, len(bounds) - 1, held):
        limits = bounds[g:g + held + 1]
        # A single batch with no rejected pairs already has the right tile order.
        if limits[0] == 0 and limits[-1] == len(graph.order):
            at = slice(None)
        else:
            at = ((graph.order >= limits[0]) & (graph.order < limits[-1])).nonzero()[:, 0]
        # Matrix k has all edges below limits[k].
        index = torch.searchsorted(torch.tensor(limits, dtype=torch.int32, device=device),
                                   graph.order[at], right=True, out_int32=True)
        # Programs that run together read the same rows if the edges are in tile order.
        order = index.byte().argsort(stable=True)
        at = order if isinstance(at, slice) else at[order]
        index = index[order]
        del order
        bits = torch.zeros((len(limits), n, words), dtype=torch.int32, device=device)
        if base is not None:
            bits[0] = base
            base = None
        _add_bits(bits, index, graph.i[at], graph.j[at])
        torch.cumsum(bits, 0, dtype=torch.int32, out=bits)
        if g + held < len(bounds) - 1:
            base = bits[-1].clone()
        edges = graph.order[at]
        del at
        yield edges, index.sub_(1), bits
        del edges, index, bits


def rank_matrix(graph: Graph, ends: Tensor, share: float, work: int) -> Tensor | None:
    """All ranks as an n x n table for ``bit_rows``, or None if lists are faster.

    They are if few points are neighbours. The least ``share`` depends on what is read.
    """
    n, end = graph.n, len(ends)
    if n > _BIT_POINTS or end * (2 * end / n - share * n) < work or end <= _BIT_FIRST * n:
        return None
    if 8 * n * n + 2 * min(_BIT_BYTES, _BIT_GRAPHS * n * n // 8) > free_bytes(ends.device):
        return None
    ranks = ends.new_full((n * n,), torch.iinfo(torch.int32).max)
    i, j = ends.long().T
    rank = torch.arange(end, dtype=torch.int32, device=ends.device)
    ranks[i * n + j] = rank
    ranks[j * n + i] = rank
    return ranks


def _settle_connected(graph: Graph, faces: Tensor) -> bool:
    """Fill ``faces`` for wide links that are provably connected.

    Links of dense graphs have many vertices, but almost all are connected.
    Bit operations on whole adjacency rows of two graphs, one with a little
    fewer and one with a little more edges, prove this for most edges. A second
    pass repeats it for the others with exact rows, which are longer to read.
    Edges that need a search get -2. Returns whether there are others.
    """
    n, end = graph.n, len(graph.length)
    faces[:end] = -2
    ends = graph.ends(slice(end))
    ranks = rank_matrix(graph, ends, 1 / 16, _BIT_WORK)
    if ranks is None:
        return False
    words = (n + 31) // 32
    lanes = max(32, triton.next_power_of_2(words))
    # As many matrices back there is one with a third of the edges.
    back = round(math.log(3) / math.log(_BIT_RATIO))
    for edges, index, bits in bit_rows(graph):
        kernels.connected_links[(len(edges),)](
            edges, ends, index, bits, ranks, faces, n, words, back,
            WORDS=lanes, TRIES=40, EXACT=False, num_warps=max(1, lanes // 256))
    # Edges with few neighbours before them are faster to search in the lists.
    first = _BIT_FIRST * n
    left = _unsettled(faces, first, end)
    if len(left):
        kernels.connected_links[(len(left),)](
            left, ends, torch.zeros_like(left), bits[-1:], ranks, faces,
            n, words, 0, WORDS=lanes, TRIES=200, EXACT=True,
            num_warps=min(8, max(1, lanes // 32)))
    return True


def _unsettled(faces: Tensor, begin: int, end: int) -> Tensor:
    return (faces[begin:end, 0] == -2).nonzero()[:, 0].int() + begin


def _settle_central(graph: Graph, faces: Tensor) -> Tensor | None:
    """Fill ``faces`` for links with a vertex that provably sees all others.

    Returns rows of the edges that are left, or None if a search in the lists is
    faster for all.
    """
    axes = graph.axes()
    if axes is None:
        return None
    x, margin, short = axes
    (d, n), end = x.shape, len(graph.length)
    left = graph.order.new_empty((int(end * _LEFT), 4))
    count = torch.zeros(1, dtype=torch.int64, device=x.device)
    kernels.central_links[(n,)](
        x, graph.near, graph.near_rank, *graph.lookup(), faces, left, count, len(left),
        n, d, end, margin, short, LOOKUP=len(graph.table) > 0, num_warps=1)
    found = int(count)
    return graph.shorter(left[:found]) if found <= len(left) else None


class Rips:
    """Rules of a Rips filtration for ``h1.py``. Values are lengths in float32."""

    lune, capped = True, False
    most, further, shortest = 3.0, 2.0, 1.0

    @staticmethod
    def value(square: Tensor) -> Tensor:
        return square.sqrt().float()

    @staticmethod
    def lengths(points: Tensor, i: Tensor, j: Tensor, limit: float) -> Tensor:
        if points.shape[1] <= MAX_AXES:
            square = pair_squares(points, i, j, limit)
            value = Rips.value(square)
            # The graph would discard overflowed edges as outside the cutoff.
            if limit > torch.finfo(torch.float32).max ** 2 and (
                    square.isfinite() & value.isinf()).any():
                raise OverflowError("Rips edge lengths exceed float32")
            return value
        # There is only one graph then, and the limit is the least square with its root.
        return lengths(points, i, j, math.sqrt(limit))

    @staticmethod
    def square(value: float) -> float:
        return value * value

    @staticmethod
    def unit(value: Tensor) -> Tensor:
        return value

    @staticmethod
    def is_witness(late: Late, i: Tensor, j: Tensor, m: Tensor) -> Tensor:
        """Whether m is joined to i and j by earlier edges than ij."""
        square, key = pair_squares(late.points, i, j), late.keys(i, j)
        inside = torch.ones_like(square, dtype=torch.bool)
        for end in (i, j):
            other = pair_squares(late.points, end, m)
            inside &= (other < square) | ((other == square) & (late.keys(end, m) < key))
        return inside

    @staticmethod
    def search(graph: Graph, limit: float, rows: int) -> Search:
        """Search the links of all edges."""
        faces = graph.order.new_empty((rows, 2))
        E = len(graph.length)
        dense = _settle_connected(graph, faces)
        rows = None if dense else _settle_central(graph, faces)
        if rows is None:
            # In tile order, programs that run together read the same neighbour lists.
            rank = graph.order
            keep = rank < E
            if dense:
                keep &= faces[rank.clamp_max(E - 1), 0] == -2
            rows = graph.rows(keep.nonzero()[:, 0])
        launches = list(graph.by_width(rows))

        def launch(out, count, capacity):
            for order, options in launches:
                kernels.link_components[(len(order),)](
                    order, rows, graph.near, graph.near_rank, *graph.lookup(), faces, count,
                    out, capacity, **options)

        out = emit(launch, 3, faces.device, max(1 << 16, len(rows) // 4))
        out = out[(out[:, 0].long() << 32 | out[:, 1]).argsort()]
        return Search(faces, out, graph.length[out[:, 0]])

    @staticmethod
    def tetrahedra(*args):
        from flash_ph.rips_h2 import search

        return search(*args)

    @staticmethod
    def settle(late: Late, pairs: Tensor) -> Tensor:
        return pairs

    @staticmethod
    def late_triangles(late: Late, pairs: Tensor) -> tuple[Tensor, Tensor]:
        """Critical triangles on some pairs, as corners with the ends of the pair first."""
        pairs, seen = late.owners(pairs)
        # Pairs without a witness have an empty link.
        i, j, seen = (v[seen >= 0].contiguous() for v in (*pairs.T, seen))
        lost = torch.zeros(1, dtype=torch.int32, device=i.device)
        out = emit(lambda *out: len(i) and late_kernels.link_parts[(len(i),)](
            late.x, *late.blocks(), i, j, seen, *out, lost, *late.sizes(), late.error,
            late.margin, SIZE=shared._SIZE, K=_MARKED, num_warps=1), 2, i.device)
        if lost:
            raise TooMany
        pair, x = out.T.contiguous()
        i, j = i[pair.long()], j[pair.long()]
        keep = Rips.is_witness(late, i, j, x)
        corners = torch.stack((i, j, x), 1)[keep]
        return corners, pair_squares(late.points, *corners[:, :2].T)

    @staticmethod
    def critical_triangles(late: Late, pairs: Tensor) -> tuple[Tensor, Tensor]:
        """Those that may end an H1 class or start an H2 class, or none if all links that are
        left are connected. The search lists more triangles when unsure."""
        corners, square = Rips.late_triangles(late, pairs)
        pairs = corners[:, :2].unique(dim=0)
        if len(pairs) > _UNSURE:
            raise TooMany
        if all(_connected(late, *pair.split(1)) for pair in pairs):
            return corners[:0], square[:0]
        return corners, square


def _connected(late: Late, p: Tensor, q: Tensor) -> bool:
    """Whether the link of a pair is connected, by float64 squares of all its points."""
    def earlier(i, j):
        square = pair_squares(late.points, i, j)
        return (square < length) | (square == length) & (late.keys(i, j) < key)

    length, key = pair_squares(late.points, p, q), late.keys(p, q)
    left = torch.arange(late.n, dtype=torch.int32, device=p.device)
    left = left[Rips.is_witness(late, p.expand(late.n), q.expand(late.n), left)]
    seen, left = left[:1], left[1:]
    while len(seen) and len(left):
        near = torch.zeros_like(left, dtype=torch.bool)
        for part in seen.split(max(1, (1 << 24) // len(left))):
            near |= earlier(part.repeat_interleave(len(left)),
                            left.repeat(len(part))).view(len(part), -1).any(0)
        seen, left = left[near], left[~near]
    return not len(left)


def rips_h1(points: Tensor, cutoff: float, max_dim: int = 1) -> list[Tensor]:
    """Rips diagrams of the lengths below ``cutoff``, compared in float64."""
    from flash_ph.automatic import diagrams

    return diagrams(Rips, points, squared(cutoff), max_dim)
