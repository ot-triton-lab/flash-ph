"""Neighbour lists of a graph for persistence on CUDA.

Only the edge lengths are sorted globally. The bits of the tiles give each
position in the lists by vertex, and each list is sorted by rank on its own.
"""
from __future__ import annotations

import bisect
import math
from typing import Callable, NamedTuple

import torch
from torch import Tensor
import triton

from flash_ph.edges import Tiles, check_count, screened, tile_pairs
from flash_ph.kernels import tiles as kernels

# Lanes of the searches in lists. An edge needs one per earlier neighbour of an end.
_WIDTHS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
# Longest neighbour lists for each kernel that sorts them.
_ROWS = (64, 128, 256, 512, 1024, 2048, 4096)
# Target number of directed entries sorted together. A row is never split.
_ROW_BATCH = 1 << 22
# Up to this many blocks of 32 points, a table with an entry for any two of them
# replaces binary searches. That is 1 GiB for 524,288 points. It has at most so many entries
# per edge, which is about the memory of everything else.
_TABLE_BLOCKS = 1 << 14
_TABLE_SHARE = 32
# Coordinates help to search links up to this dimension, and from so many edges on.
_AXES = 4
_AXES_EDGES = 1 << 20


class RankLookup:
    """Operations shared by graphs with two different edge orderings."""

    @property
    def n(self) -> int:
        return len(self.points)

    def lookup(self) -> tuple:
        """Arguments for the kernels that look up edges."""
        return (self.table, self.sides, self.ptr, self.vertex, self.rank,
                triton.cdiv(self.n, 32), self.degree.bit_length())

    def ranks(self, i: Tensor, j: Tensor) -> Tensor:
        """Ranks of listed pairs, or -1 for those that are no edges."""
        out = torch.empty_like(i)
        if len(i):
            kernels.pair_ranks[(triton.cdiv(len(i), 128),)](
                i.contiguous(), j.contiguous(), out, *self.lookup(), len(i), len(self.length),
                BLOCK=128,
                LOOKUP=len(self.table) > 0)
        return out

    def by_width(self, rows: Tensor):
        """Yield (order, options) for a kernel with one lane per entry of a list.

        ``order`` selects rows of ``rows`` with lists of at most ``WIDTH`` entries.
        """
        widths = torch.tensor(_WIDTHS, dtype=torch.int32, device=rows.device)
        kind = torch.searchsorted(widths, rows[:, 3].contiguous()).to(torch.uint8)
        kind, order = kind.sort(stable=True)
        kinds = torch.arange(len(_WIDTHS), dtype=torch.uint8, device=rows.device)
        stops = torch.searchsorted(kind, kinds, right=True).tolist()
        if stops[-1] < len(rows):
            raise MemoryError("Too many points are close to each other for an exact link search")
        for width, begin, end in zip(_WIDTHS, [0] + stops, stops):
            if begin < end:
                yield order[begin:end], dict(
                    WIDTH=width, num_warps=min(32, max(1, width // 128)),
                    LOOKUP=len(self.table) > 0)

class _Lists(NamedTuple):
    """Edges in filtration order, named by rank, with two orders of neighbours.

    In tile order, which keeps memory accesses local, edge ``i[t], j[t]`` has rank
    ``order[t]``, and ``place`` gives t for each rank. There may also be pairs that
    are no edges. They have the highest ranks and no ``length``.

    ``vertex`` and ``rank`` hold the neighbours of all points by index, ``near``
    and ``near_rank`` by rank, with row pointers ``ptr``. ``table`` and ``sides``
    find the edge between two points, see ``lookup_tables``. The table is empty
    for very many points. ``slot`` has the two positions of each edge in the lists
    by index, and ``earlier`` how many neighbours come before each entry there.
    ``degree`` is the number of neighbours of the point that has the most.
    """
    points: Tensor
    length: Tensor
    i: Tensor
    j: Tensor
    order: Tensor
    place: Tensor
    ptr: Tensor
    vertex: Tensor
    rank: Tensor
    near: Tensor
    near_rank: Tensor
    degree: int
    table: Tensor
    sides: Tensor
    slot: Tensor
    earlier: Tensor


class Graph(_Lists, RankLookup):
    """Ordinary graph with both permutations of the edges."""

    def ends(self, edge: Tensor | slice) -> Tensor:
        """The points of some edges, given by rank."""
        at = self.place[edge]
        return torch.stack((self.i[at], self.j[at]), dim=1)

    def rows(self, at: Tensor) -> Tensor:
        """Rows (rank, a, b, size) for some edges, given by position in tile order.

        End a has at most as many earlier neighbours as b. They are its first
        ``size`` neighbours by rank.
        """
        out = self.i.new_empty((len(at), 4))
        if len(at):
            kernels.orient[(triton.cdiv(len(at), 256),)](
                at.contiguous(), self.i, self.j, self.order, self.slot, self.earlier, out, len(at),
                BLOCK=256)
        return out

    def shorter(self, rows: Tensor) -> Tensor:
        """The same rows, from the better end in graphs with lists that are too long."""
        return self.rows(self.place[rows[:, 0].long()]) if self.degree > _WIDTHS[-1] else rows

    def axes(self) -> tuple[Tensor, float, float] | None:
        """Coordinates for float32 tests of links, if they are faster than lists.

        Returns one row per axis, scaled so that the edges are not longer than 1, the
        relative error margin of the tests, and half the square of the shortest
        length for which it holds (see ALGORITHM.md).
        """
        if self.points.shape[1] > _AXES or len(self.length) < _AXES_EDGES:
            return None
        longest = max(float(self.length[-1]), 2.0 ** -149)
        x, *_ = screened(self.points, longest)
        if x.dtype != torch.float32:
            return None
        # Products of shorter lengths may underflow, and lengths below 2**-126 are
        # stored with fewer digits, so that their order may differ from that here.
        shortest = max(2.0 ** -39, 2.0 ** (-125 - math.frexp(longest)[1]))
        return x, (8 * len(x) + 64) * 2.0 ** -24, shortest ** 2 / 2


def table_size(n: int, count: int) -> int:
    blocks = triton.cdiv(n, 32)
    return blocks ** 2 if blocks <= _TABLE_BLOCKS and blocks ** 2 <= _TABLE_SHARE * count else 0


def adjacency(tiles: Tiles, order: Tensor, n: int, *, compact: bool):
    """Build vertex-ordered ranks and their index, including padded tile rows."""
    E, device = len(order), order.device
    blocks = triton.cdiv(n, 32)
    block_i, block_j = tiles.i.long(), tiles.j.long()
    key = torch.stack((block_j * blocks + block_i, block_i * blocks + block_j), dim=1)
    # On the diagonal, columns come first. They hold the smaller neighbours.
    key, sides = key.flatten().sort(stable=True)
    first = torch.searchsorted(key, torch.arange(blocks + 1, device=device) * blocks)
    offset = order.new_empty((len(key), 32))
    ptr = order.new_zeros(32 * blocks + 1)
    kernels.row_offsets[(blocks,)](tiles.counts, sides, first, offset, ptr[1:], CHUNK=32)
    widest = int(ptr.max())
    torch.cumsum(ptr, 0, dtype=torch.int32, out=ptr)

    start = (tiles.size.cumsum(0) - tiles.size).int()
    rank = order.new_empty(2 * E)
    # The compact representation uses the table for every lookup and derives
    # its search directions when sorting rows.
    vertex, slot = (order.new_empty(0 if compact else 2 * E) for _ in range(2))
    if len(start):
        kernels.neighbours[(len(start),)](
            tiles.i, tiles.j, tiles.bits, start, offset, ptr, order, vertex, rank, slot,
            COMPACT=compact)
    table = torch.full((table_size(n, E),), -1, dtype=torch.int32, device=device)
    sides = torch.empty(64 * len(start) if len(table) else 0, dtype=torch.int64, device=device)
    if len(sides):
        kernels.lookup_tables[(len(start),)](
            tiles.i, tiles.j, tiles.bits, offset, ptr, table, sides, blocks)
    return ptr, vertex, rank, widest, table, sides, slot


def row_batches(ptr: Tensor):
    """Yield a first row, a last row (exclusive) and the corresponding entry slice."""
    offsets = ptr.tolist()
    start = 0
    while start < len(offsets) - 1:
        lo = offsets[start]
        stop = max(start + 1, bisect.bisect_right(offsets, lo + _ROW_BATCH) - 1)
        if offsets[stop] > lo:
            yield start, stop, slice(lo, offsets[stop])
        start = stop


def row_keys(ptr: Tensor, rank: Tensor, start: int, stop: int, part: slice):
    """One key per directed entry, with its row in the high bits."""
    row = torch.repeat_interleave(ptr[start:stop + 1].diff().long(), output_size=part.stop - part.start)
    return ((row + start) << 32) | rank[part]


def build(
    tiles: Tiles, points: Tensor, lengths: Callable[[Tensor, Tensor], Tensor],
) -> Graph:
    """Graph of the marked pairs with a finite length."""
    n = len(points)
    i, j = tile_pairs(tiles)
    E, device = len(i), i.device
    check_count(E)
    value, place = lengths(i, j).sort(stable=True)
    order = i.new_empty(E)
    order[place] = torch.arange(E, dtype=torch.int32, device=device)

    ptr, vertex, rank, widest, table, sides, slot = adjacency(tiles, order, n, compact=False)
    near, near_rank, earlier = (i.new_empty(2 * E) for _ in range(3))
    if widest <= _ROWS[-1]:
        degree, rows = ptr.diff().sort()
        rows = rows.int()
        stops = torch.searchsorted(degree, degree.new_tensor((0, *_ROWS)), right=True).tolist()
        for width, begin, end in zip(_ROWS, stops, stops[1:]):
            if begin < end:
                kernels.sort_rows[(end - begin,)](
                    rows[begin:end], ptr, vertex, rank, near, near_rank, earlier,
                    WIDTH=width, num_warps=min(32, width // 64))
    else:
        for a, b, part in row_batches(ptr):
            key, by = row_keys(ptr, rank, a, b, part).sort()
            near[part] = vertex[part][by]
            near_rank[part] = key.int()
            earlier[part][by] = torch.arange(part.start, part.stop, device=device).int() - ptr[key >> 32]
            del key, by
    edges = int(torch.searchsorted(value, math.inf))
    return Graph(points, value[:edges], i, j, order, place, ptr[:n + 1], vertex, rank,
                 near, near_rank, widest, table, sides, slot, earlier)
