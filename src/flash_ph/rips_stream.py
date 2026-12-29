"""Batch Rips H2 link forests when their working set would dominate the graph.

Adjacency stays on the GPU. Only a batch of search rows is live at a time.
Copy exceptions to pinned host memory until H1 has finished using the faces.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple

import torch
from torch import Tensor
import triton

from flash_ph import edges, graph
from flash_ph.geometry import CellSearch, EdgeSearch
from flash_ph.kernels import rips_h2, tiles as kernels
from flash_ph.late import TooMany, emit

# Vertices occupy 17 bits. The remaining 23 bits include the sign of a parent.
MAX_POINTS = 1 << 17
_NARROW_ROOTS = 1 << 22
_MAX_ROOTS = (1 << 31) - 1
_MAX_ROWS = 1 << 32
# Boundary keys reserve the sign bit and hold a 31-bit column number.
_MAX_CHORDS = (1 << 31) - 1
# Keep even a retry local to this many marked pairs.
_BATCH = 1 << 21
_INITIAL_RECORDS = 24
# At most 192 MiB of output triples for a batch, unless just one link
# needs more. Packing and the later H1 and H2 reductions use other buffers.
_BATCH_RECORDS = 1 << 24
_ROOT_SAMPLE = 4096
_ROOT_TRIALS = 8


@dataclass
class CompactGraph(graph.RankLookup):
    """Endpoints in rank order and one orientation code per pair.

    The lower bit selects the end with fewer earlier neighbours, with ties
    broken as in kernels.orient. The other bits give how many to scan.
    The table supplies all vertex lookups, so the vertex array is empty.
    """
    points: Tensor
    length: Tensor
    endpoints: Tensor
    order: Tensor
    ptr: Tensor
    vertex: Tensor
    rank: Tensor
    near: Tensor
    near_rank: Tensor
    degree: int
    table: Tensor
    sides: Tensor
    choice: Tensor

    def ends(self, edge: Tensor | slice) -> Tensor:
        return self.endpoints[edge]

    def rows(self, at: Tensor) -> Tensor:
        out = self.order.new_empty((len(at), 4))
        if len(at):
            kernels.orient_compact[(triton.cdiv(len(at), 256),)](
                at.contiguous(), self.order, self.choice, self.endpoints, out, len(at), BLOCK=256)
        return out


def build(tiles: edges.Tiles, points: Tensor,
          lengths: Callable[[Tensor, Tensor], Tensor]) -> CompactGraph:
    """Sort edges once and build the two neighbour orders a row batch at a time."""
    i, j = edges.tile_pairs(tiles)
    n, count = len(points), len(i)
    edges.check_count(count)
    if n > MAX_POINTS or not graph.table_size(n, count):
        raise ValueError("Compact H2 needs 17-bit vertices and a tile lookup table")

    values, place = lengths(i, j).sort(stable=True)
    end = int(torch.searchsorted(values, torch.inf))
    order = torch.empty_like(i)
    endpoints = i.new_empty((count, 2))
    for lo in range(0, count, _BATCH):
        hi = min(lo + _BATCH, count)
        at = place[lo:hi]
        order[at] = torch.arange(lo, hi, device=points.device, dtype=torch.int32)
        endpoints[lo:hi, 0] = i[at]
        endpoints[lo:hi, 1] = j[at]
        del at
    del i, j, place
    ptr, vertex, rank, degree, table, sides, _ = graph.adjacency(tiles, order, n, compact=True)
    ptr = ptr[:n + 1]
    near = torch.empty_like(rank)
    near_rank = torch.empty_like(rank)
    choice = torch.full_like(order, torch.iinfo(torch.int32).max)
    for a, b, part in graph.row_batches(ptr):
        keys = graph.row_keys(ptr, rank, a, b, part).sort().values
        kernels.compact_rows[(triton.cdiv(len(keys), 256),)](
            keys, ptr, endpoints, near, near_rank, choice, part.start, len(keys), BLOCK=256)
        del keys
    if degree > graph._WIDTHS[-1] and end and (int(choice[:end].max()) >> 1) > graph._WIDTHS[-1]:
        # Check the smaller earlier list of each real edge before spending
        # time on batches that precede an unsupported link.
        raise MemoryError("Too many points are close to each other for an exact link search")
    # With at most 32768 neighbours the largest earlier count is 32767.
    if degree <= 32768:
        choice = choice.short()
    return CompactGraph(points, values[:end], endpoints, order, ptr, vertex, rank, near,
                        near_rank, degree, table, sides, choice)


class PackedTree(NamedTuple):
    low: Tensor
    high: Tensor


def pack(vertex: Tensor, parent: Tensor, *, wide: bool = False) -> PackedTree:
    """One low word, then a byte or a word for the high bits.

    Parents on the host are vertex IDs. Only numbered roots can require
    more than 23 signed bits, so the wide form is needed only on restore.
    """
    low = (vertex & 65535) | (parent << 16)
    high = (vertex >> 16) | ((parent >> 16) << 1)
    return PackedTree(low, high if wide else high.byte())


def _offload(data: Tensor, stream: torch.cuda.Stream) -> Tensor:
    try:
        host = torch.empty_like(data, device="cpu", pin_memory=True)
    except RuntimeError as exc:
        raise MemoryError("Streaming Rips H2 needs more pinned host memory. "
                          "Try a smaller cutoff or a larger host memory allocation.") from exc
    stream.wait_stream(torch.cuda.current_stream(data.device))
    with torch.cuda.stream(stream):
        host.copy_(data, non_blocking=True)
        data.record_stream(stream)
    return host


class HostForest(NamedTuple):
    """Batches in append order, plus the roots numbered after the final batch."""
    blocks: list[PackedTree]
    count: int
    positions: Tensor
    roots: Tensor

    def restore(self) -> PackedTree:
        device = self.roots.device
        low = torch.empty(self.count, dtype=torch.int32, device=device)
        wide = len(self.roots) > _NARROW_ROOTS
        high = torch.empty(self.count, dtype=torch.int32 if wide else torch.uint8, device=device)
        offset = 0
        for words, flags in self.blocks:
            end = offset + len(words)
            low[offset:end].copy_(words, non_blocking=True)
            high[offset:end].copy_(flags, non_blocking=True)
            offset = end
        # The on-device root triples now contain complemented triangle IDs.
        low[self.positions], high[self.positions] = pack(*self.roots[:, 1:].T, wide=wide)
        return PackedTree(low, high)


def _trials(rows: int, initial: int, best: int, probes: int) -> int:
    """Skip extra probes on nearly covered links and when few pay off."""
    # A probe checks one neighbourhood. An insertion also needs the
    # components of its attachment. Allow up to two probes per insertion saved.
    saved = initial - best
    if 4 * saved <= rows + initial or 2 * saved <= probes:
        return 1
    # Try longer only when the first eight candidates remove most exceptions.
    return 4 * _ROOT_TRIALS if 8 * best < initial else _ROOT_TRIALS


def _root_trials(g: CompactGraph) -> int:
    """Probe across tile order once. The graph and the ordering stay untouched."""
    n = min(_ROOT_SAMPLE, len(g.order))
    if not n or not len(g.length):
        return 1
    at = ((2 * torch.arange(n, device=g.order.device) + 1) * len(g.order)) // (2 * n)
    rows = g.rows(at[g.order[at] < len(g.length)])
    if not len(rows):
        return 1
    width = triton.next_power_of_2(max(32, int(rows[:, 3].max())))
    counts = rows.new_empty((len(rows), 3))
    rips_h2.sample_roots[(len(rows),)](
        rows, g.near, g.near_rank, g.length, *g.lookup(), counts,
        WIDTH=width, TRIALS=_ROOT_TRIALS, num_warps=min(32, max(1, width // 128)))
    return _trials(len(rows), *counts.sum(0).tolist())


def _batch(g: CompactGraph, begin: int, faces: Tensor, root: Tensor, start: Tensor,
           written: int, trials: int = 1, end: int | None = None) -> Tensor:
    ranks = g.order[begin:begin + _BATCH if end is None else end]
    rows = g.rows((ranks < len(g.length)).nonzero()[:, 0] + begin)
    if not len(rows):
        return root.new_empty((0, 3))
    launches = list(g.by_width(rows))

    def launch(out, count, capacity):
        for order, options in launches:
            rips_h2.link_forest[(len(order),)](
                order, rows, g.near, g.near_rank, g.length, *g.lookup(),
                faces, root, start, out, count, capacity, TRIALS=trials, **options)

    capacity = min(_BATCH_RECORDS, max(1, _INITIAL_RECORDS * len(rows)))
    # A single link is indivisible. Keep the ordinary emit limit for it.
    most = _BATCH_RECORDS if len(rows) > 1 else (1 << 31) - 1
    tree = emit(launch, 3, root.device, capacity, most=most)
    if written + len(tree) > _MAX_ROWS:
        raise MemoryError("Too many link records for 32-bit H2 offsets")
    if written:
        # Store the unsigned offset as int32. The flow kernel widens before adding.
        at = rows[:, 0].long()
        start[at, 0] = (start[at, 0].long() + written).int()
    return tree


def search(g: CompactGraph, ends: Tensor, size: int) -> CellSearch:
    """Stream disjoint edge ranges. Only chords and extra roots stay on the GPU."""
    from flash_ph.h2 import number

    trials = _root_trials(g)
    faces = ends.new_empty((size, 2))
    root = ends.new_empty(len(g.length))
    start = ends.new_zeros((len(g.length), 2))
    transfer = torch.cuda.Stream(device=ends.device)
    blocks, extra, positions, chords = [], [], [], []
    written = 0
    begin, batch = 0, _BATCH
    while begin < len(g.order):
        end = min(begin + batch, len(g.order))
        try:
            tree = _batch(g, begin, faces, root, start, written, trials, end)
        except TooMany:
            # No offsets have been shifted and nothing has been offloaded.
            # The next launch overwrites the same faces, roots and ranges.
            if end - begin == 1:
                raise
            batch = (end - begin) // 2
            continue
        begin = end
        if len(tree) <= _BATCH_RECORDS // 4:
            batch = min(2 * batch, _BATCH)
        if len(tree):
            edge, vertex, parent = tree.T
            at = ((edge >= 0) & (vertex == parent)).nonzero()[:, 0]
            extra.append(tree[at])
            positions.append(at + written)
            chords.append(tree[edge < 0])
            blocks.append(PackedTree(*(_offload(t, transfer) for t in pack(vertex, parent))))
            written += len(tree)
            del edge, vertex, parent
        del tree

    transfer.synchronize()
    g.order = g.choice = g.near_rank = ends.new_empty(0)
    if not written:
        empty = ends.new_empty((0, 3))
        empty_values = g.length[:0]
        return CellSearch(EdgeSearch(faces, empty, empty_values), root, start,
                          empty, empty, empty_values)
    if sum(map(len, chords)) > _MAX_CHORDS:
        raise MemoryError("Too many H2 chords for signed boundary keys")
    if sum(map(len, extra)) > _MAX_ROOTS:
        raise MemoryError("Too many triangles for signed H2 parent indices")
    roots = torch.cat(extra)
    at = torch.arange(len(roots), device=ends.device)
    first = EdgeSearch(faces, *number(g, ends, roots, at, lambda longest, *_: longest))
    cells = torch.cat(chords)
    cells[:, 0].bitwise_not_()
    cells = cells[cells[:, 0].argsort()]
    forest = HostForest(blocks, written, torch.cat(positions), roots)
    return CellSearch(first, root, start, forest, cells, g.length[cells[:, 0]])
