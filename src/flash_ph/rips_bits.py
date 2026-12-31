"""Growing adjacency bitmaps shared by the Rips H1 and H2 link searches."""
from __future__ import annotations

import math

import torch
from torch import Tensor
import triton

from flash_ph.edges import free_bytes, pair_squares
from flash_ph.graph import Graph
from flash_ph.kernels import critical as kernels

# Upper bound on graph size, initial edges per point, growth ratio,
# and the graph count and memory limits for each batch.
_BIT_POINTS = 32_768
FIRST = 16
RATIO = 1.04
_BIT_GRAPHS = 160
_BIT_BYTES = 1 << 32
# Allow for the stable sort of float64 lengths with int64 positions and its
# workspace, or the rank matrix, endpoints, witnesses and growing bitmaps.
_SUFFIX_BYTES = 72
# For two runs, keep the 8-byte input and the first half's 16-byte sorted
# pairs of (square, position). Only half the sort output and workspace
# are still needed. Free the original endpoints before either sort.
_SPLIT_BYTES = 8 + 16 // 2 + (_SUFFIX_BYTES - 8 - 8) // 2
_MERGE_CHUNK = 1 << 21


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


def _bounds(first: int, end: int) -> list[int]:
    graphs = math.ceil(math.log(end / first) / math.log(RATIO))
    return [first] + [round(first * (end / first) ** (g / graphs)) for g in range(1, graphs + 1)]


def bit_rows(graph: Graph):
    """Adjacency matrices of growing parts of a graph, as rows of bits.

    Yields ranks of edges, the number of the last matrix without each of them,
    and the matrices. The next one has the edge and at most 4% more edges.
    """
    n, end, device = graph.n, len(graph.length), graph.length.device
    words, first = (n + 31) // 32, min(FIRST * n, end)
    bounds = [0] + _bounds(first, end)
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
    if n > _BIT_POINTS or end * (2 * end / n - share * n) < work or end <= FIRST * n:
        return None
    if 8 * n * n + 2 * min(_BIT_BYTES, _BIT_GRAPHS * n * n // 8) > free_bytes(ends.device):
        return None
    return _ranks(n, ends)


def _ranks(n: int, ends: Tensor) -> Tensor:
    # n <= 32,768, so both flattened indices and ranks fit in int32.
    ranks = ends.new_full((n * n,), torch.iinfo(torch.int32).max)
    # Bound the temporary indices even for all pairs on 32,768 points.
    chunk = 1 << 23
    for start in range(0, len(ends), chunk):
        i, j = ends[start:start + chunk].T
        rank = torch.arange(start, start + len(i), dtype=torch.int32, device=ends.device)
        ranks[i * n + j] = rank
        ranks[j * n + i] = rank
    return ranks


def _ordered_pairs(points: Tensor, first: int, limit: float, *, split: bool = False) -> Tensor | None:
    """All edges in the order of Rips.is_witness, including ties."""
    n = len(points)
    # A row-major upper triangle gives Late.keys order without a second sort.
    i, j = torch.triu_indices(n, n, 1, dtype=torch.int32, device=points.device)
    squares = pair_squares(points, i, j)
    if not split or len(squares) < 2:
        values, order = squares.sort(stable=True)
        del squares
        if int(torch.searchsorted(values, limit)) != first or not values[-1].sqrt().float().isfinite():
            return None
        del values
        return torch.stack((i[order], j[order]), 1)

    # Regenerate the endpoints after sorting. Sort consecutive halves so
    # that all left-hand indices precede all right-hand ones on a tie.
    del i, j
    mid = len(squares) // 2
    left, lo = squares[:mid].sort(stable=True)
    right, hi = squares[mid:].sort(stable=True)
    del squares
    before = torch.searchsorted(left, limit) + torch.searchsorted(right, limit)
    if int(before) != first or not torch.maximum(left[-1], right[-1]).sqrt().float().isfinite():
        return None
    i, j = torch.triu_indices(n, n, 1, dtype=torch.int32, device=points.device)
    ends = i.new_empty((len(i), 2))
    for values, order, other, base in ((left, lo, right, 0), (right, hi, left, mid)):
        for start in range(0, len(values), _MERGE_CHUNK):
            stop = min(start + _MERGE_CHUNK, len(values))
            # Global rank is the local rank plus the number of preceding
            # entries in the other run. Only the right run counts ties.
            rank = torch.searchsorted(other, values[start:stop], right=base != 0)
            rank += torch.arange(start, stop, device=rank.device)
            at = order[start:stop] + base
            ends[rank, 0] = i[at]
            ends[rank, 1] = j[at]
    return ends


def connected_suffix(points: Tensor, first: int, limit: float) -> bool:
    """Certify nonempty connected links for every Rips edge after a prefix.

    The prefix contains exactly the edges with squared distances below limit.
    Only a rank matrix and growing adjacency bitmaps are needed to test the
    remaining links. A failed test leaves the ordinary graph growth in charge.
    The caller checks that no H2 class survives before using this certificate.
    """
    n = len(points)
    end = n * (n - 1) // 2
    if not 0 < first < end or n > _BIT_POINTS:
        return False
    free = free_bytes(points.device)
    if _SPLIT_BYTES * end > free:
        return False
    split = _SUFFIX_BYTES * end > free
    ends = _ordered_pairs(points, first, limit, split=split)
    if ends is None:
        return False
    ranks = _ranks(n, ends)
    # Reuse the H1 witness kernel. Only its success flag (first rank >= 0) matters.
    faces = ends.new_empty((end, 2))
    words = (n + 31) // 32
    lanes = triton.next_power_of_2(words)
    back = round(math.log(3) / math.log(RATIO))
    # At most 33 matrices including the initial one. At n = 32,768 this
    # keeps every bit index in signed int32, even in the last matrix.
    # Under the tighter budget also reduce the number of bitmaps held together.
    cap = 16 if split else 32
    held = min(_BIT_GRAPHS, cap, max(1, _BIT_BYTES // (4 * n * words) - 2))
    bounds = _bounds(first, end)
    base = ends.new_zeros((1, n, words))
    _add_bits(base, ends.new_zeros(first), *ends[:first].T)
    for g in range(0, len(bounds) - 1, held):
        limits = bounds[g:g + held + 1]
        start, stop = limits[0], limits[-1]
        if start == stop:
            continue
        bits = ends.new_zeros((len(limits), n, words))
        bits[0] = base[0]
        # Endpoints are already in rank order. Add only this batch of edges.
        edges = torch.arange(start, stop, dtype=torch.int32, device=points.device)
        index = torch.searchsorted(ends.new_tensor(limits), edges, right=True, out_int32=True)
        _add_bits(bits, index, *ends[start:stop].T)
        torch.cumsum(bits, 0, dtype=torch.int32, out=bits)
        kernels.connected_links[(len(edges),)](
            edges, ends, index.sub_(1), bits, ranks, faces, n, words, back,
            WORDS=lanes, TRIES=40, EXACT=False, num_warps=max(1, lanes // 256))
        left = (faces[start:stop, 0] < 0).nonzero()[:, 0].int() + start
        if len(left):
            # The exact pass reads 32 ranks per word. Use one thread
            # per word on wide links to limit per-thread local storage.
            kernels.connected_links[(len(left),)](
                left, ends, torch.zeros_like(left), bits[-1:], ranks, faces, n, words, 0,
                WORDS=lanes, TRIES=200, EXACT=True, num_warps=max(1, lanes // 32))
            if (faces[left, 0] < 0).any():
                return False
        base.copy_(bits[-1:])
        del bits, edges, index, left
    return True
