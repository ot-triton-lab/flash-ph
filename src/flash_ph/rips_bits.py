"""Growing adjacency bitmaps shared by the Rips H1 and H2 link searches."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from flash_ph.edges import free_bytes
from flash_ph.graph import Graph

# Upper bound on graph size, initial edges per point, growth ratio,
# and the graph count and memory limits for each batch.
_BIT_POINTS = 32_768
FIRST = 16
RATIO = 1.04
_BIT_GRAPHS = 160
_BIT_BYTES = 1 << 32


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
    words, first = (n + 31) // 32, min(FIRST * n, end)
    graphs = math.ceil(math.log(end / first) / math.log(RATIO))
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
    if n > _BIT_POINTS or end * (2 * end / n - share * n) < work or end <= FIRST * n:
        return None
    if 8 * n * n + 2 * min(_BIT_BYTES, _BIT_GRAPHS * n * n // 8) > free_bytes(ends.device):
        return None
    ranks = ends.new_full((n * n,), torch.iinfo(torch.int32).max)
    i, j = ends.long().T
    rank = torch.arange(end, dtype=torch.int32, device=ends.device)
    ranks[i * n + j] = rank
    ranks[j * n + i] = rank
    return ranks
