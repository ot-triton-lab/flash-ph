"""H2 of Rips and Čech filtrations on CUDA, by the same plan as ``h1.py``.

1. A search per edge finds a parent for each triangle, the triangles without one,
   which ``h1.py`` needs too, and some tetrahedra (``rips_h2.py``, ``cech_h2.py``).
   Triangle pqx with parent y is paired with tetrahedron pqxy: in later boundaries, the
   other three faces replace it. The boundaries of all tetrahedra are then sums of those
   that the search returns and of older ones.
2. The triangles without a parent that end no H1 class start an H2 class each. Every set
   of them comes from just one cycle, so the boundaries of the tetrahedra, restricted
   to these births, give the pairs.
3. Without a cutoff the graph grows until no H2 class is left and no later triangle can
   end an H1 class or start an H2 class.

ALGORITHM.md has the proofs.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from flash_ph import h1, planner, rips_bits
from flash_ph._h1_pairs import LOW, cancel_pairs, killing_triangles
from flash_ph.edges import pair_squares
from flash_ph.geometry import CellSearch as Search
from flash_ph.graph import Graph, build
from flash_ph.kernels import h2 as kernels
from flash_ph.late import Late
from flash_ph.rips_stream import HostForest, PackedTree

# Initial space per column for pending triangles and output entries.
_STACK = 128
# Fewest tetrahedra in the first part of the second reduction.
_FIRST = 512
# A graph takes about this many times longer than for H1. The search for later triangles may
# take as long as the next graph.
_SEARCH = 16
# Largest number of pairs for each edge of the graph if all of them are searched at once.
_WHOLE = 32


def number(graph: Graph, ends: Tensor, tree: Tensor, at: Tensor, value) -> tuple[Tensor, Tensor]:
    """Number the triangles without a parent, which are rows ``at`` of ``tree``.

    Returns their edges and values, ascending. ``value`` computes them from three lengths.
    """
    edge, x, parent = tree.T
    at = at[(edge[at].long() << 32 | x[at]).argsort()]
    e, v = edge[at], x[at]
    p, q = ends[e].T.contiguous()
    triangles = torch.stack((e, graph.ranks(p, v), graph.ranks(q, v)), 1)
    size, order = value(*graph.length[triangles.T]).sort(stable=True)
    parent[at[order]] = ~torch.arange(len(at), device=ends.device, dtype=torch.int32)
    return triangles[order], size


def _flow(graph: Graph, ends: Tensor, search: Search, cells: Tensor) -> Tensor:
    """Boundaries of tetrahedra as keys ``column << 32 | triangle``, without parents.

    If any column runs out of space, repeat with twice the stack.
    """
    packed = isinstance(search.tree, PackedTree)
    tree, high = search.tree if packed else (search.tree, None)
    size, begin = max(4, _STACK), 0
    done = [ends.new_empty(0, dtype=torch.long)]
    while begin < len(cells):
        part = cells[begin:begin + max(1, h1._MAX_ENTRIES // size)]
        stack = ends.new_zeros((len(part), size), dtype=torch.long)
        lost = ends.new_zeros(1)
        kernels.flow[(len(part),)](
            part, ends, search.root, search.start, tree, high, *graph.lookup(), stack, size,
            lost, LOOKUP=len(graph.table) > 0, num_warps=1)
        status = int(lost)
        if status > 1:
            raise RuntimeError("H2 gradient is inconsistent, please report this input")
        if status:
            del stack
            size *= 2
            if size >= 1 << 31:
                raise MemoryError("Too many entries in one H2 boundary")
        else:
            # The next batch and the sort may each need another large buffer.
            keys = stack[stack < 0]
            del stack
            done.append((begin << 32) + cancel_pairs(keys.bitwise_not_()))
            del keys
            begin += len(part)
    return torch.cat(done)


def _reduce(graph: Graph, limit: float, late: Late, tail: Tensor, later: Tensor):
    """Merge values and bars of a graph, with the later critical edges for H0 and H1."""
    E = len(graph.length)
    ends = graph.ends(slice(E))
    search = late.kind.tetrahedra(graph, ends, limit, E + len(tail) + 1)
    pairs = h1.pair_edges(graph, tail, later, search.edges)
    first = h1.intervals(pairs.birth, pairs.killer, pairs.value)
    merges = pairs.merges

    starts = torch.ones_like(search.edges.value, dtype=torch.bool)
    starts[pairs.killer[pairs.killer >= 0]] = False
    births = starts.nonzero()[:, 0]
    if isinstance(search.tree, HostForest):
        # An intermediate prefix still needs length and near for the late search.
        # On the last graph free them before restoring the parent records.
        del pairs
        if limit == late.cutoff:
            graph.length = graph.length.new_empty(0)
            graph.near = ends.new_empty(0)
        search = search._replace(edges=search.edges._replace(faces=ends.new_empty(0)))
        search = search._replace(tree=search.tree.restore())

    def columns(begin, end):
        boundary = _flow(graph, ends, search, search.cells[begin:end])
        return boundary[starts[boundary & LOW]]

    killer = _killers(births, len(starts), len(search.cells), columns)
    return merges, first, h1.intervals(search.edges.value[births], killer, search.value)


def _killers(births: Tensor, rows: int, count: int, columns, *, compact=False) -> Tensor:
    """Reduce prefixes of the projected columns until no H2 class survives."""
    killer = torch.full_like(births, -1)
    parts, done, more = [], 0, _FIRST + 2 * len(births)
    while done < count and (killer < 0).any():
        end = min(count, done + more)
        parts.append((done << 32) + columns(done, end))
        done, more = end, 4 * more
        killer = killing_triangles(births, torch.cat(parts), rows, done, compact=compact)
    return killer


def _settled(late: Late, graph: Graph, limit: float) -> bool:
    """Prove that no triangle from the limit on can end an H1 or start an H2 class."""
    kind, n, E = late.kind, late.n, len(graph.length)
    pairs = n * (n - 1) // 2
    few = kind.lune and pairs <= min(planner.LARGE_PAIRS, _WHOLE * E, planner.edge_budget(late.points))
    most = 2 * pairs if few else _SEARCH * planner.blocks_for(4 * E, n)
    found = h1._beyond(graph, limit, late, most, kind.critical_triangles)
    if found is not None:
        return not len(found[1])
    if not few:
        # The next graph targets four times as many edges. If that brings
        # all pairs within reach, try certifying the suffix without building
        # its link forests. If the extra workspace does not fit, grow as usual.
        if (kind.lune and late.cutoff == math.inf
                and planner.LARGE_PAIRS < pairs <= _WHOLE * 4 * E):
            try:
                return rips_bits.connected_suffix(late.points, E, limit)
            except torch.cuda.OutOfMemoryError:
                pass
        return False
    # On closed surfaces, the links of long pairs are wide and have no centre. Then the search
    # for H1 in a graph of all pairs is faster, with rows of bits. Later edges must have the
    # order in which the critical ones were found, by float64 squares. It differs for equal ones.
    whole = build(planner.tiles(late.points, late.cutoff), late.points,
                  lambda i, j: pair_squares(late.points, i, j, late.cutoff))
    later, length = whole.length[E:], kind.value(whole.length)
    if (later[1:] == later[:-1]).any() or length[-1:].isinf().any():
        return False
    whole = whole._replace(length=length)
    triangles = kind.search(whole, late.cutoff, len(length) + 1).triangles
    return not (triangles[:, 0] >= E).any()


def h0_h1_h2(late: Late) -> tuple[Tensor, Tensor, Tensor]:
    """Values at which components merge, ascending, and the unsorted H1 and H2 bars.

    Beside the rules for ``h1.py``, ``late.kind`` has a search ``tetrahedra``.
    """
    kind, points, cutoff = late.kind, late.points, late.cutoff
    if not kind.lune and late.d < 3:
        # A union of balls in the plane has no H2.
        merges, first = h1.h0_h1(late)
        return merges, first, first[:0]
    limit, tail, square, lengths, graph = planner.initial_graph(late)
    while True:
        graph = graph or planner.build_h2_graph(kind, points, limit)
        result = _reduce(graph, limit, late, tail, kind.value(square))
        alive = result[2][result[2][:, 1].isinf(), 0]
        if limit == cutoff or not len(alive) and _settled(late, graph, limit):
            return result
        # Budget the next graph after releasing the previous adjacency.
        edge_count = len(graph.length)
        graph = None
        limit = planner.next_h2_limit(late, limit, edge_count, lengths, alive, h0_h1_h2)
        keep = square >= limit
        tail, square = tail[keep], square[keep]
