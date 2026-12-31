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
import triton

from flash_ph import edges, h1, planner, rips_bits
from flash_ph._h1_pairs import LOW, cancel_pairs, killing_triangles
from flash_ph.edges import pair_squares
from flash_ph.geometry import CellSearch as Search
from flash_ph.graph import Graph, build
from flash_ph.kernels import h2 as kernels
from flash_ph.late import Late
from flash_ph.rips_stream import HostForest, PackedTree

# Initial space per column for pending triangles and output entries.
_STACK = 128
# Reissuing a small batch avoids filtering and merging the completed columns.
# Limit such retries to 64 MiB of int64 stack entries.
_FULL_RETRY = 1 << 23
# Fewest tetrahedra in the first part of the second reduction.
_FIRST = 512
# A graph takes about this many times longer than for H1. The search for later triangles may
# take as long as the next graph.
_SEARCH = 16
# Largest number of pairs for each edge of the graph if all of them are searched at once.
_WHOLE = 32

# Below this size, building only the usual short prefixes is inexpensive.
_COVER_MIN = 1 << 16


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


def _join_columns(pieces: list[Tensor], count: int) -> Tensor:
    """Each column finished in exactly one sorted piece. Restore column order."""
    if len(pieces) == 1:
        return pieces[0]
    # Empty columns have zero length. No two pieces can set the same interval.
    begin, end = pieces[0].new_zeros((2, count))
    for keys in pieces:
        kernels.column_bounds[(triton.cdiv(len(keys), 256),)](
            keys, begin, end, len(keys), BLOCK=256)
    # The cumulative length gives each column's new exclusive end. Its
    # displacement is the same at every position in the original interval.
    shift = (end - begin).cumsum(0) - end
    result = pieces[0].new_empty(sum(map(len, pieces)))
    for keys in pieces:
        kernels.place_columns[(triton.cdiv(len(keys), 256),)](
            keys, shift, result, len(keys), BLOCK=256)
    return result


def _flow(graph: Graph, ends: Tensor, search: Search, cells: Tensor) -> Tensor:
    """Boundaries of tetrahedra as keys ``column << 32 | triangle``, without parents.

    Double the stack on overflow. For large retries, keep completed columns
    and only restart the columns whose stacks filled.
    """
    packed = isinstance(search.tree, PackedTree)
    tree, high = search.tree if packed else (search.tree, None)
    first = max(4, _STACK)
    batch = max(1, h1._MAX_ENTRIES // first)
    done = []
    for begin in range(0, len(cells), batch):
        group = cells[begin:begin + batch]
        pending = [(None, first)]
        pieces = []
        while pending:
            ids, size = pending.pop()
            part = group if ids is None else group[ids]
            stack = ends.new_zeros((len(part), size), dtype=torch.long)
            lost = ends.new_zeros(len(part) + 1)
            kernels.flow[(len(part),)](
                part, ends, search.root, search.start, tree, high, *graph.lookup(), ids, stack, size,
                lost, LOOKUP=len(graph.table) > 0, num_warps=1)
            status = int(lost[0])
            if status > 1:
                raise RuntimeError("H2 gradient is inconsistent, please report this input")
            if status:
                larger = 2 * size
                if larger >= 1 << 31:
                    raise MemoryError("Too many entries in one H2 boundary")
                if len(part) == 1 or len(part) * larger <= min(_FULL_RETRY, h1._MAX_ENTRIES):
                    del stack
                    pending.append((ids, larger))
                    continue
                failed = lost[1:].nonzero()[:, 0]
                retry = failed if ids is None else ids[failed]
                limit = max(1, h1._MAX_ENTRIES // larger)
                pending.extend((chunk, larger) for chunk in retry.split(limit))
                if len(failed) == len(part):
                    del stack
                    continue
                # A failed column may already have written terminal faces.
                stack.index_fill_(0, failed, 0)
            keys = stack[stack < 0]
            del stack
            if len(keys):
                keys = cancel_pairs(keys.bitwise_not_())
                if len(keys):
                    pieces.append(keys)
            del keys
        if pieces:
            done.append(_join_columns(pieces, len(group)).add_(begin << 32))
            pieces.clear()
    if not done:
        return ends.new_empty(0, dtype=torch.long)
    return done[0] if len(done) == 1 else torch.cat(done)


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
    fits = kind.lune and pairs <= min(planner.LARGE_PAIRS, planner.edge_budget(late.points))
    few = fits and pairs <= _WHOLE * E
    most = 2 * pairs if few else _SEARCH * planner.blocks_for(4 * E, n)
    found = h1._beyond(graph, limit, late, most, kind.critical_triangles)
    if found is not None:
        return not len(found[1])
    if not few:
        # The next graph targets four times as many edges. If the full
        # graph exceeds either limit, the cheaper connectivity check may
        # still fit. It has its own workspace guard.
        if kind.lune and late.cutoff == math.inf and not fits and pairs <= _WHOLE * 4 * E:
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


def _covered_diagrams(late: Late):
    """A single graph when the 3D covering bound fits the device budget.

    This is a sufficient stopping condition, never a user cutoff. Reject
    a loose cover before expanding the tiles, and keep the original Late
    object intact for the ordinary search if any classes are still open.
    """
    from flash_ph._rips_cover import prefix_limit

    points = late.points
    # These estimates only select a schedule. Count marked pairs before
    # building neighbour lists and leave room for projection retries.
    budget = min(320 * late.n, 3 * planner.edge_budget(points) // 4)
    if budget < 128 * late.n:
        return None
    limit = prefix_limit(points.detach().cpu().numpy())
    if limit is None:
        return None
    tiles, count, _ = edges.near_tiles(points, limit, budget)
    if count > budget:
        return None
    graph = build(tiles, points, lambda i, j: late.kind.lengths(points, i, j, limit))
    del tiles
    empty = graph.order.new_empty((0, 2))
    result = _reduce(graph, limit, late.until(limit), empty, graph.length.new_empty(0))
    merges, first, second = result
    if len(merges) != late.n - 1 or first[:, 1].isinf().any() or second[:, 1].isinf().any():
        return None
    return result


def h0_h1_h2(late: Late, *, prefer_prefix: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Values at which components merge, ascending, and the unsorted H1 and H2 bars.

    Beside the rules for ``h1.py``, ``late.kind`` has a search ``tetrahedra``.
    """
    kind, points, cutoff = late.kind, late.points, late.cutoff
    if not kind.lune and late.d < 3:
        # A union of balls in the plane has no H2.
        merges, first = h1.h0_h1(late)
        return merges, first, first[:0]
    if (kind.lune and cutoff == math.inf and late.d == 3
            and _COVER_MIN <= late.n <= 1 << 22 and points.is_cuda
            and points.dtype == torch.float32):
        try:
            result = _covered_diagrams(late)
        except (MemoryError, OverflowError, torch.cuda.OutOfMemoryError):
            # An edge in the optional longer graph may exceed float32,
            # even when all the reported deaths would fit.
            # Release the exception frame and all optional workspace first.
            pass
        else:
            if result is not None:
                return result
    # Even a modest suffix can supply many candidate tetrahedra. Keep the
    # sampled prefix only for unbounded higher-dimensional Čech H2. The
    # usual search below must still prove that the suffix can be skipped.
    prefer_prefix = prefer_prefix and not kind.lune and late.d >= 4 and cutoff == math.inf
    if prefer_prefix:
        limit, tail, square, lengths, graph = planner.initial_graph(late, prefer_prefix=True)
    else:
        limit, tail, square, lengths, graph = planner.initial_graph(late)
    while True:
        graph = graph or planner.build_h2_graph(kind, points, limit)
        result = _reduce(graph, limit, late, tail, kind.value(square))
        alive = result[2][result[2][:, 1].isinf(), 0]
        if limit == cutoff:
            return result
        if not len(alive):
            try:
                if _settled(late, graph, limit):
                    return result
            except torch.cuda.OutOfMemoryError:
                # The optional suffix proof holds the prefix in memory.
                # Treat an allocation failure as an inconclusive proof.
                if not prefer_prefix or late.n * (late.n - 1) // 2 > planner.LARGE_PAIRS:
                    raise
        # Budget the next graph after releasing the previous adjacency.
        edge_count = len(graph.length)
        graph = None
        limit = planner.next_h2_limit(late, limit, edge_count, lengths, alive, h0_h1_h2)
        keep = square >= limit
        tail, square = tail[keep], square[keep]
