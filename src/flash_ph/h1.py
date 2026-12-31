"""Joint H0 and H1 of a Rips or Čech filtration on CUDA from a part of its edges.

An edge is critical if it joins two components or starts an H1 class. Every other edge pq comes
with a triangle pqs of the same value, where s is a witness, and the path ps + sq can
replace pq in later boundaries. Few triangles are needed besides these. Then:

1. All pairs below a limit become edges of a graph with sorted neighbour lists. A
   search per edge finds a witness and the needed triangles (``rips_h1.py``, ``cech.py``).
2. Replacing edges by paths turns the boundary of a needed triangle into a sum of
   births. This is the gradient flow of a discrete Morse function.
3. The small matrix of births and triangles gives the pairs (``_h1_pairs.py``).

The limit starts small. Suppose that no H1 class is left at the limit, and that every
later critical edge joins two components. All other later edges come with a triangle, so
no class ever starts again, and only these edges still change H0. If classes are left,
for example around outliers, ``late.py`` searches the triangles that end them without
lists. If that would take too long, a larger graph follows.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from flash_ph import planner
from flash_ph._h1_pairs import LOW, cancel_pairs, killing_triangles
from flash_ph.geometry import EdgeSearch as Search
from flash_ph.boruvka import spanning_forest
from flash_ph.graph import Graph
from flash_ph.kernels import gradient as kernels
from flash_ph.late import Late, TooMany, emit

# Fewest late triangles in the first part whose boundaries are computed.
_SOME = 1 << 12
# Entries for one triangle in the program that computes boundaries, a power of two from 4 on,
# and those held at once if triangles need more.
_SLOTS = 32
_MAX_ENTRIES = 1 << 27


def boundaries(faces: Tensor, triangles: Tensor) -> Tensor:
    """Births in the boundaries of triangles, as keys ``row << 32 | birth``.

    In ``faces``, births stand for themselves, and the last row for a sum without terms.
    """
    nothing, T = len(faces) - 1, len(triangles)
    key = emit(lambda *out: T and kernels.births_in_boundaries[(T,)](
        faces, triangles, *out, nothing, SLOTS=_SLOTS, num_warps=1),
        1, faces.device, max(1 << 12, 8 * T), torch.int64)[:, 0]
    # Rows that are too long have a key with ``nothing`` instead.
    lost = (key & LOW) == nothing
    if not lost.any():
        return key
    done, left = [key[~lost]], key[lost] >> 32
    todo = [(0, len(left))]
    while todo:
        begin, end = todo.pop()
        row = left[begin:end]
        part = triangles[row]
        edge = torch.cat((faces[part[:, 0].long()], part[:, 1:]), dim=1)
        # Several triangles that need too many entries at once are split.
        most = _MAX_ENTRIES // 8 if end - begin > 1 else math.inf
        key = _flow(faces, (row[:, None] << 32 | edge).flatten(), most)
        if key is None:
            middle = (begin + end) // 2
            todo += [(begin, middle), (middle, end)]
        else:
            done.append(key)
    return torch.cat(done)


def _flow(faces: Tensor, key: Tensor, most: float = math.inf) -> Tensor | None:
    """Replace the edges in keys ``row << 32 | edge`` until only births are left."""
    nothing = len(faces) - 1
    key = cancel_pairs(key[(key & LOW) != nothing])
    while len(key):
        edge = key & LOW
        if (faces[edge, 0] == edge).all():
            break
        if len(key) > most:
            return None
        # Several steps at once save sorts, which matters if there are few keys.
        after = edge
        for _ in range(min(6, max(3, 20 - len(key).bit_length()))):
            after = faces[after.long()].flatten(1)
        key = cancel_pairs(((key - edge)[:, None] + after)[after != nothing])
    return key


def _beyond(graph: Graph, limit: float, late: Late, most: float, search=None):
    """Needed triangles with values from ``limit`` on, or None if that takes too long.

    A ``search`` on listed pairs may replace ``late_triangles``. The longest edges have at least 3/4 of that value for Čech, and all of it for Rips.
    The points near each such pair that near neighbours leave are scanned, in all at most
    ``most`` blocks of them. Returns the corners and the values, ascending.
    """
    parts = (late.kind.settle(late, pairs) for pairs, _ in late.open_pairs(
        graph, limit * late.kind.shortest, most / 16, owner=True))
    try:
        if most < math.inf:
            parts = list(parts)
            if sum(map(late.work, parts)) > most:
                return None
        corners, square = map(torch.cat, zip(*(
            (search or late.kind.late_triangles)(late, pairs) for pairs in parts)))
    except TooMany:
        return None
    keep = square >= limit
    square, order = square[keep].sort(stable=True)
    value = late.kind.value(square)
    if value.isinf().any():
        raise OverflowError("some values of the diagrams exceed float32")
    return corners[keep][order], value


def _late_boundaries(
    late: Late, graph: Graph, tail: Tensor, faces: Tensor, corners: Tensor,
) -> Tensor:
    """Births in the boundaries of late triangles, given by their corners.

    In ``faces``, pair k of ``tail`` follows the edges of the graph. Other pairs get rows
    there as well, with the edges to a witness, which are shorter.
    """
    n, E, nothing = graph.n, len(graph.length), len(faces) - 1
    known, order = late.keys(*tail.T).sort()
    p, q, r = corners.T.contiguous()
    pair = torch.cat((late.keys(p, q), late.keys(p, r), late.keys(q, r)))
    rows, last = [], nothing
    while len(pair):
        pair, back = pair.unique(return_inverse=True)
        i, j = (pair // n).int(), (pair % n).int()
        number = graph.ranks(i, j)
        if len(tail):
            at = torch.searchsorted(known, pair).clamp_max(len(tail) - 1)
            number = torch.where((number < 0) & (known[at] == pair), E + order[at], number)
        new = (number < 0).nonzero()[:, 0]
        number[new] = torch.arange(last, last + len(new), device=pair.device).to(number.dtype)
        last += len(new)
        if last >= 1 << 31:
            raise TooMany
        rows.append(number[back].int())
        i, j = i[new], j[new]
        m = late.witnesses(torch.stack((i, j), 1)) if len(new) else i
        if (m < 0).any():
            raise RuntimeError("H1 gradient is inconsistent, please report this input")
        pair = torch.cat((late.keys(i, m), late.keys(j, m)))
    if not rows:
        return pair
    more = [row.view(2, -1).T for row in rows[1:]]
    faces = torch.cat((torch.where(faces == nothing, last, faces)[:-1], *more,
                       faces.new_full((1, 2), last)))
    return boundaries(faces, rows[0].view(3, -1).T.contiguous())


class Pairs(NamedTuple):
    """Pairs of births and triangles so far.

    ``merges`` has the values at which components merge. Births have the numbers ``births``
    in ``faces`` and the values ``birth``. The triangles have ascending ``value``, their
    boundaries as keys, and ``killer`` tells which one ends each class, or -1.
    """
    merges: Tensor
    faces: Tensor
    births: Tensor
    birth: Tensor
    boundary: Tensor
    value: Tensor
    killer: Tensor

    def add(self, late: Late, graph: Graph, tail: Tensor, corners: Tensor, value: Tensor) -> Pairs:
        """The same with later triangles, given by their corners.

        Those after the end of the last class do not matter. On a circle they are many.
        """
        pairs, begin, size = self, 0, _SOME + 4 * int((self.killer < 0).sum())
        while begin < len(value) and not pairs.done():
            part = slice(begin, begin + size)
            boundary = torch.cat((pairs.boundary, (len(pairs.value) << 32) + _late_boundaries(
                late, graph, tail, self.faces, corners[part])))
            total = torch.cat((pairs.value, value[part]))
            killer = killing_triangles(self.births, boundary, len(self.faces), len(total))
            pairs = pairs._replace(boundary=boundary, value=total, killer=killer)
            begin, size = begin + size, 4 * size
        return pairs

    def done(self) -> bool:
        return bool((self.killer >= 0).all())


def pair_edges(graph: Graph, tail: Tensor, later: Tensor, search: Search) -> Pairs:
    """Pairs from the search in a graph.

    Critical edges beyond the graph have their ends in ``tail`` and values in ``later``.
    Their numbers follow the ranks of the edges. In ``search.faces``, births get their own
    number, and critical edges that join components no longer lead anywhere.
    """
    E, device = len(graph.length), tail.device
    nothing = E + len(tail)
    faces, triangles, value = search
    critical = (faces[:E, 0] < 0).nonzero()[:, 0]
    size = torch.cat((graph.length[critical], later))
    joins = spanning_forest(*torch.cat((graph.ends(critical), tail)).T.contiguous(), graph.n)
    starts = torch.ones_like(size, dtype=torch.bool)
    starts[joins] = False
    births = torch.cat((critical, torch.arange(E, nothing, device=device)))[starts]

    # Births stand for themselves, and the last row for a sum without terms.
    faces[critical] = nothing
    faces[E:] = nothing
    faces[births, 0] = births.int()
    boundary = boundaries(faces, triangles)
    killer = killing_triangles(births, boundary, nothing + 1, len(value))
    return Pairs(size[joins], faces, births, size[starts], boundary, value, killer)


def _extend(
    pairs: Pairs, graph: Graph, begin: float, stops: tuple, late: Late, tail: Tensor, most: float,
) -> Pairs | None:
    """Add the late triangles up to each of ``stops`` in turn, until no class is left.

    None if that takes more than ``most`` blocks of points.
    """
    for stop in stops:
        beyond = _beyond(graph, begin, late.until(stop), most)
        if not beyond:
            return None
        pairs, begin = pairs.add(late, graph, tail, *beyond), stop
        if pairs.done():
            break
    return pairs


def covered_diagrams(graph: Graph, prefix: Late) -> tuple[Tensor, Tensor]:
    """Reduce a certified Čech prefix with no critical tail."""
    search = prefix.kind.search(graph, prefix.cutoff, len(graph.length) + 1)
    tail = graph.order.new_empty((0, 2))
    pairs = pair_edges(graph, tail, graph.length.new_empty(0), search)
    return pairs.merges, intervals(pairs.birth, pairs.killer, pairs.value)


def unbounded_rips_3d(late: Late) -> tuple[Tensor, Tensor]:
    """Try a wider first graph to avoid having to search a second one."""
    target = planner.rips_trial_size(late)
    if target is not None:
        try:
            # The quantile can overshoot, especially on a large tie group.
            # Keep any cached work for this attempt out of the fallback.
            return h0_h1(late.until(late.cutoff), first_pairs=target)
        except (MemoryError, OverflowError, torch.cuda.OutOfMemoryError):
            # Leave the exception frame before retrying the ordinary plan.
            pass
    return h0_h1(late)


def h0_h1(late: Late, *, first_pairs: int | None = None) -> tuple[Tensor, Tensor]:
    """Values at which components merge, ascending, and the unsorted H1 bars.

    ``late`` has the points and the cutoff, and searches pairs that a graph leaves out.
    ``late.kind`` has the rules of the filtration:

    - ``value`` of an edge from its square, back with ``square``, and the values of listed
      pairs with ``lengths``, infinite from a square on,
    - ``search`` for the edges of a graph, which returns a ``Search``,
    - ``late_triangles``, ``settle`` and ``is_witness`` for pairs of points,
    - for ``late.py``: whether witnesses are the points of the ``lune``, closer to both ends
      of a pair than these are to each other, or else of its ball, the largest ``wide`` in
      ``kernels/late.py`` as ``most``, and whether the cutoff makes it smaller, ``capped``,
    - ``further``, how many more edges than up to the last critical one end all classes,
    - ``shortest``, the least square of the longest edge of a triangle by its value.
    """
    kind, cutoff = late.kind, late.cutoff
    if first_pairs is None:
        limit, tail, tail_square, lengths, graph = planner.initial_graph(late)
    else:
        limit, tail, tail_square, lengths, graph = planner.initial_graph(late, first_pairs=first_pairs)
    while True:
        graph = graph or planner.build_graph(kind, late.points, limit)
        E = len(graph.length)
        pairs = pair_edges(graph, tail, kind.value(tail_square),
                           kind.search(graph, limit, E + len(tail) + 1))
        if limit == cutoff or pairs.done():
            break
        # Few points get a short search for the triangles that end the other classes first.
        found = late.n <= planner.QUICK_POINTS and _extend(
            pairs, graph, limit, (cutoff,), late, tail, planner.QUICK_BLOCKS)
        if not found:
            stops, most, longer = planner.h1_extension(late, pairs, E, limit, lengths, h0_h1)
            found = _extend(pairs, graph, limit, stops, late, tail, most)
        if found:
            pairs = found
            break
        if longer is None:
            raise MemoryError("Exact H1 needs too many edges, please set a smaller cutoff")
        limit, graph, pairs = longer, None, None
        keep = tail_square >= limit
        tail, tail_square = tail[keep], tail_square[keep]
    return pairs.merges, intervals(pairs.birth, pairs.killer, pairs.value)


def intervals(birth: Tensor, killer: Tensor, value: Tensor) -> Tensor:
    """Bars for given births, with infinite death where the killer is -1."""
    death = torch.full_like(birth, torch.inf)
    dies = killer >= 0
    death[dies] = value[killer[dies]]
    return torch.stack((birth, death), dim=1)
