"""Solver selection, graph sizes and search budgets for automatic H0, H1 and H2.

Limits are squared distances in both filtrations. Sampling controls work.
The solvers still decide when all classes have been accounted for.
"""
from __future__ import annotations

from enum import Enum, auto
import math
from typing import NamedTuple

import torch
from torch import Tensor

from flash_ph import edges, rips_bits, rips_stream
from flash_ph.edges import pair_squares
from flash_ph.graph import Graph, build, table_size
from flash_ph.late import Late, TooMany

# Pairs from which a graph with a part of them is tried first, and the edges of that
# graph, in all and per point. With more than ``LARGE_PAIRS`` pairs, a graph of all is avoided
# as long as possible, and the next one has ``_PART`` edges per point.
TRIAL_PAIRS = 3 << 19
_FIRST = 1 << 18, 24
_PART = 128
LARGE_PAIRS = 1 << 25
# Memory of a graph and its search, in bytes per edge, with room to spare, and the share of
# the free memory that the largest graph may take.
_BYTES = 200
# The streamed search needs about 42 bytes per pair for the graph, 20 for
# per-edge state, and room for the tile table, chunk scratch and H2 reduction.
_STREAM_BYTES = 104
_STREAM_EDGES = 1 << 26
_SHARE = 0.7
# Number of points used to estimate when the remaining classes die.
_SAMPLE = 512

# Effective sizes after removing duplicates, outliers and constant axes.
COVER_MIN = 1 << 16
_COVER_MAX = 1 << 22
_WIDE_MIN, _WIDE_MAX = 1 << 17, 1 << 20
_WIDE_EDGES = 40
# Work budgets for the quick H1 extension and the H2 triangle search.
QUICK_BLOCKS = 1 << 21
QUICK_POINTS = 1 << 14
# A graph for H2 takes about 16 times longer than for H1. Allow the search
# for later triangles as much time as building the next graph.
_SEARCH = 16


class Strategy(Enum):
    """First attempt for a prepared point cloud. A heuristic never proves completion."""

    H0 = auto()
    H1 = auto()
    H2 = auto()
    REPLAY = auto()
    WIDE_RIPS_H1 = auto()
    PLANAR_CECH = auto()
    DENSE_CECH_H2 = auto()
    CECH_COVER = auto()
    RIPS_COVER = auto()


def strategy(
    late: Late, max_dim: int, *, unbounded: bool, replay: bool = False,
    has_outliers: bool = False, prefer_prefix: bool = False,
    cover_min: int = COVER_MIN,
) -> Strategy:
    """Choose the first attempt without allocating a graph.

    The unbounded flag records the request before relaxing large finite cutoffs.
    A Rips H2 cover only requires the effective cutoff to be infinite.
    The dense Čech prefix requires explicit opt-in from the public API.
    """
    if replay:
        return Strategy.REPLAY
    if not max_dim:
        return Strategy.H0
    rips = late.kind.lune
    if max_dim == 2 and not rips:
        if late.d < 3:
            return Strategy.PLANAR_CECH
        if prefer_prefix and late.d >= 4 and late.cutoff == math.inf:
            return Strategy.DENSE_CECH_H2
    if late.d == 3 and late.points.is_cuda:
        if rips and max_dim == 1 and unbounded and not has_outliers:
            return Strategy.WIDE_RIPS_H1
        if late.points.dtype == torch.float32 and cover_min <= late.n <= _COVER_MAX:
            if not rips and unbounded:
                return Strategy.CECH_COVER
            if rips and max_dim == 2 and late.cutoff == math.inf:
                return Strategy.RIPS_COVER
    return Strategy.H2 if max_dim == 2 else Strategy.H1


def rips_trial_size(late: Late) -> int | None:
    """A wider Rips H1 trial needs room for ties and quantile overshoot."""
    if _WIDE_MIN <= late.n <= _WIDE_MAX and late.usable:
        target = _WIDE_EDGES * late.n
        if 2 * target <= edge_budget(late.points):
            return target
    return None


class SuffixPlan(NamedTuple):
    blocks: float
    whole_graph: bool
    check_links: bool


def h2_suffix(late: Late, edge_count: int, whole_factor: int) -> SuffixPlan:
    """Budget the late scan and choose a fallback if its result is inconclusive."""
    n = late.n
    pairs = n * (n - 1) // 2
    fits = late.kind.lune and pairs <= min(LARGE_PAIRS, edge_budget(late.points))
    if fits and pairs <= whole_factor * edge_count:
        return SuffixPlan(2 * pairs, True, False)
    # The next graph targets four times the current number of edges.
    check = (late.kind.lune and late.cutoff == math.inf and not fits
             and pairs <= whole_factor * 4 * edge_count)
    return SuffixPlan(_SEARCH * blocks_for(4 * edge_count, n), False, check)


def first_size(n: int) -> int:
    """Number of edges sought in a trial graph."""
    return max(_FIRST[0], _FIRST[1] * n)


def edge_budget(points: Tensor) -> int:
    """Most edges of a graph that fit into memory."""
    return min((1 << 30) - 1, edges.free_bytes(points.device) // _BYTES)


def tiles(points: Tensor, limit: float) -> edges.Tiles:
    """Tiles that mark all pairs with a squared length below ``limit``, and few others."""
    most = edge_budget(points) if len(points) ** 2 // 2 > LARGE_PAIRS else LARGE_PAIRS
    return edges.near_tiles(points, limit, most)[0]


def build_graph(kind, points: Tensor, limit: float) -> Graph:
    """Graph of the pairs with a squared length below ``limit``."""
    return build(tiles(points, limit), points, lambda i, j: kind.lengths(points, i, j, limit))


def _can_stream(kind, points: Tensor) -> bool:
    n = len(points)
    return kind.lune and points.is_cuda and rips_bits._BIT_POINTS < n <= rips_stream.MAX_POINTS


def _stream_minimum(ordinary: int) -> int:
    """Avoid host staging on graphs with ample device headroom.

    On a smaller GPU start streaming as soon as the ordinary budget runs out.
    """
    return min(ordinary + 1, max(_STREAM_EDGES, int(_SHARE * ordinary)))


def _stream_budget(points: Tensor) -> int:
    return min((1 << 30) - 1, edges.free_bytes(points.device) // _STREAM_BYTES)


def build_h2_graph(kind, points: Tensor, limit: float) -> Graph | rips_stream.CompactGraph:
    """Choose from actual tile counts. Keep the bitmap and Čech paths unchanged."""
    if not _can_stream(kind, points):
        return build_graph(kind, points, limit)
    ordinary = edge_budget(points)
    marked, count, unsure = edges.near_tiles(points, limit, _stream_budget(points))
    if count >= _stream_minimum(ordinary) and table_size(len(points), count):
        builder = rips_stream.build
    else:
        edges.check_count(count - unsure, ordinary)
        builder = build
    return builder(marked, points, lambda i, j: kind.lengths(points, i, j, limit))


class LengthSample:
    """Estimated numbers of pairs below squared lengths, from a sample of the pairs."""

    def __init__(self, points: Tensor, cutoff: float):
        n = len(points)
        generator = torch.Generator(points.device).manual_seed(0)
        pair = torch.randint(n * (n - 1), (1 << 18,), device=points.device, generator=generator)
        i, j = pair // (n - 1), pair % (n - 1)
        j += j >= i
        self.squares = pair_squares(points, i.int(), j.int(), cutoff).sort().values
        self.share, self.cutoff = len(pair) / (n * (n - 1) / 2), cutoff
        self.found = int(torch.searchsorted(self.squares, math.inf))
        self.every = self.found / self.share

    def count(self, square: float) -> float:
        return int(torch.searchsorted(self.squares, square)) / self.share

    def quantile(self, count: float) -> float:
        """A limit with about ``count`` pairs below it, more if many lengths are equal."""
        if count * self.share >= self.found:
            return self.cutoff
        index = int(count * self.share)
        return min(float(self.squares[index]) * (1 + 1e-12), self.cutoff)


class InitialGraph(NamedTuple):
    """The first squared limit, critical edges beyond it and optional cached work.

    Unpack this result immediately so growing the graph releases the old buffers.
    A missing sample means the first limit is already the full cutoff.
    """
    limit: float
    tail: Tensor
    squares: Tensor
    lengths: LengthSample | None
    graph: Graph | None


def initial_graph(
    late: Late, *, prefer_prefix: bool = False, first_pairs: int | None = None,
) -> InitialGraph:
    """Limit of the first graph, all critical pairs from there on, and their squares.

    Also returns the sample of lengths, and the graph if there is one with this limit.
    ``first_pairs`` overrides the target for this trial graph alone.
    With ``prefer_prefix`` keep a sampled limit even for a majority of the pairs.
    This changes only where the first search ends. All later critical pairs are kept.
    """
    n, cutoff = late.n, late.cutoff
    none = torch.empty((0, 2), dtype=torch.int32, device=late.points.device)
    whole = InitialGraph(cutoff, none, none.new_empty(0, dtype=torch.float64), None, None)
    if n * (n - 1) // 2 <= TRIAL_PAIRS or not late.usable:
        return whole
    floor = first_size(n)
    first = floor if first_pairs is None else first_pairs
    lengths = LengthSample(late.points, cutoff)
    every, start = lengths.every, lengths.quantile(first)
    if every <= 8 * first or start == cutoff:
        return whole
    graph = build_graph(late.kind, late.points, start)
    try:
        # With many such pairs, critical ones are likely up to the greatest lengths.
        pairs, square = map(torch.cat, zip(*late.open_pairs(graph, start, int(every) // 16)))
    except TooMany:
        return whole
    square, order = square.sort(stable=True)
    pairs = pairs[order]
    # The last classes tend to die soon after the last critical edge. A few very long
    # ones often join outliers or distant clusters.
    few = n // 64 + 1
    critical, begin, size = none.new_empty(0, dtype=torch.int64), len(pairs), 1 << 13
    while begin and len(critical) < few:
        begin, end, size = max(0, begin - size), begin, 4 * size
        part = late.witnesses(pairs[begin:end], stop=True) < 0
        critical = torch.cat((part.nonzero()[:, 0] + begin, critical))

    def edges_past(k):
        """Edges of a graph that reaches a little beyond the k-th last critical pair."""
        # Use the ordinary floor to compare the cost of including outliers.
        # The wider trial already sets a lower bound on the limit via start.
        if k > len(critical):
            return floor
        return max(floor, late.kind.further * lengths.count(float(square[critical[-k]])))

    # It has all critical pairs, unless leaving out the last ``few`` makes it much smaller.
    count = edges_past(1) if edges_past(1) <= 4 * edges_past(few) else edges_past(few)
    if 2 * count > every:
        # If a graph of all is too large, more has to be done without lists.
        if every > LARGE_PAIRS:
            count = _PART * n
        elif not prefer_prefix or count >= every:
            return whole
    # Cap only oversized graphs. On a graph that fits, clipping a dense
    # prefix could put the last critical edge back outside the graph.
    if every > LARGE_PAIRS:
        count = min(count, LARGE_PAIRS // 2)
    limit = max(start, lengths.quantile(count))
    # The first graph will do if this one would have few more edges.
    if lengths.count(limit) < 1.25 * lengths.count(start):
        limit = start
    after = int(torch.searchsorted(square, limit))
    if after < begin:
        part = late.witnesses(pairs[after:begin], stop=True) < 0
        critical = torch.cat((part.nonzero()[:, 0] + after, critical))
    critical = critical[critical >= after]
    return InitialGraph(limit, pairs[critical], square[critical], lengths,
                        graph if limit == start else None)


def last_death(kind, points: Tensor, cutoff: float, bars) -> float:
    """All classes that a sample of the points shows are dead below this square.

    ``bars`` gives merge lengths and the bars of each dimension. Only the last one counts.

    A cycle through points of the sample that bounds there also bounds in the whole
    cloud. So this is a bound for its class, and a good guess for others. Zero without a
    sample, or if one of its classes lives on.
    """
    if len(points) < 2 * _SAMPLE:
        return 0.0
    generator = torch.Generator(points.device).manual_seed(0)
    some = torch.randperm(len(points), device=points.device, generator=generator)
    some = some[:_SAMPLE].sort().values
    last = bars(Late(kind, points[some], cutoff))[-1][:, 1]
    if not len(last) or last.isinf().any():
        return 0.0
    # Above all triangles of this value, which may have been rounded.
    last = last.max()
    return kind.square(float(torch.nextafter(last, last.new_tensor(math.inf))))


def blocks_for(E: float, n: int) -> float:
    """Blocks of points that a scan reads in the time that a graph with E edges takes.

    An edge takes as long as one block, and more if points have many neighbours.
    """
    return min(E * (1 + E / n / 200), 1 << 30)


class Extension(NamedTuple):
    """Late search stops, block budget and optional next squared graph limit."""
    stops: tuple[float, ...]
    blocks: float
    next_limit: float | None


def h1_extension(late: Late, pairs, E: int, limit: float, lengths: LengthSample, solve) -> Extension:
    """What to do if classes are left at the limit of a graph with E edges.

    Returns the squares up to which later triangles are searched, one after the other, how
    many blocks of points that may read, and the limit of the next graph if it needs more.
    Without memory for a larger graph, the search has no bound and that limit is None.
    """
    kind, n, cutoff = late.kind, late.n, late.cutoff
    # Most classes die soon after the last one started.
    count = 4 * lengths.count(limit)
    if pairs.births[-1] >= E:
        count = max(count, kind.further * lengths.count(kind.square(float(pairs.birth[-1]))))
    longer = lengths.quantile(count)
    # A sample may tell when those die that started long ago. Later triangles do not matter.
    guess = last_death(kind, late.points, cutoff, solve)
    left = pairs.birth[(pairs.killer < 0) & (pairs.births < E)]
    if len(left) and kind.square(float(left[-1])) < limit / 4:
        longer = max(longer, guess)
    stops = (guess, cutoff) if limit < guess < cutoff else (cutoff,)
    room = _SHARE * edge_budget(late.points) if n * n // 2 > LARGE_PAIRS else math.inf
    largest = lengths.quantile(room)
    if limit >= largest:
        return Extension(stops, math.inf, None)
    most = blocks_for(min(lengths.count(longer), room), n)
    if not limit < longer < lengths.quantile(0.9 * lengths.every):
        longer = cutoff
    return Extension(stops, most, min(longer, largest))


def next_h2_limit(
    late: Late, limit: float, edges: int, lengths: LengthSample, alive: Tensor, solve,
) -> float:
    """Advance strictly, using the cutoff if ties prevent a larger sampled limit."""
    more = lengths.quantile(4 * edges)
    if len(alive) and late.kind.square(float(alive.max())) < limit / 4:
        more = max(more, last_death(late.kind, late.points, late.cutoff, solve))
    return min(more, late.cutoff) if more > limit else late.cutoff
