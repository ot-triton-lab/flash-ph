"""Triton kernels that classify the links of all edges of a Rips filtration.

The link of edge ab holds the common neighbours of a and b by earlier edges,
joined by the earlier edges among them. Edges are named by their rank.
"""
from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.late import least, neighbour_products, point_squares
from flash_ph.kernels.tiles import append_rows, locate, lower_bound

# The rank of a pair that is no edge.
_NONE = tl.constexpr(2 ** 31 - 1)
# The bits of infinity in float32.
_INFINITE = tl.constexpr(0x7F800000)


@triton.jit
def _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, y, x, valid, LOOKUP: tl.constexpr):
    """Rank of the edge xy, or 2**31 - 1."""
    at, hit = locate(TABLE, SIDES, PTR, NBR, blocks, steps, y, x, valid, LOOKUP)
    return tl.load(RANK + at, hit, _NONE)


@triton.jit
def _squares(X, a, y, use, n, d):
    """Half the squared distances between a and the points y."""
    total = point_squares(X, a, y, use, n, d)
    return tl.where(use, 0.5 * total, 0.0)


@triton.jit
def _products(X, a, x, on, b, y, use, n, d):
    """Inner products (x - a)(b - a) and (x - a)(y - a), and half of |x - a|^2."""
    with_b, with_y, half = neighbour_products(X, a, x, on, b, use, n, d, y)
    return with_b, with_y, (0.5 * half)[:, None]


@triton.jit
def central_links(
    X, NEAR, NEAR_RANK, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    FACES, LEFT, COUNT, CAPACITY, n, d, end, margin, short, LOOKUP: tl.constexpr,
):
    """Settle most links from coordinates, one point a per program.

    Takes 32 edges ab with b > a at a time, and 32 neighbours x of a. The edges
    share the coordinates of all x, so that they stay in registers. All such b
    follow each other in the list by index.

    A float32 comparison is certain if it is off by more than ``margin`` times
    |ab|^2 / 2. Edges with |ab|^2 / 2 below ``short`` are left open. A link without
    a possible member is empty. If one certain member, the closest to the middle of
    ab, is certainly joined to all other possible ones, the link is connected.
    FACES gets its edges to a and b, or -1.
    Other edges go to LEFT as rows (rank, a, b, size), like those of ``orient``.
    """
    a = tl.program_id(0)
    # Positions next to the end of the longest lists exceed int32 by a few lanes.
    start = tl.load(PTR + a).to(tl.int64)
    stop = tl.load(PTR + a + 1).to(tl.int64)
    lane = tl.arange(0, 32)
    at = lower_bound(NBR, start, stop, a, steps)
    while at < stop:
        on = at + lane < stop
        e = tl.load(RANK + at + lane, on, -1)
        b = tl.load(NBR + at + lane, on, 0)
        mine = (e >= 0) & (e < end) & (b > a)
        last = tl.max(tl.where(mine, e, -1), 0)
        if last >= 0:
            half = _squares(X, a, b, mine, n, d)
            slack = half * margin
            closest = tl.full([32], _INFINITE, tl.int32)
            pick = tl.zeros([32], tl.int64)
            some = tl.zeros([32], tl.int1)
            c = start
            more = c < stop
            while more:
                on = c + lane < stop
                x = tl.load(NEAR + c + lane, on, 0)
                early = tl.load(NEAR_RANK + c + lane, on, _NONE)[:, None] < e[None, :]
                with_b, _, own = _products(X, a, x, on, b, b, mine, n, d)
                # Half of |ab|^2 - |xb|^2.
                gain = with_b - own
                possible = early & (gain > -slack[None, :])
                some = some | (tl.max(possible.to(tl.int32), 0) > 0)
                middle = tl.maximum(own - gain + 0.5 * half[None, :], 0.0)
                key = (middle.to(tl.int32, bitcast=True) & -32) | lane[:, None]
                key = tl.min(tl.where(early & (gain > slack[None, :]), key, _INFINITE), 0)
                pick = tl.where(key < closest, c + (key & 31), pick)
                closest = tl.minimum(closest, key)
                c += 32
                more = c < stop
                if more:
                    more = tl.load(NEAR_RANK + c) < last
            root = closest < _INFINITE
            y = tl.load(NEAR + pick, root, 0)
            level = _squares(X, a, y, root, n, d) - half
            apart = tl.zeros([32], tl.int1)
            c = start
            more = tl.max(root.to(tl.int32), 0) > 0
            while more:
                on = c + lane < stop
                x = tl.load(NEAR + c + lane, on, 0)
                early = tl.load(NEAR_RANK + c + lane, on, _NONE)[:, None] < e[None, :]
                with_b, with_y, own = _products(X, a, x, on, b, y, mine, n, d)
                possible = early & (with_b - own > -slack[None, :])
                joined = with_y - own - level[None, :] > slack[None, :]
                joined = joined | (x[:, None] == y[None, :])
                apart = apart | (tl.max((possible & ~joined).to(tl.int32), 0) > 0)
                c += 32
                more = c < stop
                if more:
                    more = tl.load(NEAR_RANK + c) < last
            left = mine & ((half < short) | (some & (~root | apart)))
            done = mine & root & ~left
            face = tl.where(done, tl.load(NEAR_RANK + pick, done, 0), -1)
            other = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, b, y, done, LOOKUP)
            out = FACES + 2 * e.to(tl.int64)
            tl.store(out, face, mine & ~left)
            tl.store(out + 1, tl.where(done, other, -1), mine & ~left)
            append_rows(LEFT, COUNT, CAPACITY, NEAR_RANK, start, stop, steps, left, e, a, b)
        at += 32


@triton.jit
def link_components(
    ORDER, EDGES, NEAR, NEAR_RANK, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    FACES, COUNT, OUT, CAPACITY, WIDTH: tl.constexpr, LOOKUP: tl.constexpr,
):
    """Search the link of one edge per program, with one lane per earlier neighbour of a.

    EDGES has rows (rank, a, b, size), see ``orient``. ORDER selects one of them.
    FACES gets the edges ax and bx to the vertex x whose longer edge comes
    first, or -1 for an empty link. Every component without x adds a row
    (edge, edge to a, edge to b) of one of its vertices to OUT.
    """
    row = EDGES + 4 * tl.load(ORDER + tl.program_id(0))
    e = tl.load(row)
    b = tl.load(row + 2)
    lane = tl.arange(0, WIDTH)
    valid = lane < tl.load(row + 3)
    start = tl.load(PTR + tl.load(row + 1))
    x = tl.load(NEAR + start + lane, valid, 0)
    to_b = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, b, x, valid, LOOKUP)
    todo = valid & (to_b < e)
    later = tl.maximum(tl.load(NEAR_RANK + start + lane, valid, 0), to_b)
    pick, some, _ = least(later.to(tl.float32, bitcast=True), lane, todo, todo)
    y = tl.load(NEAR + start + pick, some, 0)
    tl.store(FACES + 2 * e, tl.load(NEAR_RANK + start + pick, some, -1))
    face = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, b, y, some, LOOKUP)
    tl.store(FACES + 2 * e + 1, tl.where(some, face, -1))

    # Visit reached vertices first. If none is left, the rest of the link is
    # not connected to them.
    front = todo & (lane == pick)
    todo = todo & (lane != pick)
    live = tl.max(todo.to(tl.int32), 0) > 0
    while live:
        order = tl.where(front, lane, WIDTH + lane)
        pick, reached, _ = least(order.to(tl.float32, bitcast=True), lane, front | todo, front)
        y = tl.load(NEAR + start + pick)
        if ~reached:
            slot = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
            if slot < CAPACITY:
                tl.store(OUT + 3 * slot, e)
                tl.store(OUT + 3 * slot + 1, tl.load(NEAR_RANK + start + pick))
                tl.store(OUT + 3 * slot + 2, _rank(
                    TABLE, SIDES, PTR, NBR, RANK, blocks, steps, b, y, True, LOOKUP))
        todo = todo & (lane != pick)
        front = front & (lane != pick)
        rank = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, y, x, todo, LOOKUP)
        front = front | (todo & (rank < e))
        todo = todo & ~front
        live = tl.max(todo.to(tl.int32), 0) > 0


@triton.jit
def _any(words):
    return tl.sum((words != 0).to(tl.int32), 0) > 0


@triton.jit
def _first_bit(words, lane):
    """Position of the first set bit, and whether there is one."""
    i = tl.min(tl.where(words != 0, lane, 1 << 25), 0)
    some = i < (1 << 25)
    word = tl.sum(tl.where(lane == i, words, 0), 0)
    # The exponent of a power of two is its bit number, also for the sign bit.
    power = (word & -word).to(tl.float32).to(tl.int32, bitcast=True)
    return tl.where(some, 32 * i + ((power >> 23) & 255) - 127, 0), some


@triton.jit
def _row(GRAPH, RANKS, y, N, W, lane, on, e, EXACT: tl.constexpr):
    """Neighbours of y as bits: in a stored graph, or by edges before e."""
    if EXACT:
        bit = tl.arange(0, 32)[None, :]
        x = 32 * lane[:, None] + bit
        rank = tl.load(RANKS + y * N + x, on[:, None] & (x < N), _NONE)
        return tl.sum(tl.where(rank < e, 1 << bit, 0), 1)
    else:
        return tl.load(GRAPH + y * W + lane, on, 0)


@triton.jit
def connected_links(
    EDGES, ENDS, GRAPH, BITS, RANKS, FACES, N, W, BACK,
    WORDS: tl.constexpr, TRIES: tl.constexpr, EXACT: tl.constexpr,
):
    """Prove that the link of an edge is connected, one edge per program.

    BITS[k] is the adjacency matrix of a graph older than the edge, BITS[k + 1]
    that of a newer one. Common neighbours in the older graph are certain
    members of the link, those in the newer one are all possible members. If
    edges of the older graph connect every possible member to one certain
    member through certain ones, the link is connected.

    With EXACT, rows of the rank matrix give the link itself instead.
    FACES gets the two edges to that certain member, or -2 without a proof.
    """
    index = tl.program_id(0)
    e = tl.load(EDGES + index)
    a = tl.load(ENDS + 2 * e.to(tl.int64))
    b = tl.load(ENDS + 2 * e.to(tl.int64) + 1)
    lane = tl.arange(0, WORDS)
    on = lane < W
    size = N * W
    old = BITS + tl.load(GRAPH + index) * size
    if EXACT:
        possible = _row(old, RANKS, a, N, W, lane, on, e, EXACT)
        possible = possible & _row(old, RANKS, b, N, W, lane, on, e, EXACT)
        certain = possible
        y, ok = _first_bit(possible, lane)
    else:
        new = old + size
        possible = tl.load(new + a * W + lane, on, 0) & tl.load(new + b * W + lane, on, 0)
        # A common neighbour in a much older graph lies between a and b and sees
        # most of the link.
        far = BITS + tl.maximum(tl.load(GRAPH + index) - BACK, 0) * size
        centre = tl.load(far + a * W + lane, on, 0) & tl.load(far + b * W + lane, on, 0)
        y, ok = _first_bit(centre, lane)
        # Without a branch, which Triton 3.1 and 3.2 cannot compile here.
        certain = tl.load(old + a * W + lane, on & ~ok, 0)
        certain = certain & tl.load(old + b * W + lane, on & ~ok, 0)
        other, some = _first_bit(certain, lane)
        y = tl.where(ok, y, other)
        ok = ok | some
    reached = tl.where(lane == (y >> 5), 1 << (y & 31), 0)
    reached = reached | (_row(old, RANKS, y, N, W, lane, on & ok, e, EXACT) & possible)
    todo = tl.where(ok, possible & ~reached, 0)
    live = _any(todo)
    if live:
        if not EXACT:
            certain = tl.load(old + a * W + lane, on, 0) & tl.load(old + b * W + lane, on, 0)
        skip = tl.zeros([WORDS], tl.int32)
        tries = 0
        while live:
            z, more = _first_bit(todo & ~skip, lane)
            bit = tl.where((lane == (z >> 5)) & more, 1 << (z & 31), 0)
            row = _row(old, RANKS, z, N, W, lane, on & more, e, EXACT)
            touch = _any(row & reached & certain)
            through = _any(bit & certain)
            gain = bit | tl.where(through, row & possible, 0)
            reached = tl.where(touch, reached | gain, reached)
            # Look again at skipped vertices once something new is reached.
            skip = tl.where(touch, 0, skip | bit)
            todo = possible & ~reached
            tries = tries + 1
            left = _any(todo)
            live = left & _any(todo & ~skip) & (tries < TRIES)
            ok = ~left
    tl.store(FACES + 2 * e, tl.where(ok, tl.load(RANKS + a * N + y), -2))
    tl.store(FACES + 2 * e + 1, tl.where(ok, tl.load(RANKS + b * N + y), -2))
