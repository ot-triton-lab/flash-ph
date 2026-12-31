"""Triton kernels that find the edges and triangles of a Čech filtration in a graph.

They read the sorted neighbour lists of ``graph.py``. Squared lengths come in float32,
rounded once from float64 and scaled so that the longest is at most 1. With L = |pq|^2, a
point s has

    depth = (|pq|^2 - |ps|^2 - |qs|^2) / 2L,

which is positive if it is inside the ball of pq. The squared distances of s from
the middle of pq and from the line pq are (1/4 - depth) L and ``off`` L.

Every triangle below the cutoff with longest edge pq and no obtuse angle has the
centre of its ball at most sqrt(wide L) / 2 from the middle of pq. If
depth^2 > wide * off, s lies in all balls through p and q with such centres. Then
no needed triangle has pq as its longest edge.
"""
from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.late import _ball, ball_value, least, settles, wide, widest
from flash_ph.kernels.tiles import append_rows, locate, lower_bound

# Bounds for the absolute error of ``depth`` and ``off`` from rounded squares.
_ERROR = tl.constexpr(1e-6)
# Relative margin of all comparisons of squares and balls.
_MARGIN = tl.constexpr(1e-5)
_FAR = tl.constexpr(3e18)
# Listed pairs beyond the limit have at least this square, which is scaled like the others.
_BEYOND = tl.constexpr(1e18)


@triton.jit
def nearby_witnesses(
    X, SQUARE, NEAR, NEAR_RANK, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    FACES, LEFT, COUNT, CAPACITY, n, d, begin, end, cut, error, LOOKUP: tl.constexpr,
):
    """Settle edges that a near neighbour rules out as longest edge.

    One program takes a point p and 32 edges pq with q > p at a time, and tests the
    32 nearest neighbours s of p from coordinates. FACES gets the edges ps and qs
    to the deepest one of those that do. The other edges go to LEFT as rows (rank, p, q, size), like
    those of ``orient``.
    """
    p = tl.program_id(0)
    lane = tl.arange(0, 32)
    start = tl.load(PTR + p)
    stop = tl.load(PTR + p + 1)
    on = start + lane < stop
    s = tl.load(NEAR + start + lane, on, 0)
    nearer = tl.load(NEAR_RANK + start + lane, on, 2147483647)
    at = lower_bound(NBR, start, stop, p, steps)
    while at < stop:
        e = tl.load(RANK + at + lane, at + lane < stop, -1)
        mine = (e >= begin) & (e < end)
        q = tl.load(NBR + at + lane, mine, 0)
        L = tl.load(SQUARE + e, mine, 1.0)
        inner = tl.zeros([32, 32], tl.float32)
        own = tl.zeros([32], tl.float32)
        for k in range(d):
            axis = X + k.to(tl.int64) * n
            origin = tl.load(axis + p)
            delta = tl.load(axis + s, on, 0.0) - origin
            own += delta * delta
            inner += delta[:, None] * (tl.load(axis + q, mine, 0.0) - origin)[None, :]
        rules, depth = settles(inner, own[:, None], L[None, :], cut, error, 1 / 3, True, False)
        # Only earlier edges count.
        rules = rules & (nearer[:, None] < e[None, :])
        done = mine & (tl.max(rules.to(tl.int32), 0) > 0)
        pick = start + tl.argmax(tl.where(rules, depth, -1.0), 0).to(tl.int32)
        m = tl.load(NEAR + pick, done, 0)
        other, _ = locate(TABLE, SIDES, PTR, NBR, blocks, steps, q, m, done, LOOKUP)
        out = FACES + 2 * e.to(tl.int64)
        tl.store(out, tl.load(NEAR_RANK + pick, done, 0), done)
        tl.store(out + 1, tl.load(RANK + other, done, 0), done)
        append_rows(LEFT, COUNT, CAPACITY, NEAR_RANK, start, stop, steps, mine & ~done, e, p, q)
        at += 32


@triton.jit
def _exact_ball(x, y, z):
    """``ball_value`` for sides in any order, which gives the same for the same triangle."""
    low = tl.minimum(x, y)
    high = tl.maximum(x, y)
    return ball_value(tl.maximum(high, z), low, tl.minimum(high, z))


@triton.jit
def _earlier(value, other, x, y):
    """Order of triangles by balls, and by the points x and y in which they differ."""
    return (value < other) | ((value == other) & (x < y))


@triton.jit
def _entry(values, lane, at):
    return tl.sum(tl.where(lane == at, values, 0), 0)


@triton.jit
def _position(TABLE, SIDES, PTR, NBR, blocks, steps, y, x, valid,
              LOOKUP: tl.constexpr, FULL_ROWS: tl.constexpr):
    """Position of x in the row of vertex y. Its owner y is always a valid vertex."""
    if FULL_ROWS:
        # Every row contains 0,...,n-1 except for its owner. A marked pair
        # beyond the cutoff has the same slot and sentinel as in locate.
        at = tl.load(PTR + y) + x - (x > y).to(tl.int32)
        hit = (x != y) & valid
    else:
        at, hit = locate(TABLE, SIDES, PTR, NBR, blocks, steps, y, x, valid, LOOKUP)
    return at, hit


@triton.jit
def lens(
    ORDER, EDGES, SQUARE, NEAR, NEAR_RANK, NEAR_SQUARE, SQUARES, EXACT_SQUARE, TABLE, SIDES,
    PTR, NBR, RANK, blocks, steps, FACES, COUNT, OUT, CAPACITY, cut,
    WIDTH: tl.constexpr, CENTRAL: tl.constexpr, MOST: tl.constexpr, EXACT: tl.constexpr,
    LOOKUP: tl.constexpr, FULL_ROWS: tl.constexpr,
):
    """Find an inner point and the needed triangles of one edge pq per program.

    The lanes hold the points x with |px| <= |pq|. EDGES has rows (rank, p, q, size),
    see ``orient``, and ORDER selects one of them. NEAR_SQUARE and SQUARES are the
    squared lengths in the lists by rank and by vertex.

    FACES gets the edges px and qx to the deepest point x, or -1 if none is inside the
    ball of pq. OUT gets rows (pq, px, qx) for all triangles that no lane makes redundant.
    Each step computes the distances of one point y to the others. As a fourth point, y
    may make triangles redundant. As a third point, its own triangle is decided.

    FACES gets -3 if float32 cannot tell what is inside the ball, or if CENTRAL fourth
    points leave more than MOST triangles, as for points on a circle. Then EXACT repeats the
    search. It orders triangles by float64 balls, and by the points in which they differ.
    """
    row = EDGES + 4 * tl.load(ORDER + tl.program_id(0))
    e = tl.load(row)
    p = tl.load(row + 1)
    q = tl.load(row + 2)
    L = tl.load(SQUARE + e)
    lane = tl.arange(0, WIDTH)
    valid = lane < tl.load(row + 3)
    start = tl.load(PTR + p)
    x = tl.load(NEAR + start + lane, valid, 0)
    place, hit = _position(TABLE, SIDES, PTR, NBR, blocks, steps, q, x, valid, LOOKUP, FULL_ROWS)
    b = tl.load(NEAR_SQUARE + start + lane, hit, _FAR)
    a = tl.load(SQUARES + place, hit, _FAR)
    total = a + b
    if EXACT:
        longest = tl.load(EXACT_SQUARE + e)
        rank = tl.load(RANK + place, hit, 0)
        # Later edges are at least as long as this one.
        hit = hit & (rank < e)
        to_p = tl.load(EXACT_SQUARE + tl.load(NEAR_RANK + start + lane, hit, 0), hit, 0.0)
        to_q = tl.load(EXACT_SQUARE + rank, hit, 0.0)
        order = ball_value(longest, to_p, to_q)
        both = tl.where(hit, to_p + to_q, float("inf"))
        deepest = tl.argmin(both, 0).to(tl.int32)
        clear = longest * (1 - tl.load(EXACT_SQUARE - 1))
        inside = tl.min(both, 0) < clear
        code = tl.full([], -1, tl.int32)
        todo = hit & (both >= clear)
    else:
        order = total
        deepest, exists, low = least(total, lane, hit, hit)
        inside = low < L * (1 - _MARGIN)
        code = tl.where(~exists | (low > L * (1 + _MARGIN)), -1, -3)
        todo = hit & (total >= L * (1 - _MARGIN))
    m = tl.load(NEAR + start + deepest, inside, 0)
    place, _ = _position(TABLE, SIDES, PTR, NBR, blocks, steps, q, m, inside, LOOKUP, FULL_ROWS)
    face = tl.load(NEAR_RANK + start + deepest, inside, 0)
    tl.store(FACES + 2 * e, tl.where(inside, face, code))
    face = tl.load(RANK + place, inside, 0)
    tl.store(FACES + 2 * e + 1, tl.where(inside, face, code))

    ruled = tl.max(tl.where(hit, widest(L, a, b, _ERROR), 0.0), 0)
    if ruled <= wide(cut, L, _ERROR, 1 / 3):
        a = tl.where(hit, a, 1.0)
        b = tl.where(hit, b, 1.0)
        ball = _ball(L, a, b, 0.0, UP=False)
        limit = ball * (1 - _MARGIN)
        # The ball of pqx is that of pq then, smaller than that of acute triangles on
        # pq. Rounded balls would miss this for nearly right triangles.
        inner = hit & (total < L * (1 - _MARGIN))
        acute = (b - L) + a > 1e-6 * L
        todo = todo & (a <= L) & (b <= L) & (limit < cut)
        # Each triangle has its own centre, at the distance that belongs to its ball.
        todo = todo & (ruled <= ball / L * (1 + 1e-6) - 1)
        free = hit
        steps_left = CENTRAL
        live = tl.max(todo.to(tl.int32), 0) > 0
        while live:
            if EXACT:
                value = tl.min(tl.where(todo, order, float("inf")), 0)
                tied = todo & (order == value)
                pick = tl.argmin(tl.where(tied, x, 2147483647), 0).to(tl.int32)
                third = True
            else:
                # First the points closest to the middle of pq, then only third points.
                pick, third, _ = least(total, lane, free & (todo | (steps_left > 0)), todo)
            y = tl.load(NEAR + start + pick)
            by = tl.load(NEAR_SQUARE + start + pick)
            place, _ = _position(TABLE, SIDES, PTR, NBR, blocks, steps, q, y, True,
                                 LOOKUP, FULL_ROWS)
            ay = tl.load(SQUARES + place)
            bally = _ball(L, ay, by, 0.0, UP=False)
            bound = bally * (1 - _MARGIN)
            other = hit & (lane != pick)
            seen, near = _position(TABLE, SIDES, PTR, NBR, blocks, steps, y, x,
                                   other & (todo | third), LOOKUP, FULL_ROWS)
            h = tl.load(SQUARES + seen, near, 1.0)
            with_p = _ball(b, by, h, 0.0, UP=False)
            with_q = _ball(a, ay, h, 0.0, UP=False)
            if EXACT:
                cover = _earlier(value, order, y, x)
                # The point that is deepest in the ball of pqy. The weights are those of
                # the corners for its centre.
                yp = _entry(to_p, lane, pick)
                yq = _entry(to_q, lane, pick)
                # Listed pairs beyond the limit have no exact length.
                joined = near & (h < _BEYOND)
                to_y = tl.load(EXACT_SQUARE + tl.load(RANK + seen, joined, 0), joined, 0.0)
                power = yq * (longest + yp - yq) * to_p + yp * (longest + yq - yp) * to_q
                power = power + longest * (yp + yq - longest) * to_y
                at = tl.argmin(tl.where(joined, power, float("inf")), 0).to(tl.int32)
                z = _entry(x, lane, at)
                zp = _entry(to_p, lane, at)
                zq = _entry(to_q, lane, at)
                zy = _entry(to_y, lane, at)
                drop = _earlier(_entry(order, lane, at), value, z, y)
                drop = drop & _earlier(_exact_ball(zp, yp, zy), value, z, q)
                drop = drop & _earlier(_exact_ball(zq, yq, zy), value, z, p)
                drop = drop & (tl.max(joined.to(tl.int32), 0) > 0)
            else:
                cover = (bally < limit) | ((ay + by < L * (1 - _MARGIN)) & acute)
                some = (ball < bound) | (inner & ((by - L) + ay > 1e-6 * L))
                some = some & near & (with_p < bound) & (with_q < bound)
                drop = tl.max(some.to(tl.int32), 0) > 0
            cover = cover & near & (with_p < limit) & (with_q < limit)
            if third:
                if ~drop:
                    slot = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
                    if slot < CAPACITY:
                        tl.store(OUT + 3 * slot, e)
                        tl.store(OUT + 3 * slot + 1, tl.load(NEAR_RANK + start + pick))
                        tl.store(OUT + 3 * slot + 2, tl.load(RANK + place))
            free = free & other
            todo = todo & other & ~cover
            steps_left -= 1
            live = tl.max(todo.to(tl.int32), 0) > 0
            if not EXACT:
                if (steps_left == 0) & (tl.sum(todo.to(tl.int32), 0) > MOST):
                    tl.store(FACES + 2 * e, -3)
                    live = False
