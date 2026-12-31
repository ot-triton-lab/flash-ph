"""Empty balls through three and four points, and the witnesses for triangle flow.

Use the last edge pq as unit length and its midpoint as origin. Write point
x as (u, z), with q at (1/2, 0). From the squares a, b to p, q we get u,
the power g in the diametral ball and f = |z|². For a ball through p and q
with centre (0, h), x has power g - 2 h.z. Its squared diameter is 1 + 4|h|²,
at most 3/2 for a minimum ball on four points with longest edge pq.

Only a point clearly inside counts. The edge margin is smaller than the
triangle margin, which in turn is smaller than the slack in every test
that drops a tetrahedron. Thus at a dropped ball every triangle of that
ball is paired, even with several supports. See ALGORITHM.md.
"""
from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.cech import _entry, _exact_ball
from flash_ph.kernels.critical import _rank
from flash_ph.kernels.late import ball_value


@triton.jit
def _point(a, b):
    u = (a - b) * 0.5
    g = (a + b - 1) * 0.5
    return u, g, 0.25 + g - u * u


@triton.jit
def _dot(u, g, v, j, square):
    """Product of the perpendicular parts, given the square between the points."""
    return 0.25 + (g + j - square) * 0.5 - u * v


@triton.jit
def _weights(f, g, k, j, c):
    """Determinant and twice the weights of x and y times the determinant."""
    return f * k - c * c, g * k - j * c, j * f - g * c


@triton.jit
def _vector(X, p, q):
    u, v = X + 3 * p.to(tl.int64), X + 3 * q.to(tl.int64)
    return (tl.load(v).to(tl.float64) - tl.load(u).to(tl.float64),
            tl.load(v + 1).to(tl.float64) - tl.load(u + 1).to(tl.float64),
            tl.load(v + 2).to(tl.float64) - tl.load(u + 2).to(tl.float64))


@triton.jit
def _bounds(a, b, rhs, hit, lo, hi):
    """Restrict S for a*S + b*T <= rhs, marking the points that set the bounds."""
    value = (rhs - b * tl.where(b > 0, lo, hi)) / a
    lower = tl.max(tl.where(hit & (a < 0), value, -1.), 0)
    upper = tl.min(tl.where(hit & (a > 0), value, 1.), 0)
    return tl.maximum(-1., lower), tl.minimum(1., upper), (value == lower) | (value == upper)


@triton.jit
def _space(X, p, q, x, s, u, v, g, j, f, k, hit, scale, eps):
    """Bound the centre by its projections along z_s and perpendicular to it."""
    dx, dy, dz = _vector(X, p, q)
    sx, sy, sz = _vector(X, p, s)
    xx, xy, xz = _vector(X, p, x)
    # a = -z_s.z_x, b = (pq cross z_s).z_x in units of |pq|.
    a = (u + 0.5) * (v + 0.5) - (sx * xx + sy * xy + sz * xz) * scale
    b = ((dy * sz - dz * sy) * xx + (dz * sx - dx * sz) * xy
         + (dx * sy - dy * sx) * xz) * scale * tl.sqrt(scale)
    # S = j + 32 eps - 2h.z_s, T = 2h.(pq cross z_s). Bound T, then
    # S, then T again. A point on the sphere needs near equality.
    rhs = k * g + a * (j + 32 * eps) + 64 * eps
    lo, hi, keep = _bounds(b, a, rhs, hit, 0., 1.)
    blocked = hit
    if lo <= hi:
        left, right, first = _bounds(a, b, rhs, hit, lo, hi)
        left = tl.maximum(left, 0.)
        lo, hi, second = _bounds(b, a, rhs, hit, left, right)
        high = a * tl.where(a > 0, right, left) + b * tl.where(b > 0, hi, lo)
        outside = (left > right) | (lo > hi) | (rhs > high + 128 * eps)
        blocked = outside
        keep = keep | first | second | ~outside
    # If the triangle centre is outside the box, one of the points
    # that set its bounds, or s itself, must be an inner point.
    return blocked & (f * j + g * a < -128 * eps), keep | (x == s)


@triton.jit
def _blocked(X, p, q, s, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, size, scale,
             x, u, g, f, lane, hit, i, eps, wide, LOOKUP: tl.constexpr, SPACE: tl.constexpr):
    """Omit a base only if the edge witness s also works for its flow."""
    v = _entry(u, lane, i)
    j = _entry(g, lane, i)
    k = _entry(f, lane, i)
    if SPACE:
        blocked, keep = _space(X, p, q, x, s, u, v, g, j, f, k, hit, scale, eps)
    else:
        sx = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, s, x, hit & (x != s), LOOKUP)
        on = hit & (sx < size)
        a = _dot(u, g, v, j, tl.load(LENGTH + sx, on, 0.) * scale)
        # With A < 0 this bounds 4|h|² from below for balls through x.
        # With B < 0 too, it does so even if x is outside the ball.
        D, A, B = _weights(k, j, f, g, a)
        margin = 128 * eps
        lower = (j * A + g * B - 256 * eps) / tl.maximum(D, eps)
        inside = on & (A < -margin)
        pair = inside & (B < -margin)
        least = tl.max(tl.where(pair, lower, 0.), 0)
        # Each support weight is at most (1 - 4|h|²)/2, and x has
        # the larger power of the two vertices off pq.
        cap = tl.minimum(wide, 2 * g / (1 + 2 * g))
        blocked = inside & (tl.maximum(lower, least) > cap)
        keep = ~(inside & (B > margin) & (lower > wide))
        if least > wide:
            # These two points suffice as witnesses for every possible centre.
            keep = (lane == i) | (pair & (lower == least))
    return blocked & (g >= 0), keep


@triton.jit
def _probe3(X, p, q, x, valid, lane, L, LIMIT):
    """Nominate one witness before looking up opposite edge ranks."""
    # Same coordinate order and float64 arithmetic as pair_lengths.
    # A miss costs a full scan. Only graph ranks and stored lengths
    # in bases can actually settle the edge.
    ax, ay, az = _vector(X, p, x)
    bx, by, bz = _vector(X, q, x)
    a = ax * ax + ay * ay + az * az
    b = bx * bx + by * by + bz * bz
    scale = 1. / L
    _, g, f = _point(a * scale, b * scale)
    eps = tl.load(LIMIT + 1)
    wide = tl.minimum(0.5, tl.load(LIMIT) / L - 1)
    possible = valid & (g < -eps) & (g * g - wide * f > 128 * eps)
    return possible & (lane == tl.min(tl.where(possible, lane, 32), 0))


@triton.jit
def bases(
    ORDER, ROWS, NEAR, NEAR_RANK, X, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    LIMIT, FACES, ROOT, START, SPAN, size, OUT, COUNT, capacity,
    WIDTH: tl.constexpr, LOOKUP: tl.constexpr, SPACE: tl.constexpr, PROBE: tl.constexpr,
):
    """For one edge determine its witness and list possible bases pqx.

    PROBE tries a short sample only. Either pass can settle an entire
    edge with one point. Omit other bases only if the default parent
    works for triangle flow and no needed tetrahedron can grow there.
    """
    if PROBE:
        row = ROWS + 4 * tl.program_id(0).to(tl.int64)
    else:
        row = ROWS + 4 * tl.load(ORDER + tl.program_id(0)).to(tl.int64)
    e = tl.load(row)
    p = tl.load(row + 1)
    q = tl.load(row + 2)
    lane = tl.arange(0, WIDTH)
    length = tl.load(row + 3)
    valid = lane < length
    offset = lane
    if PROBE and WIDTH == 64:
        # Supplement the 32 nearest points with samples farther along the list.
        offset = tl.where(lane < 32, lane, (lane - 32) * (length // 32))
    at = tl.load(PTR + p) + offset
    x = tl.load(NEAR + at, valid, 0)
    if PROBE and SPACE:
        tl.static_assert(WIDTH == 32)
        valid = _probe3(X, p, q, x, valid, lane, tl.load(LENGTH + e), LIMIT)
    px = tl.load(NEAR_RANK + at, valid, 0)
    L = tl.load(LENGTH + e)
    scale = 1. / L
    valid = valid & (px < size)
    a = tl.load(LENGTH + px, valid, 0.)
    valid = valid & (a <= 1.34 * L)
    qx = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, q, x, valid, LOOKUP)
    b = tl.load(LENGTH + qx, qx < size, 0.)
    # Every possible witness for a triangle has both squares <= 4L/3.
    member = valid & (qx < size) & (b <= 1.34 * L)
    hit = member & (px < e) & (qx < e)
    u, g, f = _point(a * scale, b * scale)
    cut = tl.load(LIMIT)
    eps = tl.load(LIMIT + 1)
    wide = tl.minimum(0.5, cut / L - 1)
    # A point that lies inside every possible ball rules out this edge.
    inner = hit & (g < -eps)
    rules = inner & (g * g - wide * f > 128 * eps)
    if PROBE:
        i = tl.min(tl.where(rules, lane, WIDTH), 0)
        ruled = i < WIDTH
    else:
        # Float32 only ranks points that have passed the float64 tests.
        ruled = tl.max(rules.to(tl.int32), 0) > 0
        weight = (g * g).to(tl.float32) / (f + 1e-6).to(tl.float32)
        eligible = tl.where(ruled, rules, inner)
        i = tl.argmax(tl.where(eligible, weight, -1.), 0)
    pick = inner & (lane == i)
    s = tl.max(tl.where(pick, x, -1), 0)
    tl.store(ROOT + e, s)
    tl.store(FACES + 2 * e, tl.max(tl.where(pick, px, -1), 0))
    tl.store(FACES + 2 * e + 1, tl.max(tl.where(pick, qx, -1), 0))

    if PROBE:
        width = tl.full([], -1, tl.int32)
        if ~ruled:
            # Inspect the entry at each possible list width. If this one
            # is too far, that many lanes suffice by rank order.
            degree = tl.load(PTR + p + 1) - tl.load(PTR + p)
            stride = 1 << tl.minimum(lane, 30)
            rank = tl.load(NEAR_RANK + tl.load(PTR + p) + stride, stride < degree, size)
            far = tl.load(LENGTH + rank, rank < size, float("inf")) > 1.34 * L
            width = tl.minimum(degree, tl.min(tl.where(far, stride, 2147483647), 0))
        tl.store(row + 3, width)
    else:
        use = hit & ~ruled & (g >= -64 * eps)
        if cut <= 1.34 * L:
            use = use & (ball_value(L, a, b) < cut)
        if (s >= 0) & (tl.max(use.to(tl.int32), 0) > 0):
            skip, keep = _blocked(X, p, q, s, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks,
                                  steps, size, scale, x, u, g, f, lane, hit, i, eps, wide,
                                  LOOKUP, SPACE)
            use = use & ~skip
            member = member & (keep | use)
        number = tl.sum(use.to(tl.int32), 0)
        tl.store(START + 2 * e + 1, number)
        if number > 0:
            # A fourth vertex has power <= top. A triangle witness must
            # be in range of a centre with 4|h|² <= reach, since f >= g(2-g).
            top = tl.max(tl.where(use, g, 0.), 0)
            reach = tl.minimum(wide, top / (2 - top))
            member = member & ((g <= 0) | (g * g <= reach * f + 128 * eps) | (hit & (g <= top)))
            # Bases first, so the first one can set the offset for flow.
            count = tl.sum(member.to(tl.int64), 0)
            first = tl.atomic_add(COUNT, count)
            tl.store(SPAN + 2 * e, first)
            tl.store(SPAN + 2 * e + 1, count)
            before = tl.cumsum(use.to(tl.int32), 0)
            after = tl.cumsum((member & ~use).to(tl.int32), 0)
            slot = first + tl.where(use, before, number + after) - 1
            put = member & (slot < capacity)
            tl.store(OUT + 4 * slot, tl.where(use, e, -1), put)
            tl.store(OUT + 4 * slot + 1, x, put)
            tl.store(OUT + 4 * slot + 2, px, put)
            tl.store(OUT + 4 * slot + 3, qx, put)


@triton.jit
def _slope(X, p, q, x, d, a, b, L):
    """Twice the weight of x at the triangle centre.

    A short side makes a+b-1 inaccurate relative to that side. Use the
    angle at x directly then. Clamp to the two possible edge supports.
    """
    low = tl.minimum(a, b)
    t = (tl.maximum(a, b) - 1) + low
    if low < 0.001:
        product = tl.full([], 0., tl.float64)
        for k in range(d):
            r = tl.load(X + x.to(tl.int64) * d + k).to(tl.float64)
            v = tl.load(X + p.to(tl.int64) * d + k).to(tl.float64)
            w = tl.load(X + q.to(tl.int64) * d + k).to(tl.float64)
            product += (v - r) * (w - r)
        t = 2 * product / L
    t = tl.minimum(tl.maximum(t, 0.), 2 * low)
    return 2 * t / (4 * a * b - t * t)


@triton.jit
def _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, x, y, on, LOOKUP: tl.constexpr):
    rank = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, x, y, on, LOOKUP)
    return tl.load(LENGTH + rank, on, 0.)


@triton.jit
def grow(
    ORDER, AT, MEMBERS, SPAN, START, TREE, ROOT, ENDS, X, d,
    LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    LIMIT, size, OUT, COUNT, capacity, WIDTH: tl.constexpr, LOOKUP: tl.constexpr,
):
    """Find an inner point of pqx and try fourth vertices y, one base per program.

    All listed points can witness. Only earlier neighbours can extend
    the base, and the larger of the two powers must be the one at x.
    OUT gets rows (pq, x, y), or (pq, x, -1) for all y.
    """
    i = tl.load(ORDER + tl.program_id(0)).to(tl.int64)
    at = tl.load(AT + i)
    row = MEMBERS + 4 * at
    e = tl.load(row)
    x = tl.load(row + 1)
    p = tl.load(ENDS + 2 * e)
    q = tl.load(ENDS + 2 * e + 1)
    L = tl.load(LENGTH + e)
    scale = 1. / L
    px = tl.load(LENGTH + tl.load(row + 2))
    qx = tl.load(LENGTH + tl.load(row + 3))
    a, b = px * scale, qx * scale
    u, g, f = _point(a, b)
    slope = _slope(X, p, q, x, d, a, b, L)
    eps = tl.load(LIMIT + 1)
    wide = tl.minimum(0.5, tl.load(LIMIT) / L - 1)
    best = -8 * eps
    parent = tl.full([], -1, tl.int32)
    start = tl.load(SPAN + 2 * e).to(tl.int64)
    stop = start + tl.load(SPAN + 2 * e + 1)
    tl.store(START + 2 * e, i, at == start)
    lane = tl.arange(0, WIDTH)
    for base in range(start, stop, WIDTH):
        pos = base + lane
        y = tl.load(MEMBERS + 4 * pos + 1, pos < stop, 0)
        py = tl.load(MEMBERS + 4 * pos + 2, pos < stop, 0)
        qy = tl.load(MEMBERS + 4 * pos + 3, pos < stop, 0)
        use = (pos < stop) & (y != x)
        xy = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, x, y, use, LOOKUP)
        use = use & (xy < size)
        v, j, k = _point(tl.load(LENGTH + py) * scale, tl.load(LENGTH + qy) * scale)
        c = _dot(u, g, v, j, tl.load(LENGTH + xy, use, 0.) * scale)
        power = tl.where(use, j - slope * c, float("inf"))
        low = tl.min(power, 0)
        match = tl.min(tl.where(power == low, y, 2147483647), 0)
        parent = tl.where((low < best) | ((low == best) & (match < parent)), match, parent)
        best = tl.minimum(best, low)

        # Against any inner point z, 4|h|² must be at least g_z²/f_z.
        witnesses = use
        depth = tl.maximum(-j - 64 * eps, 0.)
        lower = tl.max(tl.where(witnesses, depth * depth / (k + eps), 0.), 0)
        use = use & (py < e) & (qy < e) & (xy < e) & ((g > j) | ((g == j) & (x < y)))
        D, A, B = _weights(f, g, k, j, c)
        room = 256 * eps * (f + k + eps)
        use = use & (tl.minimum(A, B) >= -room)
        use = use & (0.5 * (A + B) + tl.abs(u * A + v * B) <= D + room)
        height = g * A + j * B
        use = use & (height <= wide * D + room) & (height >= lower * D - room)

        # Try the deepest triangle witness first. It can rule out many
        # fourth vertices at once. Then test the surviving candidates
        # against one another and all witnesses in this part of the list.
        pick = tl.min(tl.where(use, lane, WIDTH), 0)
        closest = tl.min(tl.where(witnesses & (y == match), lane, WIDTH), 0)
        pick = tl.where((pick < WIDTH) & (low < -8 * eps), closest, pick)
        while pick < WIDTH:
            z = _entry(y, lane, pick)
            take = use & (lane == pick)
            other = witnesses & (lane != pick)
            yz = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, z, y, other, LOOKUP)
            other = other & (yz < size)
            h = _entry(j, lane, pick)
            n = _dot(_entry(v, lane, pick), h, v, j, tl.load(LENGTH + yz, other, 0.) * scale)
            theirs = (_entry(D, lane, pick) * j - _entry(A, lane, pick) * c
                      - _entry(B, lane, pick) * n)
            ours = D * h - A * _entry(c, lane, pick) - B * n
            clear = tl.min(tl.where(other, theirs, 0.), 0) >= -room
            if tl.max((take & clear).to(tl.int32), 0) > 0:
                slot = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
                if slot < capacity:
                    tl.store(OUT + 3 * slot, e)
                    tl.store(OUT + 3 * slot + 1, x)
                    tl.store(OUT + 3 * slot + 2, z)
            use = use & ~take & ~(other & (ours < -room))
            pick = tl.min(tl.where(use, lane, WIDTH), 0)
    # For a nearly right triangle, a point can be clearly inside the ball while the balls of the
    # other faces are smaller by less than one digit. If one of them is rounded up beyond the
    # cutoff or a float32 radius, the triangle stays without a parent. A row without a fourth
    # vertex asks for all tetrahedra on it.
    if (g >= -eps) & (parent >= 0):
        value = ball_value(L, px, qx)
        cut = tl.load(LIMIT)
        above = (0.5 * tl.sqrt(value * (1 + eps))).to(tl.float32)
        here = (0.5 * tl.sqrt(value)).to(tl.float32)
        if (value >= cut * (1 - eps)) | (above > here):
            # The list may have started at q, with the two sides in the other order.
            px = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, p, x, True, LOOKUP)
            qx = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, q, x, True, LOOKUP)
            r = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, p, parent, True, LOOKUP)
            s = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, q, parent, True, LOOKUP)
            t = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, x, parent, True, LOOKUP)
            last = tl.maximum(_exact_ball(px, r, t), _exact_ball(qx, s, t))
            last = tl.maximum(last, _exact_ball(L, r, s))
            if last > value:
                parent = tl.full([], -1, tl.int32)
                slot = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
                if slot < capacity:
                    tl.store(OUT + 3 * slot, e)
                    tl.store(OUT + 3 * slot + 1, x)
                    tl.store(OUT + 3 * slot + 2, parent)
    tl.store(TREE + 3 * i, e)
    tl.store(TREE + 3 * i + 1, x)
    tl.store(TREE + 3 * i + 2, tl.where(g < -eps, tl.load(ROOT + e), parent))


@triton.jit
def _value(L, a, b, r, s, t, u, v, f, g, k, j, c):
    """Largest face ball, or the interior maximum of the weighted variance.

    Eliminate the larger diagonal first. At an interior maximum both
    quotients giving twice a weight are bounded, even for flat tetrahedra.
    """
    first = tl.maximum(ball_value(L, a, b), _exact_ball(L, r, s))
    last = tl.maximum(_exact_ball(a, r, t), _exact_ball(b, s, t))
    face = tl.maximum(first, last)
    F = tl.maximum(f, k)
    G = tl.where(f >= k, g, j)
    H = tl.where(f >= k, j, g)
    b0 = c / F
    small = tl.minimum(f, k) - b0 * c
    rhs = H - b0 * G
    y = rhs / small
    x = G / F - b0 * y
    shift = tl.where(f >= k, u, v) * x + tl.where(f >= k, v, u) * y
    inside = (F > 0) & (small > 0) & (x > 0) & (y > 0) & (0.5 * (x + y) + tl.abs(shift) < 1)
    ball = L * (1 + (G * (G / F) + rhs * y))
    return tl.where(inside, tl.maximum(face, ball), face), face


@triton.jit
def values(
    TETRA, ENDS, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    VALUE, FACE, count, WIDTH: tl.constexpr, LOOKUP: tl.constexpr,
):
    """Squared diameters of the tetrahedra that survived the search."""
    i = tl.program_id(0).to(tl.int64) * WIDTH + tl.arange(0, WIDTH)
    row = TETRA + 3 * i
    e = tl.load(row, i < count, 0)
    x = tl.load(row + 1, i < count, 0)
    y = tl.load(row + 2, i < count, 0)
    p = tl.load(ENDS + 2 * e)
    q = tl.load(ENDS + 2 * e + 1)
    L = tl.load(LENGTH + e)
    a = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, p, x, i < count, LOOKUP)
    b = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, q, x, i < count, LOOKUP)
    r = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, p, y, i < count, LOOKUP)
    s = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, q, y, i < count, LOOKUP)
    t = _side(LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, x, y, i < count, LOOKUP)
    u, g, f = _point(a / L, b / L)
    v, j, k = _point(r / L, s / L)
    c = _dot(u, g, v, j, t / L)
    value, face = _value(L, a, b, r, s, t, u, v, f, g, k, j, c)
    tl.store(VALUE + i, value, i < count)
    tl.store(FACE + i, face, i < count)
