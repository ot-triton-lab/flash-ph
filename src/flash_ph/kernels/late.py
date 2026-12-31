"""Triton kernels for critical edges and triangles beyond the limit of a graph.

They work from coordinates X by axis in float32, with the points in spatial order. The
first kernels settle most pairs with near neighbours, which the graph has. The others
scan the points near a pair. NEAR has near points of each one from START to STOP, nearest
first. CENTRE and RADIUS are balls around blocks of SIZE
consecutive points, which tell what blocks to skip.

A witness of a pair pq is a point s that shows that pq is not critical. For Čech
filtrations it lies inside the ball of pq, and for Rips filtrations (LUNE) it is closer
to p and to q than they are to each other. With L = |pq|^2,

    depth = (|pq|^2 - |ps|^2 - |qs|^2) / 2L,

and ``off`` is the squared distance of s from the line pq divided by L. If the depth is
positive and depth^2 > wide * off, no needed triangle has pq as its longest edge (OWNER).
Here ``wide`` is at most ``most``, which is 1/3 for Čech and 3 for Rips, see ALGORITHM.md.
"""
from __future__ import annotations

import triton
import triton.language as tl

# Squares of coordinate differences below this may have lost digits.
_TINY = tl.constexpr(2.0 ** -96)
# Room that every rule leaves for float64, in units of |pq|^2 and by ``late.coordinate_error``.
# It is far above the rounding of squared lengths and balls and ``cech.margin``, so that
# searches in float64 agree.
_DEPTH = tl.constexpr(2.0 ** -20)


@triton.jit
def wide(cut, L, error, most):
    """Acute triangles give 1/3 for Čech, and those below the cutoff cut / L - 1.

    ``error`` is a bound for the relative error of L and the arithmetic here.
    """
    return tl.minimum(most, tl.maximum(cut / L * (1 + error) - 1, 0.0))


@triton.jit
def widest(L, a, b, error):
    """The greatest ``wide`` for which a point s, given by |ps|^2 and |qs|^2, rules out
    needed triangles on pq, or 0. Errors of ``depth`` and ``off`` are at most ``error``."""
    depth = (L - a - b) / L * 0.5
    skew = (a - b) / L
    off = tl.maximum(0.25 - depth - skew * skew * 0.25, 0.0)
    sure = depth - error
    return tl.where(sure > 0, sure * sure / (off + error), 0.0)


@triton.jit
def settles(inner, own, L, cut, error, most, OWNER: tl.constexpr, LUNE: tl.constexpr):
    """Whether s settles pq, from products (s - p)(q - p) and the squares |ps|^2 and |pq|^2.

    Also returns a lower bound for the depth of s times |pq|. The errors of ``part``, which is
    |ps| times the cosine at p, and of the depth times |pq| are less than half of
    ``late.coordinate_error`` times |ps|, however short ps is.
    """
    length = tl.sqrt(tl.where(L > 0, L, 1.0))
    unit = 1 / length
    part = inner * unit
    if LUNE & ~OWNER:
        part = 2 * part
    gain = part - own * unit - error * (tl.sqrt(own) + _DEPTH * length)
    rules = (own > _TINY) & (gain > 0)
    if OWNER:
        bound = wide(cut, tl.where(L > 0, L, 1.0), error, most)
        rules = rules & (gain * gain > bound * (own * (1 + error) - part * part))
    else:
        rules = rules & (own < L * (1 - 2 * error))
    return rules, gain


@triton.jit
def least(values, lane, open_, flag):
    """Lane with the least value, whether its flag is set, and the value. All in one
    reduction, which is what costs time with many lanes."""
    key = values.to(tl.int32, bitcast=True).to(tl.int64) << 32
    key = key | tl.where(flag, 0, 1 << 30) | lane
    key = tl.min(tl.where(open_, key, 9223372036854775807), 0)
    low = (key >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    return (key & 1073741823).to(tl.int32), (key & (1 << 30)) == 0, low


@triton.jit
def append(OUT, COUNT, CAPACITY, keep, first, second):
    """Append a row (first, second) for each lane of ``keep``. COUNT also counts rows
    beyond CAPACITY, which are not stored."""
    one = keep.to(tl.int64)
    found = tl.sum(one, 0)
    if found > 0:
        slot = tl.atomic_add(COUNT, found) + tl.cumsum(one, 0) - 1
        keep = keep & (slot < CAPACITY)
        tl.store(OUT + 2 * slot, first, keep)
        tl.store(OUT + 2 * slot + 1, second, keep)


@triton.jit
def open_blocks(
    X, LEFT, COUNT, CAPACITY, LIST, NEAR, START, STOP, n, d, error, most, CENTRE, RADIUS, low, high,
    OWNER: tl.constexpr, LUNE: tl.constexpr, SIZE: tl.constexpr, LISTED: tl.constexpr,
):
    """List blocks of points q that may have a pair pq which no near neighbour settles.

    One program tests the 32 nearest neighbours s of p against balls around the blocks of
    SIZE points, from that of p on. LIST has the points p, or with LISTED rows of p and a
    block of 32 such blocks. Pairs have a length from ``low`` to ``high``. A pair is
    settled if s is a witness. With OWNER, s must rule out needed triangles, for which it
    has to lie in a narrower cone around the direction of q.
    """
    item = tl.program_id(0)
    p = tl.load(LIST + (2 * item if LISTED else item))
    at = tl.load(START + p) + tl.arange(0, 32)
    on = at < tl.load(STOP + p)
    s = tl.load(NEAR + at, on, 0)
    blocks = (n + SIZE - 1) // SIZE
    first = tl.load(LIST + 2 * item + 1) * 32 if LISTED else p // SIZE
    stop = tl.minimum(first + 32, blocks) if LISTED else blocks
    while first < stop:
        block = first + tl.arange(0, 32)
        valid = (block < stop) & (block >= p // SIZE)
        radius = tl.load(RADIUS + block, valid, 0.0)
        inner = tl.zeros([32, 32], tl.float32)
        own = tl.zeros([32], tl.float32)
        far = tl.zeros([32], tl.float32)
        for k in range(d):
            origin = tl.load(X + k.to(tl.int64) * n + p)
            delta = tl.load(X + k.to(tl.int64) * n + s, on, 0.0) - origin
            across = tl.load(CENTRE + k.to(tl.int64) * blocks + block, valid, 0.0) - origin
            own += delta * delta
            far += across * across
            inner += delta[:, None] * across[None, :]
        far = tl.sqrt(far)
        reach = far + radius
        short = tl.sqrt(own)[:, None]
        if OWNER:
            # With t the angle between ps and pq, and r = |ps| / |pq|, the depth is
            # r (cos t - r), and the test is cos t - r > root sin t. Both t and r are
            # largest for one q. An upper bound for t replaces its rounded value.
            root = tl.sqrt(most)
            outside = far > radius * 1.01
            apart = tl.where(outside, far, 1.0)
            sine = tl.where(outside, radius / apart, 1.0)
            cosine = tl.sqrt(tl.maximum(1 - sine * sine, 0.0))
            size = tl.where(short > 0, short, 1.0)
            cos = tl.minimum(inner / (size * apart[None, :]), 1.0) - error
            sin = tl.sqrt(tl.maximum(1 - cos * cos, 0.0))
            gap = cos * cosine[None, :] - sin * sine[None, :]
            gap = gap - short / (apart - tl.minimum(radius, 0.995 * apart))[None, :]
            turn = sin * cosine[None, :] + cos * sine[None, :]
            room = gap - root * turn - 4 * error * (1 + root)
            closed = (cos > 0) & outside[None, :] & (
                short / (apart + radius)[None, :] * room > _DEPTH * error)
        else:
            # The least product (s - p)(q - p) for q in the ball around the block.
            gain = inner - short * radius[None, :]
            slack = error * (short + _DEPTH * reach[None, :]) * reach[None, :]
            if LUNE:
                closed = 2 * gain - own[:, None] > slack
                closed = closed & (own < low * low * (1 - error))[:, None]
            else:
                closed = gain - own[:, None] > slack
        closed = tl.max(((on & (own > _TINY))[:, None] & closed).to(tl.int32), 0)
        left = valid & (closed == 0) & (far - radius < high) & (reach > low)
        append(LEFT, COUNT, CAPACITY, left, p, block)
        first += 32


@triton.jit
def lunes_with_centre(
    X, LEFT, COUNT, CAPACITY, LIST, n, d, error, CENTRE, RADIUS, CENTRES, RADII, MIDDLE, blocks,
    SIZE: tl.constexpr,
):
    """Drop pairs of a point p and a block of 32 points q if one point sees all their lunes.

    CENTRE and RADIUS are balls around those blocks, CENTRES and RADII around groups of all
    points, and MIDDLE has a point of each group. If every group that may meet the lune of
    any pair pq is closer to a point s than |pq|, then the link of pq is a cone with apex s.
    The one of the group nearest to the middle is tried as s.
    """
    item = tl.program_id(0)
    p = tl.load(LIST + 2 * item)
    q = tl.load(LIST + 2 * item + 1)
    lane = tl.arange(0, SIZE)
    outer = (n + 31) // 32
    length = tl.full([], 0.0, tl.float32)
    for k in range(d):
        t = tl.load(CENTRE + k.to(tl.int64) * outer + q) - tl.load(X + k.to(tl.int64) * n + p)
        length += t * t
    length = tl.sqrt(length)
    radius = tl.load(RADIUS + q)
    low = (length - radius) * (1 - 4 * error)
    high = (length + radius) * (1 + 4 * error)
    best = tl.full([], float("inf"), tl.float32)
    nearest = tl.full([], 0, tl.int32)
    for first in range(0, blocks, SIZE):
        block = first + lane
        valid = block < blocks
        far = tl.zeros([SIZE], tl.float32)
        for k in range(d):
            axis = k.to(tl.int64)
            t = tl.load(CENTRES + axis * blocks + block, valid, 0.0) - 0.5 * (
                tl.load(X + axis * n + p) + tl.load(CENTRE + axis * outer + q))
            far += t * t
        pick, _, value = least(far, lane, valid, valid)
        nearest = tl.where(value < best, first + pick, nearest)
        best = tl.minimum(best, value)
    s = tl.load(MIDDLE + nearest)
    open_ = low <= 0
    first = 0
    while (first < blocks) & ~open_:
        block = first + lane
        valid = block < blocks
        to_p = tl.zeros([SIZE], tl.float32)
        to_q = tl.zeros([SIZE], tl.float32)
        to_s = tl.zeros([SIZE], tl.float32)
        for k in range(d):
            axis = k.to(tl.int64)
            c = tl.load(CENTRES + axis * blocks + block, valid, 0.0)
            t = c - tl.load(X + axis * n + p)
            to_p += t * t
            t = c - tl.load(CENTRE + axis * outer + q)
            to_q += t * t
            t = c - tl.load(X + axis * n + s)
            to_s += t * t
        size = tl.load(RADII + block, valid, 0.0)
        meets = valid & (tl.sqrt(to_p) <= high + size) & (tl.sqrt(to_q) <= high + radius + size)
        outside = tl.sqrt(to_s) + size >= low
        open_ = tl.max((meets & outside).to(tl.int32), 0) > 0
        first += SIZE
    if open_:
        slot = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
        if slot < CAPACITY:
            tl.store(LEFT + 2 * slot, p)
            tl.store(LEFT + 2 * slot + 1, q)


@triton.jit
def point_squares(X, p, x, on, n, d):
    """Squared distances from p to a block of points x, in axis order."""
    total = tl.zeros(x.shape, tl.float32)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        delta = tl.load(axis + x, on, 0.0) - tl.load(axis + p)
        total += delta * delta
    return total


@triton.jit
def neighbour_products(X, p, s, on, q, use, n, d, y=None):
    """Products of s - p with q - p and optionally y - p, and squares of s - p.

    The 32 candidate neighbours s index the rows. The 32 edges pq and
    their optional witnesses y index the columns. Only Rips needs both
    products to check whether the witness sees the whole link.
    """
    inner = tl.zeros([32, 32], tl.float32)
    other = tl.zeros([32, 32], tl.float32)
    own = tl.zeros([32], tl.float32)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        origin = tl.load(axis + p)
        delta = tl.load(axis + s, on, 0.0) - origin
        own += delta * delta
        inner += delta[:, None] * (tl.load(axis + q, use, 0.0) - origin)[None, :]
        if y is not None:
            other += delta[:, None] * (tl.load(axis + y, use, 0.0) - origin)[None, :]
    return inner, other, own


@triton.jit
def later_pairs(
    X, LEFT, COUNT, CAPACITY, LIST, NEAR, START, STOP, n, d, error, most, SAMPLE, begin, end, cut,
    OWNER: tl.constexpr, LUNE: tl.constexpr, NEAR_STEPS: tl.constexpr,
    SAMPLE_STEPS: tl.constexpr,
):
    """List pairs pq that neither near neighbours of p nor a sample settle.

    One program takes a point p and a block of points q > p from LIST. Each step tests 32
    points, first neighbours, then the sample. The squared lengths of the pairs may lie
    between ``begin`` and ``end``.
    """
    p = tl.load(LIST + 2 * tl.program_id(0))
    lane = tl.arange(0, 32)
    q = tl.load(LIST + 2 * tl.program_id(0) + 1) * 32 + lane
    left = (p < q) & (q < n)
    L = point_squares(X, p, q, left, n, d)
    left = left & (L >= begin * (1 - error)) & (L < end * (1 + error))
    for part in tl.static_range(NEAR_STEPS + SAMPLE_STEPS):
        if tl.max(left.to(tl.int32), 0) > 0:
            if part < NEAR_STEPS:
                at = tl.load(START + p) + 32 * part + lane
                on = at < tl.load(STOP + p)
                s = tl.load(NEAR + at, on, 0)
            else:
                s = tl.load(SAMPLE + 32 * (part - NEAR_STEPS) + lane)
                on = s != p
            inner, _, own = neighbour_products(X, p, s, on, q, left, n, d)
            on = on[:, None] & (s[:, None] != q[None, :])
            rules, _ = settles(inner, own[:, None], L[None, :], cut, error, most, OWNER, LUNE)
            left = left & (tl.max((on & rules).to(tl.int32), 0) == 0)
    append(LEFT, COUNT, CAPACITY, left, p, q)


@triton.jit
def other_end(
    X, OUT, PAIRS, count, NEAR, START, STOP, n, d, error, most, cut, OWNER: tl.constexpr,
    LUNE: tl.constexpr, NEAR_STEPS: tl.constexpr,
):
    """Repeat the test of ``later_pairs`` with the neighbours of q, for listed pairs."""
    index = tl.program_id(0) * 32 + tl.arange(0, 32)
    valid = index < count
    p = tl.load(PAIRS + 2 * index, valid, 0)
    q = tl.load(PAIRS + 2 * index + 1, valid, 0)
    left = valid
    for part in tl.static_range(NEAR_STEPS):
        if tl.max(left.to(tl.int32), 0) > 0:
            at = tl.load(START + q)[None, :] + 32 * part + tl.arange(0, 32)[:, None]
            on = left[None, :] & (at < tl.load(STOP + q)[None, :])
            s = tl.load(NEAR + at, on, 0)
            on = on & (s != p[None, :])
            L = tl.zeros([32], tl.float32)
            own = tl.zeros([32, 32], tl.float32)
            inner = tl.zeros([32, 32], tl.float32)
            for k in range(d):
                axis = X + k.to(tl.int64) * n
                origin = tl.load(axis + q)
                across = tl.load(axis + p) - origin
                delta = tl.load(axis + s, on, 0.0) - origin[None, :]
                L += across * across
                own += delta * delta
                inner += delta * across[None, :]
            rules, _ = settles(inner, own, L[None, :], cut, error, most, OWNER, LUNE)
            left = left & (tl.max((on & rules).to(tl.int32), 0) == 0)
    tl.store(OUT + index, left.to(tl.int32), valid)


@triton.jit
def _distance(X, CENTRE, point, block, valid, n, d, blocks):
    """Distance from a point to the centres of blocks."""
    total = tl.zeros_like(block).to(tl.float32)
    for k in range(d):
        t = tl.load(CENTRE + k.to(tl.int64) * blocks + block, valid, 0.0)
        t = t - tl.load(X + k.to(tl.int64) * n + point)
        total += t * t
    return tl.sqrt(total)


@triton.jit
def _from_middle(X, CENTRE, p, q, block, valid, n, d, blocks):
    """Distance from the middle of pq to the centres of blocks."""
    total = tl.zeros_like(block).to(tl.float32)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        t = tl.load(CENTRE + k.to(tl.int64) * blocks + block, valid, 0.0)
        t = t - 0.5 * (tl.load(axis + p) + tl.load(axis + q))
        total += t * t
    return tl.sqrt(total)


@triton.jit
def _squares(X, s, on, p, q, n, d, DT: tl.constexpr):
    """|ps|^2 and |qs|^2 for several points s, each a sum of rounded squares."""
    a = tl.zeros_like(s).to(DT)
    b = tl.zeros_like(s).to(DT)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        c = tl.load(axis + s, on, 0.0).to(DT)
        t = c - tl.load(axis + p).to(DT)
        a += t * t
        t = c - tl.load(axis + q).to(DT)
        b += t * t
    return a, b


@triton.jit
def _block_squares(X, block, lane, p, q, n, d, SIZE: tl.constexpr, DT: tl.constexpr):
    """Candidate points in a block, excluding the two endpoints of the edge."""
    s = block * SIZE + lane
    on = (s < n) & (s != p) & (s != q)
    a, b = _squares(X, s, on, p, q, n, d, DT)
    return s, on, a, b


@triton.jit
def _cross_squares(X, marked, s, on, n, d):
    """Squared distances from the marked points to one block of candidates."""
    total = tl.zeros([marked.shape[0], s.shape[0]], tl.float32)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        t = tl.load(axis + marked)[:, None] - tl.load(axis + s, on, 0.0)[None, :]
        total += t * t
    return total


@triton.jit
def _square(X, p, q, n, d, DT: tl.constexpr):
    total = tl.full([], 0.0, DT)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        t = tl.load(axis + p).to(DT) - tl.load(axis + q).to(DT)
        total += t * t
    return total


@triton.jit
def _far(X, CENTRE, RADIUS, first, length, p, q, n, d, blocks, error, LUNE: tl.constexpr,
         SIZE: tl.constexpr):
    """Distances of blocks from the middle of pq, and whether they may hold a witness."""
    block = first + tl.arange(0, SIZE)
    valid = block < blocks
    far = _from_middle(X, CENTRE, p, q, block, valid, n, d, blocks)
    radius = tl.load(RADIUS + block, valid, 0.0)
    share = 0.8661 if LUNE else 0.5
    near = valid & (far * (1 - error) <= share * length * (1 + error) + radius)
    if LUNE:
        reach = length * (1 + error) + radius
        near = near & (_distance(X, CENTRE, p, block, valid, n, d, blocks)
                       * (1 - error) <= reach)
        near = near & (_distance(X, CENTRE, q, block, valid, n, d, blocks)
                       * (1 - error) <= reach)
    return far, near


@triton.jit
def _key(i, j, n):
    return tl.minimum(i, j).to(tl.int64) * n + tl.maximum(i, j)


@triton.jit
def _earlier_sides(on, p, q, s, n, L, a, b):
    """Both ps and qs must precede pq, breaking squared-length ties by endpoint key."""
    own = _key(p, q, n)
    on = on & ((a < L) | ((a == L) & (_key(p, s, n) < own)))
    return on & ((b < L) | ((b == L) & (_key(q, s, n) < own)))


@triton.jit
def witnesses(
    X, Y, CENTRE, RADIUS, I, J, OUT, n, d, blocks, cut, error, margin, most,
    LUNE: tl.constexpr, OWNER: tl.constexpr, STOP: tl.constexpr, EXACT: tl.constexpr,
    SIZE: tl.constexpr,
):
    """A witness of each pair pq, the one closest to the middle, or -1 if there is none.

    In float32, the result is -3 - s if only a point s is left that is too close to tell.
    EXACT uses float64 sums of the coordinates Y, which may have another scale. For Rips,
    keys break ties. With STOP, any clear witness is enough. With OWNER the result is -2
    once a point rules out needed triangles. Only blocks that meet the ball around all
    witnesses are scanned.
    """
    e = tl.program_id(0)
    p = tl.load(I + e)
    q = tl.load(J + e)
    lane = tl.arange(0, SIZE)
    DT = tl.float64 if EXACT else tl.float32
    length = tl.sqrt(_square(X, p, q, n, d, tl.float32))
    L = _square(Y, p, q, n, d, DT)
    best = tl.full([], float("inf"), DT)
    at = tl.full([], -1, tl.int32)
    clear_total = 4 * L if LUNE else L * (1 - margin)
    settled = tl.full([], False, tl.int1)
    first = 0
    nearest = tl.full([], 0, tl.int32)
    if OWNER | STOP:
        # The block closest to the middle comes first, which mostly is enough.
        closest = tl.full([], float("inf"), tl.float32)
        for group in range(0, blocks, SIZE):
            far, near = _far(
                X, CENTRE, RADIUS, group, length, p, q, n, d, blocks, error, LUNE, SIZE)
            pick, _, low = least(far, lane, near, near)
            nearest = tl.where(low < closest, group + pick, nearest)
            closest = tl.where(low < closest, low, closest)
        first = -SIZE
    while first < blocks:
        alone = first < 0
        first = tl.where(alone, nearest // SIZE * SIZE, first)
        far, near = _far(
            X, CENTRE, RADIUS, first, length, p, q, n, d, blocks, error, LUNE, SIZE)
        near = near & (~alone | (first + lane == nearest))
        pick, _, low = least(far, lane, near, near)
        while low < 3e38:
            s, on, a, b = _block_squares(Y, first + pick, lane, p, q, n, d, SIZE, DT)
            total = a + b
            if LUNE:
                if EXACT:
                    on = _earlier_sides(on, p, q, s, n, L, a, b)
                else:
                    # Points that are too close to tell come last.
                    on = on & (tl.maximum(a, b) <= L * (1 + margin))
                    clear = tl.maximum(a, b) < L * (1 - margin)
                    total = tl.where(clear, total, total + 8 * L)
            else:
                on = on & (total < L * (1 + margin))
            if EXACT:
                total = tl.where(on, total, float("inf"))
                here = tl.argmin(total, 0).to(tl.int32)
                value = tl.min(total, 0)
            else:
                here, _, value = least(total, lane, on, on)
                value = tl.where(value < 3e38, value, float("inf"))
            here = (first + pick) * SIZE + here
            # The first of several points, whatever the order of the blocks.
            better = (value < best) | ((value == best) & (here < at))
            at = tl.where(better, here, at)
            best = tl.minimum(best, value)
            near = near & (lane != pick)
            if OWNER:
                rule = tl.where(on, widest(L, a, b, error), 0.0)
                settled = settled | (tl.max(rule, 0) > wide(cut, L, error, most))
                near = near & ~settled
            if STOP:
                near = near & (best >= clear_total)
            pick, _, low = least(far, lane, near, near)
        first = tl.where(alone, 0, first + SIZE)
        if OWNER:
            first = tl.where(settled, blocks, first)
        if STOP:
            first = tl.where(best < clear_total, blocks, first)
    if not EXACT:
        at = tl.where((at >= 0) & (best >= clear_total), -3 - at, at)
    tl.store(OUT + e, tl.where(settled, -2, at))


@triton.jit
def link_parts(
    X, CENTRE, RADIUS, I, J, SEEN, OUT, COUNT, CAPACITY, LOST, n, d, blocks, error, margin,
    SIZE: tl.constexpr, K: tl.constexpr,
):
    """One point of each part of the link of pq that does not hold a given one, as rows
    (pair, point).

    The link has all points closer to p and to q than |pq|, joined if they are closer to
    each other than that. Up to K of its points are marked, the given one first. Each scan
    marks the point closest to the middle of pq that sees no other marked one. In the
    end, all points see a marked one, and those that see several of them join their parts.
    Points and lengths that are too close to tell join nothing. If such a point sees no
    marked one, it gets a row as well. LOST is set if K points are not enough.
    """
    e = tl.program_id(0)
    p = tl.load(I + e)
    q = tl.load(J + e)
    lane = tl.arange(0, SIZE)
    slot = tl.arange(0, K)
    L = _square(X, p, q, n, d, tl.float32)
    length = tl.sqrt(L)
    clear = L * (1 - margin)
    marked = tl.where(slot == 0, tl.load(SEEN + e), p)
    used = 1
    joins = tl.zeros([K, K], tl.int1)
    last = False
    live = True
    while live:
        joins = tl.zeros([K, K], tl.int1)
        best = tl.full([], float("inf"), tl.float32)
        at = tl.full([], 0, tl.int32)
        unsure = tl.full([], 0, tl.int32)
        for first in range(0, blocks, SIZE):
            far, near = _far(
                X, CENTRE, RADIUS, first, length, p, q, n, d, blocks, error, True, SIZE)
            pick, _, low = least(far, lane, near, near)
            while low < 3e38:
                s, on, a, b = _block_squares(X, first + pick, lane, p, q, n, d, SIZE, tl.float32)
                on = on & (tl.maximum(a, b) <= L * (1 + margin))
                sure = on & (tl.maximum(a, b) < clear)
                away = _cross_squares(X, marked, s, on, n, d)
                sees = (away < clear) & on[None, :] & (slot < used)[:, None]
                left = on & (tl.max(sees.to(tl.int32), 0) == 0)
                total = tl.where(left & sure, a + b, float("inf"))
                value = tl.min(total, 0)
                here = (first + pick) * SIZE + tl.argmin(total, 0).to(tl.int32)
                at = tl.where(value < best, here, at)
                best = tl.minimum(best, value)
                left = left & ~sure
                unsure = unsure | tl.max(left.to(tl.int32), 0)
                if used > 1:
                    sees = sees & sure[None, :]
                    both = sees[:, None, :] & sees[None, :, :]
                    joins = joins | (tl.max(both.to(tl.int32), 2) > 0)
                if last:
                    append(OUT, COUNT, CAPACITY, left, e, s)
                near = near & (lane != pick)
                pick, _, low = least(far, lane, near, near)
        more = best < float("inf")
        if more & (used == K):
            tl.store(LOST, 1)
        # One more scan lists the points that are too close to tell.
        live = (more & (used < K)) | (~more & (unsure > 0) & ~last)
        last = ~more
        marked = tl.where(more & (slot == used), at, marked)
        used = tl.where(more & (used < K), used + 1, used)

    if used > 1:
        label = slot
        for _ in tl.static_range(K):
            label = tl.minimum(label, tl.min(tl.where(joins, label[None, :], K), 1))
        append(OUT, COUNT, CAPACITY, (slot < used) & (label == slot) & (slot > 0), e, marked)


@triton.jit
def ball_value(longest, a, b):
    """Squared diameter of the ball of a triangle, from its squared sides in float64.

    With t = a + b - L, it is q = 4abL / (4ab - t^2), or L for t <= 0. The remainder of the
    division, q t^2 - 4ab (q - L), corrects the last digit. So the value is nearly always
    that of exact arithmetic, rounded once, and triangles with the same ball agree.
    """
    low = tl.minimum(a, b)
    high = tl.maximum(a, b)
    # Without a rounding error, as well as q - L below.
    less = high - longest
    t = low + less
    product = 4 * low * high
    square = t * t
    acute = (t > 0) & (product > 0)
    rest = tl.where(acute, product - square, 1.0)
    q = product * longest / rest
    more = q - longest
    x = product * more
    error = tl.fma(q, square, -x) - tl.fma(product, more, -x)
    error += q * (tl.fma(t, t, -square) + 2 * t * ((low - t) + less))
    error -= tl.fma(4 * low, high, -product) * more
    return tl.maximum(longest, tl.where(acute, q + error / rest, longest))


@triton.jit
def ball_values(LONGEST, A, B, OUT, size, BLOCK: tl.constexpr):
    """``ball_value`` for lists of sides."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    on = i < size
    tl.store(OUT + i, ball_value(tl.load(LONGEST + i, on, 1.0), tl.load(A + i, on, 1.0),
                                 tl.load(B + i, on, 1.0)), on)


@triton.jit
def _ball(x, y, z, M, UP: tl.constexpr):
    """Upper (UP) or lower bound of a squared ball diameter from squared sides.

    The error of t is relative to the longest side, so it can exceed the shortest.
    """
    low = tl.minimum(x, y)
    high = tl.maximum(x, y)
    a = tl.minimum(low, z)
    b = tl.maximum(low, tl.minimum(high, z))
    c = tl.maximum(high, z)
    if UP:
        t = (b - c) + a + M * c
    else:
        t = (b - c) + a - M * c
    acute = (t > 0) & (a > 0)
    ratio = (t / tl.where(acute, a, 1.0)) * (t / tl.where(acute, b, 1.0)) * 0.25
    good = ratio < 0.999
    if UP:
        value = tl.where(good, c / tl.where(good, 1 - ratio, 1.0), 3e38)
        value = tl.where(acute, value, c)
    else:
        value = tl.where(acute & good, c / tl.where(good, 1 - ratio, 1.0), c)
    return value


@triton.jit
def _inside(L, a, b, wp, wq, wr, slack):
    """Whether s is clearly inside the ball of an acute triangle pqr with longest edge pq.

    From the squares L = |pq|^2, a = |qr|^2, b = |pr|^2 and those from s to p, q and r. The
    corners have the weights a (L + b - a), b (L + a - b) and L (a + b - L) for the centre.
    """
    a = a / L
    b = b / L
    power = (a * (1 + b - a) * wp + b * (1 + a - b) * wq + (a + b - 1) * wr) / L
    return power + slack < 2 * a * b * (1 - slack)


@triton.jit
def late_triangles(
    X, Y, CENTRE, RADIUS, I, J, OUT, COUNT, CAPACITY, n, d, blocks, cut, LIMITS, error, margin,
    INNER: tl.constexpr, SIZE: tl.constexpr, K: tl.constexpr,
):
    """List triangles pqr with longest edge pq that few points leave, as rows (pair, r).

    The first pass applies the rule for whole pairs to the points in the ball of pq. The
    second one takes the points r at most |pq| from both ends. Of each quarter of the lanes,
    the point closest to the middle of pq is tried as fourth point. In the end, float64 sums
    of the coordinates Y decide. LIMITS has the cutoff and the factor for angles that count as
    obtuse. The first of two scans finds the earliest triangle. Its third point is tried as
    fourth point in the second one, which helps if the balls nearly agree. With INNER, only
    points inside the ball of a triangle rule it out, and one scan is enough.
    """
    e = tl.program_id(0)
    p = tl.load(I + e)
    q = tl.load(J + e)
    lane = tl.arange(0, SIZE)
    L = _square(X, p, q, n, d, tl.float32)
    length = tl.sqrt(L)
    bound = wide(cut, L, error, 1 / 3)
    row = tl.arange(0, SIZE // K)[:, None]
    best = tl.full([K], 3e18, tl.float32)
    w = tl.full([K], 0, tl.int32)
    ruled = tl.full([], 0.0, tl.float32)
    first = 0
    while first < blocks:
        block = first + lane
        valid = block < blocks
        far = _from_middle(X, CENTRE, p, q, block, valid, n, d, blocks)
        near = far * (1 - error) <= 0.5 * length * (1 + error) + tl.load(
            RADIUS + block, valid, 0.0)
        near = near & valid
        pick, _, low = least(far, lane, near, near)
        while low < 3e38:
            s, on, a, b = _block_squares(X, first + pick, lane, p, q, n, d, SIZE, tl.float32)
            ruled = tl.maximum(ruled, tl.max(tl.where(on, widest(L, a, b, error), 0.0), 0))
            part = tl.reshape(tl.where(on, a + b, 3e18), [SIZE // K, K])
            value = tl.min(part, 0)
            here = row == tl.argmin(part, 0).to(tl.int32)[None, :]
            here = tl.sum(tl.where(here, tl.reshape(s, [SIZE // K, K]), 0), 0)
            w = tl.where(value < best, here, w)
            best = tl.minimum(best, value)
            near = near & (lane != pick) & (ruled <= bound)
            pick, _, low = least(far, lane, near, near)
        first = tl.where(ruled <= bound, first + SIZE, blocks)

    if ruled <= bound:
        use = best < 2 * L
        wp, wq = _squares(X, w, True, p, q, n, d, tl.float32)
        wp = tl.where(use, wp, 0.0)[:, None]
        wq = tl.where(use, wq, 0.0)[:, None]
        base = _ball(L, wp, wq, margin, UP=True)
        inner = wp + wq < L * (1 - margin)
        longest = _square(Y, p, q, n, d, tl.float64)
        earliest = tl.full([], float("inf"), tl.float64)
        y = tl.full([], -1, tl.int32)
        for listing in tl.static_range(INNER, 2):
            yp = tl.full([], 0.0, tl.float32)
            yq = tl.full([], 0.0, tl.float32)
            if listing:
                yp = _square(X, p, tl.maximum(y, 0), n, d, tl.float32)
                yq = _square(X, q, tl.maximum(y, 0), n, d, tl.float32)
            for first in range(0, blocks if INNER | (listing == 0) | (y >= 0) else 0, SIZE):
                block = first + lane
                valid = block < blocks
                radius = tl.load(RADIUS + block, valid, 0.0)
                far = _from_middle(X, CENTRE, p, q, block, valid, n, d, blocks)
                # All points of a block well inside the ball make obtuse triangles.
                near = far * (1 + error) + radius >= 0.5 * length * (1 - 2 * margin)
                reach = length * (1 + 2 * margin) + radius
                near = near & (_distance(X, CENTRE, p, block, valid, n, d, blocks)
                               * (1 - error) <= reach)
                near = near & (_distance(X, CENTRE, q, block, valid, n, d, blocks)
                               * (1 - error) <= reach)
                near = near & valid
                pick, _, low = least(far, lane, near, near)
                while low < 3e38:
                    r, ok, b, a = _block_squares(
                        X, first + pick, lane, p, q, n, d, SIZE, tl.float32)
                    ok = ok & (a <= L * (1 + margin)) & (b <= L * (1 + margin))
                    ok = ok & (a + b >= L * (1 - margin))
                    a = tl.where(ok, a, 1.0)
                    b = tl.where(ok, b, 1.0)
                    limit = _ball(L, a, b, margin, UP=False) * (1 - margin)
                    ok = ok & (limit < cut)
                    ok = ok & (_ball(L, a, b, margin, UP=True) / L * (1 + 1e-6) - 1 >= ruled)
                    if tl.max(ok.to(tl.int32), 0) > 0:
                        wr = _cross_squares(X, w, r, ok, n, d)
                        pair = use[:, None] & ok[None, :]
                        wr = tl.where(pair, wr, 0.0)
                        if INNER:
                            cone = pair & _inside(L, a[None, :], b[None, :], wp, wq, wr, 8 * margin)
                        else:
                            acute = ((b - L) + a > margin * L)[None, :]
                            cone = pair & ((base < limit[None, :]) | (inner & acute))
                            cone = cone & (
                                _ball(b[None, :], wp, wr, margin, UP=True) < limit[None, :])
                            cone = cone & (
                                _ball(a[None, :], wq, wr, margin, UP=True) < limit[None, :])
                        ok = ok & (tl.max(cone.to(tl.int32), 0) == 0)
                    if tl.max(ok.to(tl.int32), 0) > 0:
                        to_p, to_q = _squares(Y, r, ok, p, q, n, d, tl.float64)
                        ball = ball_value(longest, to_p, to_q)
                        ok = ok & (ball < tl.load(LIMITS))
                        ok = ok & (to_p + to_q >= longest * tl.load(LIMITS + 1))
                        ok = _earlier_sides(ok, p, q, r, n, longest, to_p, to_q)
                        if INNER:
                            append(OUT, COUNT, CAPACITY, ok, e, r)
                        elif listing:
                            to_y = point_squares(X, y, r, ok, n, d)
                            cover = (earliest < ball) | ((earliest == ball) & (y < r))
                            cover = cover & (_ball(b, yp, to_y, margin, UP=True) < limit)
                            cover = cover & (_ball(a, yq, to_y, margin, UP=True) < limit)
                            append(OUT, COUNT, CAPACITY, ok & ~cover, e, r)
                        else:
                            ball = tl.where(ok, ball, float("inf"))
                            here = tl.argmin(ball, 0).to(tl.int32)
                            low_ball = tl.min(ball, 0)
                            here = tl.where(
                                low_ball < float("inf"), (first + pick) * SIZE + here, -1)
                            better = (low_ball < earliest) | ((low_ball == earliest) & (here < y))
                            y = tl.where(better, here, y)
                            earliest = tl.minimum(earliest, low_ball)
                    near = near & (lane != pick)
                    pick, _, low = least(far, lane, near, near)


@triton.jit
def redundant(
    X, Y, CENTRE, RADIUS, P, Q, R, OUT, n, d, blocks, margin, slack, INNER: tl.constexpr,
    SIZE: tl.constexpr,
):
    """1 for each triangle pqr that some point near its ball makes redundant, else 0.

    With INNER, the point has to be inside the ball, by float64 sums of the coordinates Y.
    """
    e = tl.program_id(0)
    p = tl.load(P + e)
    q = tl.load(Q + e)
    r = tl.load(R + e)
    lane = tl.arange(0, SIZE)
    pq = _square(X, p, q, n, d, tl.float32)
    pr = _square(X, p, r, n, d, tl.float32)
    qr = _square(X, q, r, n, d, tl.float32)
    low_ball = _ball(pq, pr, qr, margin, UP=False)
    limit = low_ball * (1 - margin)
    acute = (pr - pq) + qr > margin * pq
    # Weights of the corners for the centre of the ball, which only chooses blocks.
    u = qr * tl.maximum(pq + pr - qr, 0.0)
    v = pr * tl.maximum(pq + qr - pr, 0.0)
    t = pq * tl.maximum(pr + qr - pq, 0.0)
    unit = u + v + t
    u = tl.where(unit > 0, u / unit, 0.5)
    v = tl.where(unit > 0, v / unit, 0.5)
    t = tl.where(unit > 0, t / unit, 0.0)
    reach = 0.5 * tl.sqrt(low_ball) * (1 + 10 * margin)
    hit = tl.full([], 0, tl.int32)
    first = 0
    while first < blocks:
        block = first + lane
        valid = block < blocks
        far = tl.zeros([SIZE], tl.float32)
        for k in range(d):
            axis = X + k.to(tl.int64) * n
            middle = u * tl.load(axis + p) + v * tl.load(axis + q) + t * tl.load(axis + r)
            step = tl.load(CENTRE + k.to(tl.int64) * blocks + block, valid, 0.0) - middle
            far += step * step
        far = tl.sqrt(far)
        near = valid & (far <= reach + tl.load(RADIUS + block, valid, 0.0))
        pick, _, low = least(far, lane, near, near)
        while low < 3e38:
            s = (first + pick) * SIZE + lane
            on = (s < n) & (s != p) & (s != q) & (s != r)
            DT = tl.float64 if INNER else tl.float32
            a, b = _squares(Y, s, on, p, q, n, d, DT)
            c, _ = _squares(Y, s, on, r, r, n, d, DT)
            if INNER:
                on = on & _inside(_square(Y, p, q, n, d, DT), _square(Y, q, r, n, d, DT),
                                  _square(Y, p, r, n, d, DT), a, b, c, slack)
            else:
                on = on & (a < limit) & (b < limit) & (c < limit)
                a = tl.where(on, a, 1.0)
                b = tl.where(on, b, 1.0)
                c = tl.where(on, c, 1.0)
                inner = acute & (a + b < pq * (1 - margin))
                on = on & ((_ball(pq, a, b, margin, UP=True) < limit) | inner)
                on = on & (_ball(pr, a, c, margin, UP=True) < limit)
                on = on & (_ball(qr, b, c, margin, UP=True) < limit)
            hit = tl.maximum(hit, tl.max(on.to(tl.int32), 0))
            near = near & (lane != pick) & (hit == 0)
            pick, _, low = least(far, lane, near, near)
        first = tl.where(hit == 0, first + SIZE, blocks)
    tl.store(OUT + e, hit)
