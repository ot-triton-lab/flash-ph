"""Integer bounds on nearest sites in a 3D box."""

import triton
import triton.language as tl


@triton.jit
def _cell(t, ny, nz, pitch):
    # Four cells per axis in each bin.
    slot = t // 64
    i, j, k = slot // (ny * nz), slot // nz % ny, slot % nz
    s = pitch // 4
    address = ((i + 1) * (ny + 2) + j + 1) * (nz + 2) + k + 1
    return (i * pitch + (t % 4) * s, j * pitch + (t // 4 % 4) * s,
            k * pitch + (t // 16 % 4) * s, address)


@triton.jit
def _offset(a, ny, nz):
    return ((a // 9 - 1) * (ny + 2) + (a // 3 % 3 - 1)) * (nz + 2) + a % 3 - 1


@triton.jit
def _axis(a, b, p):
    # True coordinate in [p, p+1].
    low = tl.maximum(0, tl.maximum(a - (p + 1), p - b))
    high = tl.maximum(b - p, p + 1 - a)
    return low * low, high * high


@triton.jit
def _distance(points, at, ok, i, j, k, side, sx, sy, sz):
    # A coordinate difference is at most twice the pitch plus one.
    # Even 3 * (2 * 8192 + 1)**2 fits below the sentinel.
    x = tl.load(points + 3 * at, ok, i)
    y = tl.load(points + 3 * at + 1, ok, j)
    z = tl.load(points + 3 * at + 2, ok, k)
    lx, hx = _axis(i, tl.minimum(i + side, sx), x)
    ly, hy = _axis(j, tl.minimum(j + side, sy), y)
    lz, hz = _axis(k, tl.minimum(k + side, sz), z)
    return lx + ly + lz, tl.where(ok, hx + hy + hz, 1 << 30), x, y, z


@triton.jit
def screen(points, offsets, pending, ny, nz, pitch, sx, sy, sz, BLOCK: tl.constexpr):
    # Any single witness suffices to cover an entire cell.
    t = tl.program_id(0)
    i, j, k, slot = _cell(t, ny, nz, pitch)
    goal = pitch * pitch // 4
    more = (i < sx) & (j < sy) & (k < sz)
    a = 0
    while more & (a < 27):
        # Try the home bin first. Sites beyond BLOCK still participate
        # in the exhaustive pass for cells where no witness was found.
        b = slot + _offset(tl.where(a == 0, 13, tl.where(a == 13, 0, a)), ny, nz)
        ids = tl.load(offsets + b) + tl.arange(0, BLOCK)
        valid = ids < tl.load(offsets + b + 1)
        _, upper, _, _, _ = _distance(points, ids, valid, i, j, k, pitch // 4, sx, sy, sz)
        more = tl.min(upper, 0) > goal
        a += 1
    tl.store(pending + t, more)


@triton.jit
def shortlist(points, offsets, cells, roots, choices, failure, ny, nz, pitch, sx, sy, sz,
              WIDTH: tl.constexpr, KEEP: tl.constexpr):
    t = tl.program_id(0)
    i, j, k, slot = _cell(tl.load(cells + t), ny, nz, pitch)
    lane = tl.arange(0, 32 * WIDTH)
    valid = lane < 27 * WIDTH
    b = slot + _offset(lane // WIDTH, ny, nz)
    at = tl.load(offsets + b, valid, 0) + lane % WIDTH
    valid &= at < tl.load(offsets + b + 1, valid, 0)
    lower, upper, _, _, _ = _distance(points, at, valid, i, j, k, pitch // 4, sx, sy, sz)
    best = tl.min(upper, 0)
    # Every site outside these bins is at least one pitch away. Keep
    # even near ties and decline unless all possible supports fit.
    limit = best + (best >> 23) + 1
    keep = valid & (lower <= limit)
    rank = tl.cumsum(keep.to(tl.int32), 0)
    tl.store(choices + t * KEEP + rank - 1, at, keep & (rank <= KEEP))
    if (limit >= pitch * pitch) | (tl.sum(keep.to(tl.int32), 0) > KEEP):
        tl.atomic_or(failure, 1)
    tl.store(roots + t * 4, i)
    tl.store(roots + t * 4 + 1, j)
    tl.store(roots + t * 4 + 2, k)
    tl.store(roots + t * 4 + 3, t)


@triton.jit
def _top_two(x, active, KEEP: tl.constexpr):
    # Each support weight is at most 1/2, so twice the projected
    # centre cannot exceed the sum of the two largest projections.
    a = tl.where(active, x, -(1 << 29))
    first, at = tl.max(a, 0, return_indices=True)
    second = tl.max(tl.where(tl.arange(0, KEEP) != at, a, -(1 << 29)), 0)
    return first + second


@triton.jit
def _overlap(delta, room, active, KEEP: tl.constexpr):
    return (_top_two(delta, active, KEEP) >= -2 * room) & (
        _top_two(-delta, active, KEEP) >= -2 * room)


@triton.jit
def children(points, choices, boxes, out, upper, width, goal, KEEP: tl.constexpr):
    t = tl.program_id(0)
    step = width // 2
    side = width - step
    parent = boxes + (t // 8) * 4
    i = tl.load(parent) + (t % 2) * step
    j = tl.load(parent + 1) + (t // 2 % 2) * step
    k = tl.load(parent + 2) + (t // 4 % 2) * step
    slot = tl.load(parent + 3)
    at = tl.load(choices + slot * KEEP + tl.arange(0, KEEP))
    lower, high, x, y, z = _distance(points, at, at >= 0, i, j, k, side, i + side, j + side, k + side)
    best = tl.min(high, 0)
    active = (at >= 0) & (lower <= best + (best >> 23) + 1)
    possible = best > goal
    # Enclose twice the displacement from any point in the cell to
    # a site by its midpoint delta plus or minus side + 1 on each axis.
    dx = 2 * (x - i) + 1 - side
    dy = 2 * (y - j) + 1 - side
    dz = 2 * (z - k) + 1 - side
    # One of each opposite pair in {-1, 0, 1}^3 except the zero vector.
    direction = 0
    while possible & (direction < 13):
        u = direction // 9 - 1
        v = direction // 3 % 3 - 1
        w = direction % 3 - 1
        room = (side + 1) * (tl.abs(u) + tl.abs(v) + tl.abs(w))
        possible = _overlap(u * dx + v * dy + w * dz, room, active, KEEP)
        direction += 1
    tl.store(upper + t, tl.where(possible, best, 0))
    tl.store(out + t * 4, i)
    tl.store(out + t * 4 + 1, j)
    tl.store(out + t * 4 + 2, k)
    tl.store(out + t * 4 + 3, slot)
