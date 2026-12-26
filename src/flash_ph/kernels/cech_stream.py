"""Triton kernels of the matrix-free Čech search.

They apply the tests of ``kernels.cech`` to coordinates instead of a distance
matrix. X is (d, n) float32, scaled so that squared distances stay below 2**59.
M is the relative margin of every test, above the rounding error of a sum of d
squares. As there, discarding needs a clear test and keeping is always exact. Callers
must not pass pairs with a squared length near or below the FLOOR of ``kernels.cech``.
"""
from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.cech import FLOOR

_FLOOR = tl.constexpr(FLOOR)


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
def _ids(LIST, base, s0, n, TABLE: tl.constexpr, BS: tl.constexpr):
    """Point indices of one scan step.

    TABLE: entry ``base + s0`` onwards of a list of points. Otherwise entry
    ``base + s0 // BS`` of a list of blocks of BS consecutive points.
    """
    if TABLE:
        s = tl.load(LIST + base + s0 + tl.arange(0, BS))
    else:
        s = tl.load(LIST + base + s0 // BS) * BS + tl.arange(0, BS)
    return s, s < n


@triton.jit
def _pick(s, i, BS: tl.constexpr):
    return tl.sum(tl.where(tl.arange(0, BS) == i, s, 0), 0)


@triton.jit
def _open(
    X, NBR, LP, LB, OUT_P, OUT_Q, COUNT, n, d, cut, M, capacity, K: tl.constexpr,
    BQ: tl.constexpr,
):
    """Emit pairs p < q below ``cut`` that none of K points near p rules out.

    One program handles point LP[z] and block LB[z] of BQ consecutive points.
    """
    z = tl.program_id(0)
    p = tl.load(LP + z)
    first = tl.load(LB + z) * BQ
    if first + BQ > p + 1:
        q = first + tl.arange(0, BQ)
        valid = (q > p) & (q < n)
        l = tl.zeros([BQ], tl.float32)
        for k in range(d):
            t = tl.load(X + k * n.to(tl.int64) + q, valid, 0.0) - tl.load(X + k * n.to(tl.int64) + p)
            l += t * t
        valid = valid & (l < cut)
        if tl.max(valid.to(tl.int32), 0) > 0:
            s = tl.load(NBR + p.to(tl.int64) * K + tl.arange(0, K))
            ss = tl.zeros([K], tl.float32)
            G = tl.zeros([K, BQ], tl.float32)
            for k in range(d):
                o = tl.load(X + k * n.to(tl.int64) + p)
                u = tl.load(X + k * n.to(tl.int64) + s) - o
                v = tl.load(X + k * n.to(tl.int64) + q, valid, 0.0) - o
                ss += u * u
                G += u[:, None] * v[None, :]
            unit = tl.where(valid & (l > _FLOOR), l, 1.0)[None, :]
            depth = (G - ss[:, None]) / unit
            deep = (depth > 1e-3) & (l > _FLOOR)[None, :]
            skew = tl.where(deep, 2 * G / unit - 1, 0.0)
            off = 0.25 - depth - skew * skew * 0.25
            kill = deep & (3 * depth * depth * 0.999 > off + M)
            ok = valid & (tl.max(kill.to(tl.int32), 0) == 0)
            size = tl.sum(ok.to(tl.int32), 0)
            if size > 0:
                at = tl.atomic_add(COUNT, size.to(tl.int64), sem="relaxed") + tl.cumsum(ok.to(tl.int32), 0) - 1
                tl.store(OUT_P + at, p, ok & (at < capacity))
                tl.store(OUT_Q + at, q, ok & (at < capacity))


@triton.jit
def _pair(
    X, LIST, PTR, stride, count, I, J, OUT, n, d, M, TABLE: tl.constexpr,
    STOP: tl.constexpr, DT: tl.constexpr, BS: tl.constexpr,
):
    """Best inner point m of pq, the one minimising |pm|^2 + |qm|^2.

    STOP = 1: stop with -2 once a point shows that no critical triangle has pq as
    longest edge, see ``kernels.cech._pairs``. STOP = 2: stop at the first step
    with an inner point. In float32, -1 means that there surely is none and -3
    that the result is too close to tell.
    """
    e = tl.program_id(0)
    if TABLE:
        base = tl.load(I + e).to(tl.int64) * stride
        m = count
    else:
        base = tl.load(PTR + e)
        m = ((tl.load(PTR + e + 1) - base) * BS).to(tl.int32)
    p = tl.load(I + e)
    q = tl.load(J + e)
    best = tl.full([], 3e38, DT)
    at = tl.full([], -1, tl.int32)
    s0 = 0
    live = m > 0
    length = tl.full([], 0.0, DT)
    while live:
        s, ok = _ids(LIST, base, s0, n, TABLE, BS)
        ok = ok & (s != p) & (s != q)
        a = tl.zeros([BS], DT)
        b = tl.zeros([BS], DT)
        l = tl.full([], 0.0, DT)
        for k in range(d):
            y = tl.load(X + k * n.to(tl.int64) + s, ok, 0.0).to(DT)
            xp = tl.load(X + k * n.to(tl.int64) + p).to(DT)
            xq = tl.load(X + k * n.to(tl.int64) + q).to(DT)
            a += (y - xp) * (y - xp)
            b += (y - xq) * (y - xq)
            l += (xp - xq) * (xp - xq)
        total = tl.where(ok, a + b, 3e38)
        low = tl.min(total, 0)
        arg = _pick(s, tl.argmin(total, 0).to(tl.int32), BS)
        at = tl.where(low < best, arg, at)
        best = tl.minimum(best, low)
        s0 += BS
        length = l
        live = s0 < m
        if STOP == 2:
            live = live & (best >= l * (1 - M))
        if STOP == 1:
            unit = tl.where(l > _FLOOR, l, 1.0)
            depth = (l - total) / unit * 0.5
            deep = (depth > 1e-3) & (l > _FLOOR)
            skew = tl.where(deep, a - b, 0.0) / unit
            off = 0.25 - depth - skew * skew * 0.25
            hit = tl.max((deep & (3 * depth * depth * 0.999 > off + M)).to(tl.int32), 0)
            at = tl.where(hit > 0, -2, at)
            live = live & (hit == 0)
    if DT == tl.float32:
        found = tl.where(best < length * (1 - M), at, tl.where((best > length * (1 + M)) & (length > _FLOOR), -1, -3))
        at = tl.where(at == -2, at, found)
    tl.store(OUT + e, at)


@triton.jit
def _tri(
    X, LIST, PTR, stride, count, I, J, OUT_E, OUT_R, COUNT, n, d, cut, M, capacity,
    TABLE: tl.constexpr, K: tl.constexpr, BS: tl.constexpr,
):
    """Emit non-obtuse triangles pqr with longest edge pq, up to rounding.

    Drops those that are redundant by one of K points close to the midpoint of pq.
    """
    e = tl.program_id(0)
    if TABLE:
        base = tl.load(I + e).to(tl.int64) * stride
        m = count
    else:
        base = tl.load(PTR + e)
        m = ((tl.load(PTR + e + 1) - base) * BS).to(tl.int32)
    p = tl.load(I + e)
    q = tl.load(J + e)
    best = tl.full([K], 3e18, tl.float32)
    w = tl.full([K], 0, tl.int32)
    slot = tl.arange(0, K)
    group = 0
    L = tl.full([], 0.0, tl.float32)
    for k in range(d):
        t = tl.load(X + k * n.to(tl.int64) + p) - tl.load(X + k * n.to(tl.int64) + q)
        L += t * t
    for s0 in range(0, m, BS):
        s, ok = _ids(LIST, base, s0, n, TABLE, BS)
        ok = ok & (s != p) & (s != q)
        total = tl.zeros([BS], tl.float32)
        for k in range(d):
            y = tl.load(X + k * n.to(tl.int64) + s, ok, 0.0)
            u = y - tl.load(X + k * n.to(tl.int64) + p)
            v = y - tl.load(X + k * n.to(tl.int64) + q)
            total += u * u + v * v
        total = tl.where(ok, total, 3e18)
        low = tl.min(total, 0)
        at = _pick(s, tl.argmin(total, 0).to(tl.int32), BS)
        better = (slot == group) & (low < best)
        best = tl.where(better, low, best)
        w = tl.where(better, at, w)
        group += 1
        if group == K:
            group = 0
    use = (best < 2 * L) & (L > _FLOOR)
    wp = tl.zeros([K], tl.float32)
    wq = tl.zeros([K], tl.float32)
    for k in range(d):
        y = tl.load(X + k * n.to(tl.int64) + w)
        u = y - tl.load(X + k * n.to(tl.int64) + p)
        v = y - tl.load(X + k * n.to(tl.int64) + q)
        wp += u * u
        wq += v * v
    wp = tl.where(use, wp, 0.0)[:, None]
    wq = tl.where(use, wq, 0.0)[:, None]
    vbase = _ball(L, wp, wq, M, UP=True)
    inner = wp + wq < L * (1 - M)
    for r0 in range(0, m, BS):
        r, ok = _ids(LIST, base, r0, n, TABLE, BS)
        ok = ok & (r != p) & (r != q)
        a = tl.zeros([BS], tl.float32)
        b = tl.zeros([BS], tl.float32)
        for k in range(d):
            y = tl.load(X + k * n.to(tl.int64) + r, ok, 0.0)
            u = y - tl.load(X + k * n.to(tl.int64) + q)
            v = y - tl.load(X + k * n.to(tl.int64) + p)
            a += u * u
            b += v * v
        ok = ok & (a <= L * (1 + M)) & (b <= L * (1 + M)) & (a + b >= L * (1 - M))
        if tl.max(ok.to(tl.int32), 0) > 0:
            a = tl.where(ok, a, 1.0)
            b = tl.where(ok, b, 1.0)
            wr = tl.zeros([K, BS], tl.float32)
            for k in range(d):
                t = tl.load(X + k * n.to(tl.int64) + w)[:, None] - tl.load(X + k * n.to(tl.int64) + r, ok, 0.0)[None, :]
                wr += t * t
            value = _ball(L, a, b, M, UP=False)
            limit = (value * (1 - M))[None, :]
            pair = use[:, None] & ok[None, :]
            wr = tl.where(pair, wr, 0.0)
            acute = ((b - L) + a > M * L)[None, :]
            cone = pair & ((vbase < limit) | (inner & acute))
            cone = cone & (_ball(b[None, :], wp, wr, M, UP=True) < limit) & (_ball(a[None, :], wq, wr, M, UP=True) < limit)
            ok = ok & (tl.max(cone.to(tl.int32), 0) == 0) & (value * (1 - M) < cut)
            size = tl.sum(ok.to(tl.int32), 0)
            if size > 0:
                at = tl.atomic_add(COUNT, size.to(tl.int64), sem="relaxed") + tl.cumsum(ok.to(tl.int32), 0) - 1
                tl.store(OUT_E + at, e, ok & (at < capacity))
                tl.store(OUT_R + at, r, ok & (at < capacity))


@triton.jit
def _need(
    X, LIST, PTR, stride, count, TP, TQ, TR, OUT, n, d, M, TABLE: tl.constexpr,
    BS: tl.constexpr,
):
    """0 if a scanned point makes the triangle redundant, else 1."""
    t = tl.program_id(0)
    if TABLE:
        base = tl.load(TP + t).to(tl.int64) * stride
        m = count
    else:
        base = tl.load(PTR + t)
        m = ((tl.load(PTR + t + 1) - base) * BS).to(tl.int32)
    p = tl.load(TP + t)
    q = tl.load(TQ + t)
    r = tl.load(TR + t)
    pq = tl.full([], 0.0, tl.float32)
    pr = tl.full([], 0.0, tl.float32)
    qr = tl.full([], 0.0, tl.float32)
    for k in range(d):
        x = tl.load(X + k * n.to(tl.int64) + p)
        y = tl.load(X + k * n.to(tl.int64) + q)
        z = tl.load(X + k * n.to(tl.int64) + r)
        pq += (x - y) * (x - y)
        pr += (x - z) * (x - z)
        qr += (y - z) * (y - z)
    limit = _ball(pq, pr, qr, M, UP=False) * (1 - M)
    acute = (pr - pq) + qr > M * pq
    needed = tl.full([], 1, tl.int32)
    s0 = 0
    live = (pq > _FLOOR) & (m > 0)
    while live:
        s, ok = _ids(LIST, base, s0, n, TABLE, BS)
        a = tl.zeros([BS], tl.float32)
        b = tl.zeros([BS], tl.float32)
        c = tl.zeros([BS], tl.float32)
        for k in range(d):
            y = tl.load(X + k * n.to(tl.int64) + s, ok, 0.0)
            a += (y - tl.load(X + k * n.to(tl.int64) + p)) * (y - tl.load(X + k * n.to(tl.int64) + p))
            b += (y - tl.load(X + k * n.to(tl.int64) + q)) * (y - tl.load(X + k * n.to(tl.int64) + q))
            c += (y - tl.load(X + k * n.to(tl.int64) + r)) * (y - tl.load(X + k * n.to(tl.int64) + r))
        ok = ok & (a < limit) & (b < limit) & (c < limit) & (s != p) & (s != q) & (s != r)
        a = tl.where(ok, a, 1.0)
        b = tl.where(ok, b, 1.0)
        c = tl.where(ok, c, 1.0)
        inner = acute & (a + b < pq * (1 - M))
        ok = ok & ((_ball(pq, a, b, M, UP=True) < limit) | inner) & (_ball(pr, a, c, M, UP=True) < limit) & (_ball(qr, b, c, M, UP=True) < limit)
        hit = tl.max(ok.to(tl.int32), 0)
        needed = needed * (1 - hit)
        s0 += BS
        live = (s0 < m) & (hit == 0)
    tl.store(OUT + t, needed)
