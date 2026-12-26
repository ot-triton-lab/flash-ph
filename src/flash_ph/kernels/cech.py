"""Triton kernels that find the edges and triangles a Čech filtration needs.

All kernels read a dense float32 matrix of squared distances of at most ``PEAK``.
They discard a simplex only if the test holds beyond the rounding error. Keeping
a redundant simplex is always exact and only costs time.

The tests divide lengths before they multiply, so they do not depend on the scale.
Entries near the smallest float32 have an absolute error. It stays far below the
margins only if the longest edge is above ``FLOOR``. Callers must rescale the matrix
for shorter edges, see ``cech._bands``. Far entries may then saturate at ``FAR``.

A triangle pqr is redundant if some point c gives three triangles pqc, prc and
qrc of strictly smaller value: their boundaries add up to that of pqr. This
includes every point inside the ball of an acute triangle.
"""
from __future__ import annotations

import torch
from torch import Tensor
import triton
import triton.language as tl

PEAK = 2.0 ** 59
FAR = 2.0 ** 62
FLOOR = 1e-30
_FLOOR = tl.constexpr(FLOOR)


@triton.jit
def _pairs(D, OUT, n, BQ: tl.constexpr, BS: tl.constexpr):
    """For each pair p < q write m, a point clearly inside its ball, or -1.

    The value is -2 - m if no critical triangle can have pq as longest edge.
    The circumcentre of such a triangle lies within |pq| / sqrt(12) of the
    midpoint of pq. A point inside every ball centred there rules all of them out.
    """
    p = tl.program_id(0)
    first = tl.program_id(1) * BQ
    if first + BQ > p + 1:
        q = first + tl.arange(0, BQ)
        valid = (q > p) & (q < n)
        P = D + p.to(tl.int64) * n
        Q = D + q.to(tl.int64) * n
        L = tl.load(P + q, valid, 0.0)
        inner = tl.full([BQ], -1, tl.int32)
        best = tl.full([BQ], 3e38, tl.float32)
        done = ~valid
        s0 = 0
        live = True
        while live:
            s = s0 + tl.arange(0, BS)
            ok = s < n
            a = tl.load(P + s, ok, 3e37)[None, :]
            b = tl.load(Q[:, None] + s[None, :], valid[:, None] & ok[None, :], 3e37)
            total = a + b
            low = tl.min(total, 1)
            at = s0 + tl.argmin(total, 1).to(tl.int32)
            inner = tl.where((low < best) & (low < L * (1 - 1e-5)), at, inner)
            best = tl.minimum(best, low)
            # depth: L/4 - |s - mid|^2.  off: squared distance of s from line pq.
            l = L[:, None]
            # Both are relative to l.
            unit = tl.where(l > _FLOOR, l, 1.0)
            depth = (l - total) / unit * 0.5
            deep = (depth > 1e-3) & (l > _FLOOR)
            skew = tl.where(deep, a - b, 0.0) / unit
            off = 0.25 - depth - skew * skew * 0.25
            kill = deep & (3 * depth * depth * 0.999 > off + 1e-6)
            done = done | (tl.max(kill.to(tl.int32), 1) > 0)
            s0 += BS
            live = (s0 < n) & (tl.min(done.to(tl.int32), 0) == 0)
        tl.store(OUT + p.to(tl.int64) * n + q, tl.where(done, -2 - inner, inner), valid)


@triton.jit
def _ball(x, y, z):
    """Squared ball diameter of a triangle from its squared sides.

    With sides a <= b <= c the denominator does not cancel for thin triangles,
    so the relative error stays at a few units of rounding.
    """
    low = tl.minimum(x, y)
    high = tl.maximum(x, y)
    a = tl.minimum(low, z)
    b = tl.maximum(low, tl.minimum(high, z))
    c = tl.maximum(high, z)
    t = (b - c) + a
    acute = t > 0
    ratio = (t / tl.where(acute, a, 1.0)) * (t / tl.where(acute, b, 1.0))
    return tl.where(acute, c / (1 - ratio * 0.25), c)


@triton.jit
def _triangles(
    D, I, J, OUT_E, OUT_R, COUNT, n, capacity, K: tl.constexpr, BS: tl.constexpr,
):
    """Emit non-obtuse triangles pqr with longest edge pq.

    Drops those that are redundant by one of K points close to the midpoint of pq.
    """
    e = tl.program_id(0)
    p = tl.load(I + e).to(tl.int64)
    q = tl.load(J + e).to(tl.int64)
    P = D + p * n
    Q = D + q * n
    L = tl.load(P + q)

    # Best point in each of K interleaved groups of blocks.
    best = tl.full([K], 3e18, tl.float32)
    w = tl.full([K], 0, tl.int32)
    slot = tl.arange(0, K)
    group = 0
    for s0 in range(0, n, BS):
        s = s0 + tl.arange(0, BS)
        ok = (s < n) & (s != p) & (s != q)
        total = tl.load(P + s, ok, 3e18) + tl.load(Q + s, ok, 3e18)
        low = tl.min(total, 0)
        at = s0 + tl.argmin(total, 0).to(tl.int32)
        better = (slot == group) & (low < best)
        best = tl.where(better, low, best)
        w = tl.where(better, at, w)
        group += 1
        if group == K:
            group = 0
    use = ((best < 2 * L) & (L > _FLOOR))[:, None]
    W = D + w.to(tl.int64)[:, None] * n
    wp = tl.load(W + p, use, 0.0)
    wq = tl.load(W + q, use, 0.0)
    base = _ball(L, wp, wq)
    # The value of pqw is exactly L then, below that of any acute triangle on pq.
    # Comparing rounded values would miss this for nearly right triangles.
    inner = wp + wq < L * (1 - 1e-5)

    for r0 in range(0, n, BS):
        r = r0 + tl.arange(0, BS)
        ok = (r < n) & (r != p) & (r != q)
        a = tl.load(Q + r, ok, 3e18)
        b = tl.load(P + r, ok, 3e18)
        ok = ok & (a <= L) & (b <= L) & (a + b >= L * (1 - 1e-5))
        if tl.max(ok.to(tl.int32), 0) > 0:
            a = tl.where(ok, a, 1.0)
            b = tl.where(ok, b, 1.0)
            limit = (_ball(L, a, b) * (1 - 1e-5))[None, :]
            pair = use & ok[None, :]
            wr = tl.load(W + r[None, :], pair, 0.0)
            acute = ((b - L) + a > 1e-6 * L)[None, :]
            cone = pair & ((base < limit) | (inner & acute))
            cone = cone & (_ball(b[None, :], wp, wr) < limit)
            cone = cone & (_ball(a[None, :], wq, wr) < limit)
            ok = ok & (tl.max(cone.to(tl.int32), 0) == 0)
            size = tl.sum(ok.to(tl.int32), 0)
            if size > 0:
                at = tl.atomic_add(COUNT, size.to(tl.int64), sem="relaxed")
                at = at + tl.cumsum(ok.to(tl.int32), 0) - 1
                tl.store(OUT_E + at, e, ok & (at < capacity))
                tl.store(OUT_R + at, r, ok & (at < capacity))


@triton.jit
def _needed(D, TP, TQ, TR, OUT, n, BS: tl.constexpr):
    """Test one triangle for redundancy against every point."""
    t = tl.program_id(0)
    p = tl.load(TP + t).to(tl.int64)
    q = tl.load(TQ + t).to(tl.int64)
    r = tl.load(TR + t).to(tl.int64)
    P = D + p * n
    Q = D + q * n
    R = D + r * n
    pq = tl.load(P + q)
    pr = tl.load(P + r)
    qr = tl.load(Q + r)
    limit = _ball(pq, pr, qr) * (1 - 1e-5)
    acute = (pr - pq) + qr > 1e-6 * pq  # pq is the longest edge
    needed = tl.full([], 1, tl.int32)
    s0 = 0
    live = pq > _FLOOR
    while live:
        s = s0 + tl.arange(0, BS)
        ok = s < n
        a = tl.load(P + s, ok, 3e18)
        b = tl.load(Q + s, ok, 3e18)
        c = tl.load(R + s, ok, 3e18)
        ok = ok & (a < limit) & (b < limit) & (c < limit)
        a = tl.where(ok, a, 1.0)
        b = tl.where(ok, b, 1.0)
        c = tl.where(ok, c, 1.0)
        inner = acute & (a + b < pq * (1 - 1e-5))
        ok = ok & ((_ball(pq, a, b) < limit) | inner) & (_ball(pr, a, c) < limit)
        ok = ok & (_ball(qr, b, c) < limit)
        hit = tl.max(ok.to(tl.int32), 0)
        needed = needed * (1 - hit)
        s0 += BS
        live = (s0 < n) & (hit == 0)
    tl.store(OUT + t, needed)


def pair_witnesses(D: Tensor) -> Tensor:
    """(n, n) int32 matrix of ``_pairs`` codes, defined above the diagonal."""
    n = len(D)
    out = torch.empty((n, n), dtype=torch.int32, device=D.device)
    _pairs[(n, triton.cdiv(n, 32))](D, out, n, BQ=32, BS=32, num_warps=4)
    return out


def triangle_candidates(D: Tensor, i: Tensor, j: Tensor) -> tuple[Tensor, Tensor]:
    """Pair positions and third vertices, unordered. ``i`` and ``j`` are int32."""
    capacity = 1 << 22
    while True:
        edge, third = (torch.empty(capacity, dtype=torch.int32, device=D.device)
                       for _ in range(2))
        count = torch.zeros(1, dtype=torch.int64, device=D.device)
        if i.numel():
            _triangles[(i.numel(),)](
                D, i, j, edge, third, count, len(D), capacity, K=4, BS=64, num_warps=4)
        size = int(count)
        if size <= capacity:
            return edge[:size].long(), third[:size].long()
        capacity = size


def needed_triangles(D: Tensor, p: Tensor, q: Tensor, r: Tensor) -> Tensor:
    """Mask of triangles that no point makes redundant."""
    out = torch.empty(p.numel(), dtype=torch.int32, device=D.device)
    if p.numel():
        _needed[(p.numel(),)](D, p, q, r, out, len(D), BS=64, num_warps=2)
    return out > 0
