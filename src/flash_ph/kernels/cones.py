"""Certify a cone in an edge link from either endpoint's rank-ordered neighbours."""
from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.critical import _rank


@triton.jit
def _union(a, b):
    return a | b


@triton.jit
def make_codes(PTR, NEAR, TABLE, SIDES, RANK, blocks, OUT, unit,
               K: tl.constexpr, BITS: tl.constexpr, BLOCK: tl.constexpr):
    """A monotone code for each directed candidate and each fixed anchor at p."""
    p = tl.program_id(0)
    base = tl.load(PTR + p)
    end = tl.load(PTR + p + 1)
    i = base
    while i < end:
        j = i + tl.arange(0, BLOCK)
        inside = j < end
        x = tl.load(NEAR + j, inside, 0)
        packed = tl.full([BLOCK], 0, tl.int32)
        for a in tl.static_range(K):
            c = tl.load(NEAR + base + a, base + a < end, 0)
            order = _rank(TABLE, SIDES, PTR, NEAR, RANK, blocks, 1, c, x,
                          inside & (base + a < end), True)
            tag = tl.minimum(order // unit, (1 << BITS) - 1)
            tag = tl.where(x == c, 0, tag)
            packed = packed | (tag << (a * BITS))
        tl.store(OUT + j, packed, inside)
        i += BLOCK


@triton.jit
def _test(NEAR, TABLE, SIDES, PTR, RANK, blocks, CODES, unit, base, size, q, e,
          K: tl.constexpr, BITS: tl.constexpr, BLOCK: tl.constexpr):
    """Try the first K ranked neighbours, with q at the end of the tested prefix."""
    cut = e // unit
    # q is exactly at size in p's list. Only earlier positions are eligible.
    tag_q = tl.load(CODES + base + size)
    alive = tl.full((), 0, tl.int32)
    for a in tl.static_range(K):
        tag = (tag_q >> (a * BITS)) & ((1 << BITS) - 1)
        alive = alive | tl.where((size > a) & (tag < cut), 1 << a, 0)
    j = size
    while (j > 0) & (alive != 0):
        # Near the boundary the candidate is most likely to have an obstruction.
        lane = j - BLOCK + tl.arange(0, BLOCK)
        on = lane >= 0
        at = base + tl.maximum(lane, 0)
        item = tl.load(CODES + at, on, 0)
        bad = tl.full([BLOCK], 0, tl.int32)
        for a in tl.static_range(K):
            lane_tag = (item >> (a * BITS)) & ((1 << BITS) - 1)
            bad = bad | tl.where(lane_tag >= cut, 1 << a, 0)
        probe = on & ((alive & bad) != 0)
        x = tl.load(NEAR + at, probe, 0)
        earlier = _rank(TABLE, SIDES, PTR, NEAR, RANK, blocks, 1, q, x, probe, True) < e
        blocked = tl.reduce(tl.where(probe & earlier, bad, 0), 0, combine_fn=_union)
        alive = alive & ~blocked
        j = j - BLOCK
    # The lowest surviving position gives a deterministic star. No counter
    # or record is emitted, so this is safe on a capacity retry.
    pos = tl.full((), 0, tl.int32)
    for a in tl.static_range(K):
        b = K - 1 - a
        pos = tl.where((alive & (1 << b)) != 0, b, pos)
    return tl.load(NEAR + base + pos, alive != 0, -1)


@triton.jit
def screen(ROWS, NEAR, TABLE, SIDES, PTR, RANK, blocks, CODES, unit, NEAR_RANK, WORDS, KEEP,
           K: tl.constexpr, BITS: tl.constexpr, BLOCK: tl.constexpr):
    """Try the shorter prefix first and reuse the same table on the longer one."""
    idx = tl.program_id(0)
    row = ROWS + 4 * idx
    e = tl.load(row)
    p = tl.load(row + 1)
    q = tl.load(row + 2)
    size = tl.load(row + 3)
    base = tl.load(PTR + p)
    root = _test(NEAR, TABLE, SIDES, PTR, RANK, blocks, CODES, unit, base, size, q, e,
                 K, BITS, BLOCK)
    if (root < 0) & (size > 0):
        # Rank e occurs exactly once in q's row. Orientation guarantees
        # at least size earlier entries there, including in the tied case.
        start = tl.load(PTR + q)
        stop = tl.load(PTR + q + 1)
        lo = start + size
        hi = stop
        while lo < hi:
            mid = lo + ((hi - lo) >> 1)
            before = tl.load(NEAR_RANK + mid) < e
            lo = tl.where(before, mid + 1, lo)
            hi = tl.where(before, hi, mid)
        # Reject an inconsistent position before reading the reverse code.
        found = tl.load(NEAR_RANK + lo, lo < stop, -1) == e
        other = tl.load(NEAR + lo, lo < stop, -1)
        if found & (other == p):
            root = _test(NEAR, TABLE, SIDES, PTR, RANK, blocks, CODES, unit, start, lo - start, p, e,
                         K, BITS, BLOCK)
    tl.store(WORDS + e, root + 1, root >= 0)
    tl.store(KEEP + idx, root < 0)
