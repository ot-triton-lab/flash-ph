"""Bounded parent reconstruction and F2 projection of Rips tetrahedra."""

from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.critical import _rank
from flash_ph.kernels.h2 import _faces
from flash_ph.kernels.rips_h2 import _insert


@triton.jit
def replay(
    ORDER, ROWS, NEAR, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    ROOT, START, OUT, BAD, capacity, WIDTH: tl.constexpr, LOOKUP: tl.constexpr,
):
    """Reconstruct only the parent rows of one link, never its chords."""
    lane = tl.arange(0, WIDTH)
    row = ROWS + 4 * tl.load(ORDER + tl.program_id(0))
    e = tl.load(row)
    q = tl.load(row + 2)
    on = lane < tl.load(row + 3)
    start = tl.load(PTR + tl.load(row + 1))
    v = tl.load(NEAR + start + lane, on, 0)
    qv = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, q, v, on, LOOKUP)
    member = on & (qv < e)

    root = tl.load(ROOT + e)
    pick = tl.min(tl.where(member & (v == root), lane, WIDTH), 0)
    edge = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, tl.maximum(root, 0), v, member, LOOKUP) < e
    seen = member & ((lane == pick) | edge)
    todo = member & ~seen
    count = tl.sum(todo.to(tl.int32), 0)
    # Do not flip the sign of START while another warp can still be reading
    # the expected count. Publish completed rows only after all launches.
    expected = -tl.load(START + 2 * e + 1)
    if (expected != count) | (pick == WIDTH):
        tl.atomic_or(BAD, 1)
        return
    if count > 0:
        slot = tl.load(START + 2 * e).to(tl.int64)
        if (slot < 0) | (slot + count > capacity):
            tl.atomic_or(BAD, 1)
            return
        tried = tl.zeros([WIDTH], tl.int1)
        left = count
        while left > 0:
            i, x, tried, _, _, add, parent = _insert(
                lane, start, v, member, seen, todo, tried, NEAR, TABLE, SIDES, PTR,
                NBR, RANK, blocks, steps, e, WIDTH, LOOKUP)
            if add:
                tl.store(OUT + 3 * slot, e)
                tl.store(OUT + 3 * slot + 1, x)
                tl.store(OUT + 3 * slot + 2, parent)
            slot += add.to(tl.int64)
            left -= add.to(tl.int32)
            seen = seen | ((lane == i) & add)
            todo = todo & ~seen


@triton.jit
def _local(col, key):
    # 17 bits for a local column, 29 for the last edge, 17 for its opposite vertex.
    return (col.to(tl.int64) << 46) | ((key >> 32) << 17) | (key & 131071)


@triton.jit
def seed(CELLS, ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, OUT, BAD, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    on = i < n
    e = tl.load(CELLS + 3 * i, on, 0)
    a = tl.load(CELLS + 3 * i + 1, on, 0)
    b = tl.load(CELLS + 3 * i + 2, on, 0)
    u, v, w = _faces(ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, e, a, b, on, True)
    invalid = on & (((u >> 32) >= e) | ((v >> 32) >= e) | ((w >> 32) != e) | ((w & 131071) != b))
    if tl.max(invalid.to(tl.int32), 0) > 0:
        tl.atomic_or(BAD, 2)
    tl.store(OUT + 4 * i, _local(i, (e.to(tl.int64) << 32) | a), on)
    tl.store(OUT + 4 * i + 1, _local(i, u), on)
    tl.store(OUT + 4 * i + 2, _local(i, v), on)
    tl.store(OUT + 4 * i + 3, _local(i, w), on)


@triton.jit
def parents(
    KEYS, ROOT, START, TREE, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, OUT, BAD, n, B: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    on = i < n
    key = tl.load(KEYS + i, on, 0)
    e = ((key >> 17) & 536870911).to(tl.int32)
    x = (key & 131071).to(tl.int32)
    root = tl.load(ROOT + e, on, 0)
    count = tl.load(START + 2 * e + 1, on, 0)
    test = on & (count != 0) & (x != root) & (root >= 0)
    rank = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, root, x, test, True)
    indirect = test & (rank >= e)
    ask = indirect & (count < 0)
    y = tl.where(ask, -2147483648, root)
    need = indirect & (count > 0)
    slot = tl.load(START + 2 * e, need, 0)
    j = 0
    while tl.max(need.to(tl.int32), 0) > 0:
        match = need & (tl.load(TREE + 3 * (slot + j) + 1, need, -1) == x)
        y = tl.where(match, tl.load(TREE + 3 * (slot + j) + 2, match, 0), y)
        j += 1
        need = need & ~match & (j < count)
    # A cached exception must pick a different parent from the first root.
    bad = on & ((root < 0) | (indirect & (count > 0) & ((y == root) | (y == x))))
    if tl.max(bad.to(tl.int32), 0) > 0:
        tl.atomic_or(BAD, 1)
    tl.store(OUT + i, y, on)


@triton.jit
def expand(
    KEYS, Y, ROOT, ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    ROWS, PENDING, HIT, BAD, n, rows, B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    on = i < n
    key = tl.load(KEYS + i, on, 0)
    col = key >> 46
    e = ((key >> 17) & 536870911).to(tl.int32)
    x = (key & 131071).to(tl.int32)
    root = tl.load(ROOT + e, on, 0)
    y = tl.load(Y + i, on, 0)
    use = on & (x != root) & (y >= 0)
    u, v, w = _faces(ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, e, x, y, use, True)
    invalid = use & (((u >> 32) >= e) | ((v >> 32) >= e) | ((w >> 32) != e) | ((w & 131071) != y))
    if tl.max(invalid.to(tl.int32), 0) > 0:
        tl.atomic_or(BAD, 4)
    tl.store(PENDING + 3 * i, tl.where(use, _local(col, u), -1), on)
    tl.store(PENDING + 3 * i + 1, tl.where(use, _local(col, v), -1), on)
    tl.store(PENDING + 3 * i + 2, tl.where(use & (root != y), _local(col, w), -1), on)
    # ROWS maps complemented triangle indices to one-based H2 birth numbers.
    is_root = on & (y < 0)
    if tl.max((is_root & ((~y) >= rows)).to(tl.int32), 0) > 0:
        tl.atomic_or(BAD, 8)
    number = tl.load(ROWS + (~y), is_root & ((~y) < rows), 0)
    tl.store(HIT + i, tl.where(number > 0, (col << 32) | number, -1), on)
