"""Bounded parent reconstruction and F2 projection of Rips tetrahedra."""

from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.critical import _rank
from flash_ph.kernels.h2 import _faces
from flash_ph.kernels.rips_h2 import _insert
from flash_ph.kernels.tiles import lower_bound


@triton.jit
def prepare(IDS, ENDS, CHOICE, ENDPOINTS, STATE, ROWS, KIND, BINS, start, n,
            N_WIDTHS: tl.constexpr, B: tl.constexpr):
    """Assign disjoint slots in ID order and restore the scan orientation."""
    i = tl.program_id(0) * B + tl.arange(0, B)
    on = i < n
    e = tl.load(IDS + i, on, 0)
    slot = start + tl.load(ENDS + i - 1, on & (i > 0), 0)
    tl.store(STATE + 2 * e, slot, on)
    code = tl.load(CHOICE + e, on, 0).to(tl.int32) & 65535
    p = tl.load(ENDPOINTS + 2 * e, on, 0)
    q = tl.load(ENDPOINTS + 2 * e + 1, on, 0)
    swap = (code & 1) != 0
    tl.store(ROWS + 4 * i, e, on)
    tl.store(ROWS + 4 * i + 1, tl.where(swap, q, p), on)
    tl.store(ROWS + 4 * i + 2, tl.where(swap, p, q), on)
    tl.store(ROWS + 4 * i + 3, code >> 1, on)
    # Same lower bound as RankLookup.by_width, without uploading the
    # width table on each miss. The last bin catches unsupported widths.
    kind = tl.full([B], 0, tl.int32)
    for k in tl.static_range(N_WIDTHS):
        kind += ((code >> 1) > (32 << k)).to(tl.int32)
    tl.store(KIND + i, kind, on)
    tl.atomic_add(BINS + kind, 1, on, sem="relaxed")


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
def number_roots(TREE, KEYS, LABELS, STATUS, n, roots, steps, B: tl.constexpr):
    """Check and relabel every self-parent before publishing any new link."""
    # Replay may have returned before writing a range. Never read it in that case.
    if tl.load(STATUS) != 0:
        return
    i = tl.program_id(0) * B + tl.arange(0, B)
    on = i < n
    x = tl.load(TREE + 3 * i + 1, on, 0)
    y = tl.load(TREE + 3 * i + 2, on, 0)
    root = on & (x == y)
    if tl.max(root.to(tl.int32), 0) > 0:
        e = tl.load(TREE + 3 * i, root, 0)
        value = (e.to(tl.int64) << 32) | x
        index = lower_bound(KEYS, tl.full([B], 0, tl.int32), tl.where(root, roots, 0),
                            value, steps)
        found = root & (index < roots)
        found = found & (tl.load(KEYS + index, found, -1) == value)
        if tl.max((root & ~found).to(tl.int32), 0) > 0:
            tl.atomic_or(STATUS + 1, 1)
        tl.store(TREE + 3 * i + 2, tl.load(LABELS + index, found, 0), found)


@triton.jit
def _local(col, key):
    # 17 bits for a local column, 29 for the last edge, 17 for its opposite vertex.
    return (col.to(tl.int64) << 46) | ((key >> 32) << 17) | (key & 131071)


@triton.jit
def _invalid_faces(u, v, w, e, y):
    # An unsigned comparison also rejects corrupt negative ranks. Valid
    # ranks are nonnegative and e fits in 29 bits.
    bound = e.to(tl.uint32)
    return (((u >> 32).to(tl.uint32) >= bound) | ((v >> 32).to(tl.uint32) >= bound)
            | ((w >> 32) != e) | ((w & 131071) != y))


@triton.jit
def seed(CELLS, ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, OUT, BAD, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    on = i < n
    e = tl.load(CELLS + 3 * i, on, 0)
    a = tl.load(CELLS + 3 * i + 1, on, 0)
    b = tl.load(CELLS + 3 * i + 2, on, 0)
    u, v, w = _faces(ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, e, a, b, on, True)
    invalid = on & _invalid_faces(u, v, w, e, b)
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
    # Report misses along with the consistency check. A numbered root cannot
    # equal the reserved missing-parent sentinel.
    bad = bad | (on & ~ask & (y == -2147483648))
    status = tl.max(tl.where(bad, 2, ask.to(tl.int32)), 0)
    if status > 0:
        tl.atomic_or(BAD, status)
    tl.store(OUT + i, y, on)


@triton.jit
def expand(
    KEYS, Y, ROOT, ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    ROWS, OUT, STATUS, n, rows, B: tl.constexpr,
):
    """Append pending faces at the front of OUT and terminal hits at the back.

    STATUS holds both lengths and an error mask.
    """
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
    invalid = use & _invalid_faces(u, v, w, e, y)
    if tl.max(invalid.to(tl.int32), 0) > 0:
        tl.atomic_or(STATUS + 2, 4)
    # Each input produces at most three faces or a single hit. The two
    # regions therefore fit in 3*n slots, independent of reservation order.
    third = use & (root != y)
    width = 2 * use.to(tl.int32) + third.to(tl.int32)
    start = tl.atomic_add(STATUS, tl.sum(width, 0), sem="relaxed")
    at = start + tl.cumsum(width, 0) - width
    tl.store(OUT + at, _local(col, u), use)
    tl.store(OUT + at + 1, _local(col, v), use)
    tl.store(OUT + at + 2, _local(col, w), third)
    # ROWS maps complemented triangle indices to one-based H2 birth numbers.
    is_root = on & (y < 0)
    if tl.max((is_root & ((~y) >= rows)).to(tl.int32), 0) > 0:
        tl.atomic_or(STATUS + 2, 8)
    number = tl.load(ROWS + (~y), is_root & ((~y) < rows), 0)
    hit = (number > 0).to(tl.int32)
    end = 3 * n - tl.atomic_add(STATUS + 1, tl.sum(hit, 0), sem="relaxed")
    tl.store(OUT + end - tl.cumsum(hit, 0), (col << 32) | number, hit != 0)


@triton.jit
def odd_runs(KEYS, KEEP, n, B: tl.constexpr):
    """Mark the first key of each odd run of sorted, nonnegative Replay keys."""
    i = tl.program_id(0) * B + tl.arange(0, B)
    on = i < n
    key = tl.load(KEYS + i, on, -1)
    first = on & (key != tl.load(KEYS + i - 1, on & (i > 0), -1))
    # Double the distance from each start until the key changes. Equal keys
    # may span many programs. Even the longest run needs logarithmically many
    # probes. At most 3 * 2**28 keys keep the probe offsets in signed int32.
    last = i
    step = 1
    more = first & (key == tl.load(KEYS + i + 1, i + 1 < n, -1))
    while tl.max(more.to(tl.int32), 0) > 0:
        last = tl.where(more, i + step, last)
        step *= 2
        probe = i + step
        more = more & (key == tl.load(KEYS + probe, more & (probe < n), -1))
    # The largest successful step was step/2. Try the smaller powers of
    # two in descending order to reach the exact last equal key.
    step = step >> 2
    while step > 0:
        probe = last + step
        same = key == tl.load(KEYS + probe, first & (last > i) & (probe < n), -1)
        last = tl.where(same, probe, last)
        step = step >> 1
    tl.store(KEEP + i, first & (((last - i) & 1) == 0), on)
