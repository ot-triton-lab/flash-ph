"""Flow of triangles through tetrahedra, for ``h2.py``."""
from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.critical import _rank


@triton.jit
def _corner(p, x, y, px, py, xy):
    """Triangle pxy as its last edge and the opposite vertex."""
    edge = tl.maximum(px, tl.maximum(py, xy))
    vertex = tl.where(edge == px, y, tl.where(edge == py, x, p))
    return (edge.to(tl.int64) << 32) | vertex


@triton.jit
def _faces(ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, e, x, y, use, LOOKUP: tl.constexpr):
    """The faces of pqxy other than pqx, where e is pq.

    In a Čech filtration, a parent y may have longer edges to p or q than pq.
    """
    p = tl.load(ENDS + 2 * e, use, 0)
    q = tl.load(ENDS + 2 * e + 1, use, 0)
    xy = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, x, y, use, LOOKUP)
    px = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, p, x, use, LOOKUP)
    py = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, p, y, use, LOOKUP)
    qx = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, q, x, use, LOOKUP)
    qy = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, q, y, use, LOOKUP)
    return (_corner(p, x, y, px, py, xy), _corner(q, x, y, qx, qy, xy),
            _corner(p, q, y, e, py, qy))


@triton.jit
def flow(
    CHORDS, ENDS, ROOT, START, TREE, HIGH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    COLUMNS, STACK, capacity, LOST, LOOKUP: tl.constexpr,
):
    """Project the four faces of pqxy, one column per warp.

    Pop up to 32 triangles at once. Replace pqx by the three other faces of
    pqxy for parent y. First roots disappear. Other roots have a complemented
    triangle number as parent. Write the answers as negative keys from the
    far end of the stack. LOST[0] gets bit 0 if the two parts would overlap,
    and bit 1 for a triangle without any parent. LOST[1:] marks failed columns.
    """
    column = tl.program_id(0).to(tl.int64)
    original = column if COLUMNS is None else tl.load(COLUMNS + column)
    stack = STACK + column * capacity
    chord = CHORDS + 3 * column
    owner = tl.load(chord)
    a = tl.load(chord + 1)
    b = tl.load(chord + 2)
    u, v, w = _faces(ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, owner, a, b, True, LOOKUP)
    tl.store(stack, (owner.to(tl.int64) << 32) | a)
    tl.store(stack + 1, u)
    tl.store(stack + 2, v)
    tl.store(stack + 3, w)
    lane = tl.arange(0, 32)
    top = tl.full([], 4, tl.int32)
    stop = capacity
    while (top > 0) & (top <= stop):
        tl.debug_barrier()
        base = tl.maximum(0, top - 32)
        on = base + lane < top
        key = tl.load(stack + base + lane, on, 0)
        e = (key >> 32).to(tl.int32)
        x = key.to(tl.int32)
        root = tl.load(ROOT + e, on, 0)
        y = root
        known = root >= 0
        at = tl.load(START + 2 * e, on, 0).to(tl.uint32).to(tl.int64)
        count = tl.load(START + 2 * e + 1, on, 0)
        for j in range(tl.max(count, 0)):
            if HIGH is None:
                row = TREE + 3 * (at + j)
                same = tl.load(row + 1, j < count, -1) == x
                y = tl.where(same, tl.load(row + 2, same, 0), y)
            else:
                # See rips_stream.pack. Wide high words already carry the sign.
                word = tl.load(TREE + at + j, j < count, 0)
                bits = tl.load(HIGH + at + j, j < count, 0).to(tl.int32)
                vertex = (word & 65535) | ((bits & 1) << 16)
                same = (j < count) & (vertex == x)
                upper = bits >> 1
                if HIGH.dtype.element_ty == tl.uint8:
                    upper = upper - ((upper & 64) << 1)
                parent = ((word >> 16) & 65535) | (upper << 16)
                y = tl.where(same, parent, y)
            known = known | same
        if tl.max((on & ~known).to(tl.int32), 0) > 0:
            tl.atomic_or(LOST, 2)
        use = on & (x != root) & (y >= 0)
        hit = y < 0
        width = 2 * use.to(tl.int32) + (use & (y != root)).to(tl.int32)
        new = base + tl.cumsum(width, 0) - width
        top = base + tl.sum(width, 0)
        end = stop - tl.cumsum(hit.to(tl.int32), 0)
        stop -= tl.sum(hit.to(tl.int32), 0)
        if top <= stop:
            first, second, third = _faces(ENDS, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
                                          e, x, y, use, LOOKUP)
            tl.debug_barrier()
            tl.store(stack + new, first, use)
            tl.store(stack + new + 1, second, use)
            tl.store(stack + new + 2, third, use & (y != root))
            answer = (original << 32) | ~y
            tl.store(stack + end, ~answer, hit)
    if top > stop:
        tl.store(LOST + 1 + column, 1)
        tl.atomic_or(LOST, 1)


@triton.jit
def column_bounds(KEYS, BEGIN, END, n, BLOCK: tl.constexpr):
    """Find each nonempty column's local interval in this sorted piece."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    on = i < n
    column = tl.load(KEYS + i, on, 0) >> 32
    before = tl.load(KEYS + i - 1, on & (i > 0), -1) >> 32
    after = tl.load(KEYS + i + 1, i + 1 < n, -1) >> 32
    tl.store(BEGIN + column, i, on & (column != before))
    tl.store(END + column, i + 1, on & (column != after))


@triton.jit
def place_columns(KEYS, SHIFT, OUT, n, BLOCK: tl.constexpr):
    """Translate each local interval into its assigned space in the output."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    on = i < n
    key = tl.load(KEYS + i, on, 0)
    shift = tl.load(SHIFT + (key >> 32), on, 0)
    tl.store(OUT + (i + shift), key, on)
