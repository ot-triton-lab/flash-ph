"""Triton kernels for the edges of a Rips filtration and their neighbour lists.

Points are cut into blocks of 32. A tile is a pair of blocks (I, J), I <= J, and
one program computes its 32 x 32 distances. No distance is computed twice: the
bits of the pairs that may be edges give the edges and every position in the
neighbour lists.
"""
from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import popc


@triton.jit
def tile_bits(
    LOW, HIGH, TI, TJ, BITS, COUNTS, SIZE, UNCLEAR, n, d, below, above,
    BOXES: tl.constexpr,
):
    """Mark the pairs of each tile with a squared distance of at most ``above``.

    LOW and HIGH hold the corners of boxes, one axis after the other, or the
    same points twice, in float32 or float64. BITS gets a word per row of the
    tile, COUNTS the pairs per column and then per row. UNCLEAR counts marked
    squares above ``below``.
    """
    t = tl.program_id(0)
    lane = tl.arange(0, 32)
    i = tl.load(TI + t) * 32 + lane
    j = tl.load(TJ + t) * 32 + lane
    squared = tl.zeros([32, 32], LOW.dtype.element_ty)
    for k in range(0, d, 4):
        axis = k + tl.arange(0, 4)
        row = axis.to(tl.int64)[:, None] * n
        on_i = (axis[:, None] < d) & (i[None, :] < n)
        on_j = (axis[:, None] < d) & (j[None, :] < n)
        gap = (tl.load(LOW + row + i[None, :], on_i, 0.0)[:, :, None]
               - tl.load(HIGH + row + j[None, :], on_j, 0.0)[:, None, :])
        if BOXES:
            back = (tl.load(LOW + row + j[None, :], on_j, 0.0)[:, None, :]
                    - tl.load(HIGH + row + i[None, :], on_i, 0.0)[:, :, None])
            gap = tl.maximum(tl.maximum(gap, back), 0.0)
        squared += tl.sum(gap * gap, 0)
    pair = (squared <= above) & (i[:, None] < n) & (j[None, :] < n)
    if BOXES:
        pair = pair & (i[:, None] <= j[None, :])
    else:
        pair = pair & (i[:, None] < j[None, :])
    _store_bits(pair, BITS, COUNTS, SIZE, t)
    unclear = tl.sum((pair & (squared > below)).to(tl.int32))
    if unclear > 0:
        tl.atomic_add(UNCLEAR, unclear.to(tl.int64), sem="relaxed")


@triton.jit
def _store_bits(pair, BITS, COUNTS, SIZE, t):
    lane = tl.arange(0, 32)
    one = pair.to(tl.int32)
    at = 32 * t.to(tl.int64)
    tl.store(BITS + at + lane, tl.sum(one << lane[None, :], 1))
    tl.store(COUNTS + 2 * at + lane, tl.sum(one, 0).to(tl.uint8))
    tl.store(COUNTS + 2 * at + 32 + lane, tl.sum(one, 1).to(tl.uint8))
    tl.store(SIZE + t, tl.sum(one))


@triton.jit
def tensor_pairs(
    Q, BIAS, INV, TI, TJ, PAIRS, TOTAL, capacity, n, d,
    BLOCK: tl.constexpr, K: tl.constexpr,
):
    """Keep possible edges of one block pair. Only nonempty blocks reserve space."""
    t = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    i = tl.load(TI + t) * BLOCK + lane
    j = tl.load(TJ + t) * BLOCK + lane
    dot = tl.zeros((BLOCK, BLOCK), dtype=tl.int32)
    for k in range(0, d, K):
        axis = k + tl.arange(0, K)
        a = tl.load(Q + i[:, None].to(tl.int64) * d + axis[None, :],
                    (i[:, None] < n) & (axis[None, :] < d), 0)
        b = tl.load(Q + j[:, None].to(tl.int64) * d + axis[None, :],
                    (j[:, None] < n) & (axis[None, :] < d), 0)
        dot = tl.dot(a, tl.trans(b), dot, out_dtype=tl.int32)

    # Squared norms and quantization errors have already been folded into BIAS.
    # INV is a power of two. Round the sum and twice the dot product the same way.
    bi = tl.load(BIAS + i, i < n, 0.)
    bj = tl.load(BIAS + j, j < n, 0.)
    si = tl.load(INV + i, i < n, 0.)
    sj = tl.load(INV + j, j < n, 0.)
    bound = bi[:, None] * sj[None, :] + bj[None, :] * si[:, None]
    keep = ((dot + dot).to(tl.float32) >= bound) & (i[:, None] < j[None, :]) & (j[None, :] < n)
    rows = tl.sum(keep.to(tl.int32), 1)
    count = tl.sum(rows, 0)
    if count > 0:
        start = tl.atomic_add(TOTAL, count.to(tl.int64), sem="relaxed")
        offset = tl.cumsum(rows, 0) - rows
        at = start + offset[:, None] + tl.cumsum(keep.to(tl.int32), 1) - 1
        key = i[:, None].to(tl.int64) * n + j[None, :]
        tl.store(PAIRS + at, key, keep & (at < capacity))


@triton.jit
def _squares(X, Y, i, j, m, n, d):
    """Squared lengths in coordinate order, as in pair_lengths. Disable FP fusion."""
    total = tl.zeros([32, 32], tl.float64)
    for k in range(d):
        a = tl.load(X + i.to(tl.int64) * d + k, i < m, 0.0).to(tl.float64)
        b = tl.load(Y + j.to(tl.int64) * d + k, j < n, 0.0).to(tl.float64)
        delta = a[:, None] - b[None, :]
        total += delta * delta
    return total


@triton.jit
def tile_distances(X, Y, OUT, m, n, d):
    """Write reference distances between two blocks of points."""
    lane = tl.arange(0, 32)
    i = tl.program_id(0) * 32 + lane
    j = tl.program_id(1) * 32 + lane
    length = tl.sqrt(_squares(X, Y, i, j, m, n, d))
    at = i[:, None].to(tl.int64) * n + j[None, :]
    tl.store(OUT + at, length, (i[:, None] < m) & (j[None, :] < n))


@triton.jit
def exact_bits(X, TI, TJ, BITS, COUNTS, SIZE, LIMIT, n, d):
    """Mark the pairs of each tile whose squared length is below a limit.

    The sums are those of ``pair_lengths``, with the same options.
    """
    t = tl.program_id(0)
    lane = tl.arange(0, 32)
    i = tl.load(TI + t) * 32 + lane
    j = tl.load(TJ + t) * 32 + lane
    pair = (i[:, None] < j[None, :]) & (j[None, :] < n)
    _store_bits(pair & (_squares(X, X, i, j, n, n, d) < tl.load(LIMIT)), BITS, COUNTS, SIZE, t)


@triton.jit
def tile_pairs(TI, TJ, BITS, START, OUT_I, OUT_J):
    """Write the marked pairs of each tile from START on, row by row."""
    t = tl.program_id(0)
    lane = tl.arange(0, 32)
    word = tl.load(BITS + 32 * t.to(tl.int64) + lane)
    pair = tl.reshape((word[:, None] >> lane[None, :]) & 1, [1024])
    at = tl.load(START + t) + tl.cumsum(pair, 0) - 1
    i = tl.load(TI + t) * 32 + lane
    j = tl.load(TJ + t) * 32 + lane
    tl.store(OUT_I + at, tl.reshape(tl.broadcast_to(i[:, None], [32, 32]), [1024]), pair != 0)
    tl.store(OUT_J + at, tl.reshape(tl.broadcast_to(j[None, :], [32, 32]), [1024]), pair != 0)


@triton.jit
def pair_lengths(X, I, J, OUT, CUTOFF, count, d, BLOCK: tl.constexpr, SQUARES: tl.constexpr):
    """Reference lengths of listed pairs, or -1 for those not below the cutoff.

    Squares are rounded and added in float64 in the order of the coordinates.
    The CPU path does the same, so this needs ``enable_fp_fusion=False``.
    With SQUARES, OUT gets the float64 sums instead, infinite from the cutoff on.
    """
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    on = index < count
    i = tl.load(I + index, on, 0).to(tl.int64) * d
    j = tl.load(J + index, on, 0).to(tl.int64) * d
    total = tl.zeros([BLOCK], tl.float64)
    for k in range(d):
        delta = (tl.load(X + i + k, on, 0.0).to(tl.float64)
                 - tl.load(X + j + k, on, 0.0).to(tl.float64))
        total += delta * delta
    if SQUARES:
        tl.store(OUT + index, tl.where(total < tl.load(CUTOFF), total, float("inf")), on)
    else:
        length = tl.sqrt(total)
        tl.store(OUT + index, tl.where(length < tl.load(CUTOFF), length.to(tl.float32), -1.0), on)


@triton.jit
def _square(a, b):
    """The square of a - b as a rounded product and a correction."""
    s = a - b
    v = a - s
    e = (a - (s + v)) + (v - b)
    p = s * s
    return p, tl.fma(s + s, e, tl.fma(s, s, -p))


@triton.jit
def _add(a, b):
    """The rounded sum of two nonnegative numbers and its error."""
    total = a + b
    return total, tl.minimum(a, b) - (total - tl.maximum(a, b))


@triton.jit
def tile_lengths(
    X, TI, TJ, OUT, QUEUE, COUNT, capacity, n, d, cutoff, tolerance,
):
    """Fill a symmetric matrix with the lengths below the cutoff, and infinity.

    Float64 is up to 64 times slower than float32, so sums are kept as two
    float32 numbers. Blocks of four coordinates start afresh, which keeps the
    error of the sum near 2**-48 times a small multiple of d. An interval around
    the root contains the float64 reference. If both ends round to the same
    float32 number, so does the reference. Other pairs i * n + j go to QUEUE.

    Needs ``enable_fp_fusion=False``: the error terms rely on each rounding.
    """
    t = tl.program_id(0)
    lane = tl.arange(0, 32)
    i = tl.load(TI + t) * 32 + lane
    j = tl.load(TJ + t) * 32 + lane
    high = tl.zeros([32, 32], tl.float32)
    low = tl.zeros([32, 32], tl.float32)
    for k in range(0, d, 4):
        part = tl.zeros([32, 32], tl.float32)
        rest = tl.zeros([32, 32], tl.float32)
        for m in tl.static_range(4):
            row = X + (k + m).to(tl.int64) * n
            a = tl.load(row + i, (i < n) & (k + m < d), 0.0)
            b = tl.load(row + j, (j < n) & (k + m < d), 0.0)
            p, q = _square(a[:, None], b[None, :])
            part, r = _add(part, p)
            rest = rest + (r + q)
        total, r = _add(high, part)
        low = (low + r) + rest
        high = total + low
        z = high - total
        low = (total - (high - z)) + (low - z)
    root = tl.sqrt_rn(high)
    delta = tl.div_rn((tl.fma(-root, root, high) + low) * 0.5, root)
    margin = tolerance * root
    length = root + (delta - margin)
    # The bounds are 2**-60 and 2**120. Other sums may underflow or overflow.
    sure = (length == root + (delta + margin)) & (length != cutoff)
    sure = sure & (high >= 8.673617379884035e-19) & (high <= 1.329227995784916e36)
    pair = (i[:, None] < j[None, :]) & (j[None, :] < n)
    length = tl.where(length < cutoff, length, float("inf"))
    tl.store(OUT + i[:, None] * n + j[None, :], length, pair)
    tl.store(OUT + j[None, :] * n + i[:, None], length, pair)
    unsure = (pair & ~sure).to(tl.int32)
    count = tl.sum(unsure)
    if count > 0:
        at = tl.atomic_add(COUNT, count, sem="relaxed")
        at = at + tl.reshape(tl.cumsum(tl.reshape(unsure, [1024]), 0), [32, 32]) - 1
        tl.store(QUEUE + at, i[:, None] * n + j[None, :], (unsure != 0) & (at < capacity))


@triton.jit
def row_offsets(COUNTS, SIDES, FIRST, OFFSET, DEGREE, CHUNK: tl.constexpr):
    """Where each row of a tile starts within the neighbour list of its point.

    Side 2t of tile t holds its columns as rows of block J, side 2t + 1 its rows.
    SIDES lists them by block and then by neighbouring block, from FIRST on.
    """
    block = tl.program_id(0)
    lane = tl.arange(0, 32)
    at = tl.load(FIRST + block)
    stop = tl.load(FIRST + block + 1)
    total = tl.zeros([32], tl.int32)
    while at < stop:
        index = at + tl.arange(0, CHUNK)
        on = index < stop
        side = tl.load(SIDES + index, on, 0)[:, None] * 32 + lane[None, :]
        count = tl.load(COUNTS + side, on[:, None], 0).to(tl.int32)
        until = tl.cumsum(count, 0)
        tl.store(OFFSET + side, total[None, :] + until - count, on[:, None])
        total += tl.sum(count, 0)
        at += CHUNK
    tl.store(DEGREE + block * 32 + lane, total)


@triton.jit
def neighbours(TI, TJ, BITS, START, OFFSET, PTR, RANK, VERTEX, VERTEX_RANK, SLOT,
               COMPACT: tl.constexpr = False):
    """Write both directions of the edges of a tile into lists sorted by vertex.

    RANK holds the filtration rank of each edge in tile order. SLOT gets the two
    positions of each edge, first the one in the list of its smaller vertex.
    """
    t = tl.program_id(0)
    lane = tl.arange(0, 32)
    i = tl.load(TI + t) * 32 + lane
    j = tl.load(TJ + t) * 32 + lane
    word = tl.load(BITS + 32 * t.to(tl.int64) + lane)
    pair = (word[:, None] >> lane[None, :]) & 1
    on = pair != 0
    e = tl.load(START + t) + tl.reshape(tl.cumsum(tl.reshape(pair, [1024]), 0), [32, 32]) - 1
    rank = tl.load(RANK + e, on, 0)
    side = OFFSET + 64 * t.to(tl.int64)
    first = tl.load(PTR + i) + tl.load(side + 32 + lane)
    second = tl.load(PTR + j) + tl.load(side + lane)
    at_i = first[:, None] + tl.cumsum(pair, 1) - 1
    at_j = second[None, :] + tl.cumsum(pair, 0) - 1
    tl.store(VERTEX_RANK + at_i, rank, on)
    tl.store(VERTEX_RANK + at_j, rank, on)
    if not COMPACT:
        tl.store(VERTEX + at_i, j[None, :], on)
        tl.store(VERTEX + at_j, i[:, None], on)
        slot = SLOT + 2 * e.to(tl.int64)
        tl.store(slot, at_i, on)
        tl.store(slot + 1, at_j, on)


@triton.jit
def lookup_tables(TI, TJ, BITS, OFFSET, PTR, TABLE, SIDES, blocks):
    """Where to find the edge between any two points.

    TABLE names, for two blocks, one side of their tile. For each point of the
    first block, that side has a mask of its neighbours in the second one and, in
    the upper half, the position of the first of them in its list by vertex.
    """
    t = tl.program_id(0)
    lane = tl.arange(0, 32)
    i = tl.load(TI + t)
    j = tl.load(TJ + t)
    row = tl.load(BITS + 32 * t.to(tl.int64) + lane)
    pair = (row[:, None] >> lane[None, :]) & 1
    column = tl.sum(pair << lane[:, None], 0)
    side = OFFSET + 64 * t.to(tl.int64)
    first = tl.load(PTR + i * 32 + lane) + tl.load(side + 32 + lane)
    second = tl.load(PTR + j * 32 + lane) + tl.load(side + lane)
    if i == j:
        # Smaller neighbours come first in the lists.
        row = row | column
        first = second
    out = SIDES + 64 * t.to(tl.int64) + lane
    tl.store(out, (first.to(tl.int64) << 32) | (row.to(tl.int64) & 4294967295))
    tl.store(out + 32, (second.to(tl.int64) << 32) | (column.to(tl.int64) & 4294967295))
    tl.store(TABLE + i.to(tl.int64) * blocks + j, 2 * t)
    if i != j:
        tl.store(TABLE + j.to(tl.int64) * blocks + i, 2 * t + 1)


@triton.jit
def lower_bound(KEY, lo, hi, value, steps):
    """First position from lo to hi - 1 whose key is not below ``value``, or hi."""
    for _ in range(steps):
        mid = lo + ((hi - lo) >> 1)
        less = tl.load(KEY + mid, lo < hi, 0) < value
        lo = tl.where((lo < hi) & less, mid + 1, lo)
        hi = tl.where(less, hi, mid)
    return lo


@triton.jit
def locate(TABLE, SIDES, PTR, NBR, blocks, steps, y, x, valid, LOOKUP: tl.constexpr):
    """Position of x in the neighbour list of y by vertex, and whether it is there.

    The mask of the neighbours of y among 32 points gives the position, see
    ``lookup_tables``. Without LOOKUP, a binary search finds it.
    """
    if LOOKUP:
        side = tl.load(TABLE + (y >> 5).to(tl.int64) * blocks + (x >> 5), valid, -1)
        hit = side >= 0
        entry = tl.load(SIDES + 32 * side.to(tl.int64) + (y & 31), hit, 0)
        mask = entry.to(tl.int32)
        bit = 1 << (x & 31)
        hit = (mask & bit) != 0
        at = (entry >> 32).to(tl.int32) + popc(mask & (bit - 1))
    else:
        stop = tl.load(PTR + y + 1)
        at = lower_bound(NBR, tl.where(valid, tl.load(PTR + y), 0),
                         tl.where(valid, stop, 0), x, steps)
        hit = valid & (at < stop)
        hit = hit & (tl.load(NBR + at, hit, -1) == x)
    return at, hit


@triton.jit
def pair_ranks(
    I, J, OUT, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, count, edges,
    BLOCK: tl.constexpr, LOOKUP: tl.constexpr,
):
    """Ranks of listed pairs in the graph, or -1 for those that are no edges."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    i = tl.load(I + index, valid, 0)
    j = tl.load(J + index, valid, 0)
    at, hit = locate(TABLE, SIDES, PTR, NBR, blocks, steps, i, j, valid, LOOKUP)
    rank = tl.load(RANK + at, hit, -1)
    tl.store(OUT + index, tl.where(rank < edges, rank, -1), valid)


@triton.jit
def sort_rows(ROWS, PTR, VERTEX, VERTEX_RANK, NEAR, NEAR_RANK, EARLIER, WIDTH: tl.constexpr):
    """Sort one neighbour list per program by rank, in registers.

    EARLIER gets, for each entry of the list by vertex, how many are earlier.
    """
    row = tl.load(ROWS + tl.program_id(0))
    lane = tl.arange(0, WIDTH)
    start = tl.load(PTR + row)
    on = lane < tl.load(PTR + row + 1) - start
    rank = tl.load(VERTEX_RANK + start + lane, on, 2147483647).to(tl.int64)
    key = tl.sort((rank << 32) | lane)
    at = start + (key & 4294967295).to(tl.int32)
    tl.store(NEAR + start + lane, tl.load(VERTEX + at, on, 0), on)
    tl.store(NEAR_RANK + start + lane, (key >> 32).to(tl.int32), on)
    tl.store(EARLIER + at, lane, on)


@triton.jit
def orient(EDGES, I, J, RANK, SLOT, EARLIER, ROWS, count, BLOCK: tl.constexpr):
    """Store (rank, a, b, size) for the edges ab at some positions in tile order.

    End a has at most as many earlier neighbours as b. They are the first
    ``size`` entries in its list by rank.
    """
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    on = index < count
    t = tl.load(EDGES + index, on, 0)
    i = tl.load(I + t, on, 0)
    j = tl.load(J + t, on, 0)
    slot = SLOT + 2 * t
    size_i = tl.load(EARLIER + tl.load(slot, on, 0), on, 0)
    size_j = tl.load(EARLIER + tl.load(slot + 1, on, 0), on, 0)
    swap = size_j < size_i
    out = ROWS + 4 * index.to(tl.int64)
    tl.store(out, tl.load(RANK + t, on, 0), on)
    tl.store(out + 1, tl.where(swap, j, i), on)
    tl.store(out + 2, tl.where(swap, i, j), on)
    tl.store(out + 3, tl.minimum(size_i, size_j), on)


@triton.jit
def append_rows(ROWS, COUNT, CAPACITY, NEAR_RANK, start, stop, steps, keep, e, a, b):
    """Append rows (rank, a, b, size) like those of ``orient`` for the edges ab in ``keep``.

    The lists of a start at ``start``. COUNT also counts rows beyond CAPACITY.
    """
    one = keep.to(tl.int64)
    found = tl.sum(one, 0)
    if found > 0:
        slot = tl.atomic_add(COUNT, found) + tl.cumsum(one, 0) - 1
        size = lower_bound(NEAR_RANK, tl.where(keep, start, 0),
                           tl.where(keep, stop, 0), e, steps) - start
        keep = keep & (slot < CAPACITY)
        tl.store(ROWS + 4 * slot, e, keep)
        tl.store(ROWS + 4 * slot + 1, a, keep)
        tl.store(ROWS + 4 * slot + 2, b, keep)
        tl.store(ROWS + 4 * slot + 3, size.to(tl.int32), keep)


@triton.jit
def compact_rows(
    KEYS, PTR, ENDS, NEAR, NEAR_RANK, MINIMUM, offset, n, BLOCK: tl.constexpr
):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    on = t < n
    key = tl.load(KEYS + t, on, 0)
    row = (key >> 32).to(tl.int32)
    rank = key.to(tl.int32)
    a = tl.load(ENDS + 2 * rank, on, 0)
    b = tl.load(ENDS + 2 * rank + 1, on, 0)
    swap = (row == b).to(tl.int32)
    size = offset + t - tl.load(PTR + row, on, 0)
    # A lexicographic minimum over the two directed rows. A tie keeps a first.
    tl.atomic_min(MINIMUM + rank, 2 * size + swap, on, sem="relaxed")
    tl.store(NEAR + offset + t, tl.where(swap != 0, a, b), on)
    tl.store(NEAR_RANK + offset + t, rank, on)


@triton.jit
def orient_compact(AT, ORDER, CHOICE, ENDS, OUT, n, BLOCK: tl.constexpr):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    on = t < n
    pos = tl.load(AT + t, on, 0)
    rank = tl.load(ORDER + pos, on, 0)
    code = tl.load(CHOICE + rank, on, 0).to(tl.int32)
    if CHOICE.dtype.element_ty == tl.int16:
        code = code & 65535
    a = tl.load(ENDS + 2 * rank, on, 0)
    b = tl.load(ENDS + 2 * rank + 1, on, 0)
    row = OUT + 4 * t.to(tl.int64)
    swap = (code & 1) != 0
    tl.store(row, rank, on)
    tl.store(row + 1, tl.where(swap, b, a), on)
    tl.store(row + 2, tl.where(swap, a, b), on)
    tl.store(row + 3, code >> 1, on)
