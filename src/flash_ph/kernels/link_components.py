"""Connected components of ordered triangle links for CUDA H2 reduction."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

# At most two 8 MiB bitmaps plus a left halo and compacted output indices.
_MASK_WORDS = 2 ** 21
_MAX_WIDTH = 1024


@triton.jit
def _link_adjacency(
    TRI, PTR, CSR, NBR, RANK, LIMIT, MASK, BEGIN, END, EDGE_BASE,
    STEPS: tl.constexpr, WORDS: tl.constexpr, ROWS: tl.constexpr,
):
    """One bit per local link neighbour, shared by all rows of the same edge."""
    local = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    word = tl.program_id(1)
    lane = tl.arange(0, 32)
    valid = local < END - BEGIN
    row = BEGIN + local
    key = tl.load(TRI + row, valid, 0)
    e = (key >> 32).to(tl.int32)
    w = key.to(tl.int32)
    start = tl.load(PTR + (e - EDGE_BASE), valid, 0)
    stop = tl.load(PTR + (e - EDGE_BASE) + 1, valid, 0)
    live = valid & (tl.load(LIMIT + e, valid, 2147483647) != 2147483647)
    pos = start[:, None] + word * 32 + lane[None, :]
    test = live[:, None] & (pos < stop[:, None])
    x = tl.load(TRI + pos, test, 0).to(tl.int32)

    # Batched lower_bound on w's sorted CSR neighbours. Rank, including the
    # tie break, determines membership. No dense n by n distance table.
    left = tl.load(CSR + w, live, 0)
    right = tl.load(CSR + w + 1, live, 0)
    lo = tl.where(test, left[:, None], 0)
    hi = tl.where(test, right[:, None], 0)
    for _ in range(STEPS):
        mid = lo + ((hi - lo) >> 1)
        less = tl.load(NBR + mid, lo < hi, 0) < x
        lo = tl.where((lo < hi) & less, mid + 1, lo)
        hi = tl.where(less, hi, mid)
    match = test & (lo < right[:, None])
    match = match & (tl.load(NBR + lo, match, -1) == x)
    match = match & (tl.load(RANK + lo, match, 0) < e[:, None])
    # Disjoint one-hot bits make a sum equivalent to bitwise OR.
    mask = tl.sum(tl.where(match, 1 << lane[None, :], 0), 1)
    tl.store(MASK + local * WORDS + word, mask, valid)


@triton.jit
def _component_reps(
    TRI, PTR, PIVOTS, LIMIT, ADJ, OUT, BASE, BEGIN, END, EDGE_BASE,
    STREAM: tl.constexpr,
    WIDTH: tl.constexpr, ROWS: tl.constexpr,
):
    """Keep the first extension in each component except the implicit one."""
    WORDS: tl.constexpr = WIDTH // 32
    local = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = local < END - BEGIN
    row = BEGIN + local
    key = tl.load(TRI + row, valid, 0)
    e = (key >> 32).to(tl.int32)
    w = key.to(tl.int32)
    start = tl.load(PTR + (e - EDGE_BASE), valid, 0)
    live = valid & (w >= tl.load(LIMIT + e, valid, 2147483647))
    if not STREAM:
        live = live & (tl.load(PIVOTS + row, valid, -1) >= 0)
    j = tl.arange(0, WIDTH)[None, :]
    bit = 1 << (j % 32)
    offset = (row - BASE)[:, None] * WORDS + j // 32
    neighbors = tl.load(ADJ + offset, live[:, None], 0)
    # S consists only of earlier link vertices adjacent to w before e.
    eligible = (j < (row - start)[:, None]) & ((neighbors & bit) != 0)
    root = tl.min(tl.where(eligible, j, WIDTH), 1)
    if STREAM:
        # Earlier positions are either the first triangle (an H1 death)
        # or guaranteed apparent H2 births. Only later empty sets matter.
        tl.store(PIVOTS + row, live & (root == WIDTH), valid)
    frontier = j == root[:, None]
    unseen = eligible & ~frontier
    keep = tl.full((ROWS, WIDTH), False, tl.int1)

    while tl.sum(unseen.to(tl.int32)) > 0:
        # Exhaust the frontier before seeding the next component. A path
        # through a later vertex is valid as its intermediate columns cancel.
        priority = tl.where(frontier, j, tl.where(unseen, WIDTH + j, 2 * WIDTH))
        pick = tl.min(priority, 1)
        x = pick % WIDTH
        seed = (pick >= WIDTH) & (pick < 2 * WIDTH)
        keep = keep | (seed[:, None] & (j == x[:, None]))
        neighbor_offset = (start - BASE + x)[:, None] * WORDS + j // 32
        adjacent = tl.load(ADJ + neighbor_offset, (pick < 2 * WIDTH)[:, None], 0)
        new = unseen & ((adjacent & bit) != 0)
        unseen = unseen & ~new & (j != x[:, None])
        frontier = (frontier & (j != x[:, None])) | new

    flags = tl.reshape(tl.where(keep, bit, 0), (ROWS, WORDS, 32))
    dst = local[:, None] * WORDS + tl.arange(0, WORDS)[None, :]
    tl.store(OUT + dst, tl.sum(flags, 2), valid[:, None])


def component_batches(tets, pivots, limit, earliest, batch_size, *, stream=False):
    """Produce ordered residual keys with workspace independent of tet count.

    Pair queries supply apparent witnesses in pivots. Diagram tiles instead
    receive a boolean mask of non-root triangles lacking an apparent pivot.
    """
    ptr, tri = tets.tri_ptr, tets.triangles
    sizes = ptr[1:] - ptr[:-1]
    size = int(sizes.max())
    cursor = earliest
    if size > _MAX_WIDTH:
        # One unusually wide link must not disable pruning on other edges.
        # Only contiguous range boundaries cross to the host, never columns.
        wide = sizes > _MAX_WIDTH
        size = int(sizes.masked_fill(wide, 0).max())
        pad = wide.new_zeros(1)
        flags = torch.cat((pad, wide, pad))
        spans = ptr[flags[1:] != flags[:-1]].view(-1, 2).tolist()
        del flags, wide
    else:
        spans = []
    del sizes
    for lo, hi in spans:
        if hi <= cursor:
            continue
        if cursor < lo:
            yield from _bounded(tets, pivots, limit, cursor, lo, size, batch_size, stream)
        begin = max(lo, cursor)
        if stream:
            active = tets._run(0, end=hi - begin, base=begin)
        else:
            active = pivots[begin:hi].clone()
        for offset in range(begin, hi, batch_size):
            end = min(offset + batch_size, hi)
            keys = tri[offset:end]
            a = active[offset - begin:end - begin]
            before = keys.int() < limit[keys >> 32]
            if stream:
                pivots[offset:end] = ~before & (a < 0)
            a.masked_fill_(before, -1)
        yield from tets.residuals(active, batch_size, base=begin)
        del active
        cursor = hi
    if cursor < len(tri):
        yield from _bounded(tets, pivots, limit, cursor, len(tri), size, batch_size, stream)


def _bounded(tets, pivots, limit, first_row, stop, size, batch_size, stream):
    ptr, tri = tets.tri_ptr, tets.triangles
    f = tets.filt
    width = max(32, triton.next_power_of_2(size))
    words = width // 32
    chunk = _MASK_WORDS // words
    shifts = torch.arange(32, dtype=torch.int32, device=tri.device)
    for begin in range(first_row, stop, chunk):
        end = min(begin + chunk, stop)
        # Earlier positions on a split link are still valid neighbours.
        base = max(0, begin - width + 1)
        adj = limit.new_empty((end - base, words))
        reps = limit.new_empty((end - begin, words))
        _link_adjacency[(triton.cdiv(end - base, 8), words)](
            tri, ptr, f.vert_adj_ptr, f.vert_adj_idx, f.vert_adj_rank,
            limit, adj, base, end, tets.edge_base, STEPS=(f.n - 1).bit_length(),
            WORDS=words, ROWS=8, num_warps=4,
        )
        rows = max(1, 256 // width)
        _component_reps[(triton.cdiv(end - begin, rows),)](
            tri, ptr, pivots, limit, adj, reps, base, begin, end, tets.edge_base,
            STREAM=stream, WIDTH=width, ROWS=rows, num_warps=min(4, rows),
        )
        del adj
        # Compact before decoding. Column order is (triangle rank, extra
        # vertex) even if the mask or output batch splits an edge group.
        packed = reps.flatten()
        occupied = torch.where(packed != 0)[0]
        for ids in occupied.split(8192):
            if not len(ids):
                continue
            pos, bit = torch.where(((packed[ids, None] >> shifts) & 1) != 0)
            word = ids[pos]
            row = begin + word // words
            idx = ptr[(tri[row] >> 32) - tets.edge_base] + 32 * (word % words) + bit
            keys = (row << 32) | (tri[idx] & 0xFFFFFFFF)
            yield from keys.split(batch_size)
        del packed, reps, occupied
