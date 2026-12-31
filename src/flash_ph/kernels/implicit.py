"""Recover an H2 apparent pivot after its triangle tile has been released."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_ph._limits import H2_VERTEX_BITS, H2_VERTEX_MASK

_VERTEX_BITS = tl.constexpr(H2_VERTEX_BITS)
_VERTEX_MASK = tl.constexpr(H2_VERTEX_MASK)


@triton.jit
def _apparent_tets(
    LOW, IDS, LAST, U, V, PTR, NBR, RANK, ROOT, LIMIT, OUT, N, BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    row = tl.load(LOW + idx, valid, 0)
    # An unchanged low cannot be apparent. Such a pivot would have
    # forced an addition, strictly lowering this column's last row.
    column = tl.load(IDS + idx, valid, 0)
    changed = valid & (tl.load(LAST + column, valid, -1) != row)
    tl.store(LAST + column, row, valid)
    e = (row >> _VERTEX_BITS).to(tl.int32)
    w = (row & _VERTEX_MASK).to(tl.int32)
    a = tl.load(ROOT + e, changed, -1)
    limit = tl.load(LIMIT + e, changed, 0)
    # In a star, or before its first exception, the root is the witness.
    answer = tl.where((w > a) & (w < limit), a, -1)
    live = changed & (w >= limit)
    u = tl.load(U + e, live, 0)
    v = tl.load(V + e, live, 0)
    i = tl.load(PTR + u, live, 0)
    j = tl.load(PTR + v, live, 0)
    k = tl.load(PTR + w, live, 0)
    end_i = tl.load(PTR + u + 1, live, 0)
    end_j = tl.load(PTR + v + 1, live, 0)
    end_k = tl.load(PTR + w + 1, live, 0)
    # Intersect the three sorted adjacency lists on demand. A candidate
    # must be earlier than w and all three edges must precede e.
    while tl.sum(live.to(tl.int32)) > 0:
        x = tl.load(NBR + i, live, 0)
        y = tl.load(NBR + j, live, 0)
        z = tl.load(NBR + k, live, 0)
        high = tl.maximum(tl.maximum(x, y), z)
        same = (x == y) & (y == z)
        test = live & same & (high < w)
        hit = (test & (tl.load(RANK + i, test, 0) < e)
               & (tl.load(RANK + j, test, 0) < e)
               & (tl.load(RANK + k, test, 0) < e))
        answer = tl.where(hit, x, answer)
        live = live & ~hit & (high < w)
        i += (live & ((x < high) | same)).to(tl.int32)
        j += (live & ((y < high) | same)).to(tl.int32)
        k += (live & ((z < high) | same)).to(tl.int32)
        live = live & (i < end_i) & (j < end_j) & (k < end_k)
    tl.store(OUT + idx, (row << _VERTEX_BITS) | answer.to(tl.int64), valid)


def apparent_tets(filt, first, limit, last, ids, low):
    """Map (edge, w) rows to (edge, w, x) keys, or -1 without a pivot."""
    out = torch.empty_like(low)
    if low.numel():
        _apparent_tets[(triton.cdiv(len(low), 64),)](
            low, ids, last, filt.edge_i, filt.edge_j, filt.vert_adj_ptr,
            filt.vert_adj_idx, filt.vert_adj_rank, first, limit, out,
            len(low), BLOCK=64, num_warps=2,
        )
    return out
