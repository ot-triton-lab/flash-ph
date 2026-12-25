"""Sorted link intersections for CUDA simplex queries."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_ph.rips import RipsFiltration


@triton.jit
def _link_scan(
    U, V, PTR, NBR, RANK, TRI_PTR, TRI, FIRST, OFFSETS, OUT,
    BEGIN, END, OUT_BEGIN, SIZE, BASE,
    TETS: tl.constexpr, MODE: tl.constexpr, PRUNE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One lane per latest facet. Sorted intersections need no degree cap.
    local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # A residual slice has local workspace and global triangle ranks.
    index = BEGIN + local
    row = BASE + index
    valid = local < END - BEGIN
    if TETS:
        key = tl.load(TRI + row, valid, 0)
        e = (key >> 32).to(tl.int32)
        v = key.to(tl.int32)
        # Earlier triangles with the same last edge, in extra-vertex order.
        i = tl.load(TRI_PTR + e, valid, 0)
        i_end = row.to(tl.int64)
    else:
        e = row
        u = tl.load(U + row, valid, 0)
        v = tl.load(V + row, valid, 0)
        i = tl.load(PTR + u, valid, 0)
        i_end = tl.load(PTR + u + 1, valid, 0)
    j = tl.load(PTR + v, valid, 0)
    j_end = tl.load(PTR + v + 1, valid, 0)
    if PRUNE:
        a = tl.load(FIRST + index, valid, -1)
        valid = valid & (a >= 0)
        k = tl.load(PTR + a, valid, 0)
        k_end = tl.load(PTR + a + 1, valid, 0)
    if MODE == 2:
        pos = tl.load(OFFSETS + index, valid, 0) - OUT_BEGIN
    if MODE == 0:
        value = tl.full((BLOCK,), -1, tl.int32)
    else:
        value = tl.full((BLOCK,), 0, tl.int32)

    live = valid & (i < i_end) & (j < j_end)
    while tl.sum(live.to(tl.int32), 0) > 0:
        if TETS:
            x = tl.load(TRI + i, live, 0).to(tl.int32)
            earlier = live
        else:
            x = tl.load(NBR + i, live, 0)
            earlier = tl.load(RANK + i, live, 0) < e
        y = tl.load(NBR + j, live, 0)
        match = live & (x == y) & earlier & (tl.load(RANK + j, live, 0) < e)
        advance = live
        if PRUNE:
            # a is the implicit apparent pivot. If ax precedes e, the
            # boundary of facet+x is an XOR of earlier columns (d^2 = 0).
            check = match & (x > a) & (k < k_end)
            z = tl.load(NBR + k, check, 0)
            wait = check & (z < x)
            redundant = check & (z == x) & (tl.load(RANK + k, check, 0) < e)
            k = k + wait.to(tl.int32)
            advance = live & ~wait
            match = match & (x > a) & ~wait & ~redundant

        if MODE == 0:
            value = tl.where(match, x, value)
            advance = advance & ~match
            valid = valid & ~match
        elif MODE == 1:
            value = value + match.to(tl.int32)
        else:
            store = match & (pos >= 0) & (pos < SIZE)
            tl.store(OUT + pos, (row.to(tl.int64) << 32) | x.to(tl.int64), store)
            pos = pos + match.to(tl.int64)
        i = i + (advance & (x <= y)).to(tl.int32)
        j = j + (advance & (y <= x)).to(tl.int32)
        live = valid & (i < i_end) & (j < j_end)

    if MODE != 2:
        tl.store(OUT + index, value, local < END - BEGIN)


class Links:
    """First, count, and ordered emission passes share one intersection."""

    def __init__(self, filt: RipsFiltration, tri_ptr=None, triangles=None):
        self.filt = filt
        self.tets = triangles is not None
        self.rows = len(triangles) if self.tets else len(filt.edge_i)
        self.empty = filt.edge_i.new_empty(0, dtype=torch.long)
        self.tri_ptr = tri_ptr if self.tets else self.empty
        self.triangles = triangles if self.tets else self.empty

    def _run(self, mode, first=None, offsets=None, begin=0, end=None,
             out_begin=0, size=None, base=0):
        f = self.filt
        end = self.rows if end is None else end
        out = self.empty.new_empty(size) if mode == 2 else f.edge_i.new_empty(end)
        if begin < end and out.numel():
            block = 64
            _link_scan[(triton.cdiv(end - begin, block),)](
                f.edge_i, f.edge_j, f.vert_adj_ptr, f.vert_adj_idx,
                f.vert_adj_rank, self.tri_ptr, self.triangles,
                f.edge_i if first is None else first,
                self.empty if offsets is None else offsets, out,
                begin, end, out_begin, out.numel(), base,
                TETS=self.tets, MODE=mode, PRUNE=first is not None,
                BLOCK=block, num_warps=2,
            )
        return out

    def first(self):
        return self._run(0)

    def offsets(self, first=None, *, base=0):
        rows = self.rows if first is None else len(first)
        counts = self._run(1, first, end=rows, base=base)
        ptr = self.empty.new_zeros(rows + 1)
        torch.cumsum(counts, 0, dtype=torch.long, out=ptr[1:])
        return ptr

    def materialize(self, limit=(1 << 31) - 1):
        ptr = self.offsets()
        size = int(ptr[-1])
        if size > limit:
            raise MemoryError(
                f"Simplex count {size} exceeds remaining max_simplices "
                f"or index capacity {limit}"
            )
        return ptr, self._run(2, offsets=ptr, size=size)

    def residuals(self, first, batch_size, *, base=0):
        """Clip writes even if a single row crosses a batch boundary."""
        ptr = self.offsets(first, base=base)
        total = int(ptr[-1])
        for start in range(0, total, batch_size):
            stop = min(total, start + batch_size)
            begin = int(torch.searchsorted(ptr, start, right=True)) - 1
            end = int(torch.searchsorted(ptr, stop))
            yield self._run(2, first, ptr, begin, end, start, stop - start, base=base)
