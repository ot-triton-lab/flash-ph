"""Exact parallel edge collapse for Rips filtrations on CUDA.

Times are edge ranks. At time t, edge uv is dominated if a common neighbour z
is adjacent to every other common neighbour. While an edge stays dominated its
insertion can be postponed without changing persistent homology. An edge that
stays dominated from its insertion onward can be deleted (Boissonnat & Pritam
2020, Glisse & Pritam 2022).

Edges are processed in blocks of descending rank. Within a block, no edge may
support the domination of another, and its old (earliest) time still counts
as a neighbour arrival. Each decision therefore remains valid after any subset of
the other decisions, so applying the block at once equals applying its edges
one after another. This holds for any choice of blocks.
"""
from __future__ import annotations

import torch
from torch import Tensor
import triton
import triton.language as tl

# A time with _BLOCKED set belongs to the current block. Ranks fit 30 bits
# because the bidirectional adjacency uses int32 offsets.
_BLOCKED = 1 << 30
_NEVER = _BLOCKED - 1
_ABSENT = 2 ** 31 - 1
_MAX_WIDTH = 2048
# A larger surviving fraction counts as a poor collapse.
POOR_COLLAPSE = 0.5


@triton.jit
def _lookup(NBR, RANK, TIME, lo, hi, x, valid, STEPS: tl.constexpr):
    """Times of edges from one vertex to x, by lower_bound in its sorted row."""
    left = tl.where(valid, lo, 0)
    right = tl.where(valid, hi, 0)
    for _ in range(STEPS):
        mid = left + ((right - left) >> 1)
        less = tl.load(NBR + mid, left < right, 0) < x
        left = tl.where((left < right) & less, mid + 1, left)
        right = tl.where(less, right, mid)
    found = valid & (left < hi)
    found = found & (tl.load(NBR + left, found, -1) == x)
    return tl.load(TIME + tl.load(RANK + left, found, 0), found, 2147483647)


@triton.jit
def _postpone(
    U, V, PTR, NBR, RANK, TIME, OUT, BLOCK,
    WIDTH: tl.constexpr, STEPS: tl.constexpr, ITERS: tl.constexpr,
):
    idx = tl.program_id(0)
    e = tl.load(BLOCK + idx)
    never: tl.constexpr = 1073741823
    t = tl.load(TIME + e) & never
    u = tl.load(U + e)
    v = tl.load(V + e)
    pu = tl.load(PTR + u)
    eu = tl.load(PTR + u + 1)
    pv = tl.load(PTR + v)
    ev = tl.load(PTR + v + 1)
    if ev - pv < eu - pu:
        v = u
        s = pu
        pu = pv
        pv = s
        s = eu
        eu = ev
        ev = s
    # Compare before adding pu, which can be close to the int32 limit.
    lane = tl.arange(0, WIDTH)
    ok = lane < eu - pu
    lane = pu + lane
    w = tl.load(NBR + lane, ok, 0)
    ok = ok & (w != v)
    tu = tl.load(TIME + tl.load(RANK + lane, ok, 0), ok, 2147483647)
    ok = ok & ((tu & never) < never)
    tv = _lookup(NBR, RANK, TIME, pv, ev, w, ok, STEPS)
    # Neighbours use the earliest possible time, supporting edges the latest.
    arrival = tl.maximum(tu & never, tv & never)
    support = tl.maximum(tu, tv)
    ok = ok & (arrival < never)
    untried = ok
    steps = 0
    live = t < never
    while live:
        key = tl.min(tl.where(untried & (support <= t),
                              (support.to(tl.int64) << 32) | w.to(tl.int64),
                              9223372036854775807), 0)
        if key == 9223372036854775807:
            live = False
        else:
            z = (key & 4294967295).to(tl.int32)
            others = ok & (w != z)
            zw = _lookup(NBR, RANK, TIME, tl.load(PTR + z), tl.load(PTR + z + 1),
                         w, others, STEPS)
            # z stops dominating when some w arrives before the edge zw.
            at = tl.maximum(arrival, t)
            until = tl.min(tl.where(others & (zw > at), at, never), 0)
            if until > t:
                t = until
                untried = others
            else:
                untried = untried & (w != z)
            steps += 1
            # Stopping early is safe: every postponement so far is valid.
            live = (t < never) & (steps < ITERS)
    tl.store(OUT + idx, t)


def collapse_edges(
    filt, *, rounds: int = 64, min_block: int = 512,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Return (edge_i, edge_j, squared values) of a smaller flag filtration.

    Its persistence diagrams equal those of ``filt``. Smaller blocks find more
    collapses but need more launches. Returns None if a vertex degree exceeds
    the kernel's lane limit.

    Consecutive ranks can hold a whole clique, for example with tied values,
    and then no edge has a support outside its block. If most edges survive,
    a second pass groups edges by lower endpoint. In a clique, a vertex below
    that endpoint then has its edges in other blocks and can be a support.
    """
    E = filt.edge_i.numel()
    if not E:
        return filt.edge_i, filt.edge_j, filt.edge_dist_sq
    degree = int(filt.vert_adj_ptr.diff().max())
    if degree > _MAX_WIDTH:
        return None
    width = max(32, triton.next_power_of_2(degree))
    block = max(min_block, triton.cdiv(E, rounds))
    ranks = torch.arange(E, dtype=torch.int32, device=filt.edge_i.device)
    time = ranks.clone()

    def launch(edges, where):
        out = torch.empty_like(edges)
        time[where] |= _BLOCKED
        _postpone[(edges.numel(),)](
            filt.edge_i, filt.edge_j, filt.vert_adj_ptr, filt.vert_adj_idx,
            filt.vert_adj_rank, time, out, edges,
            WIDTH=width, STEPS=degree.bit_length(), ITERS=8,
            num_warps=min(8, width // 32),
        )
        # A deleted edge must read as absent, also with the flag masked off.
        time[where] = out.masked_fill_(out >= _NEVER, _ABSENT)

    for end in range(E, 0, -block):
        # A slice updates in place, without a costlier indexed scatter.
        where = slice(max(0, end - block), end)
        launch(ranks[where], where)
    kept = torch.where(time < _NEVER)[0]
    groups = triton.cdiv(E, block)
    if groups > 1 and kept.numel() > POOR_COLLAPSE * E:
        group = filt.edge_i[kept] % groups
        sizes = group.bincount(minlength=groups).tolist()
        for edges in kept[group.argsort()].int().split(sizes):
            if edges.numel():
                launch(edges, edges)
        kept = torch.where(time < _NEVER)[0]
    return filt.edge_i[kept], filt.edge_j[kept], filt.edge_dist_sq[time[kept].long()]
