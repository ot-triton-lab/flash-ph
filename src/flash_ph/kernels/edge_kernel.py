"""Triton Rips edge enumeration kernels.

Tiles are summed in float32 and repeated in float64 only if a pair is too close
to the cutoff to decide. Lengths of the resulting edges come from float64 sums.

Count and emit edges in bounded slabs of the upper-triangular tile grid.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
import triton
import triton.language as tl


# At B=32, a slab holds at most 2**30 edges even before the graph
# capacity check. Its counts and prefixes each need at most 4 MiB + 4 bytes.
_MAX_TILES = 1 << 20


def _tile_slabs(n_blocks, capacity):
    """Yield (row, column, grid) in the original row-major tile order."""
    row = 0
    while row < n_blocks:
        width = n_blocks - row
        # A row wider than the buffer is split across several launches.
        # Otherwise each launch spans complete rows. CUDA grid.y <= 65535.
        height = min(width, 65535, max(1, capacity // width))
        for col in range(row, n_blocks, capacity):
            yield row, col, (min(capacity, n_blocks - col), height)
        row += height


@triton.jit
def _edge_tile(
    pts_ptr, n, stride_pn, stride_pd, I, J,
    B: tl.constexpr, D: tl.constexpr, DTYPE: tl.constexpr,
):
    src_base = I * B
    tgt_base = J * B
    src_offsets = tl.arange(0, B)
    tgt_offsets = tl.arange(0, B)
    src_global = src_base + src_offsets
    tgt_global = tgt_base + tgt_offsets

    # B×B squared distances, dimension by dimension
    # Use range(D) — NOT tl.static_range(D) — to avoid JIT bloat at large D
    dist_sq = tl.zeros([B, B], dtype=DTYPE)
    for d_idx in range(D):
        x_d = tl.load(
            pts_ptr + src_global.to(tl.int64) * stride_pn + d_idx * stride_pd,
            mask=src_global < n, other=0.0,
        ).to(DTYPE)
        y_d = tl.load(
            pts_ptr + tgt_global.to(tl.int64) * stride_pn + d_idx * stride_pd,
            mask=tgt_global < n, other=0.0,
        ).to(DTYPE)
        diff = x_d[:, None] - y_d[None, :]
        dist_sq += diff * diff

    valid = (src_global[:, None] < n) & (tgt_global[None, :] < n)

    # Diagonal blocks: upper triangle only (src < tgt)
    is_diag = (I == J)
    upper_tri = src_offsets[:, None] < tgt_offsets[None, :]
    valid = valid & (upper_tri | ~is_diag)

    return src_global, tgt_global, valid, dist_sq


@triton.jit
def _tile_edges(
    pts_ptr, cutoff_ptr, below, above, n, stride_pn, stride_pd, I, J,
    B: tl.constexpr, D: tl.constexpr,
):
    src, tgt, pairs, dist_sq = _edge_tile(
        pts_ptr, n, stride_pn, stride_pd, I, J, B, D, tl.float32,
    )
    valid = pairs & (dist_sq <= below)
    unclear = pairs & (dist_sq > below) & (dist_sq <= above)
    if tl.sum(unclear.to(tl.int32)) > 0:
        src64, tgt64, pairs64, exact_sq = _edge_tile(
            pts_ptr, n, stride_pn, stride_pd, I, J, B, D, tl.float64,
        )
        valid = pairs & (tl.sqrt(exact_sq) < tl.load(cutoff_ptr))
    return src, tgt, valid


@triton.jit
def _direct_edge_count_kernel(
    pts_ptr, counts_ptr, cutoff_ptr, below, above, n, stride_pn, stride_pd,
    row, col, B: tl.constexpr, D: tl.constexpr,
):
    I = row + tl.program_id(1)
    J = col + tl.program_id(0)
    tile = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
    if I > J:
        tl.store(counts_ptr + tile, 0)
        return

    src, tgt, valid = _tile_edges(
        pts_ptr, cutoff_ptr, below, above, n, stride_pn, stride_pd, I, J, B, D,
    )
    tl.store(counts_ptr + tile, tl.sum(valid.to(tl.int32)))


@triton.jit
def _direct_edge_emit_kernel(
    pts_ptr, prefix_ptr, out_i_ptr, out_j_ptr,
    cutoff_ptr, below, above, n, stride_pn, stride_pd, row, col,
    B: tl.constexpr, D: tl.constexpr,
):
    tile = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
    write_base = tl.load(prefix_ptr + tile)
    if write_base == tl.load(prefix_ptr + tile + 1):
        return

    I = row + tl.program_id(1)
    J = col + tl.program_id(0)
    src_global, tgt_global, valid = _tile_edges(
        pts_ptr, cutoff_ptr, below, above, n, stride_pn, stride_pd, I, J, B, D,
    )
    # Flatten B×B → B² for stream compaction
    flat_valid = tl.reshape(valid, [B * B]).to(tl.int32)
    flat_src = tl.reshape(
        tl.broadcast_to(src_global[:, None], [B, B]), [B * B]
    )
    flat_tgt = tl.reshape(
        tl.broadcast_to(tgt_global[None, :], [B, B]), [B * B]
    )

    scan = tl.cumsum(flat_valid)
    bool_mask = flat_valid != 0
    write_idx = write_base + scan - 1

    tl.store(out_i_ptr + write_idx, flat_src, mask=bool_mask)
    tl.store(out_j_ptr + write_idx, flat_tgt, mask=bool_mask)


def _lengths(pts: Tensor, i: Tensor, j: Tensor) -> Tensor:
    """Float64 edge lengths, rounded once to float32."""
    out = torch.empty(i.numel(), dtype=torch.float32, device=pts.device)
    size = 1 << 24
    for part, a, b in zip(out.split(size), i.split(size), j.split(size)):
        squared = torch.zeros(a.numel(), dtype=torch.float64, device=pts.device)
        for x in pts.unbind(1):
            delta = x[a].double() - x[b]
            squared.addcmul_(delta, delta)
        part.copy_(squared.sqrt_())
    return out


def _screen(cutoff: float, d: int) -> tuple[float, float]:
    """Float32 squares <= the first bound are edges, > the second are not."""
    if cutoff == math.inf:
        return math.inf, math.inf
    squared = cutoff * cutoff
    # Twice the bound (d + 2) * 2**-24 on the relative error of the sum.
    margin = (d + 4) * 2.0 ** -23
    # Outside this range squares may overflow or lose bits to underflow.
    if not 1e-25 < squared < 1e37 or margin > 0.25:
        return -1.0, math.inf
    return squared * (1 - margin), squared * (1 + margin)


def direct_edge_enumerate(
    pts: Tensor,
    n: int,
    max_edge_length: float,
    B: int = 32,
    *, max_edges: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Direct Triton edge enumeration without Morton/AABB/CSR overhead.

    Count all edges before allocating output. Large grids replay each slab's
    counts to build its local prefix, carrying the previous slab's end offset
    on device. Only tiles with at least one edge need to run the emit pass.

    Parameters
    ----------
    pts : (n, d) float32
        Point cloud coordinates, contiguous. Unsorted (original order).
    n : int
        Number of points.
    max_edge_length : float
        Strict upper bound on the length, compared in float64.
    B : int
        Tile size (default 32).
    max_edges : int, optional
        Stop after counting if the output would exceed the edge budget.

    Returns
    -------
    out_i : (E,) int32 — source indices in original order, i < j
    out_j : (E,) int32 — target indices in original order, i < j
    out_dist : (E,) float32 — edge lengths
    """
    device = pts.device
    _empty = lambda dt: torch.empty(0, dtype=dt, device=device)

    if n <= 1:
        return _empty(torch.int32), _empty(torch.int32), _empty(torch.float32)

    if n > torch.iinfo(torch.int32).max:
        raise OverflowError("Rips vertex indices exceed int32")
    pts = pts.contiguous()
    _, D = pts.shape
    n_blocks = (n + B - 1) // B

    # Triton passes most Python floats as float32, so the cutoff goes by pointer.
    cutoff = torch.tensor([max_edge_length], dtype=torch.float64, device=device)
    below, above = _screen(max_edge_length, D)
    capacity = min(n_blocks ** 2, _MAX_TILES, torch.iinfo(torch.int32).max // (B * B))
    counts = torch.empty(capacity + 1, dtype=torch.int32, device=device)

    def count(row, col, grid):
        _direct_edge_count_kernel[grid](
            pts, counts[1:], cutoff, below, above, n,
            pts.stride(0), pts.stride(1), row, col,
            B=B, D=D,
        )

    # Slab sums fit int32 by construction. Accumulate in int64, with one
    # host synchronization over the whole graph for exact output sizing.
    total = torch.zeros((), dtype=torch.int64, device=device)
    for row, col, grid in _tile_slabs(n_blocks, capacity):
        count(row, col, grid)
        size = grid[0] * grid[1]
        total.add_(counts[1:size + 1].sum(dtype=torch.int32))

    total_E = int(total.item())
    if total_E == 0:
        return _empty(torch.int32), _empty(torch.int32), _empty(torch.float32)
    if max_edges is not None and total_E > max_edges:
        raise MemoryError("Rips graph exceeds max_simplices")
    if 2 * total_E > torch.iinfo(torch.int32).max:
        raise OverflowError("Rips adjacency offsets exceed int32")

    out_i = torch.empty(total_E, dtype=torch.int32, device=device)
    out_j = torch.empty(total_E, dtype=torch.int32, device=device)

    # After the adjacency check even global edge offsets fit int32.
    # counts[0] carries the number of edges emitted by all previous slabs.
    prefix = torch.empty_like(counts)
    counts[0].zero_()
    for row, col, grid in _tile_slabs(n_blocks, capacity):
        if n_blocks ** 2 > capacity:
            count(row, col, grid)
        size = grid[0] * grid[1]
        torch.cumsum(counts[:size + 1], 0, dtype=torch.int32, out=prefix[:size + 1])
        _direct_edge_emit_kernel[grid](
            pts, prefix, out_i, out_j,
            cutoff, below, above, n, pts.stride(0), pts.stride(1), row, col,
            B=B, D=D,
        )
        counts[0].copy_(prefix[size])

    return out_i, out_j, _lengths(pts, out_i, out_j)
