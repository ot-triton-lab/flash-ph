"""Vietoris-Rips filtration construction.

Direct Triton 2D-grid edge enumeration → packed key sort → per-vertex CSR
adjacency.  No spatial sorting or AABB block-sparse path — simplified for
the flash-ph standalone package.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor


def _validate_cutoff(max_edge_length: float) -> float:
    # NumPy scalars would otherwise square and compare in their own precision.
    max_edge_length = float(max_edge_length)
    # Positive infinity requests all finite edges. NaN selects none silently.
    if not (max_edge_length >= 0):
        raise ValueError(
            f"max_edge_length must be non-negative, got {max_edge_length}"
        )
    return max_edge_length


def _as_points(points) -> Tensor:
    """Convert and check coordinates at the precision used by the kernels."""
    from_numpy = isinstance(points, np.ndarray)
    if from_numpy:
        points = torch.from_numpy(points)
    if not isinstance(points, Tensor):
        raise TypeError("points must be a NumPy array or PyTorch tensor")
    if points.ndim != 2 or points.shape[1] == 0:
        raise ValueError(f"points must have shape (n, d) with d >= 1, got {tuple(points.shape)}")
    if points.is_complex():
        raise ValueError("points must have real coordinates")
    points = points.float()
    if not torch.isfinite(points).all():
        raise ValueError("points must have finite float32 coordinates")
    return points.cuda() if from_numpy and torch.cuda.is_available() else points


class RipsFiltration(NamedTuple):
    """Result of Rips filtration construction.

    All edge arrays are sorted by filtration order (length, then colex).
    """
    edge_i: Tensor        # (E,) int32 — source vertices (i < j)
    edge_j: Tensor        # (E,) int32 — target vertices (i < j)
    edge_dist: Tensor     # (E,) float32 — edge lengths, rounded once from float64
    vert_adj_ptr: Tensor  # (n+1,) int32 — CSR row pointers
    vert_adj_idx: Tensor  # (2E,) int32 — neighbor vertex indices
    vert_adj_rank: Tensor # (2E,) int32 — edge_rank per adjacency entry
    vert_adj_dist: Tensor # (2E,) float32 — length per adjacency entry
    n: int                # number of original points


def _pack_sort_key(dist: Tensor, edge_i: Tensor, edge_j: Tensor) -> Tensor:
    """Pack (length_bits << 32 | colex) as uint64 for one-time edge sorting.

    Colex index for edge (i, j) with i < j: j*(j-1)//2 + i.

    Colex is truncated to 32 bits (``& 0xFFFFFFFF``). Starting at 92,683
    vertices this can change simplex identities among equal-length edges.
    Intervals are invariant under valid refinements of tied values.
    """
    # Float bits: reinterpret float32 as uint32
    dist_bits = dist.view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    # Colex index: j*(j-1)//2 + i (with i < j guaranteed)
    j_long = edge_j.long()
    i_long = edge_i.long()
    colex = j_long * (j_long - 1) // 2 + i_long

    # Pack: dist_bits in upper 32 bits, colex in lower 32 bits
    key = (dist_bits << 32) | (colex & 0xFFFFFFFF)
    return key


def _build_vertex_csr(
    edge_i: Tensor,
    edge_j: Tensor,
    edge_rank: Tensor,
    edge_dist: Tensor,
    n: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build per-vertex CSR adjacency with (neighbor, edge_rank, length).

    Creates two directed half-edges per undirected edge.
    Within each row, entries are sorted by neighbor vertex index.
    """
    device = edge_i.device
    E = edge_i.shape[0]

    if E == 0:
        ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
        empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        empty_f32 = torch.empty(0, dtype=torch.float32, device=device)
        return ptr, empty_i32, empty_i32, empty_f32

    # Two directed half-edges: (i→j) and (j→i)
    src = torch.cat([edge_i, edge_j])       # (2E,)
    dst = torch.cat([edge_j, edge_i])       # (2E,)
    rank = torch.cat([edge_rank, edge_rank]) # (2E,)
    dist = torch.cat([edge_dist, edge_dist]) # (2E,)

    # Sort by (src, dst) for CSR with sorted neighbors
    sort_key = src.long() * n + dst.long()
    perm = sort_key.argsort(stable=True)
    src = src[perm]
    dst = dst[perm]
    rank = rank[perm]
    dist = dist[perm]

    # Build CSR row pointers
    # Count entries per vertex
    counts = torch.zeros(n, dtype=torch.int32, device=device)
    counts.scatter_add_(0, src.long(), torch.ones(2 * E, dtype=torch.int32, device=device))
    ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
    ptr[1:] = counts.cumsum(dim=0)

    return ptr, dst.to(torch.int32), rank.to(torch.int32), dist


def rips_filtration(
    points: Tensor,
    max_edge_length: float,
    *, max_edges: int | None = None,
) -> RipsFiltration:
    """Construct a Vietoris-Rips filtration on GPU.

    Uses direct Triton 2D-grid edge enumeration kernel on CUDA,
    falls back to row tiles on CPU. Lengths are computed and compared with
    the cutoff in float64, then rounded to float32.
    Parameters
    ----------
    points : (n, d) Tensor
        Point cloud coordinates (any d >= 1).
    max_edge_length : float
        Maximum edge length (strict < inequality). Must keep graph sparse.
    max_edges : int, optional
        Edge budget for callers with a bounded simplex count.

    Returns
    -------
    RipsFiltration
        Named tuple with sorted edges and per-vertex CSR adjacency.
    """
    max_edge_length = _validate_cutoff(max_edge_length)
    n, d = points.shape
    device = points.device

    # Edge cases
    if n == 0:
        empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        empty_f32 = torch.empty(0, dtype=torch.float32, device=device)
        ptr = torch.zeros(1, dtype=torch.int32, device=device)
        return RipsFiltration(
            edge_i=empty_i32, edge_j=empty_i32,
            edge_dist=empty_f32,
            vert_adj_ptr=ptr, vert_adj_idx=empty_i32,
            vert_adj_rank=empty_i32, vert_adj_dist=empty_f32,
            n=0,
        )
    if n == 1:
        empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        empty_f32 = torch.empty(0, dtype=torch.float32, device=device)
        ptr = torch.zeros(2, dtype=torch.int32, device=device)
        return RipsFiltration(
            edge_i=empty_i32, edge_j=empty_i32,
            edge_dist=empty_f32,
            vert_adj_ptr=ptr, vert_adj_idx=empty_i32,
            vert_adj_rank=empty_i32, vert_adj_dist=empty_f32,
            n=1,
        )

    _BLOCK_SIZE = 32

    if points.is_cuda:
        # Direct Triton: no sort, no AABB, no perm mapping
        from flash_ph.kernels.edge_kernel import direct_edge_enumerate

        with torch.cuda.device(device):
            lo_ij, hi_ij, dist = direct_edge_enumerate(
                points.float().contiguous(), n, max_edge_length, _BLOCK_SIZE,
                max_edges=max_edges,
            )
    else:
        # CPU fallback on unsorted points
        lo_ij, hi_ij, dist = _cpu_edge_enumerate(
            points.float(), n, max_edge_length, max_edges=max_edges,
        )

    E = lo_ij.shape[0]
    if 2 * E > torch.iinfo(torch.int32).max:
        raise OverflowError("Rips adjacency offsets exceed int32")

    if E == 0:
        empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        empty_f32 = torch.empty(0, dtype=torch.float32, device=device)
        ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
        return RipsFiltration(
            edge_i=empty_i32, edge_j=empty_i32,
            edge_dist=empty_f32,
            vert_adj_ptr=ptr, vert_adj_idx=empty_i32,
            vert_adj_rank=empty_i32, vert_adj_dist=empty_f32,
            n=n,
        )

    orig_i = lo_ij
    orig_j = hi_ij

    # Finite float32 points can be farther apart than float32 can express.
    if max_edge_length > torch.finfo(torch.float32).max and dist.isinf().any():
        raise OverflowError("Rips edge lengths exceed float32")

    # Pack key = (float_as_uint32(dist) << 32) | colex
    sort_key = _pack_sort_key(dist, orig_i, orig_j)
    sort_perm = sort_key.argsort(stable=True)

    # Apply sort permutation
    orig_i = orig_i[sort_perm]
    orig_j = orig_j[sort_perm]
    dist = dist[sort_perm]

    # Verify i < j (debug only)
    if __debug__ and E < 100_000:
        assert (orig_i < orig_j).all(), "Edge canonicalization failed: found i >= j"

    # edge_rank = position in sorted list
    edge_rank = torch.arange(E, dtype=torch.int32, device=device)

    # Build per-vertex CSR adjacency
    adj_ptr, adj_idx, adj_rank, adj_dist = _build_vertex_csr(
        orig_i, orig_j, edge_rank, dist, n,
    )

    return RipsFiltration(
        edge_i=orig_i,
        edge_j=orig_j,
        edge_dist=dist,
        vert_adj_ptr=adj_ptr,
        vert_adj_idx=adj_idx,
        vert_adj_rank=adj_rank,
        vert_adj_dist=adj_dist,
        n=n,
    )


def _cpu_edge_enumerate(
    pts: Tensor, n: int, max_edge_length: float, *, max_edges: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """CPU fallback with row tiles and direct coordinate differences."""
    # cdist can use a matrix product with catastrophic cancellation for
    # translated clouds.
    if n < 2:
        empty = pts.new_empty(0, dtype=torch.int32)
        return empty, empty.clone(), pts.new_empty(0)
    step = max(1, (1 << 20) // n)
    sources, targets, distances = [], [], []
    count = 0
    for start in range(0, n, step):
        stop = min(start + step, n)
        squared = pts.new_zeros((stop - start, n), dtype=torch.float64)
        for coord in pts.double().unbind(dim=1):
            delta = coord[start:stop, None] - coord[None, :]
            squared.addcmul_(delta, delta)
        # NumPy rounds square roots correctly. torch.sqrt may not on CPU.
        length = torch.from_numpy(np.sqrt(squared.numpy()))
        mask = (length < max_edge_length).triu_(diagonal=start + 1)
        ii, jj = mask.nonzero(as_tuple=True)
        count += ii.numel()
        if max_edges is not None and count > max_edges:
            raise MemoryError("Rips graph exceeds max_simplices")
        sources.append((ii + start).int())
        targets.append(jj.int())
        distances.append(length[ii, jj].float())
    return torch.cat(sources), torch.cat(targets), torch.cat(distances)
