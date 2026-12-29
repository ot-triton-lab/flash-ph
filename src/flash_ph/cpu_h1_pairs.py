"""H1 simplex pairs of a Rips filtration on the CPU.

Uses cohomology (Ripser convention): process edges in reverse filtration
order, pivot = SMALLEST cofacet. This processes E edge columns instead of T
triangle columns, and most of them are apparent pairs. The others are reduced
with the merge-based Numba reducer.

CUDA pair queries use ``gpu_pairs``, and CUDA diagrams ``rips_h1``.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from flash_ph._results import SimplexPairs
from flash_ph.kernels.triangle_kernel import triangle_enumerate
from flash_ph.rips import RipsFiltration, _edge_vertices


def _ranked_triangles(filt: RipsFiltration, **limits):
    v0, v1, v2, max_ranks = triangle_enumerate(
        filt.edge_i, filt.edge_j, filt.vert_adj_ptr, filt.vert_adj_idx,
        filt.vert_adj_rank, filt.edge_i.numel(), **limits,
    )
    vertices = (v0, v1, v2)
    # Triangles with the same last edge are in colex order when sorted by their
    # third vertex. The colex index itself overflows int64 at 2,097,154 vertices.
    third = v0.long() + v1 + v2 - filt.edge_i[max_ranks] - filt.edge_j[max_ranks]
    return vertices, max_ranks, (max_ranks.long() << 32 | third).argsort()


def h1_apparent_pairs(filt: RipsFiltration) -> SimplexPairs:
    from flash_ph.kernels.apparent_pair_kernel import apparent_pair_scan

    # A triangle's last edge cannot be in the forest. Scan every edge
    # without building the forest or allocating and sorting all triangles.
    # The smallest qualifying witness is first in colex for a fixed edge.
    ranks = torch.arange(filt.edge_i.numel(), dtype=torch.int32, device=filt.edge_i.device)
    ptr = filt.vert_adj_ptr
    degree = int((ptr[1:] - ptr[:-1]).max().item()) if ranks.numel() else 0
    mask, witness = apparent_pair_scan(
        filt.edge_i, filt.edge_j, ranks, ptr, filt.vert_adj_idx, filt.vert_adj_rank,
        degree, return_witness=True,
    )
    mask = mask.bool()
    edges = _edge_vertices(filt, ranks[mask])
    triangles = torch.cat((edges, witness[mask, None].int()), dim=1)
    return SimplexPairs(edges, triangles.sort(dim=1).values)


def _h1_simplex_pairs(
    filt: RipsFiltration, triangles: tuple[Tensor, Tensor, Tensor],
    birth_ranks: Tensor, triangle_rows: Tensor, essential_ranks: Tensor,
) -> SimplexPairs:
    ranks = torch.cat((birth_ranks, essential_ranks))
    deaths = torch.full(
        (ranks.numel(), 3), -1, dtype=torch.int32, device=ranks.device,
    )
    deaths[:triangle_rows.numel()] = torch.stack(
        [v[triangle_rows] for v in triangles], dim=1,
    )
    order = ranks.argsort()
    return SimplexPairs(_edge_vertices(filt, ranks[order]), deaths[order])


# ---------------------------------------------------------------------------
# Face rank lookup
# ---------------------------------------------------------------------------

def _lookup_face_ranks(
    tri_v0: Tensor, tri_v1: Tensor, tri_v2: Tensor,
    edge_i: Tensor, edge_j: Tensor, n: int,
) -> Tensor:
    """Look up edge ranks for all triangle face edges.

    Uses packed (i*n + j) keys and searchsorted for O(E log E + 3T log E).

    Returns
    -------
    face_ranks : (T, 3) int32 — face edge ranks, sorted ascending per row
    """
    T = tri_v0.shape[0]
    E = edge_i.shape[0]
    device = tri_v0.device

    if T == 0:
        return torch.empty(0, 3, dtype=torch.int32, device=device)

    # Pack edge endpoints as unique int64 keys
    edge_key = edge_i.long() * n + edge_j.long()
    sorted_key, sort_perm = edge_key.sort()

    # Build face edge keys: (v0,v1), (v0,v2), (v1,v2) per triangle
    v0, v1, v2 = tri_v0.long(), tri_v1.long(), tri_v2.long()
    face_keys = torch.stack([v0 * n + v1, v0 * n + v2, v1 * n + v2], dim=1)
    face_keys_flat = face_keys.reshape(-1)

    # Binary search in sorted edge keys
    positions = torch.searchsorted(sorted_key, face_keys_flat)
    positions = positions.clamp(max=E - 1)

    # Map sorted position → original edge rank
    face_ranks_flat = sort_perm[positions].to(torch.int32)

    return face_ranks_flat.reshape(T, 3).sort(dim=1).values


# ---------------------------------------------------------------------------
# Cofacet CSR construction
# ---------------------------------------------------------------------------

def _build_cofacet_csr_h1(
    face_ranks: Tensor, tri_global_rank: Tensor, E: int, T: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Build edge → triangle cofacet CSR.

    For each edge (column), lists the global ranks of triangles containing
    that edge, sorted ascending within each edge.

    Parameters
    ----------
    face_ranks : (T, 3) int32 — face edge ranks per triangle
    tri_global_rank : (T,) int32 — global rank of each triangle
    E : int — number of edges
    T : int — number of triangles

    Returns
    -------
    cofacet_offsets : (E+1,) int32 — CSR pointers
    cofacet_ranks : (3*T,) int32 — triangle global ranks, sorted per edge
    """
    if T == 0:
        return (torch.zeros(E + 1, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.int32, device=device))

    # Expand: 3 entries per triangle (edge_rank, triangle_global_rank)
    tri_idx = torch.arange(T, device=device).unsqueeze(1).expand(-1, 3)
    tri_idx = tri_idx.reshape(-1)
    edge_flat = face_ranks.reshape(-1).long()
    # Sort by edge, then by triangle.
    key = (edge_flat << 32 | tri_global_rank[tri_idx]).sort().values
    del tri_idx, edge_flat
    cofacet_data = (key & 0xFFFFFFFF).to(torch.int32)
    offsets = torch.searchsorted(
        key, torch.arange(E + 1, device=device) << 32).to(torch.int32)

    return offsets, cofacet_data


# ---------------------------------------------------------------------------
# Apparent pair detection
# ---------------------------------------------------------------------------

def _apparent_pivots(
    col_ranks: Tensor,
    cofacet_offsets: Tensor,
    cofacet_ranks: Tensor,
    skip_mask: Tensor,
    total: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Find the latest face of each triangle and all apparent pivots.

    Simplex queries retain every apparent pair, including ties. Return
    the pivot ranks in the same order as the set bits of the edge mask.
    """
    dev = col_ranks.device
    K = col_ranks.shape[0]
    n_cof = cofacet_ranks.shape[0]

    # --- scatter-max: cofacet_max_face_rank ---
    entry_idx = torch.arange(n_cof, device=dev)
    parent_face = torch.searchsorted(
        cofacet_offsets[1:].long(), entry_idx, right=True,
    )
    face_ranks_expanded = col_ranks[parent_face].clone()
    face_ranks_expanded[skip_mask[parent_face]] = -1

    cof_max_face = torch.full((total,), -1, dtype=torch.int32, device=dev)
    cof_max_face.scatter_reduce_(
        0, cofacet_ranks.long(), face_ranks_expanded, reduce='amax',
    )

    # --- vectorized apparent pair detection ---
    counts = (cofacet_offsets[1:] - cofacet_offsets[:-1]).long()
    has_cofacets = counts > 0

    youngest_cof = torch.zeros(K, dtype=torch.int32, device=dev)
    has_cof_idx = has_cofacets.nonzero(as_tuple=True)[0]
    if has_cof_idx.numel() > 0:
        youngest_cof[has_cof_idx] = cofacet_ranks[
            cofacet_offsets[has_cof_idx].long()
        ]

    is_apparent = (
        has_cofacets & ~skip_mask
        & (cof_max_face[youngest_cof.long()] == col_ranks)
    )

    return cof_max_face, is_apparent, youngest_cof[is_apparent]


# ---------------------------------------------------------------------------
# Numba pool setup
# ---------------------------------------------------------------------------

def _prepare_numba_state(
    col_ranks: Tensor,
    cofacet_offsets: Tensor,
    cofacet_ranks: Tensor,
    skip_mask: Tensor,
    rank_to_filt: Tensor,
    cof_max_face: Tensor,
    is_apparent: Tensor,
):
    """Initialize the Numba hash map and column pool with apparent pivots.

    Returns numpy arrays ready for ``_general_cohomology_reduce_v2``.
    """
    from flash_ph._numba_utils import (
        _prepopulate_apparent_pool, MAX_POOL_ENTRIES,
    )

    K = col_ranks.shape[0]

    # Extend skip mask with apparent pairs
    extended_skip = skip_mask.clone()
    extended_skip[is_apparent] = True

    # Convert the CPU tensors to the dtypes the Numba reducer expects.
    col_np = col_ranks.cpu().to(torch.int32).numpy()
    off_np = cofacet_offsets.cpu().to(torch.int32).numpy()
    cof_np = cofacet_ranks.cpu().to(torch.int32).numpy()
    skip_np = extended_skip.cpu().numpy().astype(np.bool_)
    r2f_np = rank_to_filt.cpu().float().numpy()
    cmf_np = cof_max_face.cpu().to(torch.int32).numpy()

    # Apparent pair indices for pool prepopulation
    ap_indices_np = (
        is_apparent.cpu().nonzero(as_tuple=True)[0].to(torch.int32).numpy()
    )

    # Hash map sizing
    hm_cap = max(K * 4, 64)
    p = 1
    while p < hm_cap:
        p *= 2
    hm_cap = p
    hm_keys = np.full(hm_cap, np.int64(-1))
    hm_vals = np.full(hm_cap, np.int64(-1))

    # Pool sizing
    total_cofacets = int(off_np[K]) if K > 0 else 0
    pool_cap = min(max(total_cofacets * 2, K * 16, 100000), MAX_POOL_ENTRIES)
    pool_data = np.empty(pool_cap, dtype=np.int32)
    piv_start = np.empty(K, dtype=np.int64)
    piv_length = np.empty(K, dtype=np.int32)

    # Prepopulate with apparent pair columns
    pool_ptr, num_piv = _prepopulate_apparent_pool(
        ap_indices_np, off_np, cof_np,
        hm_keys, hm_vals, hm_cap,
        pool_data, piv_start, piv_length, 0, 0,
    )

    return (col_np, off_np, cof_np, skip_np, r2f_np, cmf_np,
            hm_keys, hm_vals, hm_cap,
            pool_data, piv_start, piv_length, pool_ptr, num_piv)


# ---------------------------------------------------------------------------
# Residual column reduction
# ---------------------------------------------------------------------------

def _reduce_full(
    col_np, off_np, cof_np, skip_np, r2f_np, cmf_np,
    hm_keys, hm_vals, hm_cap,
    pool_data, piv_start, piv_length, pool_ptr, num_piv,
    return_all_pairs=False,
):
    """Run full Numba reduction without budget monitoring."""
    from flash_ph.cohomology_general import (
        _general_cohomology_reduce_v2,
    )
    col_order = np.argsort(col_np)[::-1].copy()
    pb, pd, eb, _, _, _ = _general_cohomology_reduce_v2(
        col_np, off_np, cof_np, skip_np, r2f_np, cmf_np,
        hm_keys, hm_vals, hm_cap,
        pool_data, piv_start, piv_length, pool_ptr, num_piv,
        col_order, return_all_pairs=return_all_pairs,
    )
    return (pb, pd, eb)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def h1_simplex_pairs(filt: RipsFiltration, mst_idx: Tensor) -> SimplexPairs:
    """All H1 pairs, including zero-length ones, in the order of their births.

    ``mst_idx`` holds the ranks of the minimum spanning forest. There is no limit
    on the triangle count, so host memory is the only bound.
    """
    E, device = filt.edge_i.numel(), filt.edge_i.device
    triangles, tri_max_rank, tri_sort_perm = _ranked_triangles(
        filt, max_triangles=torch.iinfo(torch.int64).max)
    T = tri_max_rank.numel()
    forest = torch.zeros(E, dtype=torch.bool, device=device)
    forest[mst_idx] = True
    if T == 0:
        # Without triangles, every other edge starts an essential class.
        births = (~forest).nonzero()[:, 0].int()
        return _h1_simplex_pairs(filt, triangles, births[:0], tri_sort_perm, births)

    if max(E + T, 3 * T) > torch.iinfo(torch.int32).max:
        raise OverflowError("Native H1 triangle ranks or cofacet offsets exceed int32")
    face_ranks = _lookup_face_ranks(*triangles, filt.edge_i, filt.edge_j, filt.n)
    tri_global_rank = torch.empty(T, dtype=torch.int32, device=device)
    tri_global_rank[tri_sort_perm] = torch.arange(T, dtype=torch.int32, device=device) + E
    cofacet_offsets, cofacet_ranks = _build_cofacet_csr_h1(
        face_ranks, tri_global_rank, E, T, device,
    )
    length = filt.edge_dist
    rank_to_filt = torch.cat([length, length[tri_max_rank[tri_sort_perm].long()]])
    col_ranks = torch.arange(E, dtype=torch.int32, device=device)
    cof_max_face, is_apparent, ap_deaths = _apparent_pivots(
        col_ranks, cofacet_offsets, cofacet_ranks, forest, E + T,
    )
    births, deaths, essential = (
        torch.from_numpy(a).to(device) for a in _reduce_full(*_prepare_numba_state(
            col_ranks, cofacet_offsets, cofacet_ranks,
            forest, rank_to_filt, cof_max_face, is_apparent,
        ), return_all_pairs=True)
    )
    births = torch.cat((col_ranks[is_apparent], births))
    deaths = torch.cat((ap_deaths, deaths))
    return _h1_simplex_pairs(
        filt, triangles, births, tri_sort_perm[deaths.long() - E], essential,
    )
