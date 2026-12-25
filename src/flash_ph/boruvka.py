"""GPU-parallel Borůvka MST for H0 persistent homology.

Uses scatter_reduce for per-component minimum edge selection.
Works with integer edge_rank (position in sorted edge list) as weights,
ensuring consistency with filtration ordering used in H1.

Component IDs are root vertex indices (comp[root] == root), which
ensures pointer-jumping merges work correctly.
"""
from __future__ import annotations

import torch
from torch import Tensor


# Below this many edges, copying them to the host beats Boruvka's device syncs.
_HOST_EDGES = 1 << 19


def spanning_forest(edge_i: Tensor, edge_j: Tensor, n: int) -> Tensor:
    """Sorted int64 ranks of the minimum spanning forest of rank-ordered edges."""
    E = edge_i.numel()
    if edge_i.is_cuda and E > _HOST_EDGES:
        ranks = torch.arange(E, dtype=torch.int32, device=edge_i.device)
        return gpu_boruvka_mst(edge_i, edge_j, ranks, n)[0]
    from flash_ph._numba_utils import _spanning_forest

    ends = torch.stack((edge_i, edge_j)).cpu().numpy()
    return torch.from_numpy(_spanning_forest(ends[0], ends[1], n)).to(edge_i.device)


def gpu_boruvka_mst(
    edge_i: Tensor,
    edge_j: Tensor,
    edge_rank: Tensor,
    n: int,
) -> tuple[Tensor, Tensor]:
    """GPU-parallel Borůvka MST using scatter_reduce.

    Parameters
    ----------
    edge_i, edge_j : (E,) int32
        Edge endpoints (i < j), sorted by filtration.
    edge_rank : (E,) int32
        Edge ranks (= position in sorted edge list).
    n : int
        Number of vertices.

    Returns
    -------
    mst_edge_indices : (K,) int64
        Indices into the sorted edge list for MST edges.
    final_comp : (n,) int64
        Final component labels (root vertex indices).
    """
    device = edge_i.device
    SENTINEL = torch.iinfo(torch.int64).max

    # comp[v] = root vertex of v's component (initially each vertex is its own root)
    comp = torch.arange(n, dtype=torch.int64, device=device)
    mst_parts: list[Tensor] = []

    components = n
    while components > 1:
        # Each component nominates its lightest crossing edge.
        comp_u = comp[edge_i.long()]
        comp_v = comp[edge_j.long()]
        crossing = comp_u != comp_v
        cross_idx = crossing.nonzero(as_tuple=True)[0]

        if cross_idx.numel() == 0:
            break

        # Key = edge_rank (int64)
        key = edge_rank[cross_idx].to(torch.int64)

        # Both endpoints claim lightest for their component
        all_comp = torch.cat([comp_u[cross_idx], comp_v[cross_idx]])
        all_key = torch.cat([key, key])

        # scatter_reduce 'amin' — dense array of size n since comp IDs are vertex indices
        min_key = torch.full((n,), SENTINEL, dtype=torch.int64, device=device)
        min_key.scatter_reduce_(0, all_comp, all_key, reduce="amin",
                                include_self=True)

        # Collect unique selected edge ranks
        valid = min_key < SENTINEL
        selected_ranks = min_key[valid]
        selected = selected_ranks.unique()
        mst_parts.append(selected)

        # With unique ranks the selected edges form a forest. Contract
        # all of them before counting mergers or selecting the next batch.
        comp = _merge_roots(comp, comp_u[selected], comp_v[selected])
        components -= len(selected)

    if mst_parts:
        mst_edge_indices = torch.cat(mst_parts).sort().values
    else:
        mst_edge_indices = torch.empty(0, dtype=torch.int64, device=device)

    return mst_edge_indices, comp


def _merge_roots(parent: Tensor, u: Tensor, v: Tensor) -> Tensor:
    """Contract edges between current roots, retaining the least vertex."""
    # Multiple edges can hook the same root. Retry any still crossing after
    # pointer jumping. Every nonempty round strictly decreases the root count.
    while True:
        parent.scatter_reduce_(0, torch.maximum(u, v), torch.minimum(u, v),
                               reduce="amin")
        while True:
            jump = parent[parent]
            if torch.equal(jump, parent):
                break
            parent = jump
        u, v = parent[u], parent[v]
        if torch.equal(u, v):
            return parent


def forest_death_ranks(edge_i: Tensor, edge_j: Tensor, mst: Tensor, n: int) -> Tensor:
    """Pair vertices with rank-ordered forest edges by the elder rule.

    Split the edge order into progressively smaller power-of-two ranges.
    On entry to each level, endpoints name the oldest vertices after all
    edges before their range. Contract the left halves for the right halves
    only. A range offset keeps independent contractions in one device pass.
    At singleton ranges, the larger endpoint dies at that edge.
    """
    deaths = torch.full((n,), -1, dtype=torch.long, device=mst.device)
    if not mst.numel():
        return deaths
    ends = torch.stack((edge_i[mst], edge_j[mst])).long()
    # If every higher vertex occurs once, all edges already point from
    # a distinct surviving component to an older one.
    if ends[1].unique().numel() == mst.numel():
        deaths[ends[1]] = mst
        return deaths

    pos = torch.arange(mst.numel(), device=mst.device)
    for bit in reversed(range((mst.numel() - 1).bit_length())):
        offset = (pos >> (bit + 1)) * n
        left = (pos & (1 << bit)) == 0
        nodes, ids = torch.unique(ends + offset, sorted=True, return_inverse=True)
        u, v = ids[:, left]
        roots = _merge_roots(torch.arange(len(nodes), device=mst.device), u, v)
        ends = torch.where(left, ends, nodes[roots[ids]] - offset)
    deaths[torch.maximum(ends[0], ends[1])] = mst
    return deaths
