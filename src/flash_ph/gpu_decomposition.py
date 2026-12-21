"""CUDA boundary construction and reduction for bounded matrix exports."""
from __future__ import annotations

import numpy as np
import torch

from flash_ph.decomposition import RipsDecomposition
from flash_ph.gpu_pairs import Boundaries
from flash_ph.gpu_reduction import reduce_with_basis
from flash_ph.kernels.links import Links


def _csc(support, n):
    from scipy.sparse import csc_matrix

    if not n:
        return csc_matrix((0, 0), dtype=np.uint8)
    columns, rows = np.divmod(support.cpu().numpy(), n)
    ptr = np.empty(n + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(np.bincount(columns, minlength=n), out=ptr[1:])
    return csc_matrix((np.ones(len(rows), dtype=np.uint8), rows, ptr), shape=(n, n))


def decompose(filt, max_dim, max_simplices, max_nnz):
    # Keep vertex and simplex ranks in the range of the Triton row index.
    cap = min(max_simplices, (1 << 31) - 1)
    b = Boundaries(filt)
    device = filt.edge_i.device
    keys = [torch.arange(filt.n, device=device),
            torch.arange(len(filt.edge_i), device=device)]
    sizes = [filt.edge_dist_sq.new_zeros(filt.n), filt.edge_dist_sq]
    n = filt.n + len(filt.edge_i)
    if n > cap:
        raise MemoryError("Rips skeleton exceeds max_simplices or index capacity")
    if max_dim >= 1:
        ptr, b.tri = Links(filt).materialize(cap - n)
        keys.append(b.tri)
        sizes.append(filt.edge_dist_sq[b.tri >> 32])
        n += len(b.tri)
    if max_dim == 2:
        _, tet = Links(filt, ptr, b.tri).materialize(cap - n)
        keys.append(tet)
        sizes.append(filt.edge_dist_sq[b.tri[tet >> 32] >> 32])
        n += len(tet)

    # D has dimension + 1 facets per non-vertex. V includes its diagonal.
    if n + sum((d + 1) * len(k) for d, k in enumerate(keys) if d) > max_nnz:
        raise MemoryError("Boundary and basis diagonal exceed max_nnz")
    values, order = torch.cat(sizes).sort(stable=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(n, device=device)
    ranks = rank.split([len(k) for k in keys])
    vertices = filt.edge_i.new_full((n, max_dim + 2), -1)
    parts = []
    faces = (None, b.edges, b.triangles, b.tetrahedra)
    for dim, k in enumerate(keys):
        vertices[ranks[dim], :dim + 1] = b.vertices(dim, k)
        if dim:
            rows = ranks[dim - 1][faces[dim](k)]
            parts.append((ranks[dim][:, None] * n + rows).flatten())
    boundary = torch.cat(parts).sort().values
    reduced, basis = reduce_with_basis(boundary, n, max_nnz)
    simplices = tuple(tuple(v for v in row if v >= 0) for row in vertices.tolist())
    return RipsDecomposition(
        simplices, values.sqrt().cpu().numpy(),
        _csc(boundary, n), _csc(reduced, n), _csc(basis, n),
    )
