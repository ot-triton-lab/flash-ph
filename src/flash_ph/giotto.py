"""Positive-dimensional Rips diagrams through the optional giotto-ph reducer.

CPU queries can pass sorted edges directly. Explicit CUDA queries can collapse
the filtration first. Both paths compute H0 separately on the original edges.
"""
from __future__ import annotations

import numpy as np
import torch


# giotto-ph 0.2.4 builds a tetrahedron index table even for triangle-free
# graphs. This is the largest n for which C(n, 4) fits in signed int64.
_H2_VERTICES = 121_977


def from_filtration(filt, n, max_dim, max_edge_length, device):
    """H1 (+H2) via giotto-ph C++ lockfree reduction engine.

    Edges are collapsed on CUDA if possible, then passed to
    ``gph.ripser_parallel`` as a COO sparse distance matrix.

    The C++ reduction runs on one thread. With giotto-ph 0.2.4, 8 or more
    threads occasionally lose intervals on large sparse inputs.
    """
    graph = None
    if filt.edge_i.is_cuda:
        from flash_ph.kernels.collapse import collapse_edges

        with torch.cuda.device(filt.edge_i.device):
            graph = collapse_edges(filt)
    collapsed = graph is not None
    return from_edges(
        *(graph if collapsed else (filt.edge_i, filt.edge_j, filt.edge_dist)),
        n, max_dim, max_edge_length, device, collapse=not collapsed,
    )


def from_edges(
    edge_i, edge_j, dist, n, max_dim, max_edge_length, device, *, collapse,
):
    # Isolated vertices only affect H0. Dropping them keeps indices small.
    touched = torch.zeros(n, dtype=torch.bool, device=edge_i.device)
    touched[edge_i] = True
    touched[edge_j] = True
    label = touched.cumsum(0) - 1
    edge_i, edge_j, n = label[edge_i], label[edge_j], max(1, int(touched.sum()))

    # COO upper-triangle sparse distance matrix
    row = edge_i.cpu().numpy().astype(np.int64)
    col = edge_j.cpu().numpy().astype(np.int64)
    dist = dist.cpu().numpy()

    if max_dim == 2 and n > _H2_VERTICES and device.type == "cpu":
        return _block_diagrams(row, col, dist, n, max_edge_length, device, collapse)
    return _batch(row, col, dist, n, max_dim, max_edge_length, device, collapse)


def _block_diagrams(row, col, dist, n, cutoff, device, collapse):
    """Combine positive-dimensional bars. The caller sorts across batches."""
    from flash_ph._cpu_blocks import _has_triangle, batches
    from flash_ph._numba_utils import _spanning_forest

    parts = [[], []]
    for i, j, lengths, size in batches(row, col, dist, n, _H2_VERTICES):
        if size > _H2_VERTICES:
            # A nontrivial biconnected block with E = V is a single cycle.
            # Above three vertices it creates one essential H1 class.
            if len(i) == size and size > 3:
                parts[0].append(torch.tensor([[lengths.max(), torch.inf]],
                                             dtype=torch.float32, device=device))
                continue
            if _has_triangle(i, j, size):
                raise OverflowError(
                    f"A biconnected block has {size} vertices, exceeding the "
                    f"giotto-ph H2 limit of {_H2_VERTICES}. Please set a smaller cutoff."
                )
            # Every prefix is a graph. Each edge outside a minimum spanning
            # forest starts an essential H1 class, and H2 is always empty.
            # batches() preserves the original filtration order within a block.
            births = np.ones(len(i), dtype=np.bool_)
            births[_spanning_forest(i, j, size)] = False
            times = torch.from_numpy(lengths[births])
            parts[0].append(torch.stack((times, torch.full_like(times, torch.inf)), 1))
            continue
        diagrams = _batch(i, j, lengths, size, 2, cutoff, device, collapse)
        for group, bars in zip(parts, diagrams):
            group.append(bars)
    return [torch.cat(group) if group else torch.empty((0, 2), dtype=torch.float32, device=device)
            for group in parts]


def _batch(row, col, dist, n, max_dim, max_edge_length, device, collapse):
    """A single sparse giotto-ph call on local vertex IDs."""
    from gph import ripser_parallel
    import scipy.sparse

    # Zero diagonal (vertex birth = 0)
    diag = np.arange(n, dtype=np.int64)
    row = np.concatenate([row, diag])
    col = np.concatenate([col, diag])
    dist = np.concatenate([dist, np.zeros(n, dtype=np.float32)])

    dm = scipy.sparse.coo_matrix((dist, (row, col)), shape=(n, n))
    # Every edge is already below the cutoff. Rounding the cutoff like the
    # lengths keeps those that round up past it.
    result = ripser_parallel(
        dm, maxdim=max_dim, thresh=torch.tensor(max_edge_length, dtype=torch.float32).item(),
        metric="precomputed", collapse_edges=collapse, n_threads=1,
    )

    diagrams = []
    for d in range(1, max_dim + 1):
        dgm_np = result["dgms"][d]
        if len(dgm_np) > 0:
            t = torch.from_numpy(dgm_np).float().to(device)
        else:
            t = torch.empty(0, 2, dtype=torch.float32, device=device)
        diagrams.append(t)
    return diagrams  # [H1] or [H1, H2]
