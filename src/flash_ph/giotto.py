"""Positive-dimensional Rips diagrams through the optional giotto-ph reducer.

CPU queries can pass sorted edges directly. Explicit CUDA queries can collapse
the filtration first. Both paths compute H0 separately on the original edges.
"""
from __future__ import annotations

import numpy as np
import torch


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
    from gph import ripser_parallel
    import scipy.sparse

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
