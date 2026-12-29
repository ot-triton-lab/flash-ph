"""Public entry point for sparse Rips boundary decomposition."""
from __future__ import annotations

from operator import index

import torch

from flash_ph._results import RipsDecomposition
from flash_ph.persistence import _prepare_rips_points
from flash_ph.rips import _validate_cutoff, rips_filtration


@torch.no_grad()
def rips_decomposition(
    points, max_edge_length: float, max_dim: int = 1, *,
    max_simplices: int = 100_000, max_nnz: int = 5_000_000,
) -> RipsDecomposition:
    """Compute R = D V over F2 on the original, uncollapsed Rips skeleton.

    Includes all simplices through dimension max_dim + 1, including zero
    columns. Top-dimensional zero columns need higher cofaces to decide
    persistence beyond max_dim. Reduction runs on the input device and
    retains every column of V. max_simplices bounds the skeleton size,
    max_nnz the combined stored entries of D, R and V. These are output
    limits. Distance computation and reduction need temporary memory too.

    For simplex identities alone use rips_persistence_pairs or
    rips_apparent_pairs, which allocate no basis matrix.
    """
    max_edge_length = _validate_cutoff(max_edge_length)
    points = _prepare_rips_points(points, max_dim)
    max_simplices, max_nnz = index(max_simplices), index(max_nnz)
    if min(max_simplices, max_nnz) < 0:
        raise ValueError("max_simplices and max_nnz must be non-negative")
    if len(points) > max_simplices:
        raise MemoryError("Rips vertices exceed max_simplices")
    if len(points) > max_nnz:
        raise MemoryError("The diagonal of V exceeds max_nnz")
    filt = rips_filtration(
        points, max_edge_length, max_edges=max_simplices - len(points),
    )

    if points.is_cuda:
        from flash_ph.gpu_decomposition import decompose

        with torch.cuda.device(points.device):
            return decompose(filt, max_dim, max_simplices, max_nnz)

    from flash_ph.cpu_reduction import decompose

    return decompose(filt, max_dim, max_simplices, max_nnz)
