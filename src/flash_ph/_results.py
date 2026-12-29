"""Result types shared by the public API, CPU reducers and CUDA reducers."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from torch import Tensor

if TYPE_CHECKING:
    from scipy.sparse import csc_matrix


class SimplexPairs(NamedTuple):
    """Paired simplex vertices in one homology dimension.

    For dimension d and P pairs, birth_vertices and death_vertices have
    shapes (P, d + 1) and (P, d + 2). Both are int32 tensors on the point
    tensor's device. Vertices are ascending, zero-based input row indices.
    A death row filled with -1 represents an essential birth.
    """

    # Preserve the public import path recorded by pickle.
    __module__ = "flash_ph.persistence"

    birth_vertices: Tensor
    death_vertices: Tensor

    def as_dict(self) -> dict[tuple[int, ...], tuple[int, ...] | None]:
        """Copy to a Python lookup. A present key with value None is essential."""
        return {
            tuple(b): None if d[0] == -1 else tuple(d)
            for b, d in zip(self.birth_vertices.tolist(), self.death_vertices.tolist())
        }


class RipsDecomposition(NamedTuple):
    """Boundary, reduced boundary and basis in one global filtration order.

    Row/column i refers to simplices[i] (zero-based input vertex indices).
    filtration[i] is the Euclidean diameter. D, R and V are CPU SciPy CSC
    matrices with uint8 entries. Interpret all matrix arithmetic modulo 2.
    """

    # Keep old and new pickles readable in both directions.
    __module__ = "flash_ph.decomposition"

    simplices: tuple[tuple[int, ...], ...]
    filtration: np.ndarray
    D: csc_matrix
    R: csc_matrix
    V: csc_matrix
