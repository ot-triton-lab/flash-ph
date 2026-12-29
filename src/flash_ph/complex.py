"""GUDHI-style RipsComplex wrapper around flash_ph.rips_persistence."""
from __future__ import annotations

import numpy as np

from flash_ph._results import RipsDecomposition, SimplexPairs
from flash_ph.persistence import (
    _prepare_rips_points, rips_apparent_pairs, rips_persistence,
    rips_persistence_pairs,
)
from flash_ph.decomposition import rips_decomposition
from flash_ph.rips import _validate_cutoff


def _floor_float32(value: float) -> float:
    """Largest float32 at or below a bound, preserving infinities and NaN.

    For any stored endpoint e, both e <= value and e > value are unchanged
    by rounding the bound down. This avoids widening the entire diagram.
    """
    value = float(value)
    with np.errstate(over="ignore", under="ignore"):
        bound = np.float32(value)
        if float(bound) > value:
            bound = np.nextafter(bound, np.float32(-np.inf))
    return float(bound)


class RipsComplex:
    """GUDHI-compatible Vietoris-Rips complex backed by flash_ph GPU pipeline.

    Parameters
    ----------
    points : Tensor or ndarray
        (n, d) coordinates. The complex takes a snapshot at construction.
    max_edge_length : float
        Maximum edge length for the Rips filtration.

    Examples
    --------
    >>> rips = RipsComplex(points, max_edge_length=2.0)
    >>> rips.compute_persistence(max_dim=1)
    >>> h1 = rips.persistence_intervals_in_dimension(1)
    >>> betti = rips.betti_numbers()
    """

    def __init__(self, points, max_edge_length: float):
        # Keep cached intervals and on-demand simplex queries on one point cloud.
        # NumPy inputs and dtype conversions already have private storage.
        prepared = _prepare_rips_points(points, max_dim=0)
        self._points = prepared.detach()
        if prepared is points:
            self._points = self._points.clone()
        self._max_edge_length = _validate_cutoff(max_edge_length)
        self._diagrams = None

    def compute_persistence(self, max_dim: int = 1, homology_coeff_field: int = 2,
                             backend: str = 'auto'):
        """Compute persistent homology and store results.

        Parameters
        ----------
        max_dim : int
            Maximum homology dimension (0, 1, or 2). Default 1.
        homology_coeff_field : int
            Must be 2 (Z/2Z). Kept for GUDHI API compatibility.
        backend : str
            How to compute diagrams on CUDA. ``'auto'`` (default) searches
            edge links. ``'gpu'`` uses sparse GPU
            reduction, and ``'giotto'`` edge collapse and giotto-ph.
            For CUDA H2 at a finite cutoff, 'replay' rebuilds parents on demand.

        Returns None (GUDHI convention).
        """
        if homology_coeff_field != 2:
            raise ValueError("Only Z/2Z coefficients are supported (homology_coeff_field=2)")
        self._diagrams = rips_persistence(
            self._points, self._max_edge_length, max_dim=max_dim,
            backend=backend,
        )

    def persistence(self, max_dim: int = 1, homology_coeff_field: int = 2):
        """Compute and return GUDHI-format persistence pairs.

        Returns
        -------
        list[tuple[int, tuple[float, float]]]
            Sorted list of ``(dim, (birth, death))`` pairs.
        """
        self.compute_persistence(max_dim, homology_coeff_field)
        result = []
        for dim, dgm in enumerate(self._diagrams):
            if dgm.numel() == 0:
                continue
            arr = dgm.cpu().numpy()
            for i in range(arr.shape[0]):
                result.append((dim, (float(arr[i, 0]), float(arr[i, 1]))))
        result.sort(key=lambda x: (x[0], x[1][0], x[1][1]))
        return result

    def decomposition(
        self, max_dim: int = 1, *, max_simplices: int = 100_000, max_nnz: int = 5_000_000,
    ) -> RipsDecomposition:
        """Reduce on the point device and return CPU SciPy matrices without caching."""
        return rips_decomposition(
            self._points, self._max_edge_length, max_dim,
            max_simplices=max_simplices, max_nnz=max_nnz,
        )

    def persistence_pairs(self, max_dim: int = 1) -> list[SimplexPairs]:
        """Compute simplex pairs through the requested dimension (0, 1 or 2)."""
        return rips_persistence_pairs(self._points, self._max_edge_length, max_dim)

    def apparent_pairs(self, max_dim: int = 1) -> list[SimplexPairs]:
        """Find apparent simplex pairs directly from the filtration."""
        return rips_apparent_pairs(self._points, self._max_edge_length, max_dim)

    def persistence_intervals_in_dimension(self, dim: int):
        """Return persistence intervals for a single dimension.

        Returns
        -------
        ndarray
            (K, 2) float64 array of ``(birth, death)`` pairs.
        """
        self._check_computed()
        if dim < 0 or dim >= len(self._diagrams):
            return np.empty((0, 2), dtype=np.float64)
        dgm = self._diagrams[dim]
        if dgm.numel() == 0:
            return np.empty((0, 2), dtype=np.float64)
        return dgm.cpu().numpy().astype(np.float64)

    def betti_numbers(self):
        """Count essential (infinite-death) features per dimension.

        Returns
        -------
        list[int]
            ``[beta_0, beta_1, ...]``
        """
        self._check_computed()
        return [
            int((d[:, 1] == float("inf")).sum()) if d.numel() > 0 else 0
            for d in self._diagrams
        ]

    def persistent_betti_numbers(self, from_value: float, to_value: float):
        """Count features born <= from_value and dying > to_value, per dimension.

        Returns
        -------
        list[int]
        """
        self._check_computed()
        from_value = _floor_float32(from_value)
        to_value = _floor_float32(to_value)
        result = []
        for dgm in self._diagrams:
            if dgm.numel() == 0:
                result.append(0)
                continue
            count = int(((dgm[:, 0] <= from_value) & (dgm[:, 1] > to_value)).sum())
            result.append(count)
        return result

    def num_vertices(self) -> int:
        """Return the number of input points."""
        return self._points.shape[0]

    def _check_computed(self):
        if self._diagrams is None:
            raise RuntimeError(
                "Call compute_persistence() or persistence() first"
            )
