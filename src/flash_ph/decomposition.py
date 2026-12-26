"""Sparse F2 boundary reduction for matrix export and H2 simplex queries.

The fast diagram path uses a different (cohomology) reduction. Nothing in
that path needs to construct a change-of-basis matrix.
"""
from __future__ import annotations

from array import array
from collections import defaultdict
from itertools import combinations
from operator import index
from typing import NamedTuple, TYPE_CHECKING

import numpy as np
import torch

from flash_ph.persistence import SimplexPairs, _prepare_rips_points
from flash_ph.rips import RipsFiltration, _validate_cutoff, rips_filtration

if TYPE_CHECKING:
    from scipy.sparse import csc_matrix


class RipsDecomposition(NamedTuple):
    """Boundary, reduced boundary and basis in one global filtration order.

    Row/column i refers to simplices[i] (zero-based input vertex indices).
    filtration[i] is the Euclidean diameter. D, R and V are CPU SciPy CSC
    matrices with uint8 entries. Interpret all matrix arithmetic modulo 2.
    """

    simplices: tuple[tuple[int, ...], ...]
    filtration: np.ndarray
    D: csc_matrix
    R: csc_matrix
    V: csc_matrix


def _component_minima(remaining, adj):
    """Consume a fresh candidate set, yielding its component minima in order."""
    for x in sorted(remaining):
        if x not in remaining:
            continue
        yield x
        remaining.remove(x)
        frontier = [x]
        while remaining and frontier:
            reached = remaining & adj[frontier.pop()]
            remaining.difference_update(reached)
            frontier.extend(reached)
        if not remaining:
            break


def _cliques(filt: RipsFiltration, max_dim: int, *, first_tet_only=False, prune=False):
    """Yield (last edge rank, simplex) through dimension max_dim + 1.

    For a fixed last edge uv, its earlier common neighbours w generate
    triangles uvw in colex order. Each earlier neighbour x < w joined to w
    by an earlier edge completes uvxw. Its latest facet is uvw. Traversing
    (w, x) in that order gives colex on tetrahedra and means every facet is
    available before it is used, even for ties. No list of tetrahedra.
    """
    adj = defaultdict(set)
    for rank, (u, v) in enumerate(zip(filt.edge_i.tolist(), filt.edge_j.tolist())):
        yield rank, (u, v)
        if max_dim == 0:
            continue
        seen = set()
        for w in sorted(adj[u] & adj[v]):
            triangle = tuple(sorted((u, v, w)))
            yield rank, triangle
            if max_dim == 2:
                others = seen & adj[w]
                if first_tet_only and others:
                    extensions = (min(others),)
                elif prune and len(others) > 1:
                    # The first member is the apparent pivot. Further members
                    # in its component reduce to zero, including at tied radii.
                    extensions = _component_minima(others, adj)
                else:
                    extensions = sorted(others)
                for x in extensions:
                    yield rank, tuple(sorted((*triangle, x)))
                seen.add(w)
        adj[u].add(v)
        adj[v].add(u)


class _Columns:
    """Append-only CSC support. Every stored coefficient is one."""

    def __init__(self):
        self.rows = array("q")
        self.ptr = array("q", [0])

    def __len__(self):
        return len(self.ptr) - 1

    def append(self, rows):
        self.rows.extend(sorted(rows))
        self.ptr.append(len(self.rows))

    def __getitem__(self, j):
        return self.rows[self.ptr[j]:self.ptr[j + 1]]

    def matrix(self):
        from scipy.sparse import csc_matrix

        n = len(self)
        return csc_matrix(
            (np.ones(len(self.rows), dtype=np.uint8), self.rows, self.ptr),
            shape=(n, n),
        )


def _reduce(column, owner, reduced, basis=None):
    """Reduce one boundary in place. Only matrix export tracks operations."""
    change = {len(basis)} if basis is not None else None
    pivot = None
    while column:
        low = max(column)
        j = owner.get(low)
        if j is None:
            owner[low] = len(reduced)
            pivot = low
            break
        column.symmetric_difference_update(reduced[j])
        if basis is not None:
            change.symmetric_difference_update(basis[j])
    # Pair-only mode retains just nonempty pivot columns.
    if column or basis is not None:
        reduced.append(column)
    if basis is not None:
        basis.append(change)
    return pivot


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

    length = filt.edge_dist.tolist()
    entries = [(0.0, (i,)) for i in range(filt.n)]
    for rank, simplex in _cliques(filt, max_dim):
        if len(entries) >= max_simplices:
            raise MemoryError("Rips skeleton exceeds max_simplices")
        entries.append((length[rank], simplex))
    # Stable sort interleaves dimensions by value, preserving the native
    # order within each dimension. Internal cohomology offsets are local.
    entries.sort(key=lambda item: (item[0], len(item[1])))
    simplices = tuple(s for _, s in entries)
    values = np.asarray([d for d, _ in entries], dtype=np.float32)
    del entries
    ids = {s: i for i, s in enumerate(simplices)}

    boundary, reduced, basis = _Columns(), _Columns(), _Columns()
    owner = {}
    for s in simplices:
        column = {ids[f] for f in combinations(s, len(s) - 1)} if len(s) > 1 else set()
        boundary.append(column)
        _reduce(column, owner, reduced, basis)
        if len(boundary.rows) + len(reduced.rows) + len(basis.rows) > max_nnz:
            raise MemoryError("Combined D, R, V storage exceeds max_nnz")
    return RipsDecomposition(
        simplices, values, boundary.matrix(), reduced.matrix(), basis.matrix(),
    )


def _h2_pairs(filt: RipsFiltration, h1: SimplexPairs | None = None) -> SimplexPairs:
    """Stream tetrahedra on CPU. With no H1 table find only apparent pairs."""
    device = filt.edge_i.device
    births, deaths = [], []
    if h1 is None:
        # The first tet after a triangle is the earliest cofacet for
        # which it is the last facet. Earlier edge groups cannot contain it.
        for _, s in _cliques(filt, 2, first_tet_only=True):
            if len(s) == 3:
                triangle = s
            elif len(s) == 4:
                births.append(triangle)
                deaths.append(s)
    else:
        # A triangle is a birth precisely when it did not kill H1. This
        # requires the zero-length H1 deaths as well as the positive ones.
        killed = {tuple(s) for s in h1.death_vertices.tolist() if s[0] != -1}
        ranks = {}
        owner, partners = {}, {}
        reduced = _Columns()
        for _, s in _cliques(filt, 2, prune=True):
            if len(s) == 3:
                ranks[s] = len(ranks)
            elif len(s) == 4:
                column = {ranks[f] for f in combinations(s, 3)}
                low = _reduce(column, owner, reduced)
                if low is not None:
                    partners[low] = s
        for triangle, rank in ranks.items():
            if triangle not in killed:
                births.append(triangle)
                deaths.append(partners.get(rank, (-1,) * 4))
    return SimplexPairs(
        torch.tensor(births, dtype=torch.int32, device=device).reshape(-1, 3),
        torch.tensor(deaths, dtype=torch.int32, device=device).reshape(-1, 4),
    )
