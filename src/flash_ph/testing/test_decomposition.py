"""Check the boundary itself, matrix invariants and simplex identities."""
from itertools import combinations
from math import sqrt

import numpy as np
import pytest
import torch
from scipy.sparse import isspmatrix_csc

from flash_ph import (
    RipsComplex, rips_apparent_pairs, rips_decomposition, rips_persistence_pairs,
)
from flash_ph.rips import rips_filtration


def _reference(cloud, threshold, max_dim):
    """Exhaustive cliques, independent dense F2 reduction and mutual faces."""
    # Small integer coordinates make ties and the cutoff exact.
    pts = cloud.cpu().numpy()
    values = {(i,): 0 for i in range(len(pts))}
    for i, j in combinations(range(len(pts)), 2):
        sq = sum((pts[i] - pts[j]) ** 2)
        if sq < np.float32(threshold * threshold):
            values[i, j] = sq
    edges = sorted((s for s in values if len(s) == 2), key=lambda s: (values[s], s[::-1]))
    edge_rank = {s: i for i, s in enumerate(edges)}
    maximum = {}
    for size in range(2, max_dim + 3):
        for s in combinations(range(len(pts)), size):
            boundary_edges = list(combinations(s, 2))
            if all(e in edge_rank for e in boundary_edges):
                maximum[s] = max(edge_rank[e] for e in boundary_edges)
                values[s] = values[edges[maximum[s]]]
    order = tuple(sorted(values, key=lambda s: (values[s], len(s), maximum.get(s), s[::-1])))
    ranks = {s: i for i, s in enumerate(order)}
    D = np.zeros((len(order), len(order)), dtype=np.int64)
    for j, s in enumerate(order):
        if len(s) > 1:
            for f in combinations(s, len(s) - 1):
                D[ranks[f], j] = 1

    R = D.copy()
    pairs = [{} for _ in range(max_dim + 1)]
    apparent = [{} for _ in range(max_dim + 1)]
    pivot_column = {}
    for j, s in enumerate(order):
        dim = len(s) - 1
        if dim:
            i = np.flatnonzero(D[:, j])[-1]
            if np.flatnonzero(D[i, :])[0] == j:
                apparent[dim - 1][order[i]] = s
        while R[:, j].any():
            low = np.flatnonzero(R[:, j])[-1]
            if low not in pivot_column:
                pivot_column[low] = j
                pairs[dim - 1][order[low]] = s
                break
            R[:, j] ^= R[:, pivot_column[low]]
        else:
            if dim <= max_dim:
                pairs[dim][s] = None
    return order, [sqrt(values[s]) for s in order], D, pairs, apparent


def _check(cloud, threshold, max_dim):
    simplices, values, D, pairs, apparent = _reference(cloud, threshold, max_dim)
    dec = rips_decomposition(cloud, threshold, max_dim)
    assert dec.simplices == simplices
    np.testing.assert_allclose(dec.filtration, values, rtol=1e-6)
    for matrix in (dec.D, dec.R, dec.V):
        assert isspmatrix_csc(matrix) and matrix.has_canonical_format
        assert matrix.shape == D.shape and matrix.dtype == np.uint8
        assert (matrix.data == 1).all()
    R, V = dec.R.toarray(), dec.V.toarray()
    np.testing.assert_array_equal(dec.D.toarray(), D)
    np.testing.assert_array_equal((D @ V) % 2, R)
    assert not ((D @ D) % 2).any()
    assert not np.tril(V, -1).any() and V.diagonal().all()
    lows = {}
    for j, col in enumerate(R.T):
        if col.any():
            low = np.flatnonzero(col)[-1]
            assert low < j and low not in lows
            lows[low] = j
    via_matrix = [{} for _ in pairs]
    for i, s in enumerate(simplices):
        if len(s) <= max_dim + 1 and not R[:, i].any():
            via_matrix[len(s) - 1][s] = simplices[lows[i]] if i in lows else None
    assert via_matrix == pairs
    for query, expected in ((rips_persistence_pairs, pairs), (rips_apparent_pairs, apparent)):
        tables = query(cloud, threshold, max_dim)
        assert len(tables) == len(expected)
        for dim, (table, ref) in enumerate(zip(tables, expected)):
            assert table.birth_vertices.shape == (len(ref), dim + 1)
            assert table.death_vertices.shape == (len(ref), dim + 2)
            assert table.birth_vertices.device == table.death_vertices.device == cloud.device
            assert table.birth_vertices.dtype == table.death_vertices.dtype == torch.int32
            assert table.as_dict() == ref
            assert list(table.as_dict()) == [s for s in simplices if s in ref]


@pytest.mark.parametrize("max_dim", [0, 1, 2])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required",
    )),
])
def test_sparse_decomposition_and_pairs(max_dim, device):
    octahedron = torch.cat([torch.eye(3), -torch.eye(3)])
    for pts, threshold in [
        (torch.empty(0, 2), 0), (torch.zeros(1, 1), 0), (torch.zeros(5, 2), 0.5),
        (torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]), 1.5),
        (octahedron, 1.5), (octahedron, 2.1),
    ]:
        _check(pts.to(device), threshold, max_dim)


def test_random_dense_reference():
    rng = np.random.default_rng(411)
    for k in range(32):
        pts = torch.from_numpy(rng.integers(0, 4, size=(4 + k % 6, 3))).float()
        _check(pts, [1., 1.5, 2.4, 4.5][k % 4], 2)


def test_lookup_and_essential_h2():
    pts = torch.cat([torch.eye(3), -torch.eye(3)]).requires_grad_()
    small, large = RipsComplex(pts, 1.5), RipsComplex(pts, 2.1)
    assert small.persistence_pairs(2)[2].as_dict() == {(3, 4, 5): None}
    assert not small.apparent_pairs(2)[2].as_dict()
    assert large.persistence_pairs(2)[2].as_dict()[(3, 4, 5)] == (0, 3, 4, 5)
    assert (3, 4, 5) not in large.apparent_pairs(2)[2].as_dict()
    assert len(large.decomposition(2).simplices) == 56


def test_matrix_limits_and_wrapper():
    obj = RipsComplex(np.zeros((4, 2), dtype=np.float32), 1.)
    for cap in [0, 5, 14]:
        with pytest.raises(MemoryError, match="max_simplices"):
            obj.decomposition(2, max_simplices=cap)
    dec = obj.decomposition(2, max_simplices=15)
    total = dec.D.nnz + dec.R.nnz + dec.V.nnz
    assert obj.decomposition(2, max_nnz=total).simplices == dec.simplices
    with pytest.raises(MemoryError, match="max_nnz"):
        obj.decomposition(2, max_nnz=total - 1)
    with pytest.raises(ValueError):
        obj.decomposition(2, max_nnz=-1)
    with pytest.raises(ValueError):
        obj.decomposition(3)


def test_pairs_skip_export_and_apparent_skips_reduction(monkeypatch):
    from flash_ph.decomposition import _reduce as original

    def unexpected(*args, **kwargs):
        pytest.fail("unnecessary matrix construction or reduction")

    pts = torch.zeros(5, 2)
    monkeypatch.setattr("flash_ph.decomposition._Columns.matrix", unexpected)

    def no_basis(column, owner, reduced, basis=None):
        assert basis is None
        return original(column, owner, reduced)

    monkeypatch.setattr("flash_ph.decomposition._reduce", no_basis)
    assert rips_persistence_pairs(pts, 1., 2)[2].birth_vertices.shape == (4, 3)
    monkeypatch.setattr("flash_ph.decomposition._reduce", unexpected)
    monkeypatch.setattr("flash_ph.reduce_h1_gpu._ranked_triangles", unexpected)
    assert rips_apparent_pairs(pts, 1., 2)[2].birth_vertices.shape == (4, 3)


def test_cpu_filtration_translation_and_strict_boundary():
    line = torch.arange(26, dtype=torch.float32)[:, None] + 10_000
    assert rips_filtration(line, 0.5).edge_i.numel() == 0
    assert rips_filtration(line, 1.1).edge_i.numel() == 25
    pts = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    assert rips_filtration(pts, sqrt(2)).edge_i.numel() == 4
    # More than one row tile. The crossing edge must occur exactly once.
    line = torch.arange(1100, dtype=torch.float32)[:, None]
    graph = rips_filtration(line, 1.1)
    assert graph.edge_i.tolist() == list(range(1099))
    assert graph.edge_j.tolist() == list(range(1, 1100))


def test_native_diagram_fails_on_capacity_loss(monkeypatch):
    from flash_ph.boruvka import gpu_boruvka_mst
    from flash_ph.reduce_h1_gpu import rips_h1_gpu_native

    pts = torch.tensor([[2., 6.], [8., 5.], [7., 8.], [7., 3.], [2., 4.], [7., 8.]])
    filt = rips_filtration(pts, 15.)
    ranks = torch.arange(filt.edge_i.numel(), dtype=torch.int32)
    mst, _ = gpu_boruvka_mst(filt.edge_i, filt.edge_j, ranks, len(pts))
    args = (filt, len(pts), mst, 15., pts.device)
    torch.testing.assert_close(
        rips_h1_gpu_native(*args, backend="gpu"), torch.tensor([[sqrt(29), sqrt(34)]]),
    )
    monkeypatch.setattr("flash_ph._numba_utils.MAX_POOL_ENTRIES", 0)
    with pytest.raises(MemoryError, match="pivot pool"):
        rips_h1_gpu_native(*args, backend="gpu")


def test_h2_prunes_dependent_columns_only_for_pair_queries():
    from flash_ph.decomposition import _cliques, _component_minima

    # Vertex 2 is reached from the first vertex via 4. Vertex 3 cannot
    # use vertex 1 as a bridge because 1 is outside this candidate set.
    adj = [{4, 1}, {0, 3}, {4}, {1}, {0, 2}]
    assert list(_component_minima({0, 2, 3, 4}, adj)) == [0, 3]
    pts = torch.zeros(6, 2)
    f = rips_filtration(pts, 1.)
    assert sum(len(s) == 4 for _, s in _cliques(f, 2)) == 15
    assert sum(len(s) == 4 for _, s in _cliques(f, 2, prune=True)) == 10
    _check(pts, 1., 2)
