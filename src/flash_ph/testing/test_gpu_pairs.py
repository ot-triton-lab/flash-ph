"""Run with CUDA or TRITON_INTERPRET=1 on a CPU build with Triton installed."""
import os
from math import comb

import numpy as np
import pytest
import torch

from flash_ph.boruvka import gpu_boruvka_mst
from flash_ph.gpu_reduction import reduce_with_basis
from flash_ph.rips import rips_filtration
from flash_ph.testing.test_decomposition import _reference


@pytest.fixture
def device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.importorskip("triton")
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    pytest.skip("requires CUDA or TRITON_INTERPRET=1")


def test_parallel_sparse_reduction():
    # Test the same parallel column operations on machines without Triton.
    g = torch.Generator().manual_seed(174)
    for n in (1, 8, 31, 53):
        D = torch.triu(torch.randint(2, (n, n), generator=g), diagonal=1)
        keys = torch.where(D.T.flatten())[0]
        r, v = reduce_with_basis(keys, n, n ** 3 + 1)
        R, V = torch.zeros_like(D), torch.zeros_like(D)
        R[r % n, r // n] = 1
        V[v % n, v // n] = 1
        assert torch.equal(D @ V % 2, R)
        assert not V.tril(-1).any() and V.diag().all()
        low = (R * torch.arange(1, n + 1)[:, None]).amax(0)
        assert torch.unique(low[low > 0]).numel() == (low > 0).sum()


def _cases():
    octahedron = torch.cat([torch.eye(3), -torch.eye(3)])
    yield torch.empty(0, 2), 1.
    yield torch.zeros(6, 2), 1.
    yield torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]), 1.25
    yield octahedron, 1.5
    yield octahedron, 2.1
    # The first link vertex missing an edge to the root may still kill H2.
    for seed in (11, 18, 41):
        g = torch.Generator().manual_seed(seed)
        yield torch.randint(0, 5, (10, 3), generator=g).float(), 6.5


@pytest.mark.parametrize("dim", [1, 2])
def test_gpu_identity_and_interval_parity(device, dim, monkeypatch):
    from flash_ph import gpu_pairs as gpu

    monkeypatch.setattr(gpu, "_BATCH", 3)
    for points, threshold in _cases():
        order, values, _, pairs, apparent = _reference(points, threshold, dim)
        diameter = dict(zip(order, values))
        f = rips_filtration(points.to(device), threshold)
        ranks = torch.arange(len(f.edge_i), dtype=torch.int32, device=device)
        mst, _ = gpu_boruvka_mst(f.edge_i, f.edge_j, ranks, f.n)
        full = gpu.persistence_pairs(f, dim)
        subset = gpu.higher(f, dim)
        intervals = gpu.higher(f, dim, mst, intervals=True)
        for tables, expected in ((full, pairs), (subset, apparent[1:])):
            for table, lookup in zip(tables, expected):
                assert table.as_dict() == lookup
                assert list(table.as_dict()) == [s for s in order if s in lookup]
                for t in table:
                    assert t.dtype == torch.int32 and t.device == device
        for bars, lookup in zip(intervals, pairs[1:]):
            expected = [(diameter[b], diameter.get(d, float("inf")))
                        for b, d in lookup.items()
                        if d is None or diameter[b] < diameter[d]]
            ref = torch.tensor(expected, device=device).view(-1, 2)
            torch.testing.assert_close(bars, ref)


def test_gpu_dense_shortcut(device, monkeypatch):
    from flash_ph import gpu_pairs as gpu

    def unexpected(*args, **kwargs):
        pytest.fail("a fully apparent complex needs no residual columns")

    n = 12
    f = rips_filtration(torch.arange(n, device=device).float()[:, None], n)
    monkeypatch.setattr(gpu.Links, "residuals", unexpected)
    monkeypatch.setattr(gpu.Boundaries, "tetrahedra", unexpected)
    h0, h1, h2 = gpu.persistence_pairs(f, 2)
    assert len(h0.birth_vertices) == n
    assert len(h1.birth_vertices) == comb(n - 1, 2)
    assert len(h2.birth_vertices) == comb(n - 1, 3)
    assert (h2.death_vertices >= 0).all()

    # For intervals, certify that all triangles pair locally before
    # allocating a cubic table. A square still has an essential H1 bar.
    monkeypatch.setattr(gpu.Links, "materialize", unexpected)
    mst = torch.arange(n - 1, device=device)
    assert all(not len(d) for d in gpu.higher(f, 2, mst, intervals=True))
    square = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], device=device)
    f = rips_filtration(square, 1.1)
    diagrams = gpu.higher(f, 2, mst[:3], intervals=True)
    assert diagrams[0].tolist() == [[1., float("inf")]]
    assert diagrams[1].shape == (0, 2)


def test_gpu_export_limits_and_basis(device):
    from flash_ph.gpu_decomposition import decompose

    pts = torch.cat([torch.eye(3), -torch.eye(3)])
    f = rips_filtration(pts.to(device), 2.1)
    order, _, D, _, _ = _reference(pts, 2.1, 2)
    dec = decompose(f, 2, len(order), 10_000)
    assert dec.simplices == order
    np.testing.assert_array_equal(dec.D.toarray(), D)
    R, V = dec.R.toarray(), dec.V.toarray()
    np.testing.assert_array_equal((D @ V) % 2, R)
    assert not np.tril(V, -1).any() and V.diagonal().all()
    nnz = dec.D.nnz + dec.R.nnz + dec.V.nnz
    with pytest.raises(MemoryError, match="max_nnz"):
        decompose(f, 2, len(order), nnz - 1)
    with pytest.raises(MemoryError, match="max_simplices"):
        decompose(f, 2, len(order) - 1, nnz)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_public_dispatch(monkeypatch):
    from flash_ph import RipsComplex

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected CPU fallback")

    monkeypatch.setattr("flash_ph.persistence._rips_h1h2_giotto", unexpected)
    monkeypatch.setattr("flash_ph.decomposition._cliques", unexpected)
    monkeypatch.setattr("flash_ph.reduce_h1_gpu.rips_h1_gpu_native", unexpected)
    points = torch.cat([torch.eye(3), -torch.eye(3)]).cuda()
    obj = RipsComplex(points, 1.5)
    obj.compute_persistence(max_dim=2, backend="gpu")
    assert obj.betti_numbers() == [1, 0, 1]
    assert obj.persistence_pairs(2)[2].as_dict() == {(3, 4, 5): None}
    assert not obj.apparent_pairs(2)[2].as_dict()
    assert obj.decomposition(2).D.shape == (26, 26)
