"""Exactness of the parallel CUDA edge collapse."""
import numpy as np
import pytest
import torch

from flash_ph import rips_persistence
from flash_ph.rips import rips_filtration

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _diagrams(n, i, j, length):
    """Reduce the given graph as it is, without another collapse."""
    from gph import ripser_parallel
    from scipy.sparse import coo_matrix

    v = np.arange(n)
    values = np.r_[length.cpu().numpy(), np.zeros(n, np.float32)]
    graph = coo_matrix((values, (np.r_[i.cpu().numpy(), v], np.r_[j.cpu().numpy(), v])),
                       shape=(n, n))
    result = ripser_parallel(graph, maxdim=2, metric="precomputed",
                             collapse_edges=False, n_threads=1)["dgms"]
    return [d[np.lexsort(d.T)] for d in result]


def _points(kind, n, d, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform":
        return torch.rand(n, d, generator=g)
    if kind == "ties":
        return torch.randint(0, 4, (n, d), generator=g).float()
    x = torch.randn(n, d, generator=g)
    return x / x.norm(dim=1, keepdim=True)


@pytest.mark.parametrize("kind", ["uniform", "ties", "sphere"])
@pytest.mark.parametrize("rounds", [1, 3, 64, 10**6])
def test_collapse_preserves_diagrams(kind, rounds):
    from flash_ph.kernels.collapse import collapse_edges

    removed = 0
    for seed, (n, d) in enumerate([(12, 2), (40, 3), (70, 2), (70, 5)]):
        x = _points(kind, n, d, seed)
        cutoff = float(torch.pdist(x).quantile(0.6)) + 1e-3
        f = rips_filtration(x.cuda(), cutoff)
        i, j, length = collapse_edges(f, rounds=rounds, min_block=1)
        removed += len(f.edge_i) - len(i)
        expected = _diagrams(n, f.edge_i, f.edge_j, f.edge_dist)
        for a, b in zip(expected, _diagrams(n, i, j, length)):
            np.testing.assert_array_equal(a, b)
    # In a single block no edge can support another, so nothing collapses.
    assert (removed > 0) == (rounds > 1)


def test_wide_links_fall_back(monkeypatch):
    from flash_ph.kernels import collapse

    x = _points("sphere", 60, 3, 0).cuda()
    expected = rips_persistence(x, 1.2, max_dim=2)
    monkeypatch.setattr(collapse, "_MAX_WIDTH", 4)
    assert collapse.collapse_edges(rips_filtration(x, 1.2)) is None
    for a, b in zip(expected, rips_persistence(x, 1.2, max_dim=2)):
        assert torch.equal(a, b)


def test_tied_cliques_collapse_in_the_second_pass():
    from flash_ph.kernels.collapse import collapse_edges

    # Rank order puts each clique of coincident points in a single block.
    x = torch.arange(8.).repeat_interleave(24)[:, None] * torch.tensor([[1., 0.]])
    f = rips_filtration(x.cuda(), 0.5)
    E = len(f.edge_i)
    i, j, length = collapse_edges(f, rounds=8, min_block=1)
    assert len(i) < E // 2
    for a, b in zip(_diagrams(len(x), f.edge_i, f.edge_j, f.edge_dist),
                    _diagrams(len(x), i, j, length)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("backend", ["auto", "giotto"])
def test_default_path_reduces_a_collapsed_graph(monkeypatch, backend):
    import gph

    x = _points("sphere", 400, 3, 0).cuda()
    expected = rips_persistence(x, 0.8, max_dim=2, backend="gpu")
    calls = []
    reduce = gph.ripser_parallel

    def record(dm, **kwargs):
        calls.append((dm.nnz - len(x), kwargs["collapse_edges"], kwargs["n_threads"]))
        return reduce(dm, **kwargs)

    monkeypatch.setattr(gph, "ripser_parallel", record)
    actual = rips_persistence(x, 0.8, max_dim=2, backend=backend)
    (kept, collapse, threads), = calls
    assert kept < len(rips_filtration(x, 0.8).edge_i) // 2
    assert (collapse, threads) == (False, 1)
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


@pytest.mark.parametrize("work", [200, 0])
def test_graphs_too_large_for_giotto_stay_on_cuda(monkeypatch, work):
    from flash_ph import persistence, reduce_h1_gpu

    x = _points("uniform", 60, 2, 0).cuda()
    expected = rips_persistence(x, 0.4)
    monkeypatch.setattr(persistence, "_GIOTTO_MAX_H1_VERTICES", 1)
    monkeypatch.setattr(persistence, "_giotto_diagrams",
                        lambda *a, **k: pytest.fail("giotto-ph cannot index this input"))
    monkeypatch.setattr(reduce_h1_gpu, "_MAX_WORK_PER_EDGE", work)
    for a, b in zip(expected, rips_persistence(x, 0.4)):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


@pytest.mark.parametrize("work", [None, 0])
def test_poor_collapse_uses_the_native_reducer(monkeypatch, work):
    from flash_ph import persistence, reduce_h1_gpu

    x = _points("uniform", 300, 16, 0).cuda()
    expected = rips_persistence(x, 1.3, backend="giotto")
    calls = []
    giotto = persistence._giotto_diagrams
    monkeypatch.setattr(persistence, "_giotto_diagrams",
                        lambda *a, **k: calls.append(1) or giotto(*a, **k))
    if work is not None:
        monkeypatch.setattr(reduce_h1_gpu, "_MAX_WORK_PER_EDGE", work)
    actual = rips_persistence(x, 1.3)
    assert len(calls) == (work == 0)
    assert len(actual[1]) > 100
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
