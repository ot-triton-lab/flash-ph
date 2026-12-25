"""Regression checks for convergence and translation of Euclidean clouds."""
import pytest
import torch

from flash_ph import (
    auto_threshold,
    enclosing_radius,
    rips_persistence,
    rips_persistence_pairs,
)


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return request.param


def _path(level):
    """Build a path in which several selected edges can share a higher root."""
    def layout(k):
        if k == 0:
            return [0], []
        if k == 1:
            return [0, 1], [1]
        left, gaps_l = layout(k - 1)
        right, gaps_r = layout(k - 2)
        # Interleave the labels so the right root falls between the
        # smallest and the second smallest labels of the left subpath.
        labels_l = [v + len(right) if v else 0 for v in left]
        labels_r = [v + 1 for v in right]
        return labels_l + labels_r, gaps_l + [k] + gaps_r

    order, gaps = layout(level)
    x = torch.empty(len(order), 1)
    x[order, 0] = torch.tensor([0] + [level + gap for gap in gaps]).cumsum(0).float()
    # Each gap is at most 2*level, and any two sum to at least 2*level+2.
    return x, 2 * level + 0.5


@pytest.mark.parametrize("level", [11, 14])
def test_path_components_and_deaths(level, device):
    x, cutoff = _path(level)
    (h0,) = rips_persistence(x.to(device), cutoff, max_dim=0)
    deaths = x[:, 0].sort().values.diff().sort().values
    assert h0.shape == (len(x), 2)
    assert torch.isposinf(h0[-1, 1])
    torch.testing.assert_close(h0[:-1, 1].cpu(), deaths, rtol=0, atol=0)


def test_path_has_no_cycle(device):
    x, cutoff = _path(14)
    h0, h1 = rips_persistence_pairs(x.to(device), cutoff, max_dim=1)
    assert len(h1.birth_vertices) == 0
    assert (h0.death_vertices[:, 0] == -1).sum().item() == 1


def test_knn_translation(device):
    x = torch.arange(32, dtype=torch.float32, device=device)[:, None]
    # Thirty second-nearest distances are 1 and two are 2.
    for shift in (0, 1_000_000):
        cloud = x + shift
        cutoff = auto_threshold(cloud, k=2, percentile=95)
        assert cutoff == pytest.approx(1.45, abs=1e-5)
        (h0,) = rips_persistence(cloud, cutoff, max_dim=0)
        assert torch.isposinf(h0[:, 1]).sum().item() == 1


def test_radius_translation(device):
    x = torch.arange(32, dtype=torch.float32, device=device)[:, None]
    for shift in (0, 1_000_000):
        assert enclosing_radius(x + shift) == 16.0


def test_parallel_forest_pairing(device):
    """Compare parallel H0 pairs to sequential Kruskal, including isolated vertices."""
    from flash_ph.boruvka import forest_death_ranks, gpu_boruvka_mst

    generator = torch.Generator().manual_seed(509)
    for n in (0, 1, 2, 7, 13, 32, 97):
        i, j = torch.triu_indices(n, n, offset=1)
        permutation = torch.randperm(len(i), generator=generator)[:n]
        i, j = i[permutation], j[permutation]
        roots = torch.arange(n)
        expected = torch.full((n,), -1, dtype=torch.long)
        for rank, (u, v) in enumerate(zip(i.tolist(), j.tolist())):
            older, younger = sorted((roots[u].item(), roots[v].item()))
            if older != younger:
                expected[younger] = rank
                roots[roots == younger] = older

        i, j = i.int().to(device), j.int().to(device)
        ranks = torch.arange(len(i), dtype=torch.int32, device=device)
        mst, comp = gpu_boruvka_mst(i, j, ranks, n)
        actual = forest_death_ranks(i, j, mst, n)
        assert torch.equal(comp.cpu(), roots)
        assert torch.equal(mst.cpu(), expected[expected >= 0].sort().values)
        assert torch.equal(actual.cpu(), expected)


def test_rolled_path_avoids_sparse_column_reduction(device, monkeypatch):
    pytest.importorskip("triton")
    from flash_ph import gpu_pairs
    from flash_ph.rips import rips_filtration

    def unexpected(*args, **kwargs):
        pytest.fail("H0 pair lookup entered the general sparse reducer")

    monkeypatch.setattr(gpu_pairs, "reduce_pairs", unexpected)
    n = 4096
    x = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    x[-1] = n - 0.5
    graph = rips_filtration(x.roll(1, 0), 1.75)
    (h0,) = gpu_pairs.persistence_pairs(graph, 0)
    # Vertex 0 arrives via the last edge, killing the component born at 1.
    assert h0.death_vertices[:2].tolist() == [[-1, -1], [0, n - 1]]
    assert torch.equal(h0.death_vertices[2:, 1].cpu(), torch.arange(2, n))
