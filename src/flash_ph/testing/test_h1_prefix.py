"""Automatic H1 from a prefix of the filtration."""
import math

import pytest
import torch

from flash_ph import persistence, rips_persistence
from flash_ph.rips import RipsFiltration, rips_filtration

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cloud(kind, n, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "ties":
        return torch.randint(0, 4, (n, 3), generator=g).float()
    if kind == "circle":
        t = torch.linspace(0, 2 * math.pi, n + 1)[:n]
        return torch.stack((t.cos(), t.sin()), 1) + 0.02 * torch.randn(n, 2, generator=g)
    return torch.randn(n, 3, generator=g)


@cuda
@pytest.mark.parametrize("kind", ["normal", "ties", "circle"])
@pytest.mark.parametrize("cutoff", [1.2, 100.0])
def test_last_edge_and_prefix_graph(kind, cutoff):
    x = _cloud(kind, 70, 0).cuda()
    f = rips_filtration(x, cutoff)
    E = len(f.edge_i)
    rank = torch.full((70, 70), E, device="cuda")
    ranks = torch.arange(E, device="cuda")
    rank[f.edge_i, f.edge_j] = rank[f.edge_j, f.edge_i] = ranks
    closes = (torch.maximum(rank[f.edge_i], rank[f.edge_j]) < ranks[:, None]).any(1)
    open_edges = ranks[~closes].tolist()
    for begin, end in ((0, E), (E // 3, E), (0, E // 2)):
        expected = max((e for e in open_edges if begin <= e < end), default=-1)
        assert persistence._last_edge_without_triangle(f, begin, end) == expected

    size = E // 2
    prefix = persistence._filtration_prefix(f, size)
    assert len(prefix.edge_i) == size
    for v in range(70):
        row = slice(int(prefix.vert_adj_ptr[v]), int(prefix.vert_adj_ptr[v + 1]))
        neighbours = (rank[v] < size).nonzero().flatten()
        assert torch.equal(prefix.vert_adj_idx[row].long(), neighbours)
        assert torch.equal(prefix.vert_adj_rank[row].long(), rank[v, neighbours])
        assert torch.equal(prefix.vert_adj_dist_sq[row],
                           f.edge_dist_sq[rank[v, neighbours]])


@cuda
@pytest.mark.parametrize("kind, cutoff, prefixes", [
    ("normal", 100.0, 1), ("ties", 100.0, 1), ("circle", 100.0, 3),
    # The loop is still alive at the cutoff, so the full graph is needed.
    ("circle", 1.0, 3),
])
def test_prefix_diagrams_match_the_full_graph(monkeypatch, kind, cutoff, prefixes):
    x = _cloud(kind, 150, 1).cuda()
    expected = rips_persistence(x, cutoff, backend="giotto")[1]
    used = []
    take = persistence._filtration_prefix
    monkeypatch.setattr(persistence, "_filtration_prefix",
                        lambda f, size: used.append(size) or take(f, size))
    actual = rips_persistence(x, cutoff)[1]
    assert 1 <= len(used) <= prefixes
    assert torch.equal(actual[actual[:, 1] > actual[:, 0]],
                       expected[expected[:, 1] > expected[:, 0]])
    assert actual[:, 1].isinf().any() == (kind == "circle" and cutoff == 1.0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_isolated_vertices_are_not_passed_to_giotto(monkeypatch, device):
    import gph

    square = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    far = torch.arange(1, 41)[:, None] * torch.tensor([[10., 10.]])
    x = torch.cat((far[:20], square, far[20:])).to(device)
    sizes = []
    reduce = gph.ripser_parallel
    monkeypatch.setattr(gph, "ripser_parallel",
                        lambda dm, **k: sizes.append(dm.shape[0]) or reduce(dm, **k))
    h0, h1, h2 = rips_persistence(x, 1.2, max_dim=2)
    assert sizes == [4]
    assert h1.tolist() == [[1.0, math.inf]] and len(h2) == 0
    assert len(h0) == 44


def test_triangle_order_beyond_the_int64_colex_range():
    from flash_ph.reduce_h1_gpu import _ranked_triangles

    # Two triangles share their last edge (0, 1). Vertex 2 comes first.
    far, n = 2_097_154, 2_097_155
    edges = torch.tensor([[0, 2], [1, 2], [0, far], [1, far], [0, 1]], dtype=torch.int32)
    ranks = torch.arange(5, dtype=torch.int32)
    source = torch.cat((edges[:, 0], edges[:, 1])).long()
    target = torch.cat((edges[:, 1], edges[:, 0]))
    order = (source * n + target).argsort()
    ptr = torch.cat((torch.zeros(1, dtype=torch.long), source.bincount(minlength=n).cumsum(0)))
    values = torch.ones(5)
    f = RipsFiltration(edges[:, 0], edges[:, 1], values, ptr.int(), target[order],
                       ranks.repeat(2)[order], values.repeat(2)[order], n)
    (_, _, third), _, order = _ranked_triangles(f)
    assert third[order].tolist() == [2, far]
