"""Large CPU H2 diagrams split only at articulation points of the final graph."""
from math import comb, inf, sqrt

import numpy as np
import pytest
import torch

from flash_ph import _cpu_blocks as blocks, giotto, rips_persistence


def _squares(k):
    x = torch.tensor([[0., 0.], [1., 0.], [0., 1.]]).repeat(k, 1)
    x += torch.arange(k).repeat_interleave(3)[:, None]
    return 1.25 * torch.cat((x, x.new_tensor([[k, k]])))


def test_giotto_index_boundary():
    assert comb(giotto._H2_VERTICES, 4) <= np.iinfo(np.int64).max
    assert comb(giotto._H2_VERTICES + 1, 4) > np.iinfo(np.int64).max


@pytest.mark.parametrize("k", [40_658, 40_659])
def test_connected_square_chain(k):
    # No leaves or isolated vertices. The larger chain exceeds C(n, 4)'s limit.
    x = _squares(k)
    h0, h1, h2 = rips_persistence(x, 1.5, 2)
    assert len(h0) == len(x) and h0[:, 1].isinf().sum() == 1
    assert len(h1) == k and (h1[:, 0] == 1.25).all() and h1[:, 1].isinf().all()
    assert len(h2) == 0


@pytest.mark.parametrize("cutoff,death", [(1.5, inf), (2., inf), (2.1, 2.)])
def test_attached_octahedron(cutoff, death):
    x = torch.zeros(giotto._H2_VERTICES + 1, 3)
    # Only the first point of the path can meet the octahedron.
    x[:-6, 0] = torch.arange(len(x) - 6) * 1.4 + 2.4
    x[-6:] = torch.cat((torch.eye(3), -torch.eye(3)))
    h0, h1, h2 = rips_persistence(x, cutoff, 2)
    assert h0[:, 1].isinf().sum() == 1 and not len(h1)
    assert torch.equal(h2, torch.tensor([[sqrt(2.), death]]))


def test_whole_blocks_and_bridges():
    # Two triangles share vertex 0. A bridge connects them to the third.
    row = np.array([0, 0, 1, 0, 0, 3, 4, 5, 5, 6])
    col = np.array([1, 2, 2, 3, 4, 4, 5, 6, 7, 7])
    split = list(blocks.batches(row, col, np.arange(len(row)), 8, 6))
    assert sorted(size for *_, size in split) == [3, 6]
    groups = set()
    for i, j, rank, size in split:
        assert (i < j).all() and i.min() >= 0 and j.max() < size
        for v in range(size):
            incident = frozenset(rank[(i == v) | (j == v)])
            assert len(incident) == 2
            groups.add(incident)
    assert groups == {frozenset(set(tri) - {e}) for tri in
                      [(0, 1, 2), (3, 4, 5), (7, 8, 9)] for e in tri}


def test_no_cycles(monkeypatch):
    monkeypatch.setattr(giotto, "_H2_VERTICES", 6)
    x = torch.arange(20, dtype=torch.float32)[:, None]
    h0, h1, h2 = rips_persistence(x, 1.5, 2)
    assert h0[:, 1].isinf().sum() == 1
    assert h1.shape == h2.shape == (0, 2)


def test_oversized_block(monkeypatch):
    monkeypatch.setattr(giotto, "_H2_VERTICES", 4)
    # One simple cycle with no triangles can be read directly.
    x = torch.tensor([[0., 0.], [1., 0.], [2., 0.], [2., 1.],
                      [2., 2.], [1., 2.], [0., 2.], [0., 1.]])
    h0, h1, h2 = rips_persistence(x, 1.1, 2)
    assert torch.equal(h1, torch.tensor([[1., inf]])) and not len(h2)
    with pytest.raises(OverflowError, match="biconnected block"):
        rips_persistence(x, 1.5, 2)


@pytest.mark.parametrize("limit", [6, 7, 12, 13, 18])
def test_packed_diagrams_match_unsplit(monkeypatch, limit):
    # The small graph has three octahedra with overlapping filtration values.
    vertices = torch.cat((torch.eye(3), -torch.eye(3)))
    x = torch.cat([vertices * s + 7 * i for i, s in enumerate([1., .75, 1.25])])
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(25))]
    for cutoff in (1.5, 1.8, 2., 2.1, 2.6):
        expected = rips_persistence(x, cutoff, 2)
        with monkeypatch.context() as patch:
            patch.setattr(giotto, "_H2_VERTICES", limit)
            actual = rips_persistence(x, cutoff, 2)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected))


def test_two_octahedra_sharing_one_vertex(monkeypatch):
    # The two octahedra meet at the origin in orthogonal 3D subspaces.
    vertices = torch.cat((torch.eye(3), -torch.eye(3))) - torch.eye(3)[0]
    x = torch.zeros(11, 6)
    x[:6, :3] = vertices
    x[6:, 3:] = 1.2 * vertices[1:]
    expected = rips_persistence(x, 2.05, 2)
    monkeypatch.setattr(giotto, "_H2_VERTICES", 6)
    h0, h1, h2 = rips_persistence(x, 2.05, 2)
    assert all(torch.equal(a, b) for a, b in zip((h0, h1, h2), expected))
    assert h0[:, 1].isinf().sum() == 1 and not len(h1)
    assert h2[:, 1].tolist() == [2., inf]


def test_oversized_triangle_free_ladder():
    n = (giotto._H2_VERTICES + 1) // 2
    x = torch.cartesian_prod(torch.arange(n).float(), torch.arange(2).float())
    h0, h1, h2 = rips_persistence(x, 1.125, 2)
    assert h0[:, 1].isinf().sum() == 1 and len(h2) == 0
    assert h1.shape == (n - 1, 2) and (h1[:, 0] == 1).all() and h1[:, 1].isinf().all()


def test_weighted_ladder_birth_order(monkeypatch):
    x = torch.cartesian_prod(torch.tensor([0., .91, 1.95, 3., 4.1]), torch.arange(2).float())
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(7))]
    direct = rips_persistence(x, 1.125, 2)
    monkeypatch.setattr(giotto, "_H2_VERTICES", 5)
    split = rips_persistence(x, 1.125, 2)
    assert len(direct[1]) == 4 and len(direct[2]) == 0
    assert all(torch.equal(a, b) for a, b in zip(direct, split))
    with pytest.raises(OverflowError, match="biconnected"):
        rips_persistence(x, 1.6, 2)


def test_large_ladder_and_small_octahedron_share_a_vertex(monkeypatch):
    # The ladder can use Kruskal while giotto-ph handles the octahedron.
    vertices = torch.cat((torch.eye(3), -torch.eye(3))) - torch.eye(3)[0]
    x = torch.zeros(15, 5)
    x[:10, :2] = 1.2 * torch.cartesian_prod(torch.arange(5), torch.arange(2))
    x[10:, 2:] = vertices[1:]
    direct = rips_persistence(x, 1.5, 2)
    monkeypatch.setattr(giotto, "_H2_VERTICES", 6)
    split = rips_persistence(x, 1.5, 2)
    assert len(direct[1]) == 4 and len(direct[2]) == 1
    assert all(torch.equal(a, b) for a, b in zip(direct, split))
