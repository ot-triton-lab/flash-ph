"""Large and sparse vertex indices in H1."""
import math

import pytest
import torch

from flash_ph import rips_persistence
from flash_ph.rips import RipsFiltration

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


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
    h0, h1, h2 = rips_persistence(x, 1.2, max_dim=2, backend="giotto")
    assert sizes == [4]
    assert h1.tolist() == [[1.0, math.inf]] and len(h2) == 0
    assert len(h0) == 44


def test_triangle_order_beyond_the_int64_colex_range():
    from flash_ph.cpu_h1_pairs import _ranked_triangles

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
                       ranks.repeat(2)[order], n)
    (_, _, third), _, order = _ranked_triangles(f)
    assert third[order].tolist() == [2, far]
