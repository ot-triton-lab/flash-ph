"""Lengths, ties and cutoffs that float32 sums get wrong."""
import math
from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest
import torch

from flash_ph import (
    auto_threshold, enclosing_radius, rips_decomposition, rips_persistence,
    rips_persistence_pairs,
)
from flash_ph.rips import rips_filtration

INF = math.inf
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
BACKENDS = [("cpu", "auto")] + [
    pytest.param("cuda", b, marks=cuda) for b in ("auto", "gpu", "giotto")]
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]
every_backend = pytest.mark.parametrize("device, backend", BACKENDS)
every_device = pytest.mark.parametrize("device", DEVICES)

SQUARE = torch.tensor([[0., 0.], [0., 1.], [1., 1.], [1., 0.]])


def _box(a, b):
    a, b = torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
    return torch.stack((torch.zeros_like(a), a, a + b, b))


def _bars(diagram):
    return [tuple(bar) for bar in diagram.tolist() if bar[0] < bar[1]]


def _round(x):
    return float(np.float32(x))


@every_backend
@pytest.mark.parametrize("points, cutoff, h1", [
    # 64 unit contributions vanish next to 2**24 in float32.
    (_box([4096.] + [0.] * 64, [0.] + [1.] * 64), 4096.00390625, [(4096.0, INF)]),
    # All four sides have length 5 * 11627, one diagonal is shorter.
    (11627 * torch.tensor([[0., 0.], [4., 3.], [3., 4.], [-1., 4.]]), INF, []),
    (_box([0., 0., 2., 59., 847., 4096.], [1., 1., 0., 0., 0., 0.]), INF,
     [(_round(math.sqrt(17498110)), _round(math.sqrt(17498112)))]),
    (SQUARE * 1.5e19, INF, [(_round(1.5e19), _round(1.5e19 * math.sqrt(2)))]),
    (SQUARE * 2.0 ** -80, INF, [(2.0 ** -80, _round(2.0 ** -80 * math.sqrt(2)))]),
    (SQUARE, 1.00000001, [(1.0, INF)]),
    (SQUARE, 1.0, []),
    (SQUARE, math.sqrt(2), [(1.0, INF)]),
    # The diagonal is exactly 11821.
    (_box([4379., 0.], [0., 10980.]), 11821., [(10980.0, INF)]),
    (_box([10980., 0.], [0., 4379.]), 11821., [(10980.0, INF)]),
])
def test_rectangles(device, backend, points, cutoff, h1):
    for x in (points, points.flip(1)):
        diagram = rips_persistence(x.to(device), cutoff, backend=backend)[1]
        assert _bars(diagram) == h1


@every_backend
def test_close_square_roots(device, backend):
    w, h = 1.0003403425216675, 0.0004
    x = torch.tensor([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0],
                      [w / 2, h / 2, .65], [w / 2, h / 2, -.65]])
    assert len(_bars(rips_persistence(x[:4].to(device), 1.1, backend=backend)[1])) == 1
    h2 = rips_persistence(x.to(device), 1.1, max_dim=2, backend=backend)[2]
    assert len(_bars(h2)) == 1


@every_device
def test_pairs_and_matrix_values(device):
    x = (11627 * torch.tensor([[0., 0.], [4., 3.], [3., 4.], [-1., 4.]])).to(device)
    values = {}
    d = rips_decomposition(x, INF)
    values.update(zip(d.simplices, d.filtration.tolist()))
    pairs = rips_persistence_pairs(x, INF)[1]
    assert len(pairs.birth_vertices)
    for birth, death in pairs.as_dict().items():
        assert values[birth] == values[death]


@every_device
@pytest.mark.parametrize("seed", range(6))
def test_lengths_against_rationals(device, seed):
    rng = np.random.default_rng(seed)
    d = int(rng.integers(1, 6))
    x = rng.integers(-4000, 4000, (40, d)).astype(np.float32)
    if seed % 2:
        x = np.float32(x * 10.0 ** rng.integers(-15, 15, d))
    exact = [[Fraction(float(v)) for v in row] for row in x]
    squared = {(i, j): sum((a - b) ** 2 for a, b in zip(exact[i], exact[j]))
               for j in range(40) for i in range(j)}
    lengths = sorted(math.sqrt(s) for s in squared.values())
    points = torch.from_numpy(x).to(device)
    for cutoff in (INF, lengths[300] * (1 + 1e-12), lengths[300] * (1 - 1e-12)):
        limit = None if cutoff == INF else Fraction(cutoff) ** 2
        expected = {k: _round(math.sqrt(s)) for k, s in squared.items()
                    if limit is None or s < limit}
        f = rips_filtration(points, cutoff)
        edges = zip(f.edge_i.tolist(), f.edge_j.tolist())
        assert dict(zip(edges, f.edge_dist.tolist())) == expected
        assert f.edge_dist.diff().ge(0).all()


@every_backend
def test_coordinate_order(device, backend):
    x = torch.randint(-3000, 3000, (40, 3), generator=torch.Generator().manual_seed(3))
    x = (x * 7).float().to(device)
    expected = rips_persistence(x, 20000., backend=backend)
    for order in permutations(range(3)):
        for a, b in zip(expected, rips_persistence(x[:, order], 20000., backend=backend)):
            assert _bars(a) == _bars(b)


@every_device
@pytest.mark.parametrize("cutoff", [
    np.int16(256), np.int32(65536), np.float16(256), np.float32(256), np.float64(256),
])
def test_numpy_cutoffs(device, cutoff):
    x = torch.tensor([[0.], [1.], [300.]], device=device)
    assert torch.equal(rips_persistence(x, cutoff)[0], rips_persistence(x, float(cutoff))[0])


@every_device
def test_unrepresentable_lengths(device):
    x = torch.tensor([[-3e38], [3e38], [2.9e38]], device=device)
    with pytest.raises(OverflowError, match="float32"):
        rips_persistence(x, INF)
    assert len(rips_persistence(x, 1e38)[0]) == 3


@every_device
@pytest.mark.parametrize("scale", [2.0 ** 65, 2.0 ** -80])
def test_threshold_helpers_at_extreme_scales(device, scale):
    x = torch.tensor([[0.], [1.], [3.]], device=device) * scale
    assert enclosing_radius(x) == 2 * scale
    assert auto_threshold(x, k=1, percentile=100) == 2 * scale


@cuda
def test_cech_h0_does_not_depend_on_max_dim():
    from flash_ph import cech_persistence

    for x, r in ((SQUARE * 1.5e19, INF), (SQUARE * 2.0 ** -80, INF), (SQUARE, 0.500000004)):
        x = x.cuda()
        assert torch.equal(cech_persistence(x, r, max_dim=0)[0], cech_persistence(x, r)[0])
