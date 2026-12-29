"""Conservative INT8 screening and the two consumers of the resulting pairs."""
import math

import pytest
import torch

pytest.importorskip("triton")

from flash_ph import cech_persistence, edges, rips_persistence
from flash_ph.rips import rips_filtration
from flash_ph.testing.reference import bars


@pytest.fixture
def cuda():
    if (not torch.cuda.is_available() or torch.version.cuda is None
            or torch.cuda.get_device_capability()[0] < 8):
        pytest.skip("requires an NVIDIA GPU with compute capability 8.0 or higher")


@pytest.fixture
def tensor_core(cuda, monkeypatch):
    monkeypatch.setattr(edges, "_TENSOR_POINTS", 1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_row_bounds(device):
    """Check all inverse scales and cached bounds independently of the dot product."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    powers = torch.arange(-32, 17, device=device)
    x = torch.rand(len(powers), 513, generator=torch.Generator().manual_seed(7)).to(device)
    x[:, 0] = 1
    x *= torch.exp2(powers.float() + 6)[:, None]
    x[0] = 0
    for radius in (2.0 ** -16, 1., 2.0 ** 16):
        q, bias, inv = edges._quantize(x, radius)
        assert torch.equal(inv, torch.exp2(-powers.float()))
        y = q.double() / inv[:, None]
        error = (x.double() - y).norm(dim=1)
        expected = (y.square().sum(1) - 2 * (radius / 2 + error).square()) * inv
        assert bias.isfinite().all() and (bias <= expected).all()


def test_tensor_dispatch(cuda, monkeypatch):
    """A spatially sorted cloud, with exactly one edge per pair of duplicates."""
    x = torch.randn(4097, 257, generator=torch.Generator().manual_seed(8))
    x = x.repeat_interleave(2, dim=0)[:-1].cuda()
    monkeypatch.setattr(edges, "_float_tiles", lambda *a: pytest.fail("unexpected fallback"))
    i, j, distance = rips_filtration(x, .01)[:3]
    assert torch.equal(i, torch.arange(0, 8192, 2, device="cuda"))
    assert torch.equal(j, i + 1) and (distance == 0).all()


@pytest.mark.parametrize("n,d", [(143, 257), (256, 960), (37, 16_384)])
def test_tensor_filtration(tensor_core, n, d):
    """Exercise both tails of the dot product, signed inputs and varying row scales."""
    x = torch.randn(n, d, generator=torch.Generator().manual_seed(d))
    x[0] = 0
    x[1::3] /= 4
    x[2] = x[3]
    x[4] *= 64
    points = x.cuda()
    radius = math.sqrt(d) * .95
    pairs = edges._tensor_pairs(points, radius)
    assert pairs is not None and 0 < len(pairs[0]) < n * (n - 1) // 2
    actual = rips_filtration(points, radius)
    expected = rips_filtration(x, radius)
    for a, b in zip(actual[:-1], expected[:-1]):
        torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)


def test_shared_offsets(cuda, monkeypatch):
    """A few thousand edges, but a dominant constant axis used to fill the buffer."""
    x = torch.randn(8192, 960, generator=torch.Generator().manual_seed(0)).cuda()
    x[:, 0] = 100
    x[:, 1] -= 100
    with monkeypatch.context() as control:
        control.setattr(edges, "_TENSOR_POINTS", len(x) + 1)
        expected = rips_filtration(x, 40.)
    monkeypatch.setattr(edges, "_float_tiles", lambda *a: pytest.fail("unexpected fallback"))
    actual = rips_filtration(x, 40.)
    assert 0 < len(actual.edge_i) < len(x)
    for a, b in zip(actual[:-1], expected[:-1]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_near_quantization_boundary(tensor_core):
    # The first two points straddle a rounding midpoint. Keep a third point
    # at zero so centering cannot make their difference exactly representable.
    x = torch.zeros(3, 256, device="cuda")
    r = 2.0 ** -12
    x[:2, 0] = 1 + 2.0 ** -7
    x[1, 0] += r
    q, _, inv = edges._quantize(x, r)
    assert (q[:2, 0].float() / inv[:2]).diff().abs() > r
    assert len(edges._tensor_pairs(x, r)[0]) == 1
    assert len(edges.edge_list(x, r, max_edges=0)[0]) == 0
    above = math.nextafter(r, math.inf)
    assert edges.edge_list(x, above)[2].item() == r
    with pytest.raises(MemoryError, match="max_simplices"):
        edges.edge_list(x, above, max_edges=0)
    with pytest.raises(MemoryError, match="max_simplices"):
        edges.near_tiles(x, edges.squared(above), max_edges=0)


def test_tensor_tiles(tensor_core, monkeypatch):
    """Counts, signed high bits and ordering survive multiple launches."""
    monkeypatch.setattr(edges, "_MAX_TILES", 1)
    x = torch.arange(259., device="cuda")[:, None].expand(-1, 256).contiguous()
    tiles, marked, unsure = edges.near_tiles(x, (16 * 35.) ** 2)
    i, j = edges.tile_pairs(tiles)
    key = (i * len(x) + j).sort().values
    a, b = torch.triu_indices(len(x), len(x), 1, device="cuda")
    assert torch.equal(key, (a * len(x) + b)[b - a < 35])
    assert marked == len(i) and unsure == 0
    bits = tiles.bits[:, :, None] >> torch.arange(32, device="cuda") & 1
    assert torch.equal(tiles.counts[:, :32], bits.sum(1))
    assert torch.equal(tiles.counts[:, 32:], bits.sum(2))
    assert torch.equal(tiles.size, bits.sum((1, 2)))
    tile_key = tiles.i * len(x) + tiles.j
    assert (tile_key.diff() > 0).all()
    empty, marked, unsure = edges.near_tiles(x, 1.)
    assert len(empty.i) == marked == unsure == 0


def test_fallback(tensor_core, monkeypatch):
    x = torch.zeros(135, 256, device="cuda")
    assert edges._tensor_pairs(x, math.inf) is None
    assert edges._tensor_pairs(x, 2.0 ** -17) is None
    assert edges._tensor_pairs(x + 2.0 ** 23, 1.) is None
    assert edges._tensor_pairs(x[:, :255], 1.) is None
    monkeypatch.setattr(edges, "_MAX_UNCLEAR", 4)
    assert edges._tensor_pairs(x, 1.) is None
    count = len(x) * (len(x) - 1) // 2
    assert len(edges.edge_list(x, 1.)[0]) == count
    assert edges.near_tiles(x, 1.)[1:] == (count, 0)


def test_late_overflow(tensor_core, monkeypatch):
    """Keep an edge from the first launch when a later launch forces a restart."""
    monkeypatch.setattr(edges, "_MAX_UNCLEAR", 4)
    monkeypatch.setattr(edges, "_MAX_TILES", 1)
    # An outer tile covers 32 blocks of 128 points. Only the last block is dense.
    x = torch.randn(4096 + 128, 256, generator=torch.Generator().manual_seed(1)).cuda()
    x[0] = x[1]
    x[4096:] = 100
    assert len(edges._tensor_pairs(x[:4096], .01)[0]) == 1
    assert edges._tensor_pairs(x, .01) is None
    tiles, count, _ = edges.near_tiles(x, .01**2)
    i, j = edges.tile_pairs(tiles)
    assert count == 1 + 128 * 127 // 2
    assert ((i == 0) & (j == 1)).sum() == 1


@pytest.mark.parametrize("method", [rips_persistence, cech_persistence])
def test_tensor_diagrams(tensor_core, method, monkeypatch):
    x = torch.randn(21, 257, generator=torch.Generator().manual_seed(17)).cuda()
    r = 22.5 if method is rips_persistence else 11.25
    actual = bars(method(x, r, 2))
    monkeypatch.setattr(edges, "_TENSOR_POINTS", len(x) + 1)
    assert actual == bars(method(x, r, 2))


def test_separated_octahedra(cuda, monkeypatch):
    """Each octahedron contributes one H2 bar in both filtrations."""
    # The centres differ in at least five binary coordinates, so every pair
    # across groups is farther apart than the antipodes of a single group.
    groups = 1366
    bit = torch.arange(64) % 11
    centres = ((torch.arange(groups)[:, None] >> bit) & 1).float()
    axes = torch.eye(3).repeat_interleave(64, 1) / 8
    vertices = torch.cat((axes, -axes)).repeat(groups, 1)
    x = torch.cat((centres.repeat_interleave(6, 0), vertices), dim=1).cuda()
    assert x.shape == (8196, 256)
    for method, cutoff, birth in [(rips_persistence, 1.8, math.sqrt(2)),
                                  (cech_persistence, .9, math.sqrt(2 / 3))]:
        with monkeypatch.context() as patch:
            patch.setattr(edges, "_float_tiles", lambda *a: pytest.fail("unexpected fallback"))
            actual = method(x, cutoff, 2)
        h2 = actual[2]
        assert len(h2) == groups and (h2[:, 0] == birth).all() and h2[:, 1].isinf().all()
        with monkeypatch.context() as patch:
            patch.setattr(edges, "_TENSOR_POINTS", len(x) + 1)
            assert bars(actual) == bars(method(x, cutoff, 2))
