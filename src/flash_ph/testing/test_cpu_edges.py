"""CPU edge enumeration against direct float64 differences."""

import math

import numpy as np
import pytest
import torch

from flash_ph import rips_persistence
from flash_ph.rips import _cpu_edge_enumerate, _scan_order


@pytest.mark.parametrize("n", [23, 256, 731])
def test_upper_triangle_and_edge_budget(n):
    # The largest case crosses a full batch of 2**18 edges.
    gen = torch.Generator().manual_seed(21)
    x = torch.randint(-8, 9, (4, n), generator=gen).float().T
    x[:, 1] *= 3
    x[-1] = x[0]
    i, j = np.triu_indices(n, 1)
    square = np.zeros(len(i))
    for axis in x.double().numpy().T:
        square += (axis[i] - axis[j]) ** 2
    lengths = np.sqrt(square)
    for cutoff in (0.0, 1e-250, 4.0, math.nextafter(4.0, math.inf), math.inf):
        keep = lengths < cutoff
        count = int(keep.sum())
        u, v, d = _cpu_edge_enumerate(x, n, cutoff, max_edges=count)
        np.testing.assert_array_equal(u.numpy(), i[keep])
        np.testing.assert_array_equal(v.numpy(), j[keep])
        np.testing.assert_array_equal(d.numpy(), lengths[keep].astype(np.float32))
        if count:
            with pytest.raises(MemoryError, match="max_simplices"):
                _cpu_edge_enumerate(x, n, cutoff, max_edges=count - 1)


def test_cpu_diagrams_do_not_need_adjacency(monkeypatch):
    from flash_ph import rips

    def unexpected(*args):
        pytest.fail("Unused CPU vertex adjacency was built")

    monkeypatch.setattr(rips, "_build_vertex_csr", unexpected)
    x = torch.cat((torch.eye(3), -torch.eye(3)))
    assert rips_persistence(x, math.inf, 2)[2].tolist() == [[float(np.float32(math.sqrt(2))), 2.0]]


def _perimeter(s):
    """Lattice points of a square's boundary, in order. Each has two at distance 1."""
    t = torch.arange(s, dtype=torch.float32)
    z, h = torch.zeros_like(t), torch.full_like(t, s)
    return torch.cat([torch.stack(side, 1) for side in ((t, z), (h, t), (h - t, h), (z, h - t))])


def _brute_force(x, cutoff):
    i, j = np.triu_indices(len(x), 1)
    square = np.zeros(len(i))
    for axis in x.double().numpy().T:
        square += (axis[i] - axis[j]) ** 2
    lengths = np.sqrt(square)
    keep = lengths < cutoff
    return i[keep], j[keep], lengths[keep].astype(np.float32)


def test_square_perimeter_scans_few_pairs():
    # Both axes put a quarter of the points at each end of the square.
    x = _perimeter(4096)
    _, key, window = _scan_order(x.double().numpy(), 1.125)
    assert (np.diff(key) >= 0).all()
    scanned = np.searchsorted(key, key + window, side="right") - np.arange(1, len(key) + 1)
    assert scanned.sum() < 10 * len(x)
    i, j, d = _cpu_edge_enumerate(x, len(x), 1.125)
    assert len(i) == len(x) and (d == 1).all()
    assert (((j - i) == 1) | ((j - i) == len(x) - 1)).all()


def test_even_clouds_keep_the_widest_axis():
    x = torch.rand(2048, 16, generator=torch.Generator().manual_seed(0)).double().numpy()
    x[:, 5] *= 2
    index, key, window = _scan_order(x, 0.1)
    assert window == 0.1
    np.testing.assert_array_equal(key, np.sort(x[:, 5]))
    np.testing.assert_array_equal(key, x[index, 5])


@pytest.mark.parametrize("scale, offset", [
    (1.0, 0.0), (1.0, 2.0 ** 23), (2.0 ** -140, 0.0), (2.0 ** 119, 0.0),
])
@pytest.mark.parametrize("flip", [False, True])
def test_diagonal_scans_match_brute_force(scale, offset, flip):
    rng = np.random.default_rng(3)
    x = _perimeter(150)
    x = torch.cat((x, x[::7]))[torch.from_numpy(rng.permutation(len(x) + len(x[::7])))]
    x = torch.cat((x, torch.zeros(len(x), 1)), 1)  # a third axis without extent
    if flip:
        x[:, 0] *= -1
    x = x * scale + offset
    _, _, window = _scan_order(x.double().numpy(), 1.125 * scale)
    assert window > 1.125 * scale  # a diagonal
    for step in (1.0, math.sqrt(2.0), 2.0, 5.0):
        for cutoff in (math.nextafter(step, 0.0), step, math.nextafter(step, math.inf)):
            found = _cpu_edge_enumerate(x, len(x), cutoff * scale)
            for a, b in zip(found, _brute_force(x, cutoff * scale)):
                np.testing.assert_array_equal(a.numpy(), b)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_triangles_leave_one_projection(sign):
    # The sides are normal to both axes and to one diagonal.
    t = torch.arange(400, dtype=torch.float32)
    z = torch.zeros_like(t)
    x = torch.cat([torch.stack(side, 1) for side in ((t, z), (z, t), (t, 400 - t))])
    x[:, 1] *= sign
    a, b = x.double().numpy().T
    _, key, _ = _scan_order(x.double().numpy(), 1.125)
    # The projection may have either sign, depending on which axis is wider.
    expected = np.sort(a - sign * b)
    assert np.array_equal(key, expected) or np.array_equal(key, np.sort(-expected))
    for cutoff in (1.0, 1.125, 1.5):
        for u, v in zip(_cpu_edge_enumerate(x, len(x), cutoff), _brute_force(x, cutoff)):
            np.testing.assert_array_equal(u.numpy(), v)


def test_parallel_lines_scan_third_axis():
    m = 1024
    t = torch.arange(m, dtype=torch.float32)
    x = torch.cat([torch.stack((t.new_full(t.shape, a), t.new_full(t.shape, b), t), 1)
                   for a in (0, m + 1) for b in (0, m)])
    _, key, window = _scan_order(x.double().numpy(), 1.125)
    candidates = np.searchsorted(key, key + window, side="right") - np.arange(1, len(x) + 1)
    assert candidates.sum() < 6 * len(x)
    i, j, distance = _cpu_edge_enumerate(x, len(x), 1.125)
    assert len(i) == 4 * (m - 1)
    assert (j == i + 1).all() and (j % m != 0).all() and (distance == 1).all()


@pytest.mark.parametrize("d", [3, 4, 5])
def test_outlier_hides_thin_axis(d):
    # One isolated point accounts for the d-1 largest spans.
    x = torch.zeros(513, d)
    x[:-1, -1] = torch.arange(512)
    x[-1, :-1] = torch.arange(513, 513 + d - 1)
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(5))]
    _, key, _ = _scan_order(x.double().numpy(), 1.125)
    np.testing.assert_array_equal(key, np.sort(x[:, -1].numpy()))
    for cutoff in (1., math.nextafter(1., math.inf)):
        for a, b in zip(_cpu_edge_enumerate(x, len(x), cutoff), _brute_force(x, cutoff)):
            np.testing.assert_array_equal(a.numpy(), b)
