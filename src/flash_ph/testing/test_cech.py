"""Exactness of Čech H0 and H1 against a direct boundary reduction."""
from itertools import combinations
import math

import numpy as np
import pytest
import torch

import flash_ph.cech as cech
from flash_ph import cech_persistence, rips_persistence


def _ball(x, simplex):
    """Radius of the minimum enclosing ball of at most three points."""
    if len(simplex) == 1:
        return 0.0
    sides = sorted(float(((x[a] - x[b]) ** 2).sum()) for a, b in combinations(simplex, 2))
    if len(sides) == 1 or sides[0] + sides[1] <= sides[2]:
        return math.sqrt(sides[-1]) / 2
    a, b, c = map(math.sqrt, sides)
    area = math.sqrt((a + b + c) * (b + c - a) * (a + c - b) * (a + b - c)) / 4
    return max(c / 2, a * b * c / (4 * area))


def _reference(x, cutoff=math.inf):
    """Reduce the whole 2-skeleton."""
    x = np.asarray(x, np.float64)
    simplices = [(_ball(x, s), k, s) for k in (1, 2, 3) for s in combinations(range(len(x)), k)]
    simplices = sorted(s for s in simplices if s[0] < cutoff or s[1] == 1)
    index = {s: i for i, (_, _, s) in enumerate(simplices)}
    pivots, bars, paired = {}, [[], []], set()
    for c, (value, size, s) in enumerate(simplices):
        column = {index[f] for f in combinations(s, size - 1)} if size > 1 else set()
        while column and max(column) in pivots:
            column ^= pivots[max(column)]
        if column:
            low = max(column)
            pivots[low] = column
            paired |= {low, c}
            bars[size - 2].append((simplices[low][0], value))
    for c, (value, size, _) in enumerate(simplices):
        if size < 3 and c not in paired:
            bars[size - 1].append((value, math.inf))
    return [np.array(sorted(b), np.float64).reshape(-1, 2) for b in bars]


def _check(got, expected):
    long = [b[b[:, 1] > b[:, 0] * (1 + 1e-5) + 1e-7 * (d == 1)] if d else b
            for d, b in enumerate(expected)]
    got = [g.cpu().double().numpy() for g in got]
    got[1] = got[1][got[1][:, 1] > got[1][:, 0] * (1 + 1e-5) + 1e-7]
    for a, b in zip(got, long):
        assert a.shape == b.shape
        # Sort after rounding, since births can be tied up to float32.
        a, b = (v[np.lexsort(np.round(v, 5).T[::-1])] for v in (a, b))
        np.testing.assert_allclose(a, b, rtol=2e-6, atol=1e-7)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("kind", ["uniform", "grid", "sphere", "clusters", "repeated"])
@pytest.mark.parametrize("cutoff", [math.inf, 0.45])
def test_matches_direct_reduction(kind, cutoff):
    for seed in range(5):
        rng = np.random.default_rng(seed)
        n, d = int(rng.integers(3, 22)), int(rng.integers(1, 5))
        x = rng.random((n, d))
        if kind == "grid":
            x = np.unique(rng.integers(0, 4, (n, d)), axis=0) / 4
        elif kind == "sphere":
            x = rng.normal(size=(n, d))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        elif kind == "clusters":
            x = rng.random((3, d))[rng.integers(0, 3, n)] + 1e-3 * x
        elif kind == "repeated":
            x = np.concatenate((x, x[:n // 2]))
        x = x.astype(np.float32)
        _check(cech_persistence(torch.from_numpy(x).cuda(), cutoff), _reference(x, cutoff))


@cuda
def test_square_and_triangle():
    square = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)
    h0, h1 = cech_persistence(square)
    assert h0.tolist() == [[0, 0.5]] * 3 + [[0, math.inf]]
    torch.testing.assert_close(h1.cpu(), torch.tensor([[0.5, math.sqrt(0.5)]]))
    # Rips fills an equilateral triangle at once, Čech at its circumradius.
    triangle = np.array([[0, 0], [1, 0], [0.5, math.sqrt(0.75)]], np.float32)
    torch.testing.assert_close(
        cech_persistence(triangle)[1].cpu(), torch.tensor([[0.5, 1 / math.sqrt(3)]]))


@cuda
def test_scale_and_cutoff():
    x = torch.rand(300, 3, generator=torch.Generator().manual_seed(1)).cuda()
    full = cech_persistence(x)
    for power in (-30, 30):
        for a, b in zip(full, cech_persistence(x * 2.0 ** power)):
            assert torch.equal(a * 2.0 ** power, b)
    r = 0.09
    h0, h1 = cech_persistence(x, r)
    expected = full[1][full[1][:, 0] < r]
    expected = torch.where(expected < r, expected, torch.inf)
    assert torch.equal(h1, cech._sort_diagram(expected))
    torch.testing.assert_close(h0, rips_persistence(x, 2 * r, max_dim=0)[0] / 2)
    assert torch.equal(cech_persistence(x, r, max_dim=0)[0].isinf(), h0.isinf())


@cuda
@pytest.mark.parametrize("distance", [1e5, 5.6e6, 1e7, 1e10, 1e15, 1e22])
def test_far_outlier(distance):
    """The scale of the whole input must not affect the tests on a small cluster."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        d = 2 + seed % 2
        x = np.concatenate((rng.random((9, d)), np.full((1, d), distance))).astype(np.float32)
        _check(cech_persistence(x), _reference(x))


@cuda
def test_redundant_triangles_are_harmless(monkeypatch):
    """Extra triangles cost time but do not change the diagram."""
    from flash_ph.kernels import cech as kernels

    x = torch.rand(60, 3, generator=torch.Generator().manual_seed(2)).cuda()
    expected = cech_persistence(x)
    monkeypatch.setattr(
        kernels, "needed_triangles", lambda D, p, q, r: torch.ones_like(p, dtype=torch.bool))
    for a, b in zip(expected, cech_persistence(x)):
        assert torch.equal(a, b)


@cuda
def test_tiny_inputs():
    for n in (0, 1, 2):
        h0, h1 = cech_persistence(np.arange(2 * n, dtype=np.float32).reshape(n, 2))
        assert h0.shape == (n, 2) and h1.shape == (0, 2)
    h0, h1 = cech_persistence(np.zeros((5, 2), np.float32))
    assert h0[:, 1].tolist() == [0] * 4 + [math.inf] and not len(h1)
    h0, h1 = cech_persistence(np.random.rand(5, 2), 0)
    assert h0[:, 1].isinf().all() and not len(h1)


def test_rejects_invalid_arguments():
    x = torch.rand(4, 2)
    for kwargs in ({"max_radius": -1}, {"max_radius": math.nan}, {"max_dim": 2}):
        with pytest.raises(ValueError):
            cech_persistence(x, **kwargs)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        cech_persistence(x)
