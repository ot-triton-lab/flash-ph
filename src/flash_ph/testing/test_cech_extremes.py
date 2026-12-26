"""Čech persistence for extreme scales, repeated points and lowered precision."""
from fractions import Fraction
from itertools import combinations
import math

import numpy as np
import pytest
import torch

import flash_ph.cech as cech
import flash_ph.cech_stream as stream
from flash_ph import cech_persistence

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

INF = math.inf
SQUARE = [(0, 0), (1, 0), (0, 1), (1, 1)]
TRIANGLE = [(0, 0), (10, 0), (5, 6)]


def _exact(x, r=INF):
    """Finite and infinite bars from a rational reduction of the 2-skeleton."""
    x = [[Fraction(float(v)) for v in p] for p in np.asarray(x, np.float32)]
    n = len(x)
    square = {e: sum((a - b) ** 2 for a, b in zip(x[e[0]], x[e[1]]))
              for e in combinations(range(n), 2)}
    simplices = [(v, 1, e) for e, v in square.items()]
    for t in combinations(range(n), 3):
        a, b, c = sorted(square[e] for e in combinations(t, 2))
        area = 2 * (a * b + b * c + a * c) - a * a - b * b - c * c
        simplices.append((c if a + b <= c else 4 * a * b * c / area, 2, t))
    if r != INF:
        simplices = [s for s in simplices if s[0] < 4 * Fraction(r) ** 2]
    simplices = [(Fraction(0), 0, (v,)) for v in range(n)] + sorted(simplices)
    index = {s: k for k, (_, _, s) in enumerate(simplices)}
    pivots, bars, open_ = {}, ([], []), {}
    radius = lambda v: float(np.float32(math.sqrt(v) / 2))
    for k, (value, dim, s) in enumerate(simplices):
        column = {index[f] for f in combinations(s, dim)} if dim else set()
        while column and max(column) in pivots:
            column ^= pivots[max(column)]
        if column:
            pivots[max(column)] = column
            birth, d = open_.pop(max(column))
            bars[d].append((birth, radius(value)))
        elif dim < 2:
            open_[k] = radius(value), dim
    for birth, d in open_.values():
        bars[d].append((birth, INF))
    return sorted(bars[0]), sorted(b for b in bars[1] if b[0] < b[1])


def _bars(diagrams):
    return tuple(sorted(map(tuple, d.tolist())) for d in diagrams)


def _far(count, step):
    return [(k * step, 0) for k in range(60, 60 + count)]


@pytest.mark.parametrize("points, r, small", [
    # The squared cutoff underflows at the scale of the cloud.
    (SQUARE + _far(2000, 2.0 ** 108), 0.6, 4),
    # The sides of a triangle underflow, so that it looked obtuse.
    (TRIANGLE + _far(2000, 2.0 ** 95), 2.0 ** 30, 3),
    # A point outside the ball of an edge was taken for an inner point.
    (TRIANGLE + [(9, 0)] + _far(2000, 2.0 ** 95), 2.0 ** 30, 4),
    # Two scans chose different points for the same edge.
    ([(0, 0), (14, 0), (7, 0), (5, 7), (7, 9)] + _far(1995, 2.0 ** 41) + [(2.0 ** 107, 0)],
     2.0 ** 30, 5),
])
def test_small_cluster_in_a_huge_cloud(points, r, small):
    x = np.array(points, np.float32)
    h0, h1 = _bars(cech_persistence(x, r))
    expected = _exact(x[:small], r)
    # The other points are farther apart than the radius.
    assert h0 == sorted(expected[0] + [(0.0, INF)] * (len(x) - small))
    assert h1 == expected[1]


@pytest.mark.parametrize("path", ["dense", "stream"])
@pytest.mark.parametrize("points", [
    TRIANGLE + [(23 / 16 * 2.0 ** 107, 0)],
    TRIANGLE + [(9, 0), (2.0 ** 107, 0)],
    SQUARE + [(2.0 ** 60, 0), (2.0 ** 60, 2.0 ** 59), (2.0 ** 120, 0)],
])
def test_unbounded_scales(monkeypatch, path, points):
    if path == "stream":
        monkeypatch.setattr(cech, "_DENSE_POINTS", 1)
    assert _bars(cech_persistence(np.array(points, np.float32))) == _exact(points)


@pytest.mark.parametrize("path", ["dense", "stream"])
def test_random_scales(monkeypatch, path):
    if path == "stream":
        monkeypatch.setattr(cech, "_DENSE_POINTS", 1)
        monkeypatch.setattr(cech, "_DENSE_POINTS_WITH_RADIUS", 1)
        monkeypatch.setattr(stream, "_MAX_OPEN", 1)
    rng = np.random.default_rng(0)
    for trial in range(40):
        d = int(rng.integers(1, 4))
        scales = 10.0 ** rng.uniform(-37, 37, 3)
        x = np.concatenate([
            s * (rng.integers(-3, 4, (5, d)) if trial % 2 else rng.normal(size=(5, d)))
            for s in scales]).astype(np.float32)
        r = INF if trial % 4 < 2 else float(rng.choice(scales))
        assert _bars(cech_persistence(x, r)) == _exact(x, r), (trial, scales, r)


@pytest.mark.parametrize("n", [2, 2001, 6000])
def test_zero_radius_has_no_edges(n):
    h0, h1 = cech_persistence(np.zeros((n, 1), np.float32), 0.0)
    assert h0.shape == (n, 2) and h0[:, 1].isinf().all() and not len(h1)


@pytest.mark.parametrize("copies, r", [(700, INF), (700, 0.6), (250_000, INF)])
def test_many_copies_of_few_points(copies, r):
    x = torch.tensor(SQUARE, dtype=torch.float32).repeat(copies, 1).cuda()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    h0, h1 = cech_persistence(x, r)
    assert torch.cuda.max_memory_allocated() - before < 5e8
    assert (h0[:, 1] == 0).sum() == 4 * copies - 4
    assert sorted(h0[-4:, 1].tolist()) == [0.5, 0.5, 0.5, INF]
    expected = float(np.float32(math.sqrt(0.5))) if r == INF else INF
    assert h1.tolist() == [[0.5, expected]]


def test_constant_coordinates_do_not_spoil_the_scale(monkeypatch):
    monkeypatch.setattr(cech, "_DENSE_POINTS", 1)
    x = torch.rand(300, 2, generator=torch.Generator().manual_seed(8)).cuda()
    padded = torch.cat((torch.full((300, 1), 1e30).cuda(), x * 2.0 ** -40), 1)
    for a, b in zip(cech_persistence(x), cech_persistence(padded)):
        assert torch.equal(a * 2.0 ** -40, b)


def test_too_many_points_for_the_matrix(monkeypatch):
    monkeypatch.setattr(stream, "_MAX_DENSE", 2000)
    x = np.array(SQUARE + _far(2000, 2.0 ** 108), np.float32)
    with pytest.raises(OverflowError, match="radius is too small"):
        cech_persistence(x, 0.6)
    with pytest.raises(OverflowError, match="too close"):
        cech_persistence(np.array(TRIANGLE + _far(2000, 2.0 ** 95), np.float32), 2.0 ** 90)


def test_lowered_precision_of_the_caller():
    x = torch.arange(2500, dtype=torch.float32)[:, None].cuda()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        with torch.autocast("cuda", dtype=torch.float16):
            h0, h1 = cech_persistence(x + 8192, 0.75)
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(precision)
    assert h0[:, 1].tolist() == [0.5] * 2499 + [INF] and not len(h1)


def test_capacity_is_checked():
    cech._check_capacity(2 ** 31 - 1, 2 ** 31 - 1)
    for sizes in ((2 ** 31,), (1, 2 ** 31)):
        with pytest.raises(OverflowError, match="too large"):
            cech._check_capacity(*sizes)
