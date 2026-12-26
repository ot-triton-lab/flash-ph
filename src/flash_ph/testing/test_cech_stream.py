"""The matrix-free Čech search against the dense one."""
import math

import numpy as np
import pytest
import torch

import flash_ph.cech as cech
import flash_ph.cech_stream as stream
from flash_ph import cech_persistence

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def both(monkeypatch):
    """Diagrams of the dense and the streaming path for one input."""
    monkeypatch.setattr(stream, "_MAX_DENSE", 0)

    def run(x, r=math.inf):
        results = []
        for limit in (10 ** 9, 1):
            monkeypatch.setattr(cech, "_DENSE_POINTS", limit)
            monkeypatch.setattr(cech, "_DENSE_POINTS_WITH_RADIUS", limit)
            results.append(cech_persistence(x, r))
        return results
    return run


def _cloud(kind, seed):
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(3, 400)), int(rng.integers(1, 12))
    x = rng.normal(size=(n, d))
    if kind == "grid":
        x = rng.integers(-2, 3, (n, d)).astype(float)
    elif kind == "sphere":
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    elif kind == "scales":
        x *= np.where(rng.random((n, 1)) < 0.5, 1, 10.0 ** -rng.integers(1, 8))
    elif kind == "torus":
        a = rng.random((n, 2)) * 2 * np.pi
        x = np.concatenate((np.cos(a), np.sin(a)), 1) @ rng.normal(size=(4, d))
    elif kind == "near-grid":
        x = rng.integers(-3, 4, (n, d)) + 1e-5 * x
    x = (x * 10.0 ** rng.integers(-9, 9)).astype(np.float32)
    lengths = torch.pdist(torch.from_numpy(x).double()).numpy()
    r = [math.inf, np.quantile(lengths, 0.05) / 2, np.quantile(lengths, 0.5) / 2][seed % 3]
    return torch.from_numpy(x).cuda(), float(r)


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("kind", ["normal", "grid", "sphere", "scales", "torus", "near-grid"])
def test_matches_dense(both, monkeypatch, kind, small):
    if small:
        # Most pairs then leave the neighbour table and use spatial blocks.
        for name, size in (("_TABLE", 64), ("_NEAR", 8), ("_SAMPLE", 64)):
            monkeypatch.setattr(stream, name, size)
    for seed in range(9):
        dense, streamed = both(*_cloud(kind, seed))
        for a, b in zip(dense, streamed):
            assert torch.equal(a, b)


@pytest.mark.parametrize("budget", [1 << 12, 1 << 26])
@pytest.mark.parametrize("r", [0.12, 0.3, math.inf])
def test_larger_cloud(both, monkeypatch, r, budget):
    monkeypatch.setattr(stream, "_BUDGET", budget)
    x = torch.randn(2500, 3, generator=torch.Generator().manual_seed(4))
    x = (x / x.norm(dim=1, keepdim=True)).cuda()
    for a, b in zip(*both(x, r)):
        assert torch.equal(a, b)


def test_dispatch_by_size(monkeypatch):
    calls = []
    run = stream.stream_diagrams
    monkeypatch.setattr(stream, "stream_diagrams", lambda x, r: calls.append(len(x)) or run(x, r))
    monkeypatch.setattr(cech, "_DENSE_POINTS", 60)
    monkeypatch.setattr(cech, "_DENSE_POINTS_WITH_RADIUS", 40)
    x = torch.rand(61, 3).cuda()
    for n, r in ((40, 0.2), (41, 0.2), (60, math.inf), (61, math.inf)):
        cech_persistence(x[:n], r)
    assert calls == [41, 61]


def test_many_open_pairs_use_the_matrix(monkeypatch):
    x = torch.randn(300, 20, generator=torch.Generator().manual_seed(7)).cuda()
    assert stream.stream_diagrams(x, math.inf) is None
    monkeypatch.setattr(stream, "_MAX_DENSE", 299)
    assert stream.stream_diagrams(x, math.inf) is not None


def test_repeated_points_stay_small(both):
    x = torch.rand(40, 2, generator=torch.Generator().manual_seed(5)).cuda()
    dense, streamed = both(x.repeat(4, 1))
    for a, b in zip(dense, streamed):
        assert torch.equal(a, b)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    h0, h1 = cech_persistence(torch.zeros(6000, 3).cuda())
    assert h0[:, 1].tolist() == [0.0] * 5999 + [math.inf] and not len(h1)
    assert torch.cuda.max_memory_allocated() - before < 1e8


def test_scales_beyond_float32_use_the_matrix(both):
    x = torch.rand(30, 2, generator=torch.Generator().manual_seed(6))
    x = torch.cat((x * 2.0 ** -40, torch.full((1, 2), 2.0 ** 120))).cuda()
    assert stream.stream_diagrams(x, math.inf) is None
    for a, b in zip(*both(x)):
        assert torch.equal(a, b)
