"""Independent CPU checks of the optional Rips box certificate."""
import math

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from flash_ph._rips_cover import prefix_limit


def _lattice():
    points = np.indices((6, 6, 6)).reshape(3, -1).T
    return points[(points != 2).any(axis=1)]  # Leave a hole at (2, 2, 2).


@pytest.mark.parametrize("power", [-124, 0, 116])
@pytest.mark.parametrize("offset", [0, -1024])
def test_full_box_bound(power, offset):
    # Verify a different subdivision of the entire box. Work in eighths
    # of a lattice step, so the following corner bounds are exact integers.
    points = _lattice()
    x = np.ldexp((points + offset).astype(np.float32), power)
    limit = prefix_limit(x)
    assert limit is not None and math.isfinite(limit)
    centres = 2 * np.indices((20, 20, 20)).reshape(3, -1).T + 1
    sites = 8 * points
    index = cKDTree(sites).query(centres)[1]
    worst = (np.abs(centres - sites[index]) + 1) ** 2
    # Every closed subbox is covered by its selected site, even if
    # the KD tree did not return the nearest site.
    assert math.ldexp(limit, -2 * power) > (19 / 8) ** 2 * worst.sum(axis=1).max() / 64


def test_decline_inappropriate_clouds():
    points = _lattice().astype(np.float32)
    assert prefix_limit(points.astype(np.float64)) is None
    assert prefix_limit(points[:, ::-1]) is None
    assert prefix_limit(points[:, :2].copy()) is None
    for z in (0., 1e-6, 1e6):
        flat = points.copy()
        flat[:, 2] *= z
        assert prefix_limit(flat) is None
    for value in (np.nan, np.inf, -np.inf, np.finfo(np.float32).smallest_subnormal):
        bad = points.copy()
        bad[0, 0] = value
        assert prefix_limit(bad) is None


def test_decline_sparse_and_crowded_regions():
    x = np.random.default_rng(371).normal(size=(8192, 3)).astype(np.float32)
    assert prefix_limit(x / np.linalg.norm(x, axis=1, keepdims=True)) is None
    assert prefix_limit(x) is None
    x[:4096] = 0
    assert prefix_limit(x) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_one_prefix_avoids_later_link_search(monkeypatch):
    from flash_ph import h2, planner, rips_persistence

    x = torch.from_numpy(_lattice().astype(np.float32)).cuda()
    ref = rips_persistence(x, math.inf, 2)
    monkeypatch.setattr(h2, "_COVER_MIN", 4)
    monkeypatch.setattr(planner, "initial_graph", lambda *_: pytest.fail("unexpected retry"))
    monkeypatch.setattr(h2, "_settled", lambda *_: pytest.fail("unexpected suffix search"))
    # Break ties in another order.
    for p in (x, x.flip(0), x.clone().requires_grad_()):
        got = rips_persistence(p, math.inf, 2)
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("reason", ["decline", "budget", "allocation", "disconnected", "open_h2"])
def test_retry_keeps_original_inputs(monkeypatch, reason):
    from flash_ph import _rips_cover, h2, planner, rips_persistence

    x = torch.eye(3, device="cuda", dtype=torch.float32)
    x = torch.cat((x, -x))
    ref = rips_persistence(x, math.inf, 2)
    assert len(ref[2]) == 1 and torch.isfinite(ref[2]).all()
    original, called = planner.initial_graph, []

    def ordinary(late):
        called.append(late.cutoff)
        return original(late)

    def attempt(points):
        if reason == "decline":
            return None
        if reason == "allocation":
            raise torch.cuda.OutOfMemoryError("optional prefix")
        if reason == "budget":
            pytest.fail("budget must be checked before certification")
        # Deliberately supply invalid bounds to exercise the checks.
        return 1. if reason == "disconnected" else 2.25

    monkeypatch.setattr(h2, "_COVER_MIN", 4)
    monkeypatch.setattr(planner, "initial_graph", ordinary)
    monkeypatch.setattr(_rips_cover, "prefix_limit", attempt)
    if reason == "budget":
        monkeypatch.setattr(planner, "edge_budget", lambda _: 200)
    got = rips_persistence(x, math.inf, 2)
    assert called == [math.inf]
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_finite_and_other_requests_never_use_the_cover(monkeypatch):
    from flash_ph import cech_persistence, h2, rips_persistence

    x = torch.eye(3, device="cuda", dtype=torch.float32)
    x = torch.cat((x, -x))
    monkeypatch.setattr(h2, "_COVER_MIN", 4)
    monkeypatch.setattr(h2, "_covered_diagrams", lambda *_: pytest.fail("unrelated request"))
    got = rips_persistence(x, 1.5, 2)
    assert len(got[2]) == 1 and torch.isinf(got[2][0, 1])
    rips_persistence(x, math.inf, 1)
    rips_persistence(x[:, :2], math.inf, 2)
    cech_persistence(x, math.inf, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("error", [torch.cuda.OutOfMemoryError, OverflowError])
def test_release_optional_graph_on_failure(monkeypatch, error):
    import weakref
    from flash_ph import h2, rips_persistence

    x = torch.from_numpy(_lattice().astype(np.float32)).cuda()
    expected = rips_persistence(x, math.inf, 2)
    original, previous = h2._reduce, []

    def fail_once(graph, limit, late, *args):
        if not previous:
            previous.append(weakref.ref(graph.length))
            assert math.isfinite(late.cutoff)
            raise error("optional prefix")
        assert previous[0]() is None
        return original(graph, limit, late, *args)

    monkeypatch.setattr(h2, "_COVER_MIN", 4)
    monkeypatch.setattr(h2, "_reduce", fail_once)
    got = rips_persistence(x, math.inf, 2)
    assert previous
    for a, b in zip(got, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
