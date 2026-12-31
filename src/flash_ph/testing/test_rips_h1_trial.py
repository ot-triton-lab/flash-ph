"""Dispatch and fallback for the optional larger Rips H1 trial."""
import math
from types import SimpleNamespace

import pytest
import torch

from flash_ph import automatic, h1, planner
from flash_ph.rips_h1 import Rips, rips_h1


def test_trial_target_is_per_call(monkeypatch):
    n = 1 << 17
    seen = []
    late = SimpleNamespace(n=n, points=torch.zeros(1, 3), cutoff=math.inf, usable=True)
    sample = SimpleNamespace(every=n * (n-1) // 2,
                             quantile=lambda count: seen.append(count) or math.inf)
    monkeypatch.setattr(planner, "LengthSample", lambda *_: sample)
    planner.initial_graph(late)
    planner.initial_graph(late, first_pairs=40*n)
    planner.initial_graph(late)
    assert seen == [24*n, 40*n, 24*n]


def test_wide_trial_keeps_the_original_outlier_ratio(monkeypatch):
    # A lone critical edge would require 150 pairs. The ordinary floor
    # excludes it (150 > 4 * 24). Using 40 in both comparisons would
    # rebuild a much larger graph instead of keeping it in the tail.
    sample = SimpleNamespace(every=1000, quantile=lambda n: n, count=lambda s: s)
    monkeypatch.setattr(planner, "TRIAL_PAIRS", 0)
    monkeypatch.setattr(planner, "_FIRST", (24, 0))
    monkeypatch.setattr(planner, "LengthSample", lambda *_: sample)
    graph = object()
    monkeypatch.setattr(planner, "build_graph", lambda *_: graph)
    pair = torch.tensor([[1, 4]], dtype=torch.int32)
    square = torch.tensor([75.], dtype=torch.float64)
    late = SimpleNamespace(n=64, points=torch.zeros(64, 3), kind=Rips, usable=True,
                           cutoff=math.inf, open_pairs=lambda *_: [(pair, square)],
                           witnesses=lambda *args, **kwargs: torch.tensor([-1]))
    result = planner.initial_graph(late, first_pairs=40)
    assert result.graph is graph and result.limit == 40
    assert torch.equal(result.tail, pair)


@pytest.mark.parametrize("n,usable,slack,wide", [
    (131071, True, 0, False), (131072, True, 0, True), (131072, False, 0, False),
    (131072, True, -1, False), (1 << 20, True, 0, True), ((1 << 20)+1, True, 0, False),
])
def test_trial_budget_and_size(monkeypatch, n, usable, slack, wide):
    copy = object()
    late = SimpleNamespace(n=n, points=None, usable=usable, cutoff=math.inf, until=lambda _: copy)
    monkeypatch.setattr(planner, "edge_budget", lambda _: 80*n + slack)
    monkeypatch.setattr(h1, "h0_h1", lambda obj, **options: (obj, options))
    obj, options = h1.unbounded_rips_3d(late)
    assert obj is (copy if wide else late)
    assert options == ({"first_pairs": 40*n} if wide else {})


@pytest.mark.parametrize("error", [MemoryError, OverflowError, torch.cuda.OutOfMemoryError])
def test_wider_trial_retries_with_original_state(monkeypatch, error):
    n = 131072
    copy = SimpleNamespace(kind=Rips, cutoff=math.inf)
    late = SimpleNamespace(n=n, points=None, usable=True, cutoff=math.inf, kind=Rips,
                           until=lambda _: copy)
    monkeypatch.setattr(planner, "edge_budget", lambda _: 80*n)
    calls = []

    def plan(obj, **options):
        calls.append(options)
        if obj is copy:
            raise error("oversized trial")
        assert obj is late
        raise StopIteration

    monkeypatch.setattr(planner, "initial_graph", plan)
    with pytest.raises(StopIteration):
        h1.unbounded_rips_3d(late)
    assert calls == [{"first_pairs": 40*n}, {}]


def test_overflow_is_not_an_unbounded_request(monkeypatch):
    seen = []

    def observe(kind, points, cutoff, dim, *, input_cutoff):
        seen.append(input_cutoff)
        return cutoff

    monkeypatch.setattr(automatic, "diagrams", observe)
    assert math.isfinite(rips_h1(torch.empty(1, 3), 1e300, 1))
    assert math.isinf(rips_h1(torch.empty(1, 3), math.inf, 1))
    assert seen == [1e300, math.inf]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_only_requested_rips_h1_widens(monkeypatch):
    from flash_ph import cech_persistence, rips_persistence

    def unexpected(*args, **kwargs):
        pytest.fail("wider Rips H1 path on an unrelated request")

    monkeypatch.setattr(automatic, "unbounded_rips_3d", unexpected)
    x = torch.eye(4, dtype=torch.float32, device="cuda")
    y = x[:, :3]
    for cutoff in (.5, 20., 1e300):
        rips_persistence(y, cutoff, 1)
    rips_persistence(y, math.inf, 0)
    rips_persistence(y, math.inf, 2)
    rips_persistence(y, 1.5, 2, backend="replay")
    rips_persistence(x, math.inf, 1)
    cech_persistence(y, math.inf, 1)
    monkeypatch.setattr(automatic, "unbounded_rips_3d", lambda late: h1.h0_h1(late))
    assert len(rips_persistence(y, math.inf, 1)) == 2
