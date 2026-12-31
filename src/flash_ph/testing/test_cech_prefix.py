"""The dense Čech H2 prefix is a scheduling choice, never a stopping test."""
import math
from types import SimpleNamespace

import pytest
import torch

from flash_ph import h2, planner
from flash_ph.cech import Cech
from flash_ph.rips_h1 import Rips


def test_dense_prefix_limits_and_tail(monkeypatch):
    # Model a uniform length sample: its count and quantile are inverses.
    monkeypatch.setattr(planner, "TRIAL_PAIRS", 0)
    monkeypatch.setattr(planner, "_FIRST", (16, 0))
    monkeypatch.setattr(planner, "_PART", 2)
    monkeypatch.setattr(planner, "LARGE_PAIRS", 1000)
    lengths = SimpleNamespace(every=1000, count=lambda v: v, quantile=lambda n: n)
    monkeypatch.setattr(planner, "LengthSample", lambda *_: lengths)
    monkeypatch.setattr(planner, "build_graph", lambda *_: object())
    pairs = torch.tensor([[0, 1], [1, 2], [0, 2], [1, 3], [0, 4]], dtype=torch.int32)
    square = torch.tensor([600., 500., 300., 500., 700.], dtype=torch.float64)
    late = SimpleNamespace(n=65, points=torch.zeros(65, 4), usable=True, cutoff=math.inf,
                           kind=Cech, open_pairs=lambda *_: [(pairs, square)],
                           witnesses=lambda p, stop: (p[:, 1] == 4).int() - 1)
    assert planner.initial_graph(late).limit == math.inf
    plan = planner.initial_graph(late, prefer_prefix=True)
    # A graph of all pairs fits. Do not clip 750 to half the budget
    # (500), which would leave the critical edge at 600 in the tail.
    assert plan.limit == 750 and plan.lengths is lengths and plan.graph is None
    assert not len(plan.tail)

    # Simulate a sampled limit exactly at two ties. Both stay in order
    # in the tail, while the witnessed pair drops.
    lengths.quantile = lambda n: 500 if n == 750 else n
    plan = planner.initial_graph(late, prefer_prefix=True)
    assert plan.limit == 500
    assert torch.equal(plan.tail, pairs[[1, 3, 0]])
    assert torch.equal(plan.squares, square[[1, 3, 0]])

    # A complete search is still chosen at exactly 1000 estimated pairs.
    square[0] = 800
    assert planner.initial_graph(late, prefer_prefix=True).limit == math.inf
    # Beyond the graph budget both policies keep the existing partial graph.
    lengths.every = 1100
    for prefer in (False, True):
        assert planner.initial_graph(late, prefer_prefix=prefer).limit == 2 * late.n


@pytest.mark.parametrize("kind,d,cut,prefer", [
    (Cech, 3, math.inf, False), (Cech, 4, 20., False), (Cech, 4, math.inf, True),
    (Rips, 4, math.inf, False),
])
def test_prefix_scope_and_suffix_checks(monkeypatch, kind, d, cut, prefer):
    late = SimpleNamespace(kind=kind, n=8, d=d, points=torch.zeros(8, d), cutoff=cut)
    tail = torch.tensor([[0, 1], [0, 2]], dtype=torch.int32)
    square = torch.tensor([3., 4.], dtype=torch.float64)
    graph = SimpleNamespace(length=torch.ones(7))
    seen, checks = [], []

    def first(obj, *, prefer_prefix=False):
        assert obj is late and prefer_prefix is prefer
        return planner.InitialGraph(2., tail, square, None, graph)

    def reduce(g, limit, obj, rest, values):
        seen.append(limit)
        assert torch.equal(rest, tail[square >= limit])
        assert torch.equal(values, kind.value(square[square >= limit]))
        return None, None, torch.tensor([[1., math.inf if limit == 2. else 2.]])

    monkeypatch.setattr(planner, "initial_graph", first)
    monkeypatch.setattr(planner, "build_h2_graph", lambda *_: graph)
    monkeypatch.setattr(h2, "_reduce", reduce)
    monkeypatch.setattr(h2, "_settled", lambda obj, g, limit: checks.append(limit) or False)
    monkeypatch.setattr(planner, "next_h2_limit", lambda obj, lim, *_: 4. if lim == 2. else cut)
    h2.h0_h1_h2(late, prefer_prefix=True)
    assert seen == [2., 4., cut]
    assert checks == [4.]  # An open class already forces growth at 2.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prefix_only_for_unbounded_high_dimensional_requests(monkeypatch):
    from flash_ph import cech_persistence

    x = torch.eye(4, device="cuda")
    original, calls = planner.initial_graph, []

    def trace(late, *, prefer_prefix=False):
        calls.append(prefer_prefix)
        return original(late, prefer_prefix=prefer_prefix)

    monkeypatch.setattr(planner, "initial_graph", trace)
    expected = cech_persistence(x, math.inf, 2)
    for r in (2., 1e300):  # finite even if 4*r*r overflows
        for a, b in zip(cech_persistence(x, r, 2), expected):
            assert torch.equal(a, b)
    cech_persistence(x, math.inf, 1)
    cech_persistence(x[:, :3], math.inf, 2)
    assert calls == [True, False, False, False, False]


@pytest.mark.parametrize("prefer", [False, True])
def test_optional_suffix_allocation_failure(monkeypatch, prefer):
    import weakref

    late = SimpleNamespace(kind=Cech, n=8, d=4, points=torch.zeros(8, 4), cutoff=math.inf)
    saved = []

    def first(*args, **kwargs):
        tail = torch.empty((0, 2), dtype=torch.int32)
        return planner.InitialGraph(1., tail, torch.empty(0), None, None)

    def build(*args):
        if saved:
            assert saved[0]() is None
        out = SimpleNamespace(length=torch.ones(20))
        saved.append(weakref.ref(out.length))
        return out

    def fail(*args):
        raise torch.cuda.OutOfMemoryError("suffix workspace")

    monkeypatch.setattr(planner, "initial_graph", first)
    monkeypatch.setattr(planner, "build_h2_graph", build)
    monkeypatch.setattr(planner, "next_h2_limit", lambda *args: math.inf)
    monkeypatch.setattr(h2, "_reduce", lambda *args: (None, None, torch.empty((0, 2))))
    monkeypatch.setattr(h2, "_settled", fail)
    if prefer:
        h2.h0_h1_h2(late, prefer_prefix=True)
        assert len(saved) == 2
    else:
        with pytest.raises(torch.cuda.OutOfMemoryError):
            h2.h0_h1_h2(late)
