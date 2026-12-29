"""The adaptive decisions can be checked without building a CUDA graph."""
import math
from types import SimpleNamespace

import pytest
import torch

from flash_ph import planner


def test_small_input_skips_sampling(monkeypatch):
    def unexpected(*args):
        pytest.fail("a graph this small fits in a single pass")

    monkeypatch.setattr(planner, "LengthSample", unexpected)
    late = SimpleNamespace(n=5, cutoff=1.5, points=torch.zeros(5, 3))
    result = planner.initial_graph(late)
    assert result.limit == 1.5
    assert result.graph is result.lengths is None
    assert result.tail.shape == (0, 2) and result.tail.dtype == torch.int32
    assert result.squares.shape == (0,) and result.squares.dtype == torch.float64


@pytest.mark.parametrize("sample,expected", [(2., 9.), (4., 9.), (5., 5.), (12., 9.)])
def test_h2_growth_progresses_and_respects_cutoff(sample, expected):
    late = SimpleNamespace(cutoff=9.)
    lengths = SimpleNamespace(quantile=lambda _: sample)
    assert planner.next_h2_limit(late, 4., 8, lengths, torch.empty(0), None) == expected


def test_h1_can_finish_by_search_when_graph_cannot_grow(monkeypatch):
    monkeypatch.setattr(planner, "LARGE_PAIRS", 0)
    monkeypatch.setattr(planner, "edge_budget", lambda points: 10)
    kind = SimpleNamespace(square=lambda v: v)
    late = SimpleNamespace(kind=kind, n=10, points=torch.zeros(10, 3), cutoff=20.)
    pairs = SimpleNamespace(births=torch.tensor([1]), birth=torch.tensor([2.]),
                            killer=torch.tensor([-1]))
    lengths = SimpleNamespace(count=lambda d: d, quantile=lambda n: n, every=45)
    plan = planner.h1_extension(late, pairs, 8, 8., lengths, None)
    assert plan.stops == (20.,)
    assert plan.blocks == math.inf and plan.next_limit is None


def test_early_h2_birth_consults_the_sample(monkeypatch):
    kind = SimpleNamespace(square=lambda value: value ** 2)
    late = SimpleNamespace(kind=kind, points=torch.zeros(30, 2), cutoff=12.)
    lengths = SimpleNamespace(quantile=lambda n: 9.)
    solver = object()

    def guess(rules, points, cutoff, solve):
        assert rules is kind and points is late.points
        assert solve is solver and cutoff == 12.
        return 11.

    monkeypatch.setattr(planner, "last_death", guess)
    assert planner.next_h2_limit(late, 8., 30, lengths, torch.tensor([1.]), solver) == 11.
    assert planner.next_h2_limit(late, 8., 30, lengths, torch.tensor([2.]), solver) == 9.
