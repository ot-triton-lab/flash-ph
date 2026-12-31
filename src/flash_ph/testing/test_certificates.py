"""Contract shared by the two three-dimensional geometric bounds."""
import math

import pytest
import torch

from flash_ph import certificates, planner
from flash_ph.cech import Cech
from flash_ph.late import Late
from flash_ph.rips_h1 import Rips


@pytest.mark.parametrize("kind,minimum,maximum,num,den", [(Cech, 64, 128, 7, 8), (Rips, 128, 320, 3, 4)])
def test_marked_pair_budget(monkeypatch, kind, minimum, maximum, num, den):
    late = Late(kind, torch.eye(3), math.inf)
    seen = []
    available = (minimum * late.n * den + num - 1) // num
    monkeypatch.setattr(planner, "edge_budget", lambda _: available - 1)
    monkeypatch.setattr(certificates, "_limit", lambda _: pytest.fail("insufficient budget"))
    assert certificates.try_prefix(late, pytest.fail) is None

    def mark(points, limit, capacity):
        seen.append(capacity)
        return None, capacity + 1, 0

    monkeypatch.setattr(certificates, "_limit", lambda _: 2.5)
    monkeypatch.setattr(certificates.edges, "near_tiles", mark)
    monkeypatch.setattr(certificates, "build", lambda *_: pytest.fail("too many marked pairs"))
    for budget in (available, available + 17, available * 10):
        monkeypatch.setattr(planner, "edge_budget", lambda _: budget)
        assert certificates.try_prefix(late, pytest.fail) is None
    assert seen == [minimum * late.n, (available + 17) * num // den, maximum * late.n]


@pytest.mark.parametrize("kind", [Cech, Rips])
def test_exact_capacity_and_retry(monkeypatch, kind):
    late = Late(kind, torch.eye(3), math.inf)
    monkeypatch.setattr(planner, "edge_budget", lambda _: 10000)
    monkeypatch.setattr(certificates, "_limit", lambda _: 2.5)
    monkeypatch.setattr(certificates.edges, "near_tiles", lambda x, limit, cap: (None, cap, 0))
    monkeypatch.setattr(certificates, "build", lambda *_: object())
    merged = torch.ones(2)
    closed = torch.tensor([[1., 2.]])
    open_bar = torch.tensor([[1., math.inf]])

    def reduce(graph, prefix):
        assert prefix.points is late.points and prefix.cutoff == 2.5
        return result

    for result in [(merged[:1], closed), (merged, open_bar, closed), (merged, closed, open_bar)]:
        assert certificates.try_prefix(late, reduce) is None
    result = merged, closed, closed
    assert certificates.try_prefix(late, reduce) is result
    assert late.cutoff == math.inf


def test_do_not_hide_unexpected_errors(monkeypatch):
    def invalid(_):
        raise RuntimeError("unexpected failure")

    late = Late(Rips, torch.eye(3), math.inf)
    monkeypatch.setattr(planner, "edge_budget", lambda _: 10000)
    monkeypatch.setattr(certificates, "_limit", invalid)
    with pytest.raises(RuntimeError, match="unexpected failure"):
        certificates.try_prefix(late, pytest.fail)
