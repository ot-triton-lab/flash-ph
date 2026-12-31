"""Dispatch after duplicates, outliers and constant axes have been handled."""
import math
from types import SimpleNamespace

import pytest
import torch

from flash_ph import planner
from flash_ph.cech import Cech
from flash_ph.planner import Strategy
from flash_ph.rips_h1 import Rips


def select(kind, dim, *, n=1 << 18, d=3, cuda=True, unbounded=True,
           effective=math.inf, **options):
    points = SimpleNamespace(is_cuda=cuda, dtype=torch.float32)
    late = SimpleNamespace(kind=kind, d=d, n=n, points=points, cutoff=effective)
    return planner.strategy(late, dim, unbounded=unbounded, **options)


@pytest.mark.parametrize("kind", [Cech, Rips])
def test_ordinary_paths(kind):
    assert select(kind, 0) is Strategy.H0
    assert select(kind, 1, cuda=False) is Strategy.H1
    assert select(kind, 2, cuda=False) is Strategy.H2
    for dim, expected in [(1, Strategy.H1), (2, Strategy.H2)]:
        assert select(kind, dim, d=10) is expected
        assert select(kind, dim, unbounded=False, effective=0.5) is expected


def test_original_and_effective_cutoff():
    assert select(Cech, 1, unbounded=False) is Strategy.H1
    assert select(Cech, 2, unbounded=False) is Strategy.H2
    assert select(Cech, 2, d=4, unbounded=False) is Strategy.H2
    assert select(Rips, 1, unbounded=False) is Strategy.H1
    # Rips H2 uses the effective cutoff even after promotion.
    assert select(Rips, 2, unbounded=False) is Strategy.RIPS_COVER
    assert select(Rips, 2, replay=True, unbounded=False) is Strategy.REPLAY


def test_specialized_paths():
    assert select(Cech, 2, d=2) is Strategy.PLANAR_CECH
    assert select(Cech, 2, d=4, prefer_prefix=True) is Strategy.DENSE_CECH_H2
    assert select(Rips, 2, d=4, prefer_prefix=True) is Strategy.H2
    assert select(Rips, 1) is Strategy.WIDE_RIPS_H1
    assert select(Rips, 1, has_outliers=True) is Strategy.H1


@pytest.mark.parametrize("n,eligible", [
    (65535, False), (65536, True), (1 << 22, True), ((1 << 22) + 1, False),
])
def test_cover_limits(n, eligible):
    assert select(Cech, 1, n=n) is (Strategy.CECH_COVER if eligible else Strategy.H1)
    assert select(Cech, 2, n=n) is (Strategy.CECH_COVER if eligible else Strategy.H2)
    assert select(Rips, 2, n=n) is (Strategy.RIPS_COVER if eligible else Strategy.H2)
