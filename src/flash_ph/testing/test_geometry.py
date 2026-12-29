"""The automatic paths share a search contract but use different units."""
import math

import pytest
import torch

from flash_ph.cech import Cech
from flash_ph.geometry import CellSearch, EdgeSearch, Geometry
from flash_ph.h1 import Search as H1Search
from flash_ph.h2 import Search as H2Search
from flash_ph.rips_h1 import Rips


@pytest.mark.parametrize("rule, dtype, scale", [
    (Rips, torch.float32, 1.0),
    (Cech, torch.float64, 0.5),
])
def test_geometry_units(rule, dtype, scale):
    assert isinstance(rule, Geometry)
    squared = torch.tensor([0., 2. ** -280, 2., 9., 2. ** 240, math.inf], dtype=torch.float64)
    value = rule.value(squared)
    assert value.dtype == dtype
    expected = (squared.sqrt() * scale).float()
    assert rule.unit(value).dtype == torch.float32
    assert torch.equal(rule.unit(value), expected)
    assert rule.square(float(value[3])) == 9.


def test_search_types_are_shared():
    assert H1Search is EdgeSearch and H2Search is CellSearch


@pytest.mark.parametrize("rule, module", [(Rips, "rips_h2"), (Cech, "cech_h2")])
def test_h2_dispatch_passes_squared_limit_and_size(monkeypatch, rule, module):
    from importlib import import_module

    graph, ends, output = object(), object(), object()

    def fake(g, edges, limit, size):
        assert g is graph and edges is ends
        assert limit == 2.25 and size == 11
        return output

    monkeypatch.setattr(import_module(f"flash_ph.{module}"), "search", fake)
    assert rule.tetrahedra(graph, ends, 2.25, 11) is output
