"""Graph lookup and graph reuse on the automatic path."""

import math
import os
import weakref
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("kind_name", ["Rips", "Cech"])
def test_reuse_first_graph(monkeypatch, kind_name):
    from flash_ph import automatic, planner
    from flash_ph.cech import Cech
    from flash_ph.rips_h1 import Rips

    kind = Rips if kind_name == "Rips" else Cech
    # Three real graph edges. A fourth marked pair failed the precise cutoff.
    x = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [4.0, 0.0]])
    ends = torch.tensor([[0, 1], [0, 2], [1, 2], [2, 3]], dtype=torch.int32)
    graph = SimpleNamespace(
        ends=lambda ranks: ends[ranks],
        length=kind.value(torch.tensor([1.0, 1.0, 2.0], dtype=torch.float64)),
    )
    tail = torch.tensor([[1, 3]], dtype=torch.int32)
    squares = torch.tensor([9.0], dtype=torch.float64)
    initial = planner.InitialGraph(4.0, tail, squares, None, graph)
    monkeypatch.setattr(planner, "initial_graph", lambda _: initial)

    def unexpected(*args):
        pytest.fail("Already sorted graph was enumerated twice")

    monkeypatch.setattr(planner, "tiles", unexpected)
    result = automatic.diagrams(kind, x, math.inf, 0)[0]
    unit = 1.0 if kind_name == "Rips" else 0.5
    assert result[:, 1].tolist() == [unit, unit, 3 * unit, math.inf]


@pytest.fixture
def kernel_device(monkeypatch):
    from flash_ph import graph

    if os.getenv("TRITON_INTERPRET") == "1":
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("requires CUDA or TRITON_INTERPRET=1")


def test_rank_lookup_accepts_strided_endpoints(kernel_device):
    from flash_ph import planner
    from flash_ph.rips_h1 import Rips

    x = torch.tensor([[0.0], [1.0], [3.0], [7.0]], device=kernel_device)
    g = planner.build_graph(Rips, x, 100.0)
    i, j = g.ends(slice(len(g.length))).T
    assert i.stride() == j.stride() == (2,)
    assert g.ranks(i, j).tolist() == list(range(6))


def test_graph_skips_empty_lookup_table(kernel_device, monkeypatch):
    from flash_ph import graph, planner
    from flash_ph.rips_h1 import Rips

    x = torch.tensor([[0.0], [1.0], [3.0], [7.0]], device=kernel_device)
    monkeypatch.setattr(graph, "_TABLE_BLOCKS", 16)
    g = planner.build_graph(Rips, x, 0.01)
    assert len(g.length) == len(g.order) == 0
    assert g.table.numel() == g.sides.numel() == 0


def test_projection_in_small_batches(kernel_device, monkeypatch):
    from flash_ph import automatic, h1, h2, planner, rips_h2
    from flash_ph.rips_h1 import Rips
    from flash_ph.testing.reference import bars, full_complex

    eye = torch.eye(3, device=kernel_device)
    x = torch.cat((eye, -eye))
    g = planner.build_graph(Rips, x, math.inf)
    ends = g.ends(slice(len(g.length)))
    search = rips_h2.search(g, ends, math.inf, len(ends) + 1)
    single = h2._flow(g, ends, search, search.cells)
    assert len(single) > 0
    cells = search.cells.repeat(5, 1)
    stride = len(search.cells) << 32
    expected = torch.cat([single + stride * i for i in range(5)])
    monkeypatch.setattr(h1, "_MAX_ENTRIES", 8)
    monkeypatch.setattr(h2, "_STACK", 4)
    assert torch.equal(h2._flow(g, ends, search, cells), expected)
    assert bars(automatic.diagrams(Rips, x, math.inf, 2)) == full_complex("rips", x, math.inf, 2)


def _bridge():
    # Point 64 is farthest from the first cluster but bridges points 62 and 63.
    x = torch.zeros(65, 2, dtype=torch.float32)
    x[:62, 0] = torch.linspace(-2., -1.99, 62, dtype=x.dtype)
    x[62:] = torch.tensor([[1.25, .7], [1.25, -.7], [2., 0.]], dtype=x.dtype)
    return x * 1e38


def test_outlier_checks_distance_before_peeling(monkeypatch):
    from flash_ph import automatic
    from flash_ph.rips_h1 import Rips

    def unexpected(*args):
        pytest.fail("The two largest distances differ by a factor of only 1.2")

    monkeypatch.setattr(automatic, "pair_squares", unexpected)
    assert automatic._outlier(Rips, _bridge()) is None


def test_h0_keeps_bridge_at_extreme_scale(kernel_device):
    from flash_ph import automatic, rips_persistence
    from flash_ph.rips_h1 import Rips

    x = _bridge()
    # All MST edges fit below this cutoff, even though some other pairs overflow.
    expected = rips_persistence(x, 3.39e38, max_dim=0)[0]
    assert int((expected[:, 1] > 1.2e38).sum()) == 2
    if kernel_device == "cuda":
        found = rips_persistence(x.cuda(), math.inf, max_dim=0)[0].cpu()
    else:
        found = automatic.diagrams(Rips, x, math.inf, 0)[0]
    assert torch.equal(found, expected)


def test_emit_releases_short_buffer_before_retry(monkeypatch):
    from flash_ph import late

    empty = torch.empty
    outputs = []

    def allocate(shape, **kwargs):
        if shape == (12, 3):
            assert outputs[0]() is None
        return empty(shape, **kwargs)

    def launch(out, count, capacity):
        outputs.append(weakref.ref(out))
        count.fill_(12)
        out.fill_(capacity)

    monkeypatch.setattr(torch, "empty", allocate)
    result = late.emit(launch, 3, "cpu", capacity=10)
    assert len(outputs) == 2
    assert result.shape == (12, 3) and (result == 12).all()
