"""Check the optional full Rips certificate against explicit earlier links."""
from itertools import combinations
import math
from types import SimpleNamespace

import pytest
import torch

from flash_ph import h1, h2, planner, rips_bits, rips_persistence
from flash_ph.cech import Cech
from flash_ph.late import Late
from flash_ph.rips_h1 import Rips
from flash_ph.testing.reference import bars, cloud, exact_complex

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _order(points):
    x = points.double().cpu().tolist()
    return sorted((sum((u - v) ** 2 for u, v in zip(x[i], x[j])), i, j)
                  for i, j in combinations(range(len(x)), 2))


def _last_failure(n, ordered):
    """Last rank with an empty or disconnected earlier link, by direct traversal."""
    near = [set() for _ in range(n)]
    last = -1
    for rank, (_, i, j) in enumerate(ordered):
        left = near[i] & near[j]
        if left:
            todo = [left.pop()]
            while todo:
                joined = left & near[todo.pop()]
                left -= joined
                todo.extend(joined)
            if left:
                last = rank
        else:
            last = rank
        near[i].add(j)
        near[j].add(i)
    return last


@pytest.mark.parametrize("kind,n", [
    ("uniform", 31), ("uniform", 32), ("uniform", 33), ("grid", 65), ("uniform", 96),
])
@pytest.mark.parametrize("split", [False, True])
def test_suffix_by_explicit_links(monkeypatch, kind, n, split):
    if split:
        memory = rips_bits._SPLIT_BYTES * (n * (n - 1) // 2)
        monkeypatch.setattr(rips_bits, "free_bytes", lambda device: memory)
    points = cloud(kind, n, 4, 19)
    if kind == "grid":
        points[-1] = points[0]
    ordered = _order(points)
    last = _last_failure(n, ordered)
    # A strict threshold cannot split a group of equal squared distances.
    for limit in (ordered[last][0], ordered[last + 1][0], ordered[-1][0]):
        first = sum(s < limit for s, i, j in ordered)
        if not first:
            continue
        ends = rips_bits._ordered_pairs(points, first, limit, split=split)
        assert ends.tolist() == [[i, j] for s, i, j in ordered]
        for held in (2, 32):
            monkeypatch.setattr(rips_bits, "_BIT_GRAPHS", held)
            assert rips_bits.connected_suffix(points, first, limit) == (first > last)


@pytest.mark.parametrize("split", [False, True])
def test_suffix_order_before_rounding(split):
    # The first three lengths round to 1 in float32. Two squares tie in
    # float64 and (0, 1), first by vertex number, has the larger square.
    x = torch.tensor([[0., 0.], [1., 2. ** -13], [0., 1.], [-1., 0.]], device="cuda")
    ends = rips_bits._ordered_pairs(x, 2, 1 + 2. ** -27, split=split)
    assert ends[:3].tolist() == [[0, 2], [0, 3], [0, 1]]


@pytest.mark.parametrize("n", [31, 32, 65, 66])
def test_split_pair_order(monkeypatch, n):
    # Each positive distance recurs across rows. Ties cross both the
    # midpoint of the upper triangle and the small merge chunks.
    points = torch.arange(n, device="cuda", dtype=torch.float32)[:, None]
    first = n - 1
    ordered = _order(points)
    monkeypatch.setattr(rips_bits, "_MERGE_CHUNK", 37)
    ends = rips_bits._ordered_pairs(points, first, 4., split=True)
    assert ends.tolist() == [[i, j] for s, i, j in ordered]
    assert rips_bits._ordered_pairs(points, first + 1, 4., split=True) is None


def test_split_budget(monkeypatch):
    n = 65
    points = torch.arange(n, device="cuda", dtype=torch.float32)[:, None]
    pairs = n * (n - 1) // 2
    seen = []
    original = rips_bits._ordered_pairs

    def observe(*args, split=False):
        seen.append(split)
        return original(*args, split=split)

    monkeypatch.setattr(rips_bits, "_ordered_pairs", observe)
    minimum = rips_bits._SPLIT_BYTES * pairs
    budgets = [(minimum - 1, False), (minimum, True), (rips_bits._SUFFIX_BYTES * pairs, True)]
    for budget, expected in budgets:
        monkeypatch.setattr(rips_bits, "free_bytes", lambda device: budget)
        assert rips_bits.connected_suffix(points, n - 1, 4.) == expected
    assert seen == [True, False]


@pytest.mark.parametrize("split", [False, True])
def test_suffix_exact_pass(monkeypatch, split):
    # Only adjacent points are in the prefix. A single wide batch leaves
    # pairs like (0, 64) with no common neighbour until the exact pass.
    points = torch.arange(65, device="cuda", dtype=torch.float32)[:, None]
    if split:
        pairs = len(points) * (len(points) - 1) // 2
        monkeypatch.setattr(rips_bits, "free_bytes", lambda device: rips_bits._SPLIT_BYTES * pairs)
    monkeypatch.setattr(rips_bits, "RATIO", 100.)
    assert rips_bits.connected_suffix(points, 64, 4.)
    assert not rips_bits.connected_suffix(points, 65, 4.)
    # The first edge between the two groups has an empty earlier link.
    points[32:] += 100
    assert not rips_bits.connected_suffix(points, 63, 4.)


@pytest.mark.parametrize("words", [512, 1024])
def test_wide_exact_suffix(monkeypatch, words):
    """Exercise both wide launches without a quadratic test fixture."""
    points = torch.arange(17, device="cuda", dtype=torch.float32)[:, None]
    run = rips_bits.kernels.connected_links.run
    launches = []

    def observe(*args, **kw):
        if kw["EXACT"]:
            launches.append((kw["WORDS"], kw["num_warps"]))
        return run(*args, **kw)

    monkeypatch.setattr(rips_bits, "triton", SimpleNamespace(next_power_of_2=lambda _: words))
    monkeypatch.setattr(rips_bits, "RATIO", 100.)
    monkeypatch.setattr(rips_bits.kernels.connected_links, "run", observe)
    assert rips_bits.connected_suffix(points, 16, 4.)
    assert launches and set(launches) == {(words, words // 32)}
    points[8:] += 100
    assert not rips_bits.connected_suffix(points, 15, 4.)


def test_suffix_budget(monkeypatch):
    points = torch.arange(65, device="cuda", dtype=torch.float32)[:, None]

    def unexpected(*args, **kwargs):
        pytest.fail("allocated all pairs before checking the budget")

    monkeypatch.setattr(torch, "triu_indices", unexpected)
    with monkeypatch.context() as small:
        small.setattr(rips_bits, "_BIT_POINTS", 64)
        assert not rips_bits.connected_suffix(points, 64, 4.)
    monkeypatch.setattr(rips_bits, "free_bytes", lambda device: 0)
    assert not rips_bits.connected_suffix(points, 64, 4.)


@pytest.mark.parametrize("case", ["line", "octahedron", "oom"])
@pytest.mark.parametrize("bound", ["size", "memory"])
def test_unbounded_stop(monkeypatch, case, bound):
    if case == "octahedron":
        # The prefix is K(2,4), with no H2. A later edge has a disconnected
        # link, and the four remaining rim edges produce a positive H2 bar.
        axes = torch.diag(torch.tensor([.8, 1., 1.], device="cuda"))
        points = torch.cat((axes, -axes))
    else:
        points = torch.arange(10, device="cuda", dtype=torch.float32)[:, None]
    expected = exact_complex("rips", points.cpu(), max_dim=2)
    assert bool(expected[2]) == (case == "octahedron")
    limits = []
    original = h2._reduce

    def first(late):
        return planner.InitialGraph(2., points.new_empty((0, 2), dtype=torch.int32),
                                    points.new_empty(0, dtype=torch.float64),
                                    planner.LengthSample(points, math.inf), None)

    def reduce(graph, limit, *args):
        limits.append(limit)
        return original(graph, limit, *args)

    def no_memory(*args):
        raise torch.cuda.OutOfMemoryError("optional certificate")

    if bound == "size":
        monkeypatch.setattr(planner, "LARGE_PAIRS", 0)
    else:
        pairs = len(points) * (len(points) - 1) // 2
        monkeypatch.setattr(planner, "edge_budget", lambda _: pairs - 1)
    monkeypatch.setattr(planner, "initial_graph", first)
    monkeypatch.setattr(h1, "_beyond", lambda *args: None)
    monkeypatch.setattr(h2, "_reduce", reduce)
    if case == "oom":
        monkeypatch.setattr(rips_bits, "connected_suffix", no_memory)
    result = rips_persistence(points, math.inf, 2)
    assert bars(result) == expected
    assert not result[1][:, 1].isinf().any()
    assert (len(limits) == 1) == (case == "line")


@pytest.mark.parametrize("kind,cutoff", [(Cech, math.inf), (Rips, 10.)])
def test_suffix_only_for_full_rips(monkeypatch, kind, cutoff):
    x = cloud("uniform", 40, 3, 1)
    g = planner.build_graph(kind, x, .5)

    def unexpected(*args):
        pytest.fail("unexpected full Rips certificate")

    monkeypatch.setattr(planner, "LARGE_PAIRS", 0)
    monkeypatch.setattr(h1, "_beyond", lambda *args: None)
    monkeypatch.setattr(rips_bits, "connected_suffix", unexpected)
    assert not h2._settled(Late(kind, x, cutoff), g, .5)


@pytest.mark.parametrize("multiple", [1, 2, 5])
def test_small_suffix_admission(monkeypatch, multiple):
    points = torch.arange(10, device="cuda", dtype=torch.float32)[:, None]
    graph = planner.build_graph(Rips, points, 2.)
    pairs = 45
    assert len(graph.length) == 9
    late = Late(Rips, points, math.inf)
    built, checked = [], []
    original = h2.build

    def whole(*args):
        built.append(True)
        return original(*args)

    def certify(points, first, limit):
        checked.append(first)
        return True

    monkeypatch.setattr(h1, "_beyond", lambda *args: None)
    monkeypatch.setattr(h2, "_WHOLE", multiple)
    monkeypatch.setattr(h2, "build", whole)
    monkeypatch.setattr(rips_bits, "connected_suffix", certify)
    # At the exact memory limit only 5 * 9 reaches all 45 pairs.
    monkeypatch.setattr(planner, "edge_budget", lambda _: pairs)
    h2._settled(late, graph, 2.)
    assert built == ([True] if multiple == 5 else [])
    assert not checked

    # With one fewer edge the full graph is ruled out. A certificate is
    # eligible as soon as the next fourfold expansion would be dense enough.
    built.clear()
    monkeypatch.setattr(planner, "edge_budget", lambda _: pairs - 1)
    assert h2._settled(late, graph, 2.) == (multiple >= 2)
    assert checked == ([9] if multiple >= 2 else [])
    assert not built
