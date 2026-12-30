"""Rips H2 against full complexes and giotto-ph, and checks of both kernels."""
from collections import defaultdict
from functools import lru_cache
import math

import numpy as np
import pytest
import torch

from flash_ph import graph, h1, h2, rips_bits, rips_h2, rips_persistence
from flash_ph.edges import pair_squares
from flash_ph.rips_h1 import Rips
from flash_ph import planner
from flash_ph.testing.reference import CLOUDS, bars, cloud, exact_complex, full_complex

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("kind", CLOUDS)
def test_rational(kind):
    points = cloud(kind, 20, 3, 7)
    expected = exact_complex("rips", points.cpu(), max_dim=2)
    assert bars(rips_persistence(points, math.inf, 2)) == expected


@pytest.mark.parametrize("kind,d,cutoff", [
    ("sphere", 3, 2.), ("sphere", 4, 1.3), ("uniform", 6, 1.),
    ("grid", 3, math.sqrt(5)), ("near-grid", 4, 3.), ("clusters", 2, 1.),
    ("normal", 5, 3.), ("scales", 3, 1.), ("torus", 4, 4.), ("uniform", 70, 3.5),
])
def test_float64(kind, d, cutoff):
    points = cloud(kind, 40, d, 3)
    expected = full_complex("rips", points, cutoff / 2, max_dim=2)
    assert bars(rips_persistence(points, cutoff, 2)) == expected


@pytest.mark.parametrize("kind,n,d,cutoff", [
    ("uniform", 500, 3, .35), ("sphere", 360, 4, .85), ("grid", 275, 4, 2.5),
    ("normal", 400, 5, 2.1), ("torus", 256, 4, 2.), ("sphere", 145, 3, math.inf),
])
def test_giotto(kind, n, d, cutoff):
    points = cloud(kind, n, d, 6)
    expected = rips_persistence(points.cpu(), cutoff, 2, backend="giotto")
    found = rips_persistence(points, cutoff, 2)
    for a, b in zip(found, expected):
        assert torch.equal(a.cpu(), b)


def test_octahedron_at_both_lengths():
    eye = torch.eye(3, device="cuda")
    points = torch.cat((eye, -eye, eye[:2]))
    for cutoff in [0., math.sqrt(2), math.nextafter(math.sqrt(2), math.inf),
                   2., math.nextafter(2., math.inf)]:
        found = bars(rips_persistence(points, cutoff, 2))
        assert found == exact_complex("rips", points.cpu(), cutoff / 2, max_dim=2)
        if cutoff == 2.:
            assert found[-1] == [(np.float32(math.sqrt(2)), math.inf)]


def test_grid_shell():
    axis = torch.arange(-1., 2., device="cuda")
    grid = torch.cartesian_prod(axis, axis, axis)
    points = grid[grid.any(dim=1)]
    for cutoff in (2., math.nextafter(2., math.inf)):
        expected = full_complex("rips", points, cutoff / 2, max_dim=2)
        found = bars(rips_persistence(points, cutoff, 2))
        assert found == expected
        assert found[2] == [(np.float32(math.sqrt(2)), math.inf if cutoff == 2 else 2.)]


@pytest.mark.parametrize("n", [0, 1, 100])
def test_all_equal(n):
    points = torch.eye(n, max(1, n), device="cuda")
    for x in (points, torch.zeros_like(points)):
        h0, h1, h2 = rips_persistence(x, 2., 2)
        assert [len(h0), len(h1), len(h2)] == [n, 0, 0]
        assert h0[:, 1].isinf().sum() == min(1, n)


def test_unrepresentable_edges():
    eye = 2.e38 * torch.eye(3, device="cuda")
    points = torch.cat((eye, -eye))
    assert rips_persistence(points, 3.5e38, 2)[2][:, 1].tolist() == [math.inf]
    with pytest.raises(OverflowError, match="float32"):
        rips_persistence(points, math.inf, 2)


def test_wide_link():
    # Two orthogonal regular simplices. All edges between them are shorter
    # than pq. Edges within either simplex are longer. The link is K(m,m).
    m = 41
    part = torch.eye(m) - 1 / m
    ends = torch.tensor([[.703], [-.703]])
    x = torch.block_diag(part, part, ends).cuda()
    h2 = rips_persistence(x, 1.41, 2)[-1]
    assert len(h2) == (m - 1) ** 2
    assert h2.unique(dim=0).shape[0] == 1
    assert h2[0, 1] == 2 * ends[0, 0].cuda()


def _use_bits(monkeypatch, held=128):
    """Search all links with rows of bits, with some matrices at a time."""
    monkeypatch.setattr(rips_h2, "_BIT_WORK", 0)
    monkeypatch.setattr(rips_bits, "FIRST", 2)
    monkeypatch.setattr(rips_bits, "_BIT_GRAPHS", held)


def _search(points):
    g = planner.build_graph(Rips, points, math.inf)
    ends = g.ends(slice(len(g.length)))
    rank = {pair: i for i, (p, q) in enumerate(ends.tolist()) for pair in [(p, q), (q, p)]}
    return g, ends, rank, rips_h2.search(g, ends, math.inf, len(ends) + 1)


def _components(vertices, rank, e):
    """Components of the induced graph on vertices with edge ranks below e."""
    left = set(vertices)
    while left:
        part = {left.pop()}
        front = part
        while front:
            front = {y for y in left if any(rank[x, y] < e for x in front)}
            left -= front
            part |= front
        yield part


@pytest.mark.parametrize("held", [0, 128, 5])
@pytest.mark.parametrize("kind,n,d", [("uniform", 36, 5), ("grid", 35, 3), ("sphere", 132, 3)])
def test_link_forest(monkeypatch, kind, n, d, held):
    if held:
        _use_bits(monkeypatch, held)
    points = cloud(kind, n, d, 5).unique(dim=0)
    g, ends, rank, search = _search(points)
    root, start, tree = (t.tolist() for t in search[1:4])
    extra = defaultdict(list)
    for e, x, y in search.cells.tolist():
        extra[e, x].append(y)
    faces = search.edges.faces.tolist()
    triangles = search.edges.triangles.tolist()
    found = []
    for e, (p, q) in enumerate(ends.tolist()):
        link = {x for x in range(g.n) if x not in (p, q) and max(rank[p, x], rank[q, x]) < e}
        a = root[e]
        if not link:
            assert a == -1 and faces[e] == [-1, -1]
            continue
        assert a in link and set(faces[e]) == {rank[p, a], rank[q, a]}
        seen = {x for x in link if x == a or rank[a, x] < e}
        begin, count = start[e]
        for edge, x, parent in tree[begin:begin + count]:
            assert edge == e and x in link - seen
            older = {y for y in seen if rank[x, y] < e}
            kept = extra.pop((e, x), [])
            if parent < 0:
                assert not any(rank[u, v] < e for u in link - seen for v in seen)
                found.append(~parent)
                assert triangles[~parent] == [e, rank[p, x], rank[q, x]]
            else:
                kept.append(parent)
            parts = list(_components(older, rank, e))
            assert len(kept) == len(parts)
            assert all(len(set(kept) & part) == 1 for part in parts)
            seen.add(x)
        assert seen == link
    assert not extra and sorted(found) == list(range(len(triangles)))


def test_triangle_flow():
    """Lift the whole fundamental cycle of each chord and project its suspension."""
    g, ends, rank, search = _search(cloud("sphere", 51, 4, 1))
    actual = h2._flow(g, ends, search, search.cells)
    assert len(actual)
    root = search.root.tolist()
    parent = {(e, x): y for e, x, y in search.tree.tolist() if e >= 0}
    pairs = ends.tolist()

    @lru_cache(None)
    def project(i, j, k):
        e, x = max((rank[i, j], k), (rank[i, k], j), (rank[j, k], i))
        if x == root[e]:
            return set()
        y = parent.get((e, x), root[e])
        if y < 0:
            return {~y}
        p, q = pairs[e]
        return project(p, q, y) ^ project(p, x, y) ^ project(q, x, y)

    expected = []
    for col, (e, x, y) in enumerate(search.cells.tolist()):
        cycle = [(x, y)]
        for v in (x, y):
            while v != root[e]:
                w = parent.get((e, v), root[e])
                if w < 0:
                    break
                cycle.append((v, w))
                v = w
        column = set()
        for p in pairs[e]:
            for i, j in cycle:
                column ^= project(p, i, j)
        expected.extend((col << 32) | t for t in column)
    assert actual.tolist() == sorted(expected)


def test_retry_only_overflowed_columns(monkeypatch):
    """Discard partial answers and restore column numbers after two compactions."""
    g, ends, _, search = _search(cloud("sphere", 51, 4, 1))
    monkeypatch.setattr(h2, "_STACK", 8192)
    expected = h2._flow(g, ends, search, search.cells)
    sources = torch.unique_consecutive(expected >> 32)
    assert len(sources) >= 2
    cells = search.cells[sources[torch.arange(9, device=ends.device) % len(sources)]]
    expected = h2._flow(g, ends, search, cells)
    calls = []
    run = h2.kernels.flow.run

    def overflow(*args, **kwargs):
        result = run(*args, **kwargs)
        stack, size, lost = args[-3:]
        assert not int(lost[0])
        ids = args[-4]
        wanted = [None, [1, 4, 5, 7], [1, 7]][len(calls)]
        if wanted is None:
            assert ids is None
        else:
            assert ids.tolist() == wanted
            assert torch.equal(args[0], cells[ids])
        calls.append((len(stack), size))
        if len(calls) <= 2:
            # A partial column can have valid terminal hits before it overflows.
            bad = [1, 4, 5, 7] if len(calls) == 1 else [0, 3]
            lost[0] = 1
            for col in bad:
                lost[1 + col] = 1
                stack[col, 0] = ~((col << 32) | 1234567)
        return result

    monkeypatch.setattr(h2.kernels.flow, "run", overflow)
    monkeypatch.setattr(h2, "_FULL_RETRY", 0)
    assert torch.equal(h2._flow(g, ends, search, cells), expected)
    assert calls == [(9, 8192), (4, 16384), (2, 32768)]


def test_mixed_stack_limits(monkeypatch):
    g, ends, _, search = _search(cloud("sphere", 80, 5, 2))
    cells = search.cells
    assert len(cells) > 32
    monkeypatch.setattr(h2, "_FULL_RETRY", 0)
    monkeypatch.setattr(h2, "_STACK", 8192)
    expected = h2._flow(g, ends, search, cells)
    run = h2.kernels.flow.run
    launches = []

    def traced(*args, **kwargs):
        result = run(*args, **kwargs)
        stack, size, lost = args[-3:]
        failures = int(lost[1:].sum())
        assert bool(lost[0]) == bool(failures)
        assert len(stack) <= max(1, h1._MAX_ENTRIES // size)
        launches.append((len(stack), failures))
        return result

    monkeypatch.setattr(h2, "_STACK", 4)
    monkeypatch.setattr(h1, "_MAX_ENTRIES", 128)
    monkeypatch.setattr(h2.kernels.flow, "run", traced)
    assert torch.equal(h2._flow(g, ends, search, cells), expected)
    assert any(0 < bad < total for total, bad in launches)
    assert any(bad == total for total, bad in launches)
    assert sum(total - bad for total, bad in launches) == len(cells)


@pytest.mark.parametrize("room", [31, 32])
def test_whole_stack_retry_limit(monkeypatch, room):
    # Two columns at the next capacity take exactly 32 entries.
    g, ends, _, search = _search(cloud("sphere", 51, 4, 1))
    cells = search.cells[:2]
    assert len(cells) == 2
    monkeypatch.setattr(h2, "_STACK", 8)
    monkeypatch.setattr(h2, "_FULL_RETRY", room)
    calls = []

    def fake(*args, **kwargs):
        ids, stack, size, lost = args[-4:]
        calls.append((len(stack), size))
        if size == 8:
            lost[0] = lost[2] = 1
            stack[0, 0] = ~1
            stack[1, 0] = ~((1 << 32) | 99)
        else:
            columns = torch.arange(2, device=ends.device) if ids is None else ids
            stack[:, 0] = ~((columns << 32) | (columns + 1))

    monkeypatch.setattr(h2.kernels.flow, "run", fake)
    assert h2._flow(g, ends, search, cells).tolist() == [1, (1 << 32) | 2]
    assert calls == [(2, 8), (1 if room < 32 else 2, 16)]


def test_join_nonconsecutive_columns():
    def column(index, count):
        return (index << 32) + torch.arange(count, device="cuda")
    a, b, c = column(1, 517), column(3, 1), column(8, 259)
    merged = h2._join_columns([b, torch.cat((a, c))], 10)
    assert torch.equal(merged, torch.cat((a, b, c)))


def test_small_limits(monkeypatch):
    """Force a second emission, stack growth and binary searches."""
    points = cloud("sphere", 30, 4, 5)
    expected = full_complex("rips", points, max_dim=2)
    calls = []
    emit = rips_h2.emit

    def small(launch, columns, device, capacity):
        def counted(out, count, size):
            calls.append(size)
            launch(out, count, size)
        return emit(counted, columns, device, 1)

    stacks = []
    run = h2.kernels.flow.run

    def traced(*args, **kwargs):
        stacks.append((len(args[0]), args[-2]))
        return run(*args, **kwargs)

    monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
    monkeypatch.setattr(h1, "_MAX_ENTRIES", 16)
    monkeypatch.setattr(h2.kernels.flow, "run", traced)
    monkeypatch.setattr(h2, "_STACK", 4)
    monkeypatch.setattr(rips_h2, "emit", small)
    assert bars(rips_persistence(points, math.inf, 2)) == expected
    assert len(calls) == 2 and calls[1] > 1
    assert stacks[-1][1] > stacks[0][1]
    assert sum(size == stacks[-1][1] for count, size in stacks) > 1


def test_vertex_numbers_above_16_bits():
    eye = torch.eye(3, device="cuda")
    far = eye.new_zeros((65536, 3))
    far[:, 0] = -10 * (torch.arange(len(far), device="cuda") + 1)
    points = torch.cat((far, eye, -eye))
    h0, h1, h2 = rips_persistence(points, 2., 2)
    assert int(h0[:, 1].isinf().sum()) == len(far) + 1
    assert not len(h1)
    assert h2.tolist() == [[np.float32(math.sqrt(2)), math.inf]]


@pytest.mark.parametrize("case", ["sphere", "outliers", "unsure", "limited", "unproven"])
def test_stop(monkeypatch, case):
    if case == "sphere":
        points = cloud("sphere", 210, 3, 1)
    else:
        # Two outliers. Their late edges are needed for H0.
        points = cloud("uniform", 150, 2, 12)
        points = torch.cat((points, points.new_tensor([[0, 20.], [15., 0.]])))
    expected = rips_persistence(points, math.inf, 2)
    reduce = h2._reduce
    sizes, live, tails = [], [], []

    def traced(g, limit, late, tail, later):
        result = reduce(g, limit, late, tail, later)
        sizes.append(len(g.length))
        live.append(int(result[-1][:, 1].isinf().sum()))
        tails.append(len(tail))
        return result

    if case == "unsure":
        # Each link seems to have a second part, which is searched again then.
        def unsure(late, pairs):
            m = late.witnesses(pairs)
            corners = torch.cat((pairs, m[:, None]), 1)[m >= 0]
            return corners, pair_squares(late.points, *corners[:, :2].T)
        monkeypatch.setattr(Rips, "late_triangles", staticmethod(unsure))
    elif case == "limited":
        # Then the H1 search in the graph of all pairs has to prove it.
        monkeypatch.setattr(h1, "_beyond", lambda *args: None)
    elif case == "unproven":
        monkeypatch.setattr(h2, "_settled", lambda *args: False)
    monkeypatch.setattr(planner, "TRIAL_PAIRS", 32)
    monkeypatch.setattr(planner, "_FIRST", (128, 6))
    monkeypatch.setattr(h2, "_reduce", traced)
    found = rips_persistence(points, math.inf, 2)
    assert bars(found) == bars(expected)
    assert sizes == sorted(set(sizes)) and live[-1] == 0
    full = len(points) * (len(points) - 1) // 2
    if case == "unproven":
        assert sizes[0] < sizes[-1] == full
    else:
        assert sizes[-1] < full
        assert live[0] > 0 if case == "sphere" else tails[-1] >= 2


def test_sample_bound_and_cutoff(monkeypatch):
    """The last death in a sample is rounded up, but the graph must not pass the cutoff."""
    points = cloud("sphere", 1000, 3, 1)
    bounds, limits = [], []
    last_death, reduce = planner.last_death, h2._reduce

    def bound(*args):
        bounds.append(last_death(*args))
        return bounds[-1]

    def traced(g, limit, late, *args):
        limits.append((limit, late.cutoff))
        return reduce(g, limit, late, *args)

    with monkeypatch.context() as patch:
        patch.setattr(planner, "TRIAL_PAIRS", 32)
        patch.setattr(planner, "_FIRST", (40_000, 6))
        patch.setattr(planner, "_SAMPLE", 100)
        patch.setattr(planner, "last_death", bound)
        patch.setattr(h2, "_reduce", traced)
        rips_persistence(points, math.inf, 2)
        above = np.float32(math.sqrt(bounds[-1]))
        cutoff = (float(above) + float(np.nextafter(above, np.float32(0)))) / 2
        found = rips_persistence(points, cutoff, 2)
    assert len(bounds) == 2 and bounds[-1] > cutoff ** 2
    assert all(limit <= most for limit, most in limits)
    assert bars(found) == bars(rips_persistence(points, cutoff, 2))


@pytest.mark.parametrize("case", ["at the limit", "later"])
def test_equal_lengths(monkeypatch, case):
    """Lengths that are equal in float32, or in float64, may have several orders."""
    if case == "later":
        # The first four points have the same distances up to rounding, and form a loop.
        points, limit = torch.zeros(7, 7), 1.9
        points[:4, :4] = torch.eye(4)
        points[:4, 4:6] = torch.tensor([[1., 0], [-1, 0], [0, 1], [0, -1]]) / 8192
        points[4:, 6] = 3 + torch.arange(3) / 16
    else:
        # The diagonals of a rectangle are longer than the limit, but equal it in float32.
        square = torch.tensor([[0., 0], [1, 0], [0, 1], [1, 1], [.5, .5]])
        wide = square[:4].clone()
        wide[[0, 2], 0] = -1e-9
        points, limit = torch.cat((wide, square + 100)), 2 + 1e-10

    def first(late):
        g = planner.build_graph(Rips, late.points, limit)
        pairs, square = map(torch.cat, zip(*late.open_pairs(g, limit, 1 << 10)))
        critical = late.witnesses(pairs) < 0
        square, order = square[critical].sort(stable=True)
        return planner.InitialGraph(limit, pairs[critical][order], square,
                                    planner.LengthSample(late.points, late.cutoff), g)

    monkeypatch.setattr(planner, "initial_graph", first)
    for beyond in (h1._beyond, lambda *args: None):
        monkeypatch.setattr(h1, "_beyond", beyond)
        found = bars(rips_persistence(points.cuda(), 2., 2))
        assert found == exact_complex("rips", points, 1., max_dim=2)


@pytest.mark.parametrize("held", [128, 5])
@pytest.mark.parametrize("kind,n,d,cutoff", [
    ("sphere", 145, 3, math.inf), ("normal", 130, 6, 2.5), ("grid", 100, 3, math.inf),
    ("near-grid", 90, 3, math.inf), ("round", 100, 2, math.inf), ("torus", 120, 4, 2.2),
    ("clusters", 120, 3, math.inf)])
def test_rows_of_bits(monkeypatch, kind, n, d, cutoff, held):
    points = cloud(kind, n, d, 6)
    expected = rips_persistence(points.cpu(), cutoff, 2, backend="giotto")
    _use_bits(monkeypatch, held)
    for a, b in zip(rips_persistence(points, cutoff, 2), expected):
        assert torch.equal(a.cpu(), b)


@pytest.mark.parametrize("held", [160, 2])
def test_sample_batch_reuse_and_retry(monkeypatch, held):
    """The first full pass uses the last batch first. A forced retry must visit every edge."""
    eye = torch.eye(3, device="cuda")
    points = torch.cat((eye, -eye))
    expected = full_complex("rips", points.cpu(), math.inf, 2)
    _use_bits(monkeypatch, held)
    monkeypatch.setattr(rips_bits, "FIRST", 1)
    monkeypatch.setattr(rips_bits, "RATIO", 1.25)
    monkeypatch.setattr(rips_h2, "_MANY", 0)
    monkeypatch.setattr(rips_h2, "_SAMPLE", 3)
    builds, capacities = [], []
    bit_rows, emit = rips_h2.bit_rows, rips_h2.emit

    def traced(g):
        builds.append(0)
        for batch in bit_rows(g):
            builds[-1] += 1
            yield batch

    def small(launch, columns, device, capacity):
        def counted(out, count, size):
            capacities.append(size)
            launch(out, count, size)
        return emit(counted, columns, device, 1)

    monkeypatch.setattr(rips_h2, "bit_rows", traced)
    monkeypatch.setattr(rips_h2, "emit", small)
    assert bars(rips_persistence(points, math.inf, 2)) == expected
    assert len(capacities) == 2 and capacities[1] > 1
    # Six intervals between the seven bounds fit in one or three batches.
    assert builds == ([1] if held == 160 else [3, 2, 3])


def test_output_is_sized_by_a_sample(monkeypatch):
    """Noise around a torus leaves many points that the first one does not see."""
    g = torch.Generator().manual_seed(0)
    angle = 2 * math.pi * torch.rand(1500, 2, generator=g)
    points = torch.cat((angle.cos(), angle.sin()), 1) + .15 * torch.randn(1500, 4, generator=g)
    # The full graph has 1,124,250 edges. Both calls would otherwise sample.
    with monkeypatch.context() as control:
        control.setattr(rips_h2, "_MANY", 1 << 62)
        expected = rips_persistence(points.cuda(), math.inf, 2)
    sizes, real = [], rips_h2.emit

    def emit(launch, columns, device, capacity):
        out = real(launch, columns, device, capacity)
        sizes.append((len(out), capacity))
        return out

    monkeypatch.setattr(rips_h2, "emit", emit)
    monkeypatch.setattr(rips_h2, "_BIT_WORK", 0)
    for a, b in zip(rips_persistence(points.cuda(), math.inf, 2), expected):
        assert torch.equal(a, b)
    assert sizes
    assert all(size <= capacity for size, capacity in sizes)
    # Neither more than needed, if there is much.
    assert all(capacity <= 1.3 * size for size, capacity in sizes if size > 1 << 18)


def test_width_limit(monkeypatch):
    """The same dense graph with rows of bits, lists and insufficient list width."""
    points = cloud("sphere", 145, 3, 6)
    _use_bits(monkeypatch)
    expected = rips_persistence(points, math.inf, 2)
    monkeypatch.setattr(rips_h2, "_BIT_WORK", 1 << 62)
    assert bars(rips_persistence(points, math.inf, 2)) == bars(expected)
    monkeypatch.setattr(graph, "_WIDTHS", (32,))
    with pytest.raises(MemoryError, match="close to each other"):
        rips_persistence(points, math.inf, 2)
