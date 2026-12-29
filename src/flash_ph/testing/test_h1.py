"""H0 and H1 of Rips and Čech filtrations: the steps that both share."""
import math

import numpy as np
import pytest
import torch

from flash_ph import automatic, cech_persistence, edges, graph, h1, late, planner, rips_persistence
from flash_ph.cech import Cech
from flash_ph.edges import pair_squares
from flash_ph.rips_h1 import Rips
from flash_ph.testing.reference import CLOUDS, INF, bars, cloud, exact_complex, full_complex

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

KINDS = {"rips": Rips, "cech": Cech}


@pytest.fixture(params=KINDS)
def kind(request):
    return request.param


def persistence(kind, x, r=INF, dim=1):
    return rips_persistence(x, 2 * r, dim) if kind == "rips" else cech_persistence(x, r, dim)


def radius(x, share):
    """Half a length that this share of the pairs stay below."""
    return INF if share == 1 else float(torch.pdist(x.double()).quantile(share)) / 2


def same(a, b):
    return all(torch.equal(u, v) for u, v in zip(a, b, strict=True))


def in_one_graph(monkeypatch, kind, x, r=INF):
    """Diagrams from a graph with all pairs, which needs no stopping rule."""
    with monkeypatch.context() as m:
        m.setattr(planner, "TRIAL_PAIRS", 1 << 60)
        return persistence(kind, x, r)


def record_graphs(monkeypatch):
    """Number of points, squared limit and number of edges for each graph."""
    graphs, build = [], planner.build_graph

    def spy(kind, points, limit):
        found = build(kind, points, limit)
        graphs.append((len(points), limit, len(found.length)))
        return found
    monkeypatch.setattr(planner, "build_graph", spy)
    return graphs


def start_small(monkeypatch):
    """Try a graph with 24 edges per point first, also for few points."""
    monkeypatch.setattr(planner, "TRIAL_PAIRS", 1)
    monkeypatch.setattr(planner, "_FIRST", (1, 24))


def start_with(monkeypatch, share):
    """Begin with a graph of this share of the pairs, whatever classes that leaves."""
    def first(late):
        lengths = planner.LengthSample(late.points, late.cutoff)
        limit = lengths.quantile(share * lengths.every)
        none = torch.empty((0, 2), dtype=torch.int32, device="cuda")
        if not late.usable or not 0 < limit < late.cutoff:
            return planner.InitialGraph(late.cutoff, none, none.new_empty(0, dtype=torch.float64),
                                        lengths, None)
        found = planner.build_graph(late.kind, late.points, limit)
        pairs, square = map(torch.cat, zip(*late.open_pairs(found, limit, INF)))
        square, order = square.sort()
        keep = late.witnesses(pairs[order], stop=True) < 0
        return planner.InitialGraph(limit, pairs[order][keep], square[keep], lengths, found)
    monkeypatch.setattr(planner, "initial_graph", first)


def always_scan(monkeypatch):
    """Never build a second graph."""
    beyond = h1._beyond
    monkeypatch.setattr(h1, "_beyond", lambda *a: beyond(*a[:-1], INF))


@pytest.mark.parametrize("name", CLOUDS)
def test_small_clouds_match_rational_arithmetic(kind, name):
    for seed in range(12):
        x = cloud(name, 4 + seed, 1 + seed % 4, seed)
        r = radius(x, [1, .3, .7][seed % 3])
        assert bars(persistence(kind, x, r)) == exact_complex(kind, x.cpu(), r)


@pytest.mark.parametrize("search", ["default", "no table", "no coordinates", "graphs", "scans"])
@pytest.mark.parametrize("name", CLOUDS)
def test_matches_the_full_complex(monkeypatch, kind, name, search):
    if search == "no table":
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
    elif search == "no coordinates":
        monkeypatch.setattr("flash_ph.cech.MAX_AXES", 0)
    elif search == "graphs":
        monkeypatch.setattr(h1, "_beyond", lambda *a: None)
        monkeypatch.setattr(planner, "_SAMPLE", 12)
    elif search == "scans":
        always_scan(monkeypatch)
        monkeypatch.setattr(late, "_SIZE", 16)
    for seed in range(7):
        x = cloud(name, 50 + 7 * seed, 1 + seed, 100 + seed)
        r = radius(x, [1, .1, .5][seed % 3])
        if search in ("graphs", "scans"):
            start_with(monkeypatch, [.02, .1, .25, .5, .8][seed % 5])
        assert bars(persistence(kind, x, r)) == full_complex(kind, x, r)


@pytest.mark.parametrize("name, d", [("sphere", 3), ("normal", 2), ("torus", 8)])
def test_later_pairs_are_skipped_once_no_class_is_left(monkeypatch, kind, name, d):
    x = cloud(name, 1500, d, 0)
    expected = in_one_graph(monkeypatch, kind, x)
    graphs = record_graphs(monkeypatch)
    start_small(monkeypatch)
    assert same(persistence(kind, x), expected)
    assert graphs[-1][1] < INF and graphs[-1][2] < 1500 * 1499 // 4


def test_distant_points_do_not_need_all_pairs(monkeypatch, kind):
    """Outliers and distant clusters are joined by some of the longest critical edges."""
    x = cloud("sphere", 1000, 3, 1)
    far = torch.cat((x, x.new_tensor([[50., 0, 0]]), x[:300] / 3 - 200))
    expected = in_one_graph(monkeypatch, kind, far)
    graphs = record_graphs(monkeypatch)
    start_small(monkeypatch)
    always_scan(monkeypatch)
    assert same(persistence(kind, far), expected)
    assert graphs[-1][1] < 1
    # Together, three distant parts start a class.
    far[1000] = far.new_tensor([-300, 100, 0])
    expected = in_one_graph(monkeypatch, kind, far)
    if kind == "cech":
        assert expected[1][-1, 0] > 180
    assert same(persistence(kind, far), expected)


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("far, left", [
    ({3: 100}, (19, 20)), ({0: 2. ** 42}, (19, 19)), ({7: 2. ** 85}, (19, 19)),
    ({1: 1e4, 0: 1e14, 9: 1e30}, (17, 18))])
def test_points_that_only_join(monkeypatch, kind, far, left, dim):
    """Points far away are left out. Čech simplices with them must have the same radius."""
    monkeypatch.setattr(automatic, "_MOST_FAR", 4)
    x, sizes = cloud("normal", 20, 3, 5), []
    for k, distance in far.items():
        x[k] = distance * x.new_tensor([1, -.5, .25])
    x = torch.cat((x, x[:3]))
    monkeypatch.setattr(automatic, "Late", lambda kind, points, cutoff:
                        sizes.append(len(points)) or late.Late(kind, points, cutoff))
    assert bars(persistence(kind, x, INF, dim)) == full_complex(kind, x, INF, max(dim, 1))[:dim + 1]
    assert sizes == [left[kind == "cech"]]


def test_one_distant_point_in_a_large_cloud(kind):
    x = cloud("uniform", 5000, 3, 0)
    core = persistence(kind, x[1:])
    for distance in (2. ** 42, 1e30):
        x[0] = distance
        found = persistence(kind, x)
        assert torch.equal(found[1], core[1]) and torch.equal(found[0][:-2], core[0][:-1])
        assert found[0][-2, 1] == np.float32(distance * math.sqrt(3) / (1 if kind == "rips" else 2))


def test_h0_from_the_shortest_pairs(monkeypatch, kind):
    """If they connect all points, no search for later critical pairs is needed."""
    searches, first = [], planner.initial_graph
    monkeypatch.setattr(planner, "initial_graph", lambda late: searches.append(late.n) or first(late))
    for name, d, count in (("sphere", 70, 0), ("clusters", 3, 1)):
        x = cloud(name, 3000, d, 0)
        expected = rips_persistence(x.cpu(), INF, 0)[0]
        found = persistence(kind, x, INF, 0)[0].cpu()
        assert torch.equal(found * (2 if kind == "cech" else 1), expected)
        assert len(searches) == count


def test_centre_with_too_many_neighbours(monkeypatch, kind):
    """The search of an edge may start at the end with the shorter list."""
    x = cloud("sphere", 300, 30, 0)
    x[0] = 0
    r = .54
    expected = persistence(kind, x, r)
    monkeypatch.setattr(graph, "_WIDTHS", (32, 64))
    assert same(persistence(kind, x, r), expected)


@pytest.mark.parametrize("far", [1e4, 1e7, 1e10])
def test_parts_at_a_very_large_distance(monkeypatch, kind, far):
    """A square far away, whose class is as large as the cloud or much larger."""
    x = cloud("uniform", 700, 2, 1)
    square = x.new_tensor([[0, 0], [1, 0], [0, 1], [1, 1]]) * 2. ** round(math.log2(far) - 13)
    x = torch.cat((x, square + x.new_tensor([far, 0])))
    expected = in_one_graph(monkeypatch, kind, x)
    assert float(expected[1].diff(dim=1).max()) > .1 * float(square.max())
    graphs = record_graphs(monkeypatch)
    start_small(monkeypatch)
    always_scan(monkeypatch)
    assert same(persistence(kind, x), expected)
    assert graphs[-1][1] < 1


def test_uneven_density(monkeypatch, kind):
    """Most points have no neighbours in the first graph, which only has edges in a small cube."""
    x = cloud("uniform", 4000, 3, 1)
    x[:900] = .5 + 1e-3 * x[:900]
    expected = in_one_graph(monkeypatch, kind, x)
    graphs = record_graphs(monkeypatch)
    assert same(persistence(kind, x), expected)
    assert graphs[0][1] < 1e-6 and graphs[-1][2] < 1_500_000


def test_cutoffs_beyond_all_values(monkeypatch, kind):
    x = cloud("uniform", 2500, 2, 3)
    expected = persistence(kind, x)
    graphs = record_graphs(monkeypatch)
    for r in (3., 1e13, 1e30, 1e200):
        assert same(persistence(kind, x, r), expected)
    assert all(limit < .1 for _, limit, _ in graphs)


@pytest.mark.parametrize("d", [64, 65])
def test_most_coordinates_of_a_scan(monkeypatch, kind, d):
    """With more than 64, there is only one graph, and results are the same."""
    x = cloud("circle", 600, 2, 5) @ cloud("normal", 2, d, 0)
    expected = in_one_graph(monkeypatch, kind, x)
    graphs = record_graphs(monkeypatch)
    start_small(monkeypatch)
    assert same(persistence(kind, x), expected)
    assert (graphs[0][1] < INF) == (d == 64)


def test_scans_that_give_up(monkeypatch, kind):
    """Too many parts of a link, or too many triangles, lead to a larger graph."""
    x = cloud("circle", 600, 2, 2)
    expected = in_one_graph(monkeypatch, kind, x)
    start_small(monkeypatch)
    monkeypatch.setattr("flash_ph.rips_h1._MARKED", 1)
    monkeypatch.setattr(late, "MOST_TRIANGLES", 1)
    monkeypatch.setattr(late.emit, "__defaults__", (1, *late.emit.__defaults__[1:]))
    found, beyond = [], h1._beyond
    monkeypatch.setattr(h1, "_beyond", lambda *a: found.append(beyond(*a)) or found[-1])
    assert same(persistence(kind, x), expected)
    assert None in found


def test_out_of_memory(monkeypatch, kind):
    def full(*args):
        raise torch.cuda.OutOfMemoryError
    monkeypatch.setattr(planner, "initial_graph", full)
    with pytest.raises(MemoryError, match="smaller cutoff"):
        persistence(kind, cloud("normal", 50, 2, 0))


def test_h1_does_not_depend_on_max_dim(kind):
    for name, n, d, share in (("normal", 300, 3, .2), ("sphere", 200, 3, 1), ("near-grid", 100, 4, 1)):
        x = cloud(name, n, d, 1)
        r = radius(x, share)
        found = (rips_persistence(x, 2 * r, 2) if kind == "rips" else cech_persistence(x, r, 2))
        assert same(found[:2], persistence(kind, x, r))


def test_loops_that_die_late(monkeypatch, kind):
    """A long loop without outliers."""
    x = cloud("circle", 800, 2, 2)
    monkeypatch.setattr(planner, "_SAMPLE", 100)
    start_small(monkeypatch)
    beyond = h1._beyond
    for r in (INF, .7):
        expected = in_one_graph(monkeypatch, kind, x, r)
        birth, death = expected[1][expected[1].diff(dim=1).argmax()].tolist()
        assert death > 3 * birth
        for most in (INF, -1):
            with monkeypatch.context() as m:
                graphs = record_graphs(m)
                m.setattr(h1, "_beyond", lambda *a, most=most: beyond(*a[:-1], most))
                assert same(persistence(kind, x, r), expected)
            last = [limit for n, limit, _ in graphs if n == 800][-1]
            last = math.sqrt(last) / 2 * (1 if kind == "cech" else 2)
            if r == .7 or most == INF:
                # The loop lives on, or a scan tells when it dies.
                assert last < death
            else:
                # A sample tells how long the loop lives.
                assert last > death * .999 and any(n == 100 for n, *_ in graphs)


@pytest.mark.parametrize("scan", [True, False])
def test_four_clusters_start_a_class_late(monkeypatch, kind, scan):
    x = cloud("normal", 800, 2, 3) * .05
    x += 5. * torch.tensor([[0, 0], [0, 1], [1, 1], [1, 0]]).cuda().repeat(200, 1)
    expected = in_one_graph(monkeypatch, kind, x)
    assert expected[1][-1, 0] > 2 and expected[1][-1, 1] > 3
    start_small(monkeypatch)
    if scan:
        always_scan(monkeypatch)
    else:
        monkeypatch.setattr(h1, "_beyond", lambda *a: None)
    assert same(persistence(kind, x), expected)


def test_limited_memory(monkeypatch, kind):
    """Without room for a larger graph, the scans have to do, whatever they take."""
    x = cloud("normal", 700, 3, 4)
    expected = in_one_graph(monkeypatch, kind, x)
    start_small(monkeypatch)
    monkeypatch.setattr(planner, "LARGE_PAIRS", 1000)
    monkeypatch.setattr(planner, "edge_budget", lambda points: 60_000)
    monkeypatch.setattr(late.Late, "work", lambda *a: INF)
    graphs = record_graphs(monkeypatch)
    assert same(persistence(kind, x), expected)
    assert max(size for _, _, size in graphs) <= 60_000
    monkeypatch.setattr(h1, "_beyond", lambda *a: None)
    with pytest.raises(MemoryError, match="smaller cutoff"):
        persistence(kind, x)


def test_scans_in_parts(monkeypatch, kind):
    x = cloud("normal", 600, 3, 4)
    expected = in_one_graph(monkeypatch, kind, x)
    start_with(monkeypatch, .05)
    always_scan(monkeypatch)
    parts, search = [], KINDS[kind].late_triangles
    monkeypatch.setattr(KINDS[kind], "late_triangles", staticmethod(
        lambda late, pairs: parts.append(len(pairs)) or search(late, pairs)))
    for rows in (1 << 26, 1 << 11, 1 << 8):
        monkeypatch.setattr(late, "_ROWS", rows)
        parts.clear()
        assert same(persistence(kind, x), expected)
        assert len(parts) == 1 if rows == 1 << 26 else len(parts) > 3


def test_empty_part_of_a_scan(monkeypatch, kind):
    """Every other point is in the middle of a circle. That half of the rows has no late pair."""
    angle = torch.arange(16) * math.pi / 8
    x = torch.zeros(33, 2)
    x[::2, 0] = torch.linspace(-.01, .01, 17)
    x[1::2] = torch.stack((angle.cos(), angle.sin()), 1)
    expected = in_one_graph(monkeypatch, kind, x.cuda())
    start_with(monkeypatch, .9)
    always_scan(monkeypatch)
    monkeypatch.setattr(late, "_ROWS", 32)
    assert same(persistence(kind, x.cuda()), expected)


def test_boundaries_in_parts(monkeypatch, kind):
    x = cloud("uniform", 400, 5, 5)
    expected = persistence(kind, x)
    parts, flow = [], h1._flow
    monkeypatch.setattr(h1, "_SLOTS", 4)
    monkeypatch.setattr(h1, "_MAX_ENTRIES", 200)
    monkeypatch.setattr(h1, "_flow", lambda *a: parts.append(len(a[1])) or flow(*a))
    assert same(persistence(kind, x), expected)
    assert len(parts) > 3 and min(parts) < max(parts)


def test_more_triangles_than_expected(monkeypatch, kind):
    """The first guess for the output is too small, so the search runs twice."""
    x = cloud("normal", 500, 12, 5)
    expected, sizes = persistence(kind, x), []

    def emit(launch, columns, device, capacity=1):
        def spy(*out):
            sizes.append(out[2])
            launch(*out)
        return late.emit(spy, columns, device, 1)
    monkeypatch.setattr(f"flash_ph.{Rips.__module__.split('.')[-1] if kind == 'rips' else 'cech'}"
                        ".emit", emit)
    assert same(persistence(kind, x), expected)
    # For Čech, a second search follows for a few edges.
    assert len(sizes) in (2, 4) and sizes[0] == 1 < sizes[1]


def test_links_beyond_the_search_width(monkeypatch, kind):
    monkeypatch.setattr(graph, "_WIDTHS", (32, 64))
    with pytest.raises(MemoryError, match="close to each other"):
        persistence(kind, cloud("normal", 600, 3, 4))


def test_many_equal_lengths(monkeypatch, kind):
    """Each point has 56 nearest neighbours, so no graph can have 24 edges per point."""
    x = torch.zeros(435, 30).cuda()
    x[torch.arange(435)[:, None], torch.combinations(torch.arange(30))] = 1
    expected = in_one_graph(monkeypatch, kind, x)
    graphs = record_graphs(monkeypatch)
    start_small(monkeypatch)
    assert same(persistence(kind, x), expected)
    assert graphs[0] == (435, pytest.approx(2), 435 * 28)


@pytest.mark.parametrize("extra", [False, True])
def test_circles_without_noise(monkeypatch, kind, extra):
    """Near neighbours settle no long pairs there, and all needed triangles nearly tie."""
    x = cloud("round", 1200, 2, 2)
    if extra:
        x = torch.cat((x, 3 + cloud("round", 300, 2, 3), x.new_tensor([[9., 9.]])))
    expected = in_one_graph(monkeypatch, kind, x)
    assert (expected[1].diff(dim=1) > .5).sum() == (2 if extra else 1)
    start_small(monkeypatch)
    if not extra:
        always_scan(monkeypatch)
    for lunes in (0, 1 << 60):
        monkeypatch.setattr(late, "_LUNES", lunes)
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        assert same(persistence(kind, x), expected)
        assert torch.cuda.max_memory_allocated() - before < 2e9


def test_no_edges(kind):
    x = torch.arange(3000.)[:, None].cuda()
    for r in (.2, .5):
        h0, h1_ = persistence(kind, x, r)
        assert h0[:, 1].isinf().all() and not len(h1_)
    h0, h1_ = persistence(kind, x, .50001)
    assert h0[:-1, 1].unique().tolist() == [.5 if kind == "cech" else 1.] and not len(h1_)
    assert [len(h) for h in persistence(kind, x[:1])] == [1, 0]


def test_values_beyond_float32(kind):
    """An error only if a pair below the cutoff is too long."""
    big = 3e38
    x = torch.tensor([[-big, 0], [big, 0], [0, 0]]).cuda()
    function = rips_persistence if kind == "rips" else cech_persistence
    for max_dim in (0, 1):
        h0 = function(x[:2], 4e38 if kind == "rips" else 2e38, max_dim=max_dim)[0]
        assert h0[:, 1].tolist() == [INF, INF]
        assert function(x, INF, max_dim=0)[0][:-1, 1].tolist() == [
            float(x[1, 0]) / (1 if kind == "rips" else 2)] * 2
        with pytest.raises(OverflowError, match="float32"):
            function(torch.tensor([[-big, -big], [big, big]]).cuda(), INF, max_dim=max_dim)


def test_repeated_points(kind):
    """Copies only add bars of length zero, and take no memory for simplices."""
    x = cloud("normal", 300, 2, 1)
    h0, h1_ = persistence(kind, x)
    copies = torch.cat((x, x[:200].repeat(500, 1)))
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    more = persistence(kind, copies)
    assert torch.cuda.max_memory_allocated() - before < 1e8
    assert torch.equal(more[1], h1_) and torch.equal(more[0][100_000:], h0)
    assert (more[0][:100_000] == 0).all()


def test_h0_alone(monkeypatch, kind):
    for name in CLOUDS:
        x = cloud(name, 1200, 3, 2)
        for r in (INF, radius(x, .2)):
            function = rips_persistence if kind == "rips" else cech_persistence
            r *= 2 if kind == "rips" else 1
            assert torch.equal(function(x, r, max_dim=0)[0], function(x, r)[0])


@pytest.mark.parametrize("owner", [False, True])
@pytest.mark.parametrize("name", ["normal", "grid", "sphere", "near-grid", "clusters", "torus",
                                  "scales"])
def test_open_pairs(kind, name, owner):
    """Pairs that near neighbours settle have a witness, or no needed triangle."""
    rules, settled = KINDS[kind], 0
    for d in (2, 4):
        x = cloud(name, 500, d, d).unique(dim=0)
        x = x[edges.spatial_order(x)].contiguous()
        limit = 4 * radius(x, .2) ** 2
        search = late.Late(rules, x, 4 * radius(x, .9) ** 2)
        pairs, square = map(torch.cat, zip(*search.open_pairs(
            planner.build_graph(rules, x, limit), limit, INF, owner)))
        assert torch.equal(square, pair_squares(x, *pairs.T)) and (pairs[:, 0] < pairs[:, 1]).all()
        assert (square >= limit).all() and (square < search.cutoff).all()
        every = torch.combinations(torch.arange(len(x), device="cuda")).int()
        length = pair_squares(x, *every.T)
        every = every[(length >= limit) & (length < search.cutoff)]
        assert owner or len(pairs) < .8 * len(every)
        if owner:
            # The rule of ALGORITHM.md, Section 3.2, for the best of all points.
            gone = every[~torch.isin(search.keys(*every.T), search.keys(*pairs.T))][::5]
            settled += len(gone)
            L = pair_squares(x, *gone.T)[:, None]
            a, b = (torch.cdist(x[end].double(), x.double()).square() / L for end in gone.long().T)
            depth, wide = (1 - a - b) / 2, (search.cutoff / L - 1).clamp_max(1 / 3)
            off = 0.25 - depth - (a - b).square() / 4
            wide = 3 if kind == "rips" else wide
            assert ((depth > 0) & (depth.square() > wide * off)).any(1).all()
        else:
            critical = every[search.witnesses(every, stop=True) < 0]
            assert torch.isin(search.keys(*critical.T), search.keys(*pairs.T)).all()
    assert settled > 20 or not owner


@pytest.mark.parametrize("name", ["normal", "near-grid", "grid", "clusters", "circle", "scales"])
def test_witnesses(monkeypatch, kind, name):
    """Against float64 sums for all points."""
    monkeypatch.setattr(late, "_SIZE", 32)
    x = cloud(name, 400, 3, 7).unique(dim=0)
    x = x[edges.spatial_order(x)].contiguous()
    n, search = len(x), late.Late(KINDS[kind], x, INF)
    i, j = pairs = torch.combinations(torch.arange(n, device="cuda")).int()[::5].T.contiguous()
    points = torch.arange(n, dtype=torch.int32, device="cuda")
    inside = torch.stack([KINDS[kind].is_witness(search, i, j, s.expand(len(i)).contiguous())
                          for s in points], 1)
    inside.scatter_(1, pairs.T.long(), False)
    total = torch.stack([pair_squares(x, i, s.expand(len(i)).contiguous())
                         + pair_squares(x, j, s.expand(len(i)).contiguous()) for s in points], 1)
    assert .01 < inside.any(1).double().mean() < 1
    for stop in (False, True):
        m = search.witnesses(pairs.T, stop).long()
        assert torch.equal(m >= 0, inside.any(1))
        found = (m >= 0).nonzero()[:, 0]
        assert inside[found, m[found]].all()
        if not stop:
            nearest = total.masked_fill(~inside, INF)[found].amin(1)
            assert torch.allclose(total[found, m[found]], nearest, rtol=1e-4)


def test_boundaries_match_their_definition(monkeypatch):
    """Random gradients, with sums that are too long for the kernel."""
    rng = torch.Generator().manual_seed(0)
    for E, share, T in ((40, .5, 0), (40, .5, 60), (3000, .3, 500), (3000, .01, 40),
                        (900, .3, 60_000)):
        faces = torch.stack([(torch.rand(E, generator=rng) * torch.arange(E)).long()
                             for _ in range(2)], 1).int()
        value = []
        for e in range(E):
            kind = float(torch.rand((), generator=rng))
            if e < 2 or kind < share:
                birth = e > 0 and kind < .7 * share
                faces[e] = torch.tensor([e if birth else E, E])
                value.append({e} if birth else set())
            else:
                a, b = faces[e].tolist()
                value.append(value[a] ^ value[b])
        faces = torch.cat((faces, torch.tensor([[E, E]], dtype=torch.int32)))
        triangles = torch.randint(E, (T, 3), generator=rng, dtype=torch.int32)
        expected = sorted(t << 32 | e for t, (a, b, c) in enumerate(triangles.tolist())
                          for e in value[a] ^ value[b] ^ value[c])
        for slots, most in ((32, 1 << 27), (4, 1 << 27), (4, 20 * T)):
            monkeypatch.setattr(h1, "_SLOTS", slots)
            monkeypatch.setattr(h1, "_MAX_ENTRIES", most)
            found = h1.boundaries(faces.cuda(), triangles.cuda())
            assert found.sort().values.tolist() == expected
