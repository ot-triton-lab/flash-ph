"""Edges and triangles of Čech filtrations, against their definition, and extreme inputs."""
from fractions import Fraction
from itertools import combinations, permutations
import math

import numpy as np
import pytest
import torch

from flash_ph import cech, cech_persistence, edges, planner, rips_persistence
from flash_ph.cech import Cech
from flash_ph.edges import pair_squares
from flash_ph.late import Late
from flash_ph.testing.reference import INF, bars, cloud, exact_complex, full_complex

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

SQUARE = [(0, 0), (1, 0), (0, 1), (1, 1)]
TRIANGLE = [(0, 0), (10, 0), (5, 6)]


def test_square_and_triangle():
    h0, h1_ = cech_persistence(np.array(SQUARE, np.float32))
    assert h0.tolist() == [[0, 0.5]] * 3 + [[0, INF]]
    assert h1_.tolist() == [[0.5, float(np.float32(math.sqrt(0.5)))]]
    # Rips fills an equilateral triangle at once, Čech at its circumradius.
    triangle = np.array([[0, 0], [1, 0], [0.5, math.sqrt(0.75)]], np.float32)
    torch.testing.assert_close(
        cech_persistence(triangle)[1].cpu(), torch.tensor([[0.5, 1 / math.sqrt(3)]]))


def test_scale_and_cutoff():
    x = torch.rand(300, 3, generator=torch.Generator().manual_seed(1)).cuda()
    full = cech_persistence(x)
    for power in (-30, 30):
        for a, b in zip(full, cech_persistence(x * 2.0 ** power)):
            assert torch.equal(a * 2.0 ** power, b)
    r = 0.09
    h0, h1_ = cech_persistence(x, r)
    expected = full[1][full[1][:, 0] < r]
    assert bars([h1_]) == bars([torch.where(expected < r, expected, torch.inf)])
    torch.testing.assert_close(h0, rips_persistence(x, 2 * r, max_dim=0)[0] / 2)


@pytest.mark.parametrize("tables", [True, False])
@pytest.mark.parametrize("marked", ["complete", "extra", "partial", "tied", "one_missing"])
def test_lens_positions_match_lookup(monkeypatch, tables, marked):
    """Marked pairs beyond the limit still occupy slots in the vertex lists."""
    from flash_ph import graph

    if not tables:
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
    x = cloud("uniform", 65, 5, 3)
    if marked == "tied":
        index = torch.arange(65, device="cuda")
        x = torch.stack((index // 10, index % 10), 1).float()
    limit = .65 if marked in ("extra", "partial") else INF
    if marked == "one_missing":
        length = planner.build_graph(Cech, x, INF).length
        limit = float(length[-2:].mean())
    if marked == "extra":
        tiles = planner.tiles(x, INF)
        g = graph.build(tiles, x, lambda i, j: pair_squares(x, i, j, limit))
        assert len(g.length) < len(g.order)
    else:
        g = planner.build_graph(Cech, x, limit)
    full = marked not in ("partial", "one_missing")
    if marked == "one_missing":
        assert len(g.order) == len(x) * (len(x) - 1) // 2 - 1
    assert (len(g.order) == len(x) * (len(x) - 1) // 2) == full
    assert bool(len(g.table)) == tables
    # Force second-pass work independently of whether the coordinates lie on a sphere.
    monkeypatch.setattr(cech, "_CENTRAL", 1)
    monkeypatch.setattr(cech, "_MOST", 0)
    launch = cech.kernels.lens
    observed = set()

    class Generic:
        def __getitem__(self, grid):
            def invoke(*args, **kwargs):
                assert kwargs["FULL_ROWS"] == full
                observed.add(kwargs["EXACT"])
                kwargs["FULL_ROWS"] = False
                return launch[grid](*args, **kwargs)
            return invoke

    actual = Cech.search(g, limit, len(g.length))
    monkeypatch.setattr(cech.kernels, "lens", Generic())
    expected = Cech.search(g, limit, len(g.length))
    assert observed == {False, True}
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


def test_lens_on_tied_squares_at_two_scales(monkeypatch):
    """Keep the same two loops when all cross-component marks fail the cutoff."""
    from flash_ph import graph, h1

    side = 2. ** 48
    small = torch.tensor(SQUARE, dtype=torch.float32, device="cuda")
    x = torch.cat((small, (small + 4) * side))
    limit = 3 * side ** 2
    # Force every edge through the lens search, once per scale band.
    monkeypatch.setattr(cech, "MAX_AXES", 0)
    settle, bands = cech._settle, []

    def observed(g, faces, begin, end, cutoff):
        bands.append((begin, end))
        return settle(g, faces, begin, end, cutoff)

    monkeypatch.setattr(cech, "_settle", observed)
    for marked, count in [(limit, 12), (INF, 28)]:
        bands.clear()
        tiles = planner.tiles(x, marked)
        g = graph.build(tiles, x, lambda i, j: pair_squares(x, i, j, limit))
        assert len(g.order) == count and len(g.length) == 12
        search = Cech.search(g, limit, len(g.length) + 1)
        assert bands == [(6, 12), (0, 6)]
        pairs = h1.pair_edges(g, g.order.new_empty((0, 2)), g.length[:0], search)
        bars = h1.intervals(pairs.birth, pairs.killer, pairs.value)
        # Internal filtration values are squared diameters.
        assert bars[bars[:, 0] < bars[:, 1]].tolist() == [[1., 2.], [side ** 2, 2 * side ** 2]]


def test_rejects_invalid_arguments():
    x = torch.rand(4, 2)
    for kwargs in ({"max_radius": -1}, {"max_radius": math.nan}, {"max_dim": 3}):
        with pytest.raises(ValueError):
            cech_persistence(x, **kwargs)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        cech_persistence(x)


def _ball(square, *points):
    """Squared diameter of the smallest ball around three points."""
    a, b, c = sorted(Fraction(square[e]) for e in combinations(points, 2))
    return c if a + b <= c else 4 * a * b * c / (4 * a * b - (a + b - c) ** 2)


def _check_left_out(count, square, listed, limit):
    """Any other triangle is obtuse, too large, or the sum of three earlier ones.

    Triangles with equal balls that differ in one point are ordered by that point.
    """
    for points in combinations(range(count), 3):
        sides = sorted(square.get(e, INF) for e in combinations(points, 2))
        if points in listed or sides[2] == INF or (
                Fraction(sides[0]) + Fraction(sides[1]) <= sides[2]):
            continue
        value = _ball(square, *points)
        assert value >= limit * (1 - 1e-9) or any(
            all((a, c) in square for a in points)
            and all((_ball(square, *(b for b in points if b != a), c), c) < (value, a)
                    for a in points)
            for c in range(count) if c not in points)


def _squares(ends, value):
    square = {}
    for (i, j), v in zip(ends, value.tolist()):
        square[i, j] = square[j, i] = v
    return square


@pytest.mark.parametrize("axes", [0, 64])
@pytest.mark.parametrize("name, share", [
    ("normal", 1), ("normal", .3), ("grid", 1), ("grid", .4), ("sphere", 1), ("near-grid", 1),
    ("scales", 1), ("torus", .2), ("line", 1), ("round", 1)])
def test_edges_and_triangles_match_their_definition(monkeypatch, name, share, axes):
    monkeypatch.setattr(cech, "MAX_AXES", axes)
    for d in (2, 3, 6):
        x = cloud(name, 28, d, d).unique(dim=0)
        limit = INF if share == 1 else float(torch.pdist(x.double()).quantile(share)) ** 2
        graph = planner.build_graph(Cech, x, limit)
        E = len(graph.length)
        faces, triangles, ball = Cech.search(graph, limit, E + 1)
        ends = [tuple(ab) for ab in graph.ends(slice(E)).tolist()]
        square = _squares(ends, graph.length)
        rank = {ab: e for e, ab in enumerate(ends)}
        for e, (p, q) in enumerate(ends):
            inside = [m for m in range(len(x)) if (p, m) in square and (q, m) in square
                      and square[p, m] + square[q, m] < square[p, q] * (1 - cech.margin(d))]
            u, v = faces[e].tolist()
            if inside:
                # Both edges to one inner point are shorter.
                m, = set(ends[u]) & set(ends[v])
                assert m in inside and max(u, v) < e
                assert {u, v} == {rank[min(a, m), max(a, m)] for a in (p, q)}
            else:
                assert u == v == -1
        listed = set()
        for (a, b, c), value in zip(triangles.tolist(), ball.tolist()):
            points = tuple(sorted(set(ends[a]) | set(ends[b]) | set(ends[c])))
            assert len(points) == 3 and a > max(b, c)
            assert value == pytest.approx(float(_ball(square, *points)), rel=1e-9)
            assert value < limit
            listed.add(points)
        assert len(listed) == len(triangles) and (ball.diff() >= 0).all()
        _check_left_out(len(x), square, listed, limit)


@pytest.mark.parametrize("most", [0, 8])
def test_balls_that_float32_cannot_order(monkeypatch, most):
    """Nearly all triangles would be needed without an order of these balls."""
    monkeypatch.setattr(cech, "_MOST", most)
    for seed in range(4):
        x = cloud("round", 120, 2 + seed, seed)
        graph = planner.build_graph(Cech, x, INF)
        triangles, value = Cech.search(graph, INF, len(graph.length) + 1)[1:]
        acute = value > graph.length[triangles[:, 0].long()] * (1 + 1e-5)
        assert int(acute.sum()) < 5000 < 120 * 119 * 118 // 24


@pytest.mark.parametrize("name", ["round", "normal", "sphere", "near-grid"])
def test_settled_pairs_have_no_needed_triangles(monkeypatch, name):
    monkeypatch.setattr(cech, "_MANY", 0)
    for seed in range(4):
        x = cloud(name, 40, 2, seed).unique(dim=0)
        x = x[edges.spatial_order(x)].contiguous()
        pairs = torch.combinations(torch.arange(len(x), device="cuda")).int()
        length = pair_squares(x, *pairs.T)
        value = Cech.late_triangles(Late(Cech, x, INF), pairs)[1]
        # In the middle of the triangles, which nearly tie for points on a circle.
        cutoff = float(value.sort().values[len(value) // 2])
        late, pairs, length = Late(Cech, x, cutoff), pairs[length < cutoff], length[length < cutoff]
        left = Cech.settle(late, pairs)
        assert 0 < len(left) < len(pairs)
        listed = {tuple(sorted(c)) for c in Cech.late_triangles(late, left)[0].tolist()}
        _check_left_out(len(x), _squares(map(tuple, pairs.tolist()), length), listed, cutoff)


@pytest.mark.parametrize("name", ["normal", "grid", "sphere", "near-grid", "clusters", "circle"])
def test_late_triangles_match_their_definition(monkeypatch, name):
    monkeypatch.setattr("flash_ph.late._SIZE", 16)
    for seed in range(3):
        x = cloud(name, 40, 2 + seed, seed).unique(dim=0)
        cutoff = [INF, 1, 4][seed] * float(torch.pdist(x.double()).median()) ** 2
        pairs = torch.combinations(torch.arange(len(x), device="cuda")).int()
        pairs = pairs[pair_squares(x, *pairs.T) < cutoff]
        corners, ball = Cech.late_triangles(Late(Cech, x, cutoff), pairs)
        square = _squares(map(tuple, pairs.tolist()), pair_squares(x, *pairs.T))
        listed = {tuple(sorted(c)) for c in corners.tolist()}
        assert len(listed) == len(corners)
        for c, value in zip(corners.tolist(), ball.tolist()):
            assert value == pytest.approx(float(_ball(square, *c)), rel=1e-9) and value < cutoff
            assert square[c[0], c[1]] >= max(square[c[0], c[2]], square[c[1], c[2]])
        _check_left_out(len(x), square, listed, cutoff)


def test_cones_leave_room_for_rounding():
    """A point at 1e-12 of a corner is inside the ball of a triangle by less than float64 can tell."""
    eps, k = 1e-12, 1e-5
    x = torch.tensor([[1, 0, 1], [0, 0, 0], [1, 1, 0],
                      [2 * k * eps, (1 + k) * eps, (k - 1) * eps]], device="cuda")
    expected = full_complex("cech", x)
    assert expected[1] == [(np.float32(math.sqrt(1 / 2)), np.float32(math.sqrt(2 / 3)))]
    for order in permutations(range(4)):
        assert bars(cech_persistence(x[list(order)])) == expected


@pytest.mark.parametrize("name", ["normal", "grid", "sphere", "near-grid", "clusters", "circle"])
def test_critical_triangles_have_no_inner_point(monkeypatch, name):
    """For H2, only points inside its ball rule out a triangle that is not obtuse."""
    monkeypatch.setattr("flash_ph.late._SIZE", 16)
    for seed in range(3):
        x = cloud(name, 60, 2 + seed, seed).unique(dim=0)
        cutoff = [INF, 1, 4][seed] * float(torch.pdist(x.double()).median()) ** 2
        pairs = torch.combinations(torch.arange(len(x), device="cuda")).int()
        found = Cech.critical_triangles(Late(Cech, x, cutoff), pairs[pair_squares(x, *pairs.T) < cutoff])
        listed = {tuple(c) for c in found[0].sort(dim=1).values.tolist()}
        assert len(listed) == len(found[0])
        square = torch.cdist(x.double(), x.double(), compute_mode="donot_use_mm_for_euclid_dist").square()
        c = torch.combinations(torch.arange(len(x), device="cuda"), 3)
        # The corners p, q, r with the longest edge pq, and the squares |qr|^2 and |pr|^2 by its.
        opposite = torch.stack([square[c[:, i], c[:, j]] for i, j in ((1, 2), (0, 2), (0, 1))], 1)
        p, q, r = c.gather(1, opposite.argsort(dim=1)).T
        L = square[p, q][:, None]
        a, b = square[q, r][:, None] / L, square[p, r][:, None] / L
        power = a * (1 + b - a) * square[p] + b * (1 + a - b) * square[q] + (a + b - 1) * square[r]
        power = power / L / (2 * a * b) - 1
        # The corners are on the sphere.
        least = power.scatter(1, c, INF).amin(1)
        value = L * 4 * a * b / (4 * a * b - (a + b - 1) ** 2)
        acute = (a + b > 1 + 1e-9) & (value < cutoff * (1 - 1e-9))
        needed = c[(acute & (least[:, None] > 0))[:, 0]].tolist()
        assert {tuple(t) for t in needed} <= listed
        # Very thin triangles may be kept, because squared lengths have too few digits for them.
        inner = (least < -1e-6) & (a * b > 1e-5)[:, 0]
        assert not listed & {tuple(t) for t in c[inner].tolist()}
        assert needed or name == "grid"


def test_ball_values_are_rounded_once():
    """Triangles with the same ball must agree, also with a tetrahedron on it."""
    rng = np.random.default_rng(0)
    circle = np.array([(3, 4), (4, 3), (0, 5), (5, 0), (-3, 4), (-4, 3), (0, -5), (3, -4)])
    points = [scale * rng.random((3, d)).astype(np.float32)
              for d in (2, 3, 5) for scale in (1, 1e-20, 1e15) for _ in range(300)]
    points += [rng.integers(1, 9999) * circle[rng.choice(8, 3, replace=False)] for _ in range(500)]
    sides = np.array([[((x[i].astype(float) - x[j]) ** 2).sum()
                       for i, j in combinations(range(3), 2)] for x in points])
    # Nearly right angles.
    longest = 1 + rng.random(1000)
    least = longest * rng.random(1000) / 2
    other = longest - least * (1 - 10.0 ** rng.uniform(-14, 0, 1000))
    sides = np.sort(np.concatenate((sides, np.stack((longest, other, least), 1))))[:, ::-1]

    def exact(*sides):
        c, b, a = map(Fraction, sides)
        t = a + b - c
        return float(c + c * t * t / (4 * a * b - t * t) if t > 0 else c)

    found = cech.ball_values(*torch.from_numpy(sides.T.copy()).cuda())
    assert found.tolist() == [exact(*row) for row in sides.tolist()]


def _far(count, step):
    return [(k * step, 0) for k in range(60, 60 + count)]


@pytest.mark.parametrize("points, r, small", [
    # The squared cutoff underflows at the scale of the cloud.
    (SQUARE + _far(2000, 2.0 ** 108), 0.6, 4),
    # The sides of a triangle underflow, so that it looked obtuse.
    (TRIANGLE + _far(2000, 2.0 ** 95), 2.0 ** 30, 3),
    # A point outside the ball of an edge was taken for an inner point.
    (TRIANGLE + [(9, 0)] + _far(2000, 2.0 ** 95), 2.0 ** 30, 4),
    # Two scans chose different points for the same edge.
    ([(0, 0), (14, 0), (7, 0), (5, 7), (7, 9)] + _far(1995, 2.0 ** 41) + [(2.0 ** 107, 0)],
     2.0 ** 30, 5),
])
def test_small_cluster_in_a_huge_cloud(points, r, small):
    x = np.array(points, np.float32)
    h0, h1_ = bars(cech_persistence(x, r))
    expected = exact_complex("cech", x[:small], r)
    # The other points are farther apart than the radius.
    assert h0 == sorted(expected[0] + [(0.0, INF)] * (len(x) - small))
    assert h1_ == expected[1]


@pytest.mark.parametrize("distance", [1e5, 5.6e6, 1e7, 1e10, 1e15, 1e22])
def test_far_outlier(distance):
    """The scale of the whole input must not affect the tests on a small cluster."""
    for seed in range(12):
        x = cloud("uniform", 10, 2 + seed % 2, seed)
        x[-1] = distance
        assert bars(cech_persistence(x)) == exact_complex("cech", x.cpu())


@pytest.mark.parametrize("points", [
    TRIANGLE + [(23 / 16 * 2.0 ** 107, 0)],
    TRIANGLE + [(9, 0), (2.0 ** 107, 0)],
    SQUARE + [(2.0 ** 60, 0), (2.0 ** 60, 2.0 ** 59), (2.0 ** 120, 0)],
])
def test_unbounded_scales(points):
    x = np.array(points, np.float32)
    assert bars(cech_persistence(x)) == exact_complex("cech", x)


def test_random_scales():
    rng = np.random.default_rng(0)
    for trial in range(60):
        d = int(rng.integers(1, 4))
        scales = 10.0 ** rng.uniform(-37, 37, 3)
        x = np.concatenate([
            s * (rng.integers(-3, 4, (5, d)) if trial % 2 else rng.normal(size=(5, d)))
            for s in scales]).astype(np.float32)
        r = INF if trial % 4 < 2 else float(rng.choice(scales))
        assert bars(cech_persistence(x, r)) == exact_complex("cech", x, r), (trial, scales, r)


@pytest.mark.parametrize("n", [2, 2001, 6000])
def test_zero_radius_has_no_edges(n):
    h0, h1_ = cech_persistence(np.zeros((n, 1), np.float32), 0.0)
    assert h0.shape == (n, 2) and h0[:, 1].isinf().all() and not len(h1_)
    h0, h1_ = cech_persistence(np.zeros((n, 1), np.float32), 1e-200)
    assert h0[:, 1].tolist() == [0.] * (n - 1) + [INF] and not len(h1_)


def test_constant_coordinates_do_not_spoil_the_scale():
    x = torch.rand(3000, 2, generator=torch.Generator().manual_seed(8)).cuda()
    padded = torch.cat((torch.full((3000, 1), 1e30).cuda(), x * 2.0 ** -40), 1)
    for a, b in zip(cech_persistence(x), cech_persistence(padded)):
        assert torch.equal(a * 2.0 ** -40, b)


def test_lowered_precision_of_the_caller():
    x = torch.arange(2500, dtype=torch.float32)[:, None].cuda()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        with torch.autocast("cuda", dtype=torch.float16):
            h0, h1_ = cech_persistence(x + 8192, 0.75)
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(precision)
    assert h0[:, 1].tolist() == [0.5] * 2499 + [INF] and not len(h1_)


def test_edges_of_very_different_length():
    """For the edge from 0 to 2**-40, the point at 2**100 overflows in float32."""
    x = torch.tensor([0, 2 ** -41, 2 ** -40, 1, 2. ** 100])[:, None].cuda()
    h0, h1_ = cech_persistence(x)
    assert h0[:, 1].tolist() == [2 ** -42, 2 ** -42, .5, 2. ** 99, INF] and not len(h1_)
    for n in range(6, 40, 3):
        y = torch.cat((x, 2. ** 100 * (1 + torch.arange(1, n - 4.).cuda()[:, None] / 64)))
        graph = planner.build_graph(Cech, y, INF)
        E = len(graph.length)
        faces = Cech.search(graph, INF, E + 1).faces[:E]
        assert (faces.amax(1) < torch.arange(E).cuda()).all()


def _start_small(monkeypatch, *first):
    monkeypatch.setattr(planner, "TRIAL_PAIRS", 1)
    monkeypatch.setattr(planner, "_FIRST", first)


def test_very_distant_point(monkeypatch):
    """Squares of its coordinates overflow in float32."""
    a = torch.arange(1534.).cuda() / 4096
    x = torch.cat((a, a.new_tensor([1, 2. ** 80])))[:, None]
    for _ in range(2):
        h0, h1_ = cech_persistence(x, 1.)
        assert h0[:, 1].tolist() == [2. ** -13] * 1533 + [(1 - 1533 / 4096) / 2, INF, INF]
        assert not len(h1_)
        _start_small(monkeypatch, 1, 24)


@pytest.mark.parametrize("power", [20, 40, 60])
def test_nearly_equal_points_beyond_the_first_graph(monkeypatch, power):
    """Two edges of a triangle tie, and the third one is too short to matter."""
    a = torch.arange(1534.).cuda() / 4096
    eps = 2. ** -power
    x = torch.cat((torch.stack((a - 5, 0 * a - 5), 1),
                   a.new_tensor([[-eps, 2 * eps], [0, 0], [0, 1]])))
    _start_small(monkeypatch, 1, 24)
    assert not len(cech_persistence(x, 1.)[1])


def test_limit_does_not_pass_the_cutoff(monkeypatch):
    """The quantile that gives the limit is just below the cutoff."""
    n = 28
    x = torch.zeros(3 * n + 3, 7).cuda()
    for k in range(3):
        x[k * n:(k + 1) * n, 2 * k:2 * k + 2] = .5
        x[k * n:(k + 1) * n, 6] = torch.arange(n).cuda() * (2 ** -22 / n)
    x[-3, :6] = 1 / 8
    x[-2:, 0] = -4
    x[-1, 1] = 1
    x[-1, 6] = 2 ** -20
    r = .5 * (1 + 2 ** -43)
    expected, limits, build = cech_persistence(x, r), [], planner.build_graph
    monkeypatch.setattr(planner, "build_graph", lambda *a: limits.append(a[2]) or build(*a))
    _start_small(monkeypatch, 1, 1)
    found = cech_persistence(x, r)
    assert limits and all(limit <= 4 * r * r for limit in limits)
    assert found[0][:, 1].isinf().sum() == 3
    assert all(torch.equal(a, b) for a, b in zip(found, expected))


def test_triangle_just_below_the_cutoff():
    """With 64 coordinates, a float32 sum of squares is off by more than the gap."""
    x = torch.zeros(4, 64).cuda()
    x[1, 0] = 2
    x[1, 2:] = 2 ** -11 * (1 + 2 ** -15)
    x[2:] = x[1] / 2
    x[2, 1] = 1.001
    x[3, 1] = -.99975
    r = 1.0000027
    late = Late(Cech, x[edges.spatial_order(x)], 4 * r * r)
    graph = planner.build_graph(Cech, late.points, 2.2)
    (pairs, square), = late.open_pairs(graph, 2.2 * .75, INF, owner=True)
    ball = Cech.late_triangles(late, pairs)[1]
    assert square.max() == pair_squares(x, *x.new_tensor([[0], [1]]).int()) and len(ball) == 1
    assert ball < late.cutoff


def _check_last_digit(monkeypatch, columns, scale=1.):
    """Of two points for the pair (0, 1), only the last one is clearly inside the ball."""
    monkeypatch.setattr(cech, "margin", lambda d: 1e-10)
    x = torch.from_numpy((np.array(columns) * scale).astype(np.float32)).cuda()
    pair = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    s = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
    late = Late(Cech, x, INF)
    i, j = pair.T.contiguous()
    assert Cech.is_witness(late, i.repeat(2), j.repeat(2), s).tolist() == [False, True]
    for stop in (False, True):
        assert late.witnesses(pair, stop).tolist() == [3]


def test_inner_point_that_only_counts_in_the_last_digit(monkeypatch):
    """Two points give sums on both sides of the bound, one rounding apart."""
    _check_last_digit(monkeypatch, [
        [-1, 2.e-10, 0, 0], [1, 2.e-10, 0, 0],
        [0, .9999992251396179, .0012449531350284815, 3.4431034237059066e-06],
        [0, .9999985098838806, .001726385555230081, 4.788770638697315e-06]])


def test_inner_point_with_very_small_coordinates(monkeypatch):
    """Scaling rounds one coordinate to zero, which a chain of roundings carries up."""
    columns = [(2. ** -98, 2. ** -98, -2. ** -150, 0)]
    for j in (-98, -72, -46):
        h = 2. ** j
        columns += [(h / 2, h / 2, 0, 0), (h / 2, h / 2, h * 2 ** -51, h * 2 ** -51),
                    (h * 2 ** 26, h * 2 ** 26, 0, 0)]
    a = 2. ** -20
    r = a * (1 + 2 ** -12)
    columns.append((-r, r, 0, 0))
    unit = a * a * 2 ** -52
    gap = int((2 * r * r * (1 - 1e-10) - 2 * unit - a * a - r * r) / unit)
    for bit in range(1, gap.bit_length()):
        if gap >> bit & 1:
            h = a * 2 ** (bit // 2 - 26)
            columns += [(0, 0, -h, h)] * (2 if bit % 2 else 1)
    columns.append((.75, .75, .75, .75))
    _check_last_digit(monkeypatch, np.array(columns).T, 2. ** 81)
