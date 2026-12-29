"""Čech H2 against full complexes, including ties and small work arrays."""
from itertools import permutations
import math

import numpy as np
import pytest
import torch

from flash_ph import cech_h2, cech_persistence, graph, h1, h2, planner
from flash_ph.cech import Cech
from flash_ph.late import Late
from flash_ph.testing.reference import CLOUDS, INF, bars, cloud, exact_complex, full_complex

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

TETRA = [[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]]


@pytest.mark.parametrize("kind", CLOUDS)
def test_rational(kind):
    points = cloud(kind, 12, 3, 7)
    assert bars(cech_persistence(points, INF, 2)) == exact_complex(
        "cech", points.cpu(), max_dim=2)


@pytest.mark.parametrize("kind,d,r", [
    ("sphere", 3, INF), ("sphere", 4, .83), ("grid", 4, 1.8), ("uniform", 10, .65),
    ("normal", 5, 1.6), ("clusters", 3, .23), ("torus", 6, 2.), ("near-grid", 3, 1.7),
])
def test_float64(kind, d, r):
    points = cloud(kind, 25, d, 3)
    expected = full_complex("cech", points, r, 2)
    assert bars(cech_persistence(points, r, 2)) == expected


def test_octahedron():
    eye = torch.eye(3, device="cuda")
    points = torch.cat((eye, -eye, eye[:2]))
    for r in (0., .8, .9, 1., math.nextafter(1., INF), INF):
        actual = bars(cech_persistence(points, r, 2))
        assert actual == exact_complex("cech", points.cpu(), r, 2)
        if r == 1.:
            assert actual[2] == [(np.float32(math.sqrt(2 / 3)), INF)]


def test_regular_tetrahedron():
    # An extra point at the centre removes the bar altogether.
    points = torch.tensor(TETRA, device="cuda")
    for power in (-140, -120, 0, 120, 127):
        x = points * 2.0 ** power
        a, b = math.sqrt(8 / 3), math.sqrt(3)
        expected = [(np.float32(a * 2.0 ** power), np.float32(b * 2.0 ** power))]
        assert full_complex("cech", x, max_dim=2)[2] == expected
        assert bars(cech_persistence(x, INF, 2))[2] == expected
        assert not len(cech_persistence(torch.cat((x, x[:1] * 0)), INF, 2)[2])


@pytest.mark.parametrize("points, r", [
    # The squared diameter of the first triangle on the longest edge is one digit below the
    # cutoff, and that of a triangle with the point inside its ball equals it.
    ([[0, 0, 0], [1, 0, 0], [0.2113480120897293, 0.4082646667957306, 0],
      [0.21025358140468597, 0.4074886739253998, 2. ** -28]], 0.5000000000000001),
    # Two of the triangles stay below the cutoff, and only the tetrahedron on both ends them.
    ([[0, 0, 0], [1, 0, 0], [0.2113480120897293, 0.4082646667957306, 0],
      [0.21025358140468597, 0.4074886739253998, 3.725290298461914e-09],
      [0.211347296833992, 0.40826416015625, 1.1175870895385742e-08]], 0.5000000000000001),
    # They round to different radii in float32.
    ([[-2. ** -24, 0, 0], [1, 0, 0], [0.06896474957466125, 0.25339430570602417, 0],
      [0.2942447066307068, 0.455702543258667, 0]], INF),
    # A triangle just below the cutoff, and all faces with an inner point are far below it.
    ([[71.93142700195312, -105.87641906738281, 0.23061975836753845],
      [-227.354248046875, -240.04898071289062, -10.362153053283691],
      [-255.0065460205078, -141.190185546875, 86.89305877685547], [0, 0, 0],
      [78.57997131347656, 16.575925827026367, 16.953475952148438],
      [-148.7533416748047, 254.80320739746094, 105.90225982666016]], 171.48209964098186)])
def test_balls_that_differ_in_the_last_digit(monkeypatch, points, r):
    """An inner point can give faces whose balls are smaller, but not in float64."""
    x = torch.tensor(points, device="cuda")
    expected = full_complex("cech", x, r, 2)
    for order in permutations(range(4)):
        assert bars(cech_persistence(x[[*order, *range(4, len(x))]], r, 2)) == expected
    if r < INF:
        # Beyond a graph, such a triangle counts as critical.
        pairs = torch.combinations(torch.arange(len(x), device="cuda")).int()
        assert len(Cech.critical_triangles(Late(Cech, x, 4 * r * r), pairs)[0])


def test_no_empty_facet():
    # Each new point lies inside the opposite face ball, outside the tetrahedron ball.
    x = torch.tensor(TETRA, device="cuda")
    x = torch.cat((x, -1.125 * x))
    expected = exact_complex("cech", x.cpu(), max_dim=2)
    assert any(b == np.float32(math.sqrt(3)) for a, b in expected[2])
    assert bars(cech_persistence(x, INF, 2)) == expected


def test_common_sphere_at_cut():
    x = torch.tensor([[2, 3, -6], [0, 0, -7], [-6, -2, 3], [-2, -6, -3], [0, 7, 0],
                      [6, -3, 2], [7, 0, 0], [-3, 6, -2], [6, 3, 2], [3, 2, 6], [0, -7, 0]],
                     dtype=torch.float32, device="cuda")
    for r in (7., math.nextafter(7., INF)):
        expected = exact_complex("cech", x.cpu(), r, 2)
        assert bars(cech_persistence(x, r, 2)) == expected
        assert expected[2][0][1] == (INF if r == 7. else 7.)


CIRCLE = [[7888, -31059], [-11475, 29920], [25200, 19795], [-4901, -31668], [26312, 18291]]


@pytest.mark.parametrize("points, r", [
    ([[-1, -2, -2. ** -25], [-1, 1, 0], [0, 1, -2. ** -25], [1, -1, 2. ** -25]],
     1.5811388300841898),
    (np.array(CIRCLE) @ [[1, 2, 2], [2, 1, -2]], 96135.)])
def test_equal_balls_at_the_cutoff(points, r):
    """Triangles do not enter before the tetrahedron that has the same ball."""
    x = np.array(points, dtype=np.float32)
    for r in (math.nextafter(r, 0), r, math.nextafter(r, INF), INF):
        for order in ([0, 1, 2, 3], [3, 1, 0, 2], [2, 0, 3, 1], [1, 3, 2, 0]):
            y = np.concatenate((x[order], x[4:]))
            assert bars(cech_persistence(y, r, 2)) == exact_complex("cech", y, r, 2)


def test_death_at_the_middle_of_two_radii():
    """A cutoff beyond the last death does not change its last digit."""
    x = np.array([[-14884385, 12840744, 13286100], [11650504, -15255252, -13946079],
                  [15570060, -6670444, -16614105], [11670759, -14325556, 14883612]], np.float32)
    for r in (INF, math.nextafter(23726569., INF)):
        assert bars(cech_persistence(x, r, 2)) == exact_complex("cech", x, r, 2)


def test_order_of_nearly_equal_balls():
    """Two balls differ by less than their radii do in float32, whatever graph finds them."""
    x = np.array([[-2. ** -24, 0, 0], [1, 0, 0], [0.06896474957466125, 0.25339430570602417, 0],
                  [0.2942447066307068, 0.455702543258667, 0],
                  [0.6500070691108704, -0.387187123298645, 0.27853909134864807]], np.float32)
    assert bars(cech_persistence(x, INF, 2)) == exact_complex("cech", x, INF, 2)
    line = np.zeros((2304, 3), np.float32)
    for width in (19., 19.6):  # the first graph is larger without the second one
        line[:, 0] = np.linspace(50, 50 + width, len(line))
        assert len(cech_persistence(np.concatenate((x, line)), 12.5, 2)[2]) == 0


def test_longer_edge_in_flow():
    # Point 4 is inside the ball of 012 but 04 is longer than 01.
    x = torch.tensor([[-1., 0., 0.], [1., 0., 0.], [0., 1.7, 0.], [0., .56, 1.65],
                      [.9, 1.1, -.25]], device="cuda")
    assert bars(cech_persistence(x, INF, 2)) == exact_complex("cech", x.cpu(), max_dim=2)


@pytest.mark.parametrize("n,d,limit", [(70, 4, .65), (200, 3, INF)])
def test_projection(n, d, limit):
    """Projected tetrahedra are cycles, even before removing H1 killers.

    In the larger cloud, some parents have longer edges to a triangle than its own.
    """
    x = cloud("uniform", n, d, 1)
    g = planner.build_graph(Cech, x, limit)
    E = len(g.length)
    ends = g.ends(slice(E))
    search = cech_h2.search(g, ends, limit, E + 1)
    triangles, value = search.edges, search.value
    boundary = h1.pair_edges(g, ends[:0], g.length[:0], triangles).boundary
    projected = h2._flow(g, ends, search, search.cells)
    assert len(value) and len(projected)
    assert (value.diff() >= 0).all() and (value < limit).all()
    assert (triangles.value[projected & 0xffffffff] <= value[projected >> 32]).all()
    edges = [set() for _ in triangles.value]
    for key in boundary.tolist():
        edges[key >> 32].add(key & 0xffffffff)
    columns = [set() for _ in value]
    for key in projected.tolist():
        columns[key >> 32] ^= edges[key & 0xffffffff]
    assert not any(columns)


def test_small_limits(monkeypatch):
    """Force retries of both lists and of the stack, and binary searches."""
    x = cloud("uniform", 18, 4, 11)
    expected = full_complex("cech", x, max_dim=2)
    emit = cech_h2.emit
    monkeypatch.setattr(cech_h2, "emit", lambda launch, n, device, capacity:
                        emit(launch, n, device, 1))
    monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
    monkeypatch.setattr(h2, "_STACK", 4)
    monkeypatch.setattr(h2, "_FIRST", 1)
    monkeypatch.setattr(h1, "_MAX_ENTRIES", 64)
    assert bars(cech_persistence(x, INF, 2)) == expected


def test_hub(monkeypatch):
    """A point with more neighbours than lanes, while they have only that one."""
    points = torch.cat((torch.zeros(1, 50), torch.eye(50), -torch.eye(50))).cuda()
    monkeypatch.setattr(graph, "_WIDTHS", (32,))
    h0, h1_, h2_ = cech_persistence(points, .51, 2)
    assert h0[:, 1].tolist() == [.5] * 100 + [INF]
    assert not len(h1_) and not len(h2_)


@pytest.mark.parametrize("n", [0, 1, 99])
def test_repeats(n):
    x = torch.zeros(n, 3, device="cuda")
    h0, h1_, h2 = cech_persistence(x, INF, 2)
    assert len(h0) == n and int(h0[:, 1].isinf().sum()) == min(n, 1)
    assert not len(h1_) and not len(h2)


@pytest.mark.parametrize("kind,n,d,seed,r", [
    ("uniform", 800, 3, 13, .108), ("sphere", 160, 3, 13, INF),
    ("sphere", 512, 3, 0, INF), ("torus", 1500, 4, 0, INF),
])
def test_alpha(kind, n, d, seed, r):
    gudhi = pytest.importorskip("gudhi")
    x = cloud(kind, n, d, seed)
    alpha = gudhi.AlphaComplex(points=x.cpu().numpy()).create_simplex_tree(max_alpha_square=r*r)
    alpha.compute_persistence(homology_coeff_field=2)
    for k, actual in enumerate(bars(cech_persistence(x, r, 2))):
        expected = np.sqrt(alpha.persistence_intervals_in_dimension(k)).astype(np.float32)
        assert actual == sorted(map(tuple, expected[expected[:, 0] < expected[:, 1]]))


def test_stop(monkeypatch):
    x = cloud("uniform", 200, 3, 1)
    expected = bars(cech_persistence(x, INF, 2))
    sizes, live = [], []
    reduce = h2._reduce

    def traced(g, *args):
        sizes.append(len(g.length))
        result = reduce(g, *args)
        live.append(int(result[2][:, 1].isinf().sum()))
        return result

    monkeypatch.setattr(planner, "TRIAL_PAIRS", 32)
    monkeypatch.setattr(planner, "_FIRST", (64, 5))
    monkeypatch.setattr(h2, "_reduce", traced)
    assert bars(cech_persistence(x, INF, 2)) == expected
    assert sizes == sorted(set(sizes)) and sizes[-1] < len(x) * (len(x) - 1) // 2
    assert live[0] and not live[-1]
