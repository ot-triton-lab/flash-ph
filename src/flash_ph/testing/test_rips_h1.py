"""Critical edges and triangles of Rips filtrations, against the links of all edges."""
import math

import pytest
import torch

from flash_ph import graph, planner, rips_h1, rips_persistence
from flash_ph.edges import pair_squares, spatial_order
from flash_ph.kernels import late as kernels
from flash_ph.late import Late
from flash_ph import rips_bits
from flash_ph.rips_h1 import Rips, squared
from flash_ph.testing.reference import INF, bars, cloud, exact_complex

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CLOUDS = [("uniform", 45, 2, .5), ("uniform", 40, 3, 9.), ("uniform", 40, 6, .9),
          ("grid", 40, 3, 9.), ("circle", 40, 2, 9.), ("clusters", 40, 2, 99.)]


def _links(ends, n):
    """Ranks of the edges by their ends, and the parts of the link of each edge."""
    rank = {}
    for e, (i, j) in enumerate(ends):
        rank[i, j] = rank[j, i] = e
    links = []
    for e, (i, j) in enumerate(ends):
        left = {x for x in range(n) if rank.get((i, x), e) < e and rank.get((j, x), e) < e}
        parts = []
        while left:
            part, front = set(), {min(left)}
            while front:
                part |= front
                front = {y for y in left - part for x in front if rank.get((x, y), e) < e}
            parts.append(part)
            left -= part
        links.append(parts)
    return rank, links


def _ends(g):
    return [tuple(ab) for ab in g.ends(slice(len(g.length))).tolist()]


def _graph(x, r):
    return planner.build_graph(Rips, x, squared(r))


def _check_links(g, found, nearest=True):
    """Compare first and critical triangles with the parts of all links."""
    ends = _ends(g)
    rank, links = _links(ends, g.n)
    faces, triangles = found.faces.tolist(), found.triangles.tolist()

    def vertex(e, faces):
        """Third vertex of the triangle on edge e with two other edges."""
        x, = set(ends[faces[0]]) & set(ends[faces[1]])
        assert {rank[ends[e][0], x], rank[ends[e][1], x]} == set(faces)
        return x

    critical = {}
    for e, *others in triangles:
        critical.setdefault(e, []).append(vertex(e, others))
    assert triangles == sorted(triangles, key=lambda row: row[:2])
    assert torch.equal(found.value, g.length[found.triangles[:, 0].long()])
    for e, parts in enumerate(links):
        if not parts:
            assert faces[e] == [-1, -1] and e not in critical
            continue
        x = vertex(e, faces[e])
        i, j = ends[e]
        if nearest:
            assert x == min(set().union(*parts), key=lambda y: max(rank[i, y], rank[j, y]))
        # The first triangle and the critical ones hit each part once.
        hits = [x] + critical.get(e, [])
        assert len(hits) == len(parts)
        assert all(sum(y in part for y in hits) == 1 for part in parts)


def _search(g):
    return Rips.search(g, INF, len(g.length) + 1)


@pytest.mark.parametrize("table", [True, False])
@pytest.mark.parametrize("name, n, d, r", CLOUDS)
def test_links_match_their_definition(monkeypatch, name, n, d, r, table):
    if not table:
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
    g = _graph(cloud(name, n, d, 0), r)
    _check_links(g, _search(g))


def _use_coordinates(monkeypatch):
    monkeypatch.setattr(graph, "_AXES", 99)
    monkeypatch.setattr(graph, "_AXES_EDGES", 1)
    monkeypatch.setattr(rips_h1, "_LEFT", 1)


@pytest.mark.parametrize("table", [True, False])
@pytest.mark.parametrize("name, n, d, r", CLOUDS + [
    ("torus", 70, 4, 9.), ("near-grid", 60, 3, 9.), ("near-grid", 60, 3, 2.),
    ("scales", 60, 3, 9.), ("scales", 60, 3, 1e-6), ("normal", 60, 30, 99.), ("line", 60, 1, 9.)])
def test_coordinates_only_settle_clear_links(monkeypatch, name, n, d, r, table):
    if not table:
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
    _use_coordinates(monkeypatch)
    g = _graph(cloud(name, n, d, 1), r)
    E = len(g.length)
    ends = _ends(g)
    rank, links = _links(ends, n)
    faces = torch.full((E + 1, 2), -7, dtype=torch.int32, device="cuda")
    left = rips_h1._settle_central(g, faces).tolist()
    for e, a, b, size in left:
        assert ends[e] == (a, b) and size == sum(rank.get((a, y), e) < e for y in range(n))
    left = {row[0] for row in left}
    for e, (u, v) in enumerate(faces[:E].tolist()):
        if e in left:
            assert u == v == -7
        elif not links[e]:
            assert u == v == -1
        else:
            y, = set(ends[u]) & set(ends[v])
            assert len(links[e]) == 1 and y in links[e][0]
            assert (u, v) == (rank[ends[e][0], y], rank[ends[e][1], y])
    # Float32 decides almost all lengths of a random cloud.
    if name in ("uniform", "circle", "torus"):
        assert sum(e in left for e, parts in enumerate(links) if not parts) <= 2
    _check_links(g, _search(g), nearest=False)


# Lengths of one or two units of 2**-149 are stored with one digit.
TINY = [
    ([(0, 0), (1, 2), (0, 1), (1, 1)], 2 ** 31),
    ([(0, 0), (0, 1), (2, 2), (2, 0)], 2 ** 31),
    ([(0, 0), (0, 1), (1, 2), (1, 1)], 2 ** 31),
    ([(0, 0), (0, 1), (2, 1), (1, 2)], 2 ** 31),
    ([(0, 0), (1, 0), (1, 1)], 2 ** 31),
]


@pytest.mark.parametrize("offset", [0., 2. ** -126])
@pytest.mark.parametrize("corners, far", TINY)
def test_coordinates_leave_subnormal_lengths_to_lists(monkeypatch, corners, far, offset):
    """Different lengths may round to the same number there, and ranks break the tie."""
    _use_coordinates(monkeypatch)
    x = torch.tensor([*corners, (far, 0)], dtype=torch.float32).cuda() * 2. ** -149 + offset
    for r in (INF, 1.125 * far * 2. ** -149):
        g = _graph(x, r)
        _check_links(g, _search(g), nearest=False)
        assert bars(rips_persistence(x, r)) == exact_complex("rips", x.cpu(), r / 2)


def test_a_few_tiny_lengths_in_a_large_cloud():
    q, s = 2. ** -149, 2. ** -118
    for corners, _ in TINY[:3]:
        tiny = torch.tensor(corners, dtype=torch.float32) * q
        i, j = torch.meshgrid(torch.arange(1., 521), torch.arange(65.), indexing="ij")
        lines = torch.stack(((4 * i + j / 64) * s, 0 * i), -1).view(-1, 2)
        x = torch.cat((tiny, lines)).cuda()
        h0, h1_ = rips_persistence(x, 1.125 * s)
        assert len(h1_) == 0 and int(h0[:, 1].isfinite().sum()) == 3 + 520 * 64


def test_coordinates_give_way_to_lists(monkeypatch):
    """If there are many axes or few edges, or if they settle too few links."""
    x = cloud("uniform", 60, 3, 1)
    g = _graph(x, 9.)
    E = len(g.length)
    assert g.axes() is None
    monkeypatch.setattr(graph, "_AXES_EDGES", E)
    assert g.axes() is not None
    monkeypatch.setattr(graph, "_AXES", 2)
    assert g.axes() is None
    _use_coordinates(monkeypatch)
    faces = torch.empty((E + 1, 2), dtype=torch.int32, device="cuda")
    monkeypatch.setattr(rips_h1, "_LEFT", .001)
    assert rips_h1._settle_central(g, faces) is None
    _check_links(g, _search(g))
    # Scaled to lengths near 1, these coordinates exceed float32.
    far = x * 1e-30 + 1e10 * (torch.arange(60, device="cuda")[:, None] % 2)
    assert _graph(far, 1e-30).axes() is None


@pytest.mark.parametrize("held", [128, 5])
@pytest.mark.parametrize("name, n, d, r", [c for c in CLOUDS if c[3] > 1] + [("torus", 70, 4, 9.)])
def test_bit_rows_only_settle_connected_links(monkeypatch, name, n, d, r, held):
    monkeypatch.setattr(rips_h1, "_BIT_WORK", 0)
    monkeypatch.setattr(rips_bits, "FIRST", 2)
    monkeypatch.setattr(rips_bits, "_BIT_GRAPHS", held)
    g = _graph(cloud(name, n, d, 1).unique(dim=0), r)
    E = len(g.length)
    faces = torch.empty((E + 1, 2), dtype=torch.int32, device="cuda")
    assert rips_h1._settle_connected(g, faces)
    left = set((faces[:E, 0] == -2).nonzero()[:, 0].tolist())
    assert set(range(2 * g.n)) <= left and len(left) < E
    _check_links(g, _search(g), nearest=False)
    _, links = _links(_ends(g), g.n)
    assert all(len(links[e]) == 1 for e in range(E) if e not in left)


@pytest.mark.parametrize("name", ["normal", "grid", "near-grid", "clusters", "circle", "sphere"])
def test_late_triangles_match_their_definition(monkeypatch, name):
    """One triangle per part of the link that the witness does not hit."""
    monkeypatch.setattr("flash_ph.late._SIZE", 16)
    for d in (2, 3, 5):
        x = cloud(name, 45, d, d).unique(dim=0)
        x = x[spatial_order(x)].contiguous()
        late = Late(Rips, x, INF)
        # Keys break ties, also in the graph.
        pairs = torch.combinations(torch.arange(len(x), device="cuda")).int()
        square = pair_squares(x, *pairs.T)
        pairs = pairs[square.argsort(stable=True)]
        _, links = _links([tuple(p) for p in pairs.tolist()], len(x))
        corners, square = Rips.late_triangles(late, pairs)
        assert torch.equal(square, pair_squares(x, *corners[:, :2].T))
        witness = late.witnesses(pairs)
        hits = {}
        for p, q, s in corners.tolist():
            hits.setdefault((p, q), []).append(s)
        extra = 0
        for (p, q), first, parts in zip(pairs.tolist(), witness.tolist(), links):
            assert (first >= 0) == bool(parts)
            found = hits.get((p, q), [])
            assert all(any(s in part for part in parts) for s in found)
            if len(parts) > 1:
                assert sum(any(s in part for s in found) for part in parts) >= len(parts) - 1
            extra += len(found) - max(len(parts) - 1, 0)
        # Points that are too close to tell add triangles, which are harmless.
        assert extra <= 5 or name not in ("normal", "circle", "sphere")
        # For H2, a search in float64 decides which links have several parts.
        single = torch.tensor([len(parts) <= 1 for parts in links], device="cuda")
        assert all(rips_h1._connected(late, *pair.split(1)) == one
                   for pair, one in list(zip(pairs, single.tolist()))[::7])
        assert not len(Rips.critical_triangles(late, pairs[single])[0])
        assert single.all() or len(Rips.critical_triangles(late, pairs)[0])


def test_cones_leave_room_for_rounding():
    """A point at 1e-12 of an end sees all of a link, but only by less than float64 can tell."""
    h, d, t = 10 * 2. ** -29, 2. ** -10, 2. ** -41 + 161 * 2. ** -60
    x = torch.tensor([[0] * 5, [h, d, 1, 0, 1], [h, d, 1, 1, 0],
                      [0, 0, t, 2 * t, -t * (1 - 2. ** -14)]], device="cuda")
    late = Late(Rips, x, 9.)
    graph = planner.build_graph(Rips, x, 1.)
    left = torch.cat([pairs for pairs, _ in late.open_pairs(graph, 1., INF, owner=True)]).tolist()
    links = {(p, q): rips_h1._connected(late, *torch.tensor([p, q], device="cuda").int().split(1))
             for p, q in ((0, 1), (0, 2), (1, 2), (1, 3), (2, 3))}
    assert not all(links.values())
    assert all(one or [p, q] in left for (p, q), one in links.items())
    # The same with a second part, so that a graph of some pairs comes first.
    line = torch.zeros((2300, 5), device="cuda")
    line[:, 4] = torch.linspace(4, 4.75, 2300)
    cutoff = math.sqrt(float((x[1].double() - x[3]).square().sum()))
    assert not len(rips_persistence(torch.cat((x, line)), cutoff)[1])


@pytest.mark.parametrize("name", ["round", "circle", "torus", "sphere", "normal"])
def test_lunes_with_a_centre(monkeypatch, name):
    """Each pair of a dropped block has a point that sees all others of its link."""
    x = cloud(name, 1500, 3, 2)
    x = x[spatial_order(x)].contiguous()
    n, late = len(x), Late(Rips, x, INF)
    blocks = torch.cartesian_prod(torch.arange(n), torch.arange(math.ceil(n / 32)))[::97]
    blocks = blocks.int().cuda()
    groups = late._groups()
    # The groups cover all points.
    assert len(groups[2]) == len(groups[1]) and (groups[2].diff() > 0).all()
    left = torch.empty_like(blocks)
    count = torch.zeros(1, dtype=torch.int64, device="cuda")
    kernels.lunes_with_centre[(len(blocks),)](
        late.x, left, count, len(blocks), blocks, n, late.d, late.error, *late._balls(32),
        *groups, len(groups[2]), SIZE=128, num_warps=1)
    left = {tuple(row) for row in left[:int(count)].tolist()}
    dropped = [row for row in blocks.tolist() if tuple(row) not in left]
    if name in ("round", "circle"):
        assert len(dropped) > len(blocks) // (5 if name == "round" else 20)
    square = torch.cdist(x.double(), x.double()).square()
    for p, block in dropped[:300]:
        q = torch.arange(32 * block, min(n, 32 * block + 32), device="cuda")
        link = (square[p] < square[p, q][:, None]) & (square[q] < square[p, q][:, None])
        link[:, p] = False
        link[torch.arange(len(q)), q] = False
        # Rows of pairs, points s, and points x of the link that s does not see.
        misses = (link[:, None] & (square[None] >= square[p, q][:, None, None])).sum(2)
        assert (link & (misses == 0)).any(1).all()


@pytest.mark.parametrize("search", ["bits", "lists", "no table", "coordinates"])
@pytest.mark.parametrize("name, n, d, r", [
    ("uniform", 1500, 2, .12), ("uniform", 700, 3, .5), ("uniform", 400, 5, .7),
    ("uniform", 300, 20, 1.6), ("grid", 200, 3, 1.8), ("grid", 90, 3, 9.), ("circle", 300, 2, 9.),
    ("circle", 300, 2, 1.2), ("torus", 300, 4, 9.), ("clusters", 200, 2, .5), ("line", 200, 1, 9.),
    ("near-grid", 150, 3, 3.), ("scales", 200, 3, 9.)])
def test_diagrams_match_giotto(monkeypatch, name, n, d, r, search):
    if search == "bits":
        monkeypatch.setattr(rips_h1, "_BIT_WORK", 0)
    elif search == "coordinates":
        _use_coordinates(monkeypatch)
    elif search == "no table":
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
    x = cloud(name, n, d, 3)
    for a, b in zip(rips_persistence(x, r), rips_persistence(x, r, backend="giotto")):
        assert torch.equal(a, b)


def test_many_coordinates():
    """Lengths come from a matrix, and no pair is searched from its coordinates."""
    for name, n, d in (("normal", 1000, 700), ("grid", 700, 1000), ("normal", 60, 100)):
        x = cloud(name, n, d, 3)
        r = float(torch.pdist(x[:50]).median())
        for cutoff in (INF, r):
            for a, b in zip(rips_persistence(x, cutoff),
                            rips_persistence(x, cutoff, backend="giotto")):
                assert torch.equal(a, b)


def test_critical_triangles_are_counted_with_int64():
    g = _graph(cloud("uniform", 150, 3, 6), .8)
    E = len(g.length)
    found = _search(g)
    count = torch.tensor([2 ** 31 + 7], device="cuda")
    out = torch.full((4, 3), -5, dtype=torch.int32, device="cuda")
    rips_h1.kernels.link_components[(E,)](
        torch.arange(E, device="cuda"), g.rows(g.place[:E]), g.near, g.near_rank, *g.lookup(),
        found.faces, count, out, 4, WIDTH=256, LOOKUP=True)
    assert int(count) == 2 ** 31 + 7 + len(found.triangles) and (out == -5).all()


def test_graphs_without_triangles():
    square = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [9., 9.]], device="cuda")
    h0, h1_ = rips_persistence(square, 1.2)
    assert h0[:, 1].tolist() == [1., 1., 1., math.inf, math.inf]
    assert h1_.tolist() == [[1., math.inf]]
    assert [len(h) for h in rips_persistence(square, .5)] == [5, 0]
    # Float32 cannot rule out these pairs, but none is an edge.
    assert [len(h) for h in rips_persistence(square[:4], 1.)] == [4, 0]
    assert [len(h) for h in rips_persistence(square[:2], 1.2)] == [2, 0]
