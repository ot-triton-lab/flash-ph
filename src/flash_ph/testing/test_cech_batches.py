"""Exercise edge chunks on all three output dimensions and check parent records."""
import math

import pytest
import torch

from flash_ph import cech_h2, cech_persistence, graph, planner
from flash_ph.cech import Cech
from flash_ph.testing.reference import INF, bars, cloud, exact_complex

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("kind,d,r", [
    ("uniform", 10, INF), ("grid", 4, 1.9), ("sphere", 3, INF), ("near-grid", 4, 2.2),
    ("normal", 3, 1.4), ("clusters", 5, INF), ("torus", 4, INF),
])
def test_batched_diagrams(monkeypatch, kind, d, r):
    x = cloud(kind, 12, d, 11)
    expected = exact_complex("cech", x.cpu(), r, 2)
    # Force one edge per batch, including empty batches. Exercise both lookups.
    monkeypatch.setattr(cech_h2, "_MEMBERS", 1)
    for table in (0, 1 << 14):
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", table)
        assert bars(cech_persistence(x, r, 2)) == expected


def test_empty_and_repeated(monkeypatch):
    monkeypatch.setattr(cech_h2, "_MEMBERS", 1)
    x = torch.eye(3, device="cuda")
    x = torch.cat((x, -x, x[:2]))
    for r in (.2, 0.8, 1., math.nextafter(1., INF), INF):
        assert bars(cech_persistence(x, r, 2)) == exact_complex("cech", x.cpu(), r, 2)
    # No triangles, although several edges enter.
    line = torch.arange(12, device="cuda", dtype=torch.float32)
    line = torch.stack((line, line * 2, line * 3), 1)
    assert bars(cech_persistence(line, 2., 2)) == exact_complex("cech", line.cpu(), 2., 2)


def _by_owner(search):
    """All records of a nonempty edge are contiguous at its global offset."""
    starts = search.start
    offset, count = starts[starts[:, 1] != 0].long().T
    at = torch.arange(len(starts), device=starts.device)[starts[:, 1] != 0]
    assert int(count.sum()) == len(search.tree)
    assert (search.tree[offset, 0] == at).all()
    assert (search.tree[offset + count - 1, 0] == at).all()
    row = search.tree[:, 0]
    position = torch.arange(len(row), device=starts.device)
    rel = position - starts[row, 0]
    assert ((rel >= 0) & (rel < starts[row, 1])).all()
    return search.tree[row.argsort(stable=True)]


@pytest.mark.parametrize("d,n,cut,target", [
    (3, 86, INF, 256), (10, 91, INF, 512), (4, 82, .67, 64), (3, 1034, INF, 1 << 20),
])
def test_shifted_offsets(monkeypatch, d, n, cut, target):
    x = cloud("uniform", n, d, 3)
    if n > 1024:
        # The last edge has 1032 bases. Each grow program scans at least two
        # internal tiles, while the surrounding edge batch stays intact.
        x[:2] = x.new_tensor([[-1, 0, 0], [1, 0, 0]])
        x[2:] = (x[2:] - .5) * .04 + x.new_tensor([0, 1.04, 0])
    g = planner.build_graph(Cech, x, cut)
    e = len(g.length)
    ends = g.ends(slice(e))
    whole = cech_h2.search(g, ends, cut, e + 1)
    monkeypatch.setattr(cech_h2, "_MEMBERS", target)
    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        split = cech_h2.search(g, ends, cut, e + 1)
    current.wait_stream(stream)
    assert torch.equal(whole.start[:, 1], split.start[:, 1])
    assert torch.equal(_by_owner(whole), _by_owner(split))
    for a, b in ((whole.root, split.root), (whole.cells, split.cells), (whole.value, split.value),
                 (whole.edges.faces[:e], split.edges.faces[:e]),
                 (whole.edges.triangles, split.edges.triangles),
                 (whole.edges.value, split.edges.value)):
        assert torch.equal(a, b)
    if n > 1024:
        assert int(split.start[-1, 1]) == n - 2


def test_grow_retries(monkeypatch):
    """Offsets must be applied once even if the tetrahedra need another pass."""
    x = cloud("uniform", 48, 10, 3)
    g = planner.build_graph(Cech, x, INF)
    e = len(g.length)
    ends = g.ends(slice(e))
    expected = cech_h2.search(g, ends, INF, e + 1)
    emit = cech_h2.emit
    sizes = []

    def retry(launch, columns, device, capacity):
        output = emit(launch, columns, device, 1)
        sizes.append(len(output))
        return output

    monkeypatch.setattr(cech_h2, "_MEMBERS", 512)
    monkeypatch.setattr(cech_h2, "emit", retry)
    actual = cech_h2.search(g, ends, INF, e + 1)
    assert any(size > 1 for size in sizes[1:])
    assert torch.equal(_by_owner(expected), _by_owner(actual))
    assert torch.equal(expected.cells, actual.cells)
    assert torch.equal(expected.value, actual.value)


@pytest.mark.parametrize("cut,expected,lookup", [(math.inf, 2016, True), (12., 1608, False)])
def test_spatial_probe_ties_and_padding(monkeypatch, cut, expected, lookup):
    from flash_ph import h2

    # Mark all pairs. A finite strict squared-diameter cut then leaves
    # padding interleaved with real pairs, including ties exactly at 12.
    axis = torch.arange(4, device="cuda", dtype=torch.float32)
    x = torch.cartesian_prod(axis, axis, axis)
    monkeypatch.setattr(graph, "_TABLE_BLOCKS", (1 << 14) if lookup else 0)
    g = graph.build(planner.tiles(x, math.inf), x, lambda i, j: Cech.lengths(x, i, j, cut))
    e = len(g.length)
    assert e == expected and e > 24 * len(x) and len(g.order) == 2016
    assert bool(len(g.table)) == lookup
    ends = g.ends(slice(e))
    tile = (g.order < e).nonzero()[:, 0]
    assert not torch.equal(tile, g.place[:e])
    if e < len(g.order):
        assert (tile >= e).any()

    # Force the pre-change length order only for the reference call.
    rows = graph.Graph.rows
    with monkeypatch.context() as m:
        m.setattr(graph.Graph, "rows", lambda self, at: rows(self, self.place[:e]))
        ref = cech_h2.search(g, ends, cut, e + 1)

    monkeypatch.setattr(cech_h2, "_MEMBERS", 4096)
    got = cech_h2.search(g, ends, cut, e + 1)
    assert len(ref.tree) and len(ref.cells)
    assert torch.equal(ref.start[:, 1], got.start[:, 1])
    assert torch.equal(_by_owner(ref), _by_owner(got))
    for a, b in ((ref.root, got.root), (ref.edges.faces[:e], got.edges.faces[:e]),
                 (ref.edges.triangles, got.edges.triangles), (ref.edges.value, got.edges.value),
                 (ref.cells, got.cells), (ref.value, got.value)):
        assert torch.equal(a, b)
    assert torch.equal(h2._flow(g, ends, ref, ref.cells), h2._flow(g, ends, got, got.cells))


@pytest.mark.parametrize("kind,power,lookup", [
    ("uniform", -80, False), ("uniform", 80, True),
    ("near-grid", 0, True), ("sphere", 0, False),
])
def test_coordinate_probe_matches_full_lookup(monkeypatch, kind, power, lookup):
    x = (cloud(kind, 103, 3, 43) * 2.0 ** power).contiguous()
    monkeypatch.setattr(graph, "_TABLE_BLOCKS", (1 << 14) if lookup else 0)
    cut = float((x.amax(0).double() - x.amin(0)).square().sum()) / 2
    g = graph.build(planner.tiles(x, INF), x, lambda i, j: Cech.lengths(x, i, j, cut))
    e = len(g.length)
    assert 24 * len(x) < e <= len(g.order)
    bounds = g.length.new_tensor([cut, cech_h2.margin(3)])

    def probe(space):
        rows = g.rows(g.place[:e])
        faces = rows.new_empty((e, 2))
        root = rows.new_empty(e)
        cech_h2.kernels.bases[(e,)](
            None, rows, g.near, g.near_rank, x, g.length, *g.lookup(), bounds,
            faces, root, None, None, e, None, None, 0, WIDTH=32, PROBE=True,
            LOOKUP=lookup, SPACE=space, num_warps=1, enable_fp_fusion=False)
        return rows[:, 3], root, faces

    widths, witnesses, faces = probe(False)
    assert (widths < 0).any() and (widths >= 0).any()
    for before, after in zip((widths, witnesses, faces), probe(True)):
        assert torch.equal(before, after)


def _two_witness_cloud():
    return torch.tensor([
        [-.5, 0, 0, 0], [.5, 0, 0, 0], [0, .45, .1, 0],
        [0, -.45, .1, 0], [0, 0, -.71, 1 / 256], [0, 0, -.8, 0],
    ], device="cuda", dtype=torch.float32)


@pytest.mark.parametrize("lookup", [False, True])
@pytest.mark.parametrize("near_midpoint", [False, True])
def test_two_witness_base_and_rounding_veto(monkeypatch, lookup, near_midpoint):
    """Remove the first base if safe. It still witnesses the surviving base."""
    monkeypatch.setattr(cech_h2, "_FILTER_MIN", 4)
    x = _two_witness_cloud()
    if near_midpoint:
        # The face and its outward error bound straddle a float32 radius midpoint.
        x[4] = x.new_tensor([0, 0, -.7100107073783875, .0003343024873174727])
    if not lookup:
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
    g = planner.build_graph(Cech, x, INF)
    E = len(g.length)
    ends = g.ends(slice(E))
    owner = int(((ends[:, 0] == 0) & (ends[:, 1] == 1)).nonzero()[0, 0])
    with monkeypatch.context() as m:
        m.setattr(cech_h2, "_witnesses", lambda *args: 0)
        old = cech_h2.search(g, ends, INF, E + 1)
    monkeypatch.setattr(cech_h2, "_MEMBERS", 1)
    new = cech_h2.search(g, ends, INF, E + 1)
    _by_owner(new)
    before = old.tree[old.tree[:, 0] == owner, 1:].tolist()
    after = new.tree[new.tree[:, 0] == owner, 1:].tolist()
    assert before == [[4, 2], [5, 4]]
    assert after == (before if near_midpoint else [[5, 4]])
    assert torch.equal(old.root, new.root)
    assert torch.equal(old.edges.triangles, new.edges.triangles)
    assert bars(cech_persistence(x, INF, 2)) == exact_complex("cech", x.cpu(), INF, 2)


def test_dense_two_witness_probe_and_fallback(monkeypatch):
    """Exercise the actual crossover as well as the dense public path."""
    x = torch.cat((_two_witness_cloud(), 3 + cloud("uniform", 250, 4, 480)))
    assert cech_h2._witnesses(planner.build_graph(Cech, x[:-1], INF), INF) == 0
    g = planner.build_graph(Cech, x, INF)
    E = len(g.length)
    ends = g.ends(slice(E))
    assert E > 24 * len(x) and cech_h2._witnesses(g, INF) == 2
    assert cech_h2._witnesses(g, 100.) == 0
    assert cech_h2._witnesses(g._replace(length=g.length[:-1]), INF) == 0
    assert cech_h2._witnesses(g._replace(points=x[:, :3]), INF) == 0
    with monkeypatch.context() as m:
        m.setattr(cech_h2, "_witnesses", lambda *args: 0)
        old = cech_h2.search(g, ends, INF, E + 1)
        expected = cech_persistence(x, INF, 2)
    monkeypatch.setattr(cech_h2, "_MEMBERS", 1 << 18)
    new = cech_h2.search(g, ends, INF, E + 1)
    _by_owner(new)
    assert len(new.tree) < len(old.tree)
    assert torch.equal(old.root, new.root)
    assert torch.equal(old.edges.faces[:E], new.edges.faces[:E])
    assert torch.equal(old.edges.triangles, new.edges.triangles)
    assert torch.equal(old.edges.value, new.edges.value)
    selected = []
    select = cech_h2._witnesses

    def observe(g, limit):
        selected.append(select(g, limit))
        return selected[-1]

    monkeypatch.setattr(cech_h2, "_witnesses", observe)
    for a, b in zip(cech_persistence(x, INF, 2), expected, strict=True):
        assert torch.equal(a, b)
    assert selected == [2]


def _changed_parent_cloud():
    return torch.tensor([
        [-.5, 0, 0, 0], [.5, 0, 0, 0], [0, .75, 0, 0], [0, 0, 21 / 64, 0],
        [5 / 32, 5 / 32, 1 / 4, -7 / 32], [0, 1 / 4, -15 / 16, 1 / 16],
    ], device="cuda", dtype=torch.float32)


def test_two_witness_changed_projection(monkeypatch):
    """Triangle 012 switches from point 4 to the root 3 in the boundary of 0125."""
    monkeypatch.setattr(cech_h2, "_FILTER_MIN", 4)
    from flash_ph import h2

    x = _changed_parent_cloud()
    g = planner.build_graph(Cech, x, INF)
    E = len(g.length)
    ends = g.ends(slice(E))
    owner = int(((ends[:, 0] == 0) & (ends[:, 1] == 1)).nonzero()[0, 0])
    truth = exact_complex("cech", x.cpu(), INF, 2)

    def projected(records):
        search = cech_h2.search(g, ends, INF, E + 1)
        assert int(search.root[owner]) == 3
        assert search.tree[search.tree[:, 0] == owner, 1:].tolist() == records
        assert bars(cech_persistence(x, INF, 2)) == truth
        # Isolate the tetrahedron found through a different edge. For one
        # column the high half of every flow key is zero.
        cells = [i for i, (e, a, b) in enumerate(search.cells.tolist())
                 if sorted(ends[e].tolist() + [a, b]) == [0, 1, 2, 5]]
        assert len(cells) == 1 and int(search.cells[cells[0], 0]) != owner
        keys = h2._flow(g, ends, search, search.cells[cells])
        return sorted(sorted(set(ends[t].flatten().tolist())) for t in search.edges.triangles[keys])

    assert projected([]) == [[0, 1, 5], [0, 2, 3], [0, 2, 5], [1, 2, 5]]
    monkeypatch.setattr(cech_h2, "_witnesses", lambda *args: 0)
    assert projected([[2, 4]]) == [[0, 1, 5], [0, 2, 4], [0, 2, 5], [1, 2, 5]]


def test_two_witness_offsets_in_one_batch(monkeypatch):
    """Remove a leading base and an entire edge before a surviving three-base edge."""
    monkeypatch.setattr(cech_h2, "_FILTER_MIN", 4)
    pair, change = _two_witness_cloud(), _changed_parent_cloud()
    fork = pair.new_tensor([
        [-.5, 0, 0, 0], [.5, 0, 0, 0], [0, .8, 0, 0], [0, .3, .7, 0], [0, .3, -.7, 0],
    ])
    change[:, 0] += 4
    fork[:, 0] += 8
    g = planner.build_graph(Cech, torch.cat((pair, change, fork)), INF)
    E = len(g.length)
    ends = g.ends(slice(E))
    owners = [int(((ends[:, 0] == p) & (ends[:, 1] == p + 1)).nonzero()[0, 0])
              for p in (0, 6, 12)]
    first, empty, last = owners
    with monkeypatch.context() as m:
        m.setattr(cech_h2, "_witnesses", lambda *args: 0)
        old = cech_h2.search(g, ends, INF, E + 1)
    assert old.start[owners, 1].tolist() == [2, 1, 3]
    assert old.tree[old.tree[:, 0] == first, 1:].tolist() == [[4, 2], [5, 4]]
    assert old.tree[old.tree[:, 0] == empty, 1:].tolist() == [[8, 10]]

    # The atomic allocation order varies. Put these three full member spans
    # last, in order, so a missed offset write cannot pass by starting at zero.
    original = cech_h2.kernels.filter_bases

    class Ordered:
        def __getitem__(self, grid):
            assert grid == (E,)

            def launch(*args, **kwargs):
                start, span, members = args[14:17]
                active = (start[:, 1] > 0).nonzero().flatten().tolist()
                order = [e for e in active if e not in owners] + owners
                saved = members.clone()
                pos = 0
                for e, (begin, count) in zip(order, span[order].tolist(), strict=True):
                    members[pos:pos + count] = saved[begin:begin + count]
                    span[e, 0] = pos
                    pos += count
                original[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(cech_h2.kernels, "filter_bases", Ordered())
    new = cech_h2.search(g, ends, INF, E + 1)
    _by_owner(new)
    assert new.start[owners, 1].tolist() == [1, 0, 3]
    assert len(new.tree) > 4
    assert new.start[[first, last], 0].tolist() == [len(new.tree) - 4, len(new.tree) - 3]
    assert new.tree[-4].tolist() == [first, 5, 4]
    assert torch.equal(new.tree[-3:], old.tree[old.tree[:, 0] == last])
    assert int((new.cells[:, 0] == last).sum()) == 2
