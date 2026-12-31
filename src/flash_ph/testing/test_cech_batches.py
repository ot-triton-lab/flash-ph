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
