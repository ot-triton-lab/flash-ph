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
