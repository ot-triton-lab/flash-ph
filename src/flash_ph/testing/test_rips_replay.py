"""The opt-in parent replay path, including checks before global reduction."""
from copy import copy
import math

import pytest
import torch

from flash_ph import edges, h2, rips_persistence, rips_replay as replay, rips_stream
from flash_ph._h1_pairs import killing_triangles
from flash_ph.rips_h1 import Rips
from flash_ph.testing.reference import bars, cloud, full_complex

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_layout_and_sentinels():
    replay._check_layout(2**17 - 1, 2**29 - 1, 32767)
    with pytest.raises(ValueError, match="131072"):
        replay._check_layout(2**17, 0, 0)
    with pytest.raises(MemoryError, match="edges"):
        replay._check_layout(5, 2**29, 10)
    with pytest.raises(MemoryError, match="degree"):
        replay._check_layout(65536, 1, 32768)
    word = torch.tensor([0, -1], dtype=torch.int32)
    assert ((word & replay._VERTEX_MASK) - 1).tolist() == [-1, 131070]
    assert ((word >> 17) & 32767).tolist() == [0, 32767]


def test_parent_state_consumes_packed_words(monkeypatch):
    monkeypatch.setattr(replay, "_BATCH", 2)
    roots = torch.tensor([-1, 0, 1, 131070, 42], dtype=torch.int32)
    counts = torch.tensor([0, 0, 16383, 16384, 32767], dtype=torch.int32)
    words = (counts << 17) | (roots + 1)
    root, state = replay._parent_state(words)
    assert root.data_ptr() == words.data_ptr()
    assert torch.equal(root, roots)
    assert not state[:, 0].any()
    assert torch.equal(state[:, 1], -counts)


@cuda
@pytest.mark.parametrize("kind,n,radius", [("grid", 83, 3.0), ("sphere", 91, 1.6)])
def test_scan_rank_filter(monkeypatch, kind, n, radius):
    """Compare exact decisions and chord representatives, including partial tiles."""
    x = cloud(kind, n, 3, 42)
    limit = edges.squared(radius)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    assert len(g.length) > 255 and n % 32
    assert not replay._index_fits(g)
    monkeypatch.setattr(replay, "_BATCH", 257)
    need = n * ((n + 31) // 32) * 32
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (4 * need - 1, 8 * need))
    assert not replay._index_fits(g)
    control, reference = replay._scan(copy(g))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (4 * need, 8 * need))
    assert replay._index_fits(g)
    observed = []
    run = replay.rips_h2.link_forest.run

    def capture(*args, **kwargs):
        tags = kwargs.get("CODES")
        if tags is not None and not observed:
            observed.append(tags)
        return run(*args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(replay.rips_h2.link_forest, "run", capture)
        words, records = replay._scan(copy(g))
    tags, = observed
    assert tags.nbytes == need and int(tags.max()) > 127
    target = torch.zeros_like(tags)
    i, j = g.endpoints[:len(words)].T
    unit = (len(words) + 254) // 255
    bins = (1 + torch.arange(len(words), device=x.device) // unit).byte()
    target[i, j] = bins
    target[j, i] = bins
    assert torch.equal(tags, target)
    assert torch.equal(words, control)
    assert sorted(records.tolist()) == sorted(reference.tolist())


@cuda
def test_sparse_graph_skips_rank_filter(monkeypatch):
    """A large free-memory reading alone cannot justify a quadratic workspace."""
    x = torch.arange(257, device="cuda", dtype=torch.float32)[:, None]
    limit = edges.squared(1.1)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    monkeypatch.setattr(replay, "_BATCH", 127)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (1 << 30, 1 << 30))
    assert len(g.order) > replay._BATCH and len(g.length) == 256
    assert not replay._index_fits(g)


@cuda
def test_rank_filter_allocation_failure(monkeypatch):
    x = cloud("sphere", 42, 3, 3)
    limit = edges.squared(1.7)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    monkeypatch.setattr(replay, "_BATCH", 97)
    calls = []
    allocate = torch.Tensor.new_zeros

    def bounded(t, size, *args, **kw):
        if kw.get("dtype") == torch.uint8 and size == (len(x), 64):
            calls.append(size)
            raise torch.cuda.OutOfMemoryError("rank index")
        return allocate(t, size, *args, **kw)

    assert replay._index_fits(g)
    with monkeypatch.context() as ctx:
        ctx.setattr(torch.Tensor, "new_zeros", bounded)
        actual, records = replay._scan(copy(g))
    assert calls == [(len(x), 64)]
    monkeypatch.setattr(replay, "_index_fits", lambda _: False)
    expected, ordinary = replay._scan(g)
    assert torch.equal(actual, expected)
    assert sorted(records.tolist()) == sorted(ordinary.tolist())


@cuda
def test_mixed_rank_lookups(monkeypatch):
    # Run indexed and ordinary programs on the same batch. Padding a small
    # graph preserves the relative priority of all active lanes.
    x = cloud("sphere", 42, 3, 3)
    limit = edges.squared(1.7)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    expected, reference = replay._scan(copy(g))
    seen = set()
    run = replay.rips_h2.link_forest.run

    def groups(rows):
        order = torch.arange(len(rows), device=rows.device)
        mid = len(order) // 2
        assert 0 < mid < len(order)
        yield order[:mid], dict(LOOKUP=True, WIDTH=128, num_warps=1)
        yield order[mid:], dict(LOOKUP=True, WIDTH=8192, num_warps=32)

    def check(*args, **kwargs):
        seen.add((kwargs["WIDTH"], kwargs.get("CODES") is not None))
        return run(*args, **kwargs)

    monkeypatch.setattr(g, "by_width", groups)
    monkeypatch.setattr(replay, "_index_fits", lambda _: True)
    monkeypatch.setattr(replay.rips_h2.link_forest, "run", check)
    actual, records = replay._scan(g)
    assert seen == {(128, True), (8192, False)}
    assert torch.equal(actual, expected)
    assert sorted(records.tolist()) == sorted(reference.tolist())


@cuda
def test_retry_scan_without_rank_filter(monkeypatch):
    x = cloud("sphere", 44, 3, 3)
    limit = edges.squared(1.7)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    monkeypatch.setattr(replay, "_BATCH", 43)
    seen = []
    emit = replay.emit

    def interrupted(*args, **kwargs):
        seen.append(True)
        if len(seen) == 2:
            raise torch.cuda.OutOfMemoryError("second batch")
        return emit(*args, **kwargs)

    assert replay._index_fits(g)
    with monkeypatch.context() as ctx:
        ctx.setattr(replay, "emit", interrupted)
        words, records = replay._scan(copy(g))
    monkeypatch.setattr(replay, "_index_fits", lambda _: False)
    control, reference = replay._scan(g)
    assert len(seen) >= 4 and torch.equal(words, control)
    assert sorted(records.tolist()) == sorted(reference.tolist())


def test_replay_requires_cuda():
    with pytest.raises(ValueError, match="CUDA"):
        rips_persistence(torch.zeros((2, 3)), 1, 2, backend="replay")


@pytest.mark.parametrize("width", [1, 4, 120])
def test_numbered_rows(width):
    rows = torch.arange(7)
    columns = torch.arange(width)
    # Some columns tie on the largest birth, exercising reduction after projection.
    c, r = torch.where((columns[:, None] + 2 * rows[None, :]) % 5 < 3)
    keys = c << 32 | r
    direct = killing_triangles(rows, keys, len(rows), width)
    assert torch.equal(killing_triangles(rows, keys, len(rows), width, compact=True), direct)


@cuda
def test_explicit_scope():
    x = torch.eye(3, device="cuda")
    with pytest.raises(ValueError, match="finite cutoff"):
        rips_persistence(x, math.inf, 2, backend="replay")
    with pytest.raises(ValueError, match="max_dim=2"):
        rips_persistence(x, 2., 1, backend="replay")


@cuda
@pytest.mark.parametrize("kind,n,d,r", [
    ("sphere", 44, 3, 1.6), ("grid", 34, 4, math.sqrt(5)),
    ("grid", 34, 4, math.nextafter(math.sqrt(5), math.inf)),
    ("normal", 25, 5, 2.85), ("near-grid", 28, 3, 3.),
    ("clusters", 38, 6, .4), ("uniform", 24, 65, 4.),
    ("line", 20, 3, 0.), ("line", 20, 1, 1e-12),
])
def test_replay_against_all_simplices(monkeypatch, kind, n, d, r):
    x = cloud(kind, n, d, 3)
    x = torch.cat((x, x[:2])).requires_grad_()
    monkeypatch.setattr(replay, "_BATCH", 43)
    monkeypatch.setattr(replay, "_COLUMNS", 3)
    monkeypatch.setattr(replay, "_SLOTS", 96)
    ref = full_complex("rips", x.detach(), r / 2, max_dim=2)
    result = rips_persistence(x, r, 2, backend="replay")
    assert all(not v.requires_grad and v.device == x.device for v in result)
    assert bars(result) == ref


@cuda
def test_octahedron_death_tie_and_single_column_growth(monkeypatch):
    eye = torch.eye(3, device="cuda")
    points = torch.cat((eye, -eye))
    monkeypatch.setattr(replay, "_LAYER", 1)
    monkeypatch.setattr(replay, "_SLOTS", 4)
    for r in [2., math.nextafter(2., math.inf)]:
        assert bars(rips_persistence(points, r, 2, backend="replay")) == full_complex(
            "rips", points, r / 2, max_dim=2)


@cuda
@pytest.mark.parametrize("closed", [False, True])
def test_parent_state_only_for_projection(monkeypatch, closed):
    eye = torch.eye(3, device="cuda")
    points = torch.cat((eye, -eye))
    radius = math.nextafter(2., math.inf) if closed else 2.
    events = []
    pairing, decode = replay.h1.pair_edges, replay._parent_state

    def pair(*args, **kwargs):
        result = pairing(*args, **kwargs)
        events.append("paired")
        return result

    def parents(words):
        events.append("parents")
        return decode(words)

    monkeypatch.setattr(replay.h1, "pair_edges", pair)
    monkeypatch.setattr(replay, "_parent_state", parents)
    actual = rips_persistence(points, radius, 2, backend="replay")
    assert bars(actual) == full_complex("rips", points, radius / 2, max_dim=2)
    assert events == (["paired", "parents"] if closed else ["paired"])


@cuda
@pytest.mark.parametrize("trials", [1, 8])
def test_reconstructed_parents_and_projection(monkeypatch, trials):
    """Every stored exception, chord, H1 witness and projected column must match."""
    x = cloud("sphere", 42, 3, 3)
    limit = edges.squared(1.7)
    monkeypatch.setattr(rips_stream, "_ROOT_TRIALS", trials)
    monkeypatch.setattr(rips_stream, "_root_trials", lambda _: trials)

    def build():
        tiles = edges.near_tiles(x, limit)[0]
        return rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))

    ref = build()
    ends = ref.ends(slice(len(ref.length)))
    z = rips_stream.search(ref, ends, len(ends) + 1)
    assert isinstance(z.tree, rips_stream.HostForest) and len(z.cells)
    table = z.tree.restore()
    g = build()
    monkeypatch.setattr(replay, "_BATCH", 31)
    words, records = replay._scan(g)
    decisions = words.clone()
    faces = replay._witnesses(g, words)
    assert torch.equal(words, decisions)
    root, state = replay._parent_state(words)
    assert torch.equal(root, z.root) and torch.equal(faces[:-1], z.edges.faces[:-1])
    assert torch.equal(-state[:, 1], z.start[:, 1])
    extra = records[records[:, 0] >= 0]
    h2.number(g, ends, extra, torch.arange(len(extra), device=x.device), lambda a, *_: a)
    keys, order = ((extra[:, 0].long() << 32) | extra[:, 1]).sort()
    labels = extra[order, 2].contiguous()
    mapping = torch.arange(1, len(extra) + 1, device=x.device, dtype=torch.int32)
    links = replay._Links(g, root, state, keys, labels, mapping)
    capacity = int(z.start[:, 1].max())
    assert 0 < capacity < int(z.start[:, 1].sum())
    if capacity > 1:
        with pytest.raises(MemoryError, match="parent cache"):
            replay._Cache(links, capacity - 1)
    cache = replay._Cache(links, capacity)
    # Decode by the stored unsigned offsets, not by replay insertion order.
    edge = torch.arange(len(root), device=x.device).repeat_interleave(z.start[:, 1].long())
    pos = torch.arange(len(edge), device=x.device)
    offset = z.start[edge, 0].long() & 0xffffffff
    at = offset + pos - (z.start[:, 1].long().cumsum(0) - z.start[:, 1])[edge]
    low, high = table.low[at], table.high[at].int()
    vertex = (low & 65535) | ((high & 1) << 16)
    upper = high >> 1
    parent = ((low >> 16) & 65535) | ((upper - ((upper & 64) << 1)) << 16)
    assert torch.equal(cache.resolve((edge << 17) | vertex), parent)
    cache.clear()
    assert torch.equal(-state[:, 1], z.start[:, 1])
    assert not state[:, 0].any()
    cells = records[records[:, 0] < 0]
    cells[:, 0].bitwise_not_()

    def canonical(a):
        return a[((a[:, 0].long() << 34) | (a[:, 1].long() << 17) | a[:, 2]).argsort()]

    cells = canonical(cells)
    assert torch.equal(cells, canonical(z.cells))
    full = h2._flow(ref, ends, z._replace(tree=table), cells)
    projected = replay._block(cache, cells, 8) - 1
    assert torch.equal(projected, full)
