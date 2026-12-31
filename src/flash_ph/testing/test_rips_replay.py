"""The opt-in parent replay path, including checks before global reduction."""
import math
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from flash_ph import edges, h2, rips_persistence, rips_replay as replay, rips_stream
from flash_ph._h1_pairs import killing_triangles
from flash_ph.kernels.rips_replay import _invalid_faces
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
def test_cancel_runs_across_programs():
    lengths = torch.tensor([1, 2, 3, 4, 5, 126, 127, 128, 129, 255, 256, 257, 2048, 4097])
    keys = torch.arange(len(lengths))
    keys[-1] = torch.iinfo(torch.int64).max
    entries = keys.repeat_interleave(lengths).flip(0).cuda()
    assert torch.equal(replay.cancel_pairs(entries).cpu(), keys[lengths % 2 == 1])
    assert torch.equal(replay.cancel_pairs(entries[:1]), entries[:1])
    assert not len(replay.cancel_pairs(entries[:0]))


@cuda
@pytest.mark.parametrize("length", [2**16, 2**16 + 1])
def test_cancel_one_run_filling_layer(length):
    entries = torch.full((length,), 17, dtype=torch.int64, device="cuda")
    assert torch.equal(replay.cancel_pairs(entries), entries[:length % 2])


@pytest.fixture
def layer_graph():
    x = torch.arange(5, dtype=torch.float32, device="cuda")[:, None]
    limit = edges.squared(5.)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    rank = {tuple(pair): i for i, pair in enumerate(g.endpoints.tolist())}
    return g, rank, g.order.new_full((len(g.length),), 3)


@cuda
@pytest.mark.parametrize("pattern", [(2,), (-2,), (2, 3, -1, -2)])
def test_expand_regions(layer_graph, pattern):
    """All faces, all hits, then mixed reservations across three programs."""
    g, rank, root = layer_graph
    n, e = 259, rank[0, 4]
    cols = torch.arange(n, device=root.device) + (1 << 17) - n
    keys = (cols << 46) | (e << 17) | 1
    parent = root.new_tensor([pattern[i % len(pattern)] for i in range(n)])
    mapping = root.new_tensor([0, 17])
    out = keys.new_full((3 * n,), -7)
    status = root.new_zeros(3)
    replay.kernels.expand[(3,)](keys, parent, root, g.endpoints, *g.lookup(), mapping,
                                out, status, n, len(mapping), B=128)
    active, hits, bad = status.tolist()
    faces, terminal = [], []
    for col, y in zip(cols.tolist(), parent.tolist()):
        if y > 0:
            # In the line 0..4 the outer edge 04 owns the current face.
            faces.extend([(col << 46) | (rank[0, y] << 17) | 1,
                          (col << 46) | (rank[1, 4] << 17) | y])
            if y != 3:
                faces.append((col << 46) | (e << 17) | y)
        elif y == -2:
            terminal.append((col << 32) | 17)
    assert (active, hits, bad) == (len(faces), len(terminal), 0)
    assert sorted(out[:active].tolist()) == sorted(faces)
    assert sorted(out[3 * n - hits:].tolist()) == sorted(terminal)
    assert (out[active:3 * n - hits] == -7).all()


@cuda
def test_expand_rejects_missing_parent(layer_graph):
    g, rank, root = layer_graph
    keys = root.new_tensor([(rank[0, 4] << 17) | 1], dtype=torch.int64)
    # An unresolved cache miss complements to INT32_MAX in the row lookup.
    parent = root.new_tensor([-(1 << 31)])
    out = keys.new_full((3,), -7)
    status = root.new_zeros(3)
    replay.kernels.expand[(1,)](keys, parent, root, g.endpoints, *g.lookup(),
                                root.new_tensor([17]), out, status, 1, 1, B=128)
    assert status.tolist() == [0, 0, 8]
    assert out.tolist() == [-7, -7, -7]


@cuda
def test_expand_rejects_truncated_mapping(layer_graph):
    g, rank, root = layer_graph
    cells = root.new_tensor([[rank[0, 4], 1, 2]])
    links = SimpleNamespace(graph=g, root=root, mapping=root.new_tensor([1]))
    cache = SimpleNamespace(links=links, bad=root.new_zeros(1),
                            resolve=lambda keys: root.new_full((len(keys),), -2))
    with pytest.raises(RuntimeError, match="face descent"):
        replay._project(cache, cells, 16)


@cuda
@pytest.mark.parametrize("corner", [0, 4])
def test_negative_face_sets_seed_and_expand_flags(layer_graph, corner):
    g, rank, root = layer_graph
    e = rank[0, 4]
    cells = root.new_tensor([[e, 1, 2]])
    # The negative-rank check sees only the face's leading rank, the maximum
    # of its three edge ranks. Corrupt all three to make that maximum negative.
    for pair in ((corner, 1), (corner, 2), (1, 2)):
        g.rank.masked_fill_(g.rank == rank[tuple(sorted(pair))], -1)
    out = root.new_empty(4, dtype=torch.int64)
    bad = root.new_zeros(1)
    replay.kernels.seed[(1,)](cells, g.endpoints, *g.lookup(), out, bad, 1, B=128)
    assert int(bad) == 2
    keys = out.new_tensor([(e << 17) | 1])
    status = root.new_zeros(3)
    replay.kernels.expand[(1,)](keys, root.new_tensor([2]), root, g.endpoints, *g.lookup(),
                                root.new_tensor([1]), out, status, 1, 1, B=128)
    assert int(status[2]) == 4


@triton.jit
def _check_third_face(W, BAD):
    i = tl.arange(0, 4)
    lower = tl.zeros([4], tl.int64)
    edge = tl.full([4], 5, tl.int32)
    tl.store(BAD + i, _invalid_faces(lower, lower, tl.load(W + i), edge, 2))


@cuda
def test_third_face_requires_owner_and_opposite_vertex():
    # The faces share edges. Supply w independently so u and v stay valid.
    w = torch.tensor([(5 << 32) | 2, (4 << 32) | 2, (6 << 32) | 2, (5 << 32) | 3],
                     dtype=torch.int64, device="cuda")
    bad = torch.empty_like(w, dtype=torch.bool)
    _check_third_face[(1,)](w, bad)
    assert bad.tolist() == [False, True, True, True]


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
    # Reserve faces and hits from several programs in a single layer. Equal
    # triangles in different local columns must survive independently.
    cache.clear()
    cache = replay._Cache(links, int(z.start[:, 1].sum()))
    copies = max(2, 128 // len(cells) + 1)
    offsets = (torch.arange(copies, device=x.device) * len(cells)) << 32
    expected = (offsets[:, None] + full).flatten()
    projected = replay._project(cache, cells.repeat(copies, 1), replay._LAYER) - 1
    assert torch.equal(projected, expected)
