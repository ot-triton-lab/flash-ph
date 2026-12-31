"""The opt-in parent replay path, including checks before global reduction."""
import math

import pytest
import torch

from flash_ph import edges, graph, h2, rips_persistence, rips_replay as replay, rips_stream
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
@pytest.mark.parametrize("wide", [False, True])
def test_wrapped_range_and_stamp_rebase(monkeypatch, wide):
    # Each component has one long edge and k mutually nonadjacent
    # common neighbours. Its range consists of k-1 numbered roots.
    def component(k):
        eye = torch.eye(5, device="cuda")
        return torch.cat((0.625 * eye[:1], -0.625 * eye[:1], eye[1:k + 1]))

    x = torch.cat([component(k) + i * 4 for i, k in enumerate((2, 4, 2))])
    limit = edges.squared(1.3)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    words, extra = replay._scan(g)
    root, state = replay._parent_state(words)
    assert len(extra) == 5 and (extra[:, 0] >= 0).all()
    keys = ((extra[:, 0].long() << 32) | extra[:, 1]).sort().values
    edges_by_key = keys >> 32
    labels = ~torch.arange(5, dtype=torch.int32, device=x.device)
    if wide:
        monkeypatch.setattr(rips_stream, "_NARROW_ROOTS", 4)
        labels -= (1 << 31) - 1 - len(labels)
    else:
        labels -= (1 << 22) - 5
    links = replay._Links(g, root, state, keys, labels, root[:0])
    cache = replay._Cache(links, 4)
    assert cache.tree.high.element_size() == (4 if wide else 1)
    queries = (edges_by_key << 17) | (keys & replay._VERTEX_MASK)
    singles = (state[edges_by_key, 1] == -1).nonzero()[:, 0]
    triple = (state[edges_by_key, 1] == -3).nonzero()[:, 0]
    assert len(singles) == 2 and len(triple) == 3

    def check(i):
        assert torch.equal(cache.resolve(queries[i]), labels[i])

    check(singles)
    check(triple)
    assert cache.head == 5
    check(singles[1:])
    check(triple)
    assert cache.head == 5
    # Move the logical clock close to the int32 limit without changing
    # physical positions or relative ages. The next fills must rebase.
    shift = ((2**31 - 1 - cache.head) // 4) * 4
    state[state[:, 0] > 0, 0] += shift
    cache.head += shift
    check(singles[:1])
    check(singles[1:])
    assert cache.head == 2**31 - 1
    check(triple)
    assert cache.head == 10
    check(triple)
    check(singles[1:])
    assert cache.head == 10
    cache.clear()
    assert not state[:, 0].any() and cache.head == 0
    check(singles)
    # An allocation error after assigning stamps must not make them
    # visible when some other fill advances the head past them.
    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("prepare")

    with monkeypatch.context() as mp:
        mp.setattr(torch, "stack", fail)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="prepare"):
            check(triple)
    assert not state[:, 0].any() and cache.head == 0
    check(singles)
    check(triple)
    for invalid in (-1, 2**63 - 1):
        cache.clear()
        check(singles)
        saved = keys.clone()
        keys.fill_(invalid)
        with pytest.raises(RuntimeError, match="Unnumbered root"):
            cache.resolve(queries[triple])
        assert not state[:, 0].any() and cache.head == 0
        keys.copy_(saved)
        check(triple)


@cuda
def test_packed_replay_uses_high_vertex_bits():
    # The active link is the path 2--3--4 with first root 2. Move this
    # five-vertex tile past 2**16 without building any pairs in the gap.
    g = graph.RankLookup()
    offset = 1 << 16
    g.points = torch.zeros((offset + 5, 1), device="cuda")
    ids = torch.arange(5, dtype=torch.int32, device="cuda") + offset
    g.degree = 4
    blocks = offset // 32 + 1
    g.table = ids.new_full((blocks * blocks,), -1)
    g.table[-1] = 0
    pairs = [(0, 2), (1, 2), (0, 3), (1, 3), (0, 4), (1, 4), (2, 3), (3, 4), (0, 1)]
    g.endpoints = ids.new_tensor(pairs) + offset
    ranks, sides = [], []
    for i in range(32):
        side = len(ranks) << 32
        for j in range(5):
            edge = tuple(sorted((i, j)))
            if edge in pairs:
                side |= 1 << j
                ranks.append(pairs.index(edge))
        sides.append(side)
    g.rank, g.sides = ids.new_tensor(ranks), ids.new_tensor(sides, dtype=torch.int64)
    g.ptr, g.vertex = ids.new_zeros(offset + 6), ids[:0]
    g.near = ids[2:]
    g.choice = ids.new_full((9,), 6, dtype=torch.int16)
    root, state = ids.new_full((9,), -1), ids.new_zeros((9, 2))
    root[8], state[8, 1] = offset + 2, -1
    links = replay._Links(g, root, state, ids[:0].long(), ids[:0], ids[:0])
    cache = replay._Cache(links, 1)
    key = (8 << 17) | ids[-1:].long()
    assert torch.equal(cache.resolve(key), ids[3:4])
    assert cache.tree.high.item() == 3
    assert torch.equal(cache.resolve(key), ids[3:4]) and cache.head == 1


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
    queries = (edge << 17) | vertex
    assert torch.equal(cache.resolve(queries), parent)
    # Revisit every exception without clearing. Even with a full cache at
    # entry, the shuffled pass must wrap more than once.
    assert len(queries) > 3 * capacity
    rng = torch.Generator(device=x.device).manual_seed(42)
    shuffled = torch.randperm(len(queries), generator=rng, device=x.device)
    for batch in shuffled.split(7):
        assert torch.equal(cache.resolve(queries[batch]), parent[batch])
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
