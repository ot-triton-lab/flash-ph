"""The opt-in parent replay path, including checks before global reduction."""
from copy import copy
import math

import pytest
import torch
import triton
import triton.language as tl

from flash_ph import edges, graph, h2, rips_persistence, rips_replay as replay, rips_stream
from flash_ph._h1_pairs import killing_triangles
from flash_ph.kernels.rips_h2 import _star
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


@triton.jit
def _seed_masks(ROW, NEAR, NEAR_RANK, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
                OUT, WIDTH: tl.constexpr, LOOKUP: tl.constexpr, TRIALS: tl.constexpr):
    lane = tl.arange(0, WIDTH)
    _, _, _, _, _, _, _, _, _, hits = _star(
        ROW, lane, NEAR, NEAR_RANK, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks,
        steps, None, None, LOOKUP, TRIALS, True)
    tl.store(OUT + lane, hits)


def _link_scan(size, link, trials, *, reverse=False, lookup=True, width=None, masks=None):
    """Give the link of edge 01 an arbitrary simple graph in a fixed lane order."""
    if reverse:
        order = [(0, i) for i in range(2, size + 2)]
        order += [(1, i) for i in range(size + 1, 1, -1)]
    else:
        order = [(p, i) for i in range(2, size + 2) for p in (0, 1)]
    order += [(i + 2, j + 2) for i, j in link]
    e = len(order)
    weight = torch.full((size + 2, size + 2), math.inf)
    for k, (i, j) in enumerate(order + [(0, 1)]):
        weight[i, j] = weight[j, i] = k + 1
    weight = weight.cuda()
    x = torch.arange(size + 2, device="cuda", dtype=torch.float32)[:, None]
    tiles = edges.near_tiles(x, float((size + 2) ** 2))[0]
    build = rips_stream.build if lookup else graph.build
    g = build(tiles, x, lambda i, j: weight[i, j])
    rows = g.order.new_tensor([[e, 0, 1, size]])
    group = g.order.new_zeros(1, dtype=torch.int64)
    width = width or (256 if reverse else 64)
    args = dict(WIDTH=width, LOOKUP=lookup, TRIALS=trials, num_warps=max(1, width // 128))

    if masks is not None:
        out = g.order.new_empty(width)
        _seed_masks[(1,)](rows, g.near, g.near_rank, g.length, *g.lookup(), out, **args)
        values = out.tolist()
        assert {i: values[i] for i in masks} == masks

    def run(certify, store):
        roots = g.order.new_empty(e + 1)
        faces = g.order.new_empty((e + 1, 2)) if store else None
        spans = g.order.new_zeros((e + 1, 2)) if store else None
        out = g.order.new_empty((size * size + 1, 3))
        count = g.order.new_zeros(1, dtype=torch.int64)
        replay.rips_h2.link_forest[(1,)](
            group, rows, g.near, g.near_rank, g.length, *g.lookup(), faces, roots,
            spans, out, count, len(out), CERTIFY=certify, **args)
        assert int(count) <= len(out)
        witness = (faces[e].tolist(), spans[e].tolist()) if store else None
        return int(roots[e]), witness, out[:int(count)].tolist()

    # One program gives deterministic order even for atomic appends.
    stored = run(False, True)
    packed = run(False, False)
    assert run(True, True) == stored
    assert run(True, False) == packed
    return e, stored, packed


@cuda
@pytest.mark.parametrize("connected", [False, True])
def test_connected_trial_neighbours(connected):
    # Root 0 misses only 8. Of the tested neighbours of 8, centres 2
    # and 3 are not adjacent. Centre 1 can connect them in the attachment.
    link = [(0, j) for j in range(1, 10) if j != 8]
    link += [(8, 1), (8, 2), (8, 3), (8, 9), (9, 2)]
    if connected:
        link += [(1, j) for j in range(2, 8)]
    masks = {8: 0b1110 if connected else 0b0010, 9: 0b0101}
    e, stored, packed = _link_scan(10, link, 8, masks=masks)
    chords = [] if connected else [[~e, 10, 4], [~e, 10, 5]]
    assert stored == (2, ([0, 1], [0, 1]), [[e, 10, 3]] + chords)
    assert packed == ((1 << 17) | 3, None, chords)


@cuda
def test_pending_trial_cannot_connect_its_own_attachment():
    # The eighth trial wins. The first trial, still pending, sees 1 and 2.
    # Their only other common neighbour is 7, which is not adjacent to 0.
    link = [(7, j) for j in range(1, 9) if j != 7] + [(0, 1), (0, 2)]
    masks = {0: 0b10, 7: 0b11111110, 8: 0b10000000}
    e, stored, packed = _link_scan(9, link, 8, masks=masks)
    chord = [~e, 2, 4]
    assert stored == (9, ([14, 15], [0, 1]), [[e, 2, 3], chord])
    assert packed == ((1 << 17) | 10, None, [chord])


@cuda
@pytest.mark.parametrize("extra", [False, True])
def test_covered_neighbours_do_not_hide_another_component(extra):
    # Centre 0 wins. Centre 1 covers every tested centre, including
    # vertex 2 outside the winning star. Vertex 8 was never tested.
    link = [(0, j) for j in range(1, 9) if j != 2] + [(1, j) for j in range(2, 8)]
    if extra:
        link.append((2, 8))
    e, stored, packed = _link_scan(9, link, 8)
    chords = [[~e, 4, 10]] if extra else []
    assert stored == (2, ([0, 1], [0, 1]), [[e, 4, 3]] + chords)
    assert packed == ((1 << 17) | 3, None, chords)


@cuda
@pytest.mark.parametrize("trials", [2, 4, 8])
def test_certified_scan_matches_full_search(trials):
    import random

    rng = random.Random(3)
    for n, density in [(9, 0.), (13, 1.), (17, .3), (33, .1), (37, .7), (40, .5)]:
        link = [(i, j) for i in range(n) for j in range(i) if rng.random() < density]
        _link_scan(n, link, trials)


@cuda
@pytest.mark.parametrize("connected", [False, True])
@pytest.mark.parametrize("lookup", [True, False])
def test_first_parent_outside_the_certified_set(connected, lookup):
    # Trial scores decrease with lane, so the winner is 8 and 7 is
    # a common centre. The first parent of 6 is the untested lane 0.
    link = [(8, j) for j in range(8) if j != 6] + [(7, j) for j in range(1, 7)]
    link.append((6, 0))
    if connected:
        link += [(6, 1), (0, 1)]
    e, stored, packed = _link_scan(9, link, 8, reverse=True, lookup=lookup)
    chords = [] if connected else [[~e, 8, 9]]
    assert stored == (10, ([8, 9], [0, 1]), [[e, 8, 2]] + chords)
    assert packed == ((1 << 17) | 11, None, chords)


@cuda
def test_certified_batches_keep_all_records(monkeypatch):
    x = cloud("sphere", 310, 3, 42)
    limit = edges.squared(1.6)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    monkeypatch.setattr(replay, "_BATCH", 4096)
    words, triples = replay._scan(copy(g))
    sizes = set()
    run = replay.rips_h2.link_forest.run

    def original(*args, **kw):
        if kw.pop("CERTIFY"):
            sizes.add(kw["num_warps"])
        return run(*args, **kw)

    monkeypatch.setattr(replay.rips_h2.link_forest, "run", original)
    expected, ordinary = replay._scan(g)
    assert max(sizes) > 1 and len(triples)
    assert torch.equal(words, expected)
    assert sorted(triples.tolist()) == sorted(ordinary.tolist())


@cuda
def test_wide_reactivation_and_new_root():
    # Lane 2016 has priority 63, before 1 and 2. It fails first, then
    # beats 2 again as soon as 1 enters the forest. Without reactivation,
    # 2 would attach to 7 first, changing the next chord. Lane 4 is isolated.
    high = 2016
    link = [(0, j) for j in range(3, 2047) if j not in (4, high)]
    link += [(high, 1), (high, 2), (1, 5), (1, 6), (2, 7)]
    e, stored, packed = _link_scan(2047, link, 8, width=2048)
    parents = [[e, 3, 7], [e, high + 2, 3], [e, 4, 9], [e, 6, 6]]
    chords = [[~e, 3, 8], [~e, 4, high + 2]]
    assert stored == (2, ([0, 1], [0, 4]), parents + chords)
    assert packed == ((4 << 17) | 3, None, chords + [[e, 6, 6]])


@cuda
def test_last_priority_carries_a_nonempty_mask():
    # Centre 1 covers every sampled centre, but misses lane 8. The
    # last lane lies outside the winning star and is adjacent to 1.
    link = [(0, j) for j in range(1, 2047)]
    link += [(1, j) for j in range(2, 2048) if j != 8]
    e, stored, packed = _link_scan(2048, link, 8, width=2048)
    assert stored == (2, ([0, 1], [0, 1]), [[e, 2049, 3]])
    assert packed == ((1 << 17) | 3, None, [])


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
