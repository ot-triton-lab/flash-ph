"""The opt-in parent replay path, including checks before global reduction."""
from copy import copy
import math
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from flash_ph import edges, graph, h2, rips_persistence, rips_replay as replay, rips_stream
from flash_ph._h1_pairs import killing_triangles
from flash_ph.kernels.rips_replay import _invalid_faces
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


@cuda
@pytest.mark.parametrize("n", [2, 3, 7, 256, 257, 258, 259, 267])
def test_cone_precheck_against_rank_prefix(n):
    # Lots of equal lengths. The last inputs also straddle the two-byte
    # bin boundary and the 256-position sweep boundary.
    x = torch.arange(n, device="cuda", dtype=torch.float32)[:, None]
    limit = edges.squared(float(n))
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    codes, unit = replay._cone_index(g)
    assert unit == max(1, (len(g.length) + 32766) // 32767)
    rows = g.rows((g.order < len(g.length)).nonzero()[:, 0])
    assert torch.equal(g.near[g.ptr[rows[:, 1]] + rows[:, 3]], rows[:, 2])
    words = g.order.new_full((len(g.length),), -1)
    left = replay._residual_rows(g, rows, words, (codes, unit))
    unresolved = set(left[:, 0].tolist())
    assert len(left) == len(unresolved)
    # An independent graph uses only the true endpoints in increasing rank.
    seen = [set() for _ in range(n)]
    for e, ((p, q), value) in enumerate(zip(g.endpoints[:len(words)].tolist(), words.tolist())):
        if e in unresolved:
            assert value == -1
        else:
            c = value - 1
            link = seen[p] & seen[q]
            assert c in link and link - {c} <= seen[c]
        seen[p].add(q)
        seen[q].add(p)
    if n >= 7:
        assert 0 < len(unresolved) < len(rows)


@cuda
def test_cone_rejects_a_square_and_a_late_obstruction():
    # The first two anchor candidates in a square each miss a vertex.
    # In the large link one obstruction is in the other sweep block.
    for n in (4, 257):
        order = [(p, x) for x in range(2, n + 2) for p in (0, 1)]
        if n == 4:
            order += [(2, 3), (3, 4), (4, 5), (5, 2)]
        else:
            order += [(2, x) for x in range(4, n + 2)]
            order += [(3, x) for x in range(4, n + 2)]
        e = len(order)
        m = torch.full((n + 2, n + 2), math.inf)
        for rank, (i, j) in enumerate(order + [(0, 1)]):
            m[i, j] = m[j, i] = rank + 1
        x = torch.arange(n + 2, device="cuda", dtype=torch.float32)[:, None]
        m = m.cuda()
        tiles = edges.near_tiles(x, float((n + 2) ** 2))[0]
        g = rips_stream.build(tiles, x, lambda i, j: m[i, j])
        row = g.order.new_tensor([[e, 0, 1, n]])
        words = g.order.new_full((e + 1,), -1)
        left = replay._residual_rows(g, row, words, replay._cone_index(g))
        assert torch.equal(left, row) and int(words[e]) == -1


def _ordered_cone_graph(n, prefix, tail=math.inf):
    """A prescribed rank prefix. Keep the remaining marked pairs for the cutoff tests."""
    x = torch.arange(n, dtype=torch.float32, device="cuda")[:, None]
    weights = torch.full((n, n), float(tail), dtype=torch.float32)
    for i, (u, v) in enumerate(prefix):
        weights[u, v] = weights[v, u] = i + 1
    weights = weights.cuda()
    tiles = edges.near_tiles(x, float(n * n))[0]
    return rips_stream.build(tiles, x, lambda i, j: weights[i, j])


@cuda
@pytest.mark.parametrize("swap", [False, True])
def test_cone_at_reverse_search_boundary(monkeypatch, swap):
    # The first two candidates on p are nonadjacent leaves. The true
    # centre is last on p, outside the eight best original scores. On q
    # it is the first or second candidate. Vertex 11 breaks the size tie.
    p, q = int(swap), 1 - int(swap)
    order = [(q, 11)] if swap else []
    order.append((q, 10))
    order.extend((u, v) for v in range(2, 10) for u in (p, q))
    order.extend((v, 10) for v in range(2, 10))
    order.extend([(p, 10), (p, q)])
    e = len(order) - 1
    g = _ordered_cone_graph(12, order)
    row = g.rows((g.order == e).nonzero()[:, 0])
    assert row.tolist() == [[e, p, q, 9]]
    # The reverse match is at the lower bound or the last legal slot.
    at = g.ptr[q] + (10 if swap else 9)
    assert int(g.near_rank[at]) == e and int(g.near[at]) == p
    assert int(g.ptr[q + 1] - at) == (1 if swap else 2)

    monkeypatch.setattr(replay, "_cone_budget", lambda _: False)
    before, baseline = replay._scan(copy(g))
    assert int(before[e]) == ((7 << 17) | 3)
    monkeypatch.setattr(replay, "_cone_budget", lambda _: True)
    words, records = replay._scan(copy(g))
    assert int(words[e]) == 11
    assert sorted(records.tolist()) == sorted(baseline.tolist())
    assert replay._witnesses(g, words)[e].tolist() == [e - 1, int(swap)]

    # Every leaf gets the new centre as parent without a cache refill.
    root, state = replay._parent_state(words)
    empty = root.new_empty(0)
    links = replay._Links(g, root, state, empty.long(), empty, empty)
    cache = replay._Cache(links, 16)
    leaves = torch.arange(2, 10, device=root.device)
    assert cache.resolve((e << 17) | leaves).tolist() == [10] * 8
    assert cache.used == 0

    # A missing reverse match or an inconsistent endpoint must leave the
    # decision untouched for the ordinary scan.
    index = replay._cone_index(g)
    for field in ("near_rank", "near"):
        damaged = copy(g)
        values = getattr(g, field).clone()
        values[at] = e + 1 if field == "near_rank" else q
        setattr(damaged, field, values)
        out = root.new_full((e + 1,), -1)
        assert torch.equal(replay._residual_rows(damaged, row, out, index), row)
        assert int(out[e]) == -1


@cuda
def test_cone_rejects_equal_labels_including_bucket_zero():
    # 66430 edges require bins of width three. The first two triangles
    # close in the same bin as their incident edges. The last one closes
    # just inside a new bin. Keep the rejected rows in their input order.
    prefix = [(0, 2), (1, 2), (0, 1), (3, 5), (4, 5), (3, 4),
              (6, 8), (7, 8), (9, 10), (6, 7)]
    g = _ordered_cone_graph(365, prefix, tail=100.)
    codes, unit = replay._cone_index(g)
    assert len(g.length) == 66430 and unit == 3
    assert int(codes.min()) >= 0 and int(codes.max()) < 1 << 30
    rows = g.order.new_tensor([[5, 3, 4, 1], [9, 6, 7, 1], [2, 0, 1, 1]])
    words = g.order.new_full((len(g.length),), -1)
    left = replay._residual_rows(g, rows, words, (codes, unit))
    assert torch.equal(left, rows[[0, 2]])
    assert words[[2, 5, 9]].tolist() == [-1, -1, 9]


@cuda
def test_cone_missing_edge_and_allocation_failure(monkeypatch):
    # Vertices 2 and 3 are earlier common neighbours of 01 but do not
    # share a marked pair. The absent rank is clipped to the top code.
    x = torch.tensor([[0., 0.], [1., 0.], [.5, .8], [.5, -.8]], device="cuda", dtype=torch.float32)
    limit = edges.squared(1.01)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    assert len(g.order) == len(g.length) == 5
    index = replay._cone_index(g)
    assert int(index[0][g.ptr[0]]) >> 15 == 32767
    row = g.rows((g.order == 4).nonzero()[:, 0])
    out = g.order.new_full((5,), -1)
    assert torch.equal(replay._residual_rows(g, row, out, index), row)
    assert int(out[4]) == -1

    expected, records = replay._scan(copy(g))

    def fail(_):
        raise torch.cuda.OutOfMemoryError("allocating the cone index")

    monkeypatch.setattr(replay, "_cone_budget", lambda _: True)
    monkeypatch.setattr(replay, "_cone_index", fail)
    actual, retry = replay._scan(g)
    assert torch.equal(actual, expected)
    assert sorted(retry.tolist()) == sorted(records.tolist())


@cuda
def test_cone_empty_filtration_skips_index(monkeypatch):
    g = _ordered_cone_graph(5, [])
    assert len(g.order) and not len(g.length)
    monkeypatch.setattr(replay, "_cone_index", lambda _: pytest.fail("empty index"))
    words, records = replay._scan(g)
    assert words.shape == (0,) and records.shape == (0, 3)
    assert len(g.near_rank) == len(g.order) == 0


def test_cone_screen_preserves_record_capacity(monkeypatch):
    # Screening removes only rows that emit nothing. All the extra roots and
    # chords in a full batch can come from the remaining quarter of its rows.
    n = 1 << 20
    g = SimpleNamespace(order=torch.arange(n, dtype=torch.int32), length=range(n),
                        rows=lambda ids: ids, by_width=lambda rows: ())
    monkeypatch.setattr(replay, "_residual_rows", lambda g, rows, words, index: rows[:n // 4])
    capacities = []

    def reserve(launch, columns, device, capacity, *, most):
        capacities.append(capacity)
        return torch.empty((0, columns), dtype=torch.int32, device=device)

    monkeypatch.setattr(replay, "emit", reserve)
    replay._scan_ranges(g, None)
    replay._scan_ranges(g, object())
    assert capacities == [n // 32, n // 32]


@cuda
def test_cone_rechecks_the_same_batch_after_too_many_records(monkeypatch):
    # The first two four-vertex components each emit one extra root. The final
    # link has only vertex 12, a candidate on the reverse side alone.
    order = []
    for i in (0, 4):
        order.extend((u, v) for u in (i, i + 1) for v in (i + 2, i + 3))
        order.append((i, i + 1))
    order.extend([(8, 10), (8, 11), (8, 12), (9, 12), (9, 13), (9, 14), (8, 9)])
    g = _ordered_cone_graph(15, order)
    # Put the two records in opposite halves of the first true-edge batch.
    g.order = g.order.sort().values
    monkeypatch.setattr(replay, "_BATCH", len(order))
    monkeypatch.setattr(replay, "_cone_budget", lambda _: True)
    expected, records = replay._scan(copy(g))
    assert len(records) == 2 and int(expected[-1]) == 13
    screen = replay._residual_rows
    decisions = []

    def watch(graph, rows, words, index):
        includes_last = (rows[:, 0] == len(order) - 1).any()
        if includes_last:
            words[-1] = -1
        left = screen(graph, rows, words, index)
        if includes_last:
            assert not (left[:, 0] == len(order) - 1).any()
            decisions.append(int(words[-1]))
        return left

    # TooMany from emit forces a split. The final edge must be
    # certified twice without duplicating either root record.
    monkeypatch.setattr(replay, "_RECORDS", 1)
    monkeypatch.setattr(replay, "_residual_rows", watch)
    actual, retry = replay._scan(g)
    assert decisions == [13, 13]
    assert torch.equal(actual, expected)
    assert sorted(retry.tolist()) == sorted(records.tolist())


@cuda
@pytest.mark.parametrize("cone", [False, True])
def test_cone_with_a_long_reverse_prefix(cone):
    # Four common neighbours, followed by 29996 neighbours of the hub
    # alone. The square's obstructions are in the last reverse block.
    n = 30_002
    order = [(0, v) for v in (2, 3, 4, 5)]
    order.extend((1, v) for v in (4, 2, 3, 5))
    order.extend((1, v) for v in range(6, n))
    if cone:
        order.extend([(2, 4), (3, 4), (4, 5)])
    else:
        order.extend([(2, 3), (3, 4), (4, 5), (2, 5)])
    e = len(order)
    order.append((0, 1))

    # Pack just these edges, without allocating a quadratic weight matrix.
    i, j = torch.tensor(order, dtype=torch.int32, device="cuda").T.contiguous()
    tiles = edges._pack_pairs(n, i, j)
    keys, ranks = (i.long() * n + j).sort()

    def lengths(a, b):
        return (ranks[torch.searchsorted(keys, a.long() * n + b)] + 1).float()

    x = torch.arange(n, dtype=torch.float32, device="cuda")[:, None]
    g = rips_stream.build(tiles, x, lengths)
    row = g.rows((g.order == e).nonzero()[:, 0])
    assert row.tolist() == [[e, 0, 1, 4]]
    assert int(g.near_rank[g.ptr[1] + 30_000]) == e
    words = g.order.new_full((e + 1,), -1)
    left = replay._residual_rows(g, row, words, replay._cone_index(g))
    if cone:
        assert not len(left) and int(words[e]) == 5
    else:
        assert torch.equal(left, row) and int(words[e]) == -1


@cuda
@pytest.mark.parametrize("enabled", [False, True])
def test_release_cone_storage_before_joining_outputs(monkeypatch, enabled):
    import weakref

    x = cloud("sphere", 75, 3, 19)
    limit = edges.squared(1.55)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    codes, joins = [], []
    allocate, merge = replay._cone_index, torch.cat

    def keep_reference(graph):
        data = allocate(graph)
        codes.append(weakref.ref(data[0]))
        return data

    def join(pieces, *args, **kwargs):
        if pieces and pieces[0].ndim == 2 and pieces[0].shape[1] == 3:
            assert len(g.order) == len(g.near_rank) == 0
            assert all(ref() is None for ref in codes)
            joins.append(len(pieces))
        return merge(pieces, *args, **kwargs)

    monkeypatch.setattr(replay, "_cone_budget", lambda _: enabled)
    monkeypatch.setattr(replay, "_cone_index", keep_reference)
    monkeypatch.setattr(replay, "_BATCH", 97)
    monkeypatch.setattr(torch, "cat", join)
    _, records = replay._scan(g)
    assert bool(codes) == enabled and len(records) and len(joins) == 1


@cuda
def test_cone_precheck_retry_and_cutoff(monkeypatch):
    x = cloud("sphere", 54, 3, 9)
    limit = edges.squared(1.7)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    assert not replay._cone_budget(g)
    words, records = replay._scan(copy(g))
    monkeypatch.setattr(replay, "_BATCH", 73)
    need = 4 * g.near.nbytes
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (need - 1, need))
    assert not replay._cone_budget(g)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (need, need))
    assert replay._cone_budget(g)
    try_rows = replay._residual_rows
    calls = []

    def fail(*args):
        calls.append(True)
        if len(calls) == 2:
            raise torch.cuda.OutOfMemoryError("after a partial screen")
        return try_rows(*args)

    monkeypatch.setattr(replay, "_residual_rows", fail)
    actual, extra = replay._scan(g)
    assert len(calls) == 2
    assert torch.equal(words, actual)
    assert sorted(records.tolist()) == sorted(extra.tolist())


@cuda
@pytest.mark.parametrize("seed", [0, 2, 7])
def test_precheck_matches_all_simplices_with_ties(monkeypatch, seed):
    x = torch.cartesian_prod(*(torch.arange(3, dtype=torch.float32) for _ in range(3)))
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))].cuda()
    x = torch.cat((x, x[:2]))
    screen = replay._residual_rows
    counts = []

    def observe(g, rows, words, index):
        left = screen(g, rows, words, index)
        counts.append(len(rows) - len(left))
        return left

    monkeypatch.setattr(replay, "_BATCH", 19)
    monkeypatch.setattr(replay, "_SLOTS", 128)
    monkeypatch.setattr(replay, "_cone_budget", lambda _: True)
    monkeypatch.setattr(replay, "_residual_rows", observe)
    for radius in [2.0, math.nextafter(2.0, math.inf)]:
        counts.clear()
        ref = full_complex("rips", x, radius / 2, max_dim=2)
        assert bars(rips_persistence(x, radius, 2, backend="replay")) == ref
        assert sum(counts) > 0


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

    def run(certify, store, **options):
        roots = g.order.new_empty(e + 1)
        faces = g.order.new_empty((e + 1, 2)) if store else None
        spans = g.order.new_zeros((e + 1, 2)) if store else None
        out = g.order.new_empty((size * size + 1, 3))
        count = g.order.new_zeros(1, dtype=torch.int64)
        replay.rips_h2.link_forest[(1,)](
            group, rows, g.near, g.near_rank, g.length, *g.lookup(), faces, roots,
            spans, out, count, len(out), CERTIFY=certify, **args, **options)
        assert int(count) <= len(out)
        witness = (faces[e].tolist(), spans[e].tolist()) if store else None
        return int(roots[e]), witness, out[:int(count)].tolist()

    # One program gives deterministic order even for atomic appends.
    stored = run(False, True)
    packed = run(False, False)
    assert run(True, True) == stored
    assert run(True, False) == packed
    if width == 2048 and replay._cap_registers(
            SimpleNamespace(length=range(replay._BATCH + 1), order=g.order)):
        assert run(True, False, maxnreg=64) == packed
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


@pytest.mark.parametrize("cc", [(8, 0), (8, 6), (9, 0)])
def test_replay_register_device_and_size(monkeypatch, cc):
    from triton.backends.nvidia.compiler import CUDAOptions

    monkeypatch.setattr(torch.version, "cuda", "12.9")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: cc)
    order = SimpleNamespace(is_cuda=True, device=torch.device("cuda"))
    g = SimpleNamespace(order=order, length=range(replay._BATCH))
    assert not replay._cap_registers(g)
    g.length = range(replay._BATCH + 1)
    supported = "maxnreg" in CUDAOptions.__dataclass_fields__
    assert replay._cap_registers(g) == (cc == (8, 0) and supported)
    order.is_cuda = False
    assert not replay._cap_registers(g)


def test_replay_register_limit(monkeypatch):
    # A fixed launch trace exercises the real width buckets without CUDA.
    widths = graph._WIDTHS
    rows = torch.zeros((len(widths), 4), dtype=torch.int32)
    rows[:, 3] = torch.tensor(widths)
    g = SimpleNamespace(order=torch.arange(len(widths)), length=range(len(widths)),
                        rows=lambda ids: rows[ids], table=[0], lookup=lambda: (),
                        near=None, near_rank=None)
    g.by_width = lambda rows: graph.RankLookup.by_width(g, rows)
    calls = []

    class Trace:
        def __getitem__(self, grid):
            return lambda *args, **kw: calls.append((kw["WIDTH"], kw.get("maxnreg")))

    monkeypatch.setattr(replay.rips_h2, "link_forest", Trace())
    monkeypatch.setattr(replay, "_BATCH", len(widths))
    assert not replay._cap_registers(g)
    replay._scan_ranges(g, None)
    assert calls == [(w, None) for w in widths]
    calls.clear()
    monkeypatch.setattr(replay, "_cap_registers", lambda g: True)
    replay._scan_ranges(g, None)
    assert calls == [(w, 64 if 512 <= w <= 2048 else None) for w in widths]
    calls.clear()
    monkeypatch.setattr(rips_stream, "_ROOT_TRIALS", 1)
    replay._scan_ranges(g, None)
    assert calls == [(w, None) for w in widths]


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
        kw.pop("maxnreg", None)
        if kw.pop("CERTIFY"):
            sizes.add(kw["num_warps"])
        return run(*args, **kw)

    monkeypatch.setattr(replay.rips_h2.link_forest, "run", original)
    expected, ordinary = replay._scan(g)
    assert max(sizes) > 1 and len(triples)
    assert torch.equal(words, expected)
    assert sorted(triples.tolist()) == sorted(ordinary.tolist())


@cuda
def test_sm80_register_limit_preserves_batched_scan(monkeypatch):
    """Exercise all three capped widths with the production batch size."""
    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("Replay register limit requires SM80")
    from triton.backends.nvidia.compiler import CUDAOptions

    if "maxnreg" not in CUDAOptions.__dataclass_fields__:
        pytest.skip("Compiler has no maxnreg option")
    x = cloud("sphere", 2048, 3, 42)
    limit = edges.squared(1.6)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    assert len(g.length) > replay._BATCH and replay._cap_registers(g)
    run = replay.rips_h2.link_forest.run
    seen = set()

    def trace(*args, **kw):
        if "maxnreg" in kw:
            assert kw["CERTIFY"]
            seen.add((kw["WIDTH"], kw["maxnreg"]))
        return run(*args, **kw)

    def scan():
        # Bypass cone screening in both runs so all widths reach link_forest.
        words, parts = replay._scan_ranges(g, None)
        assert parts
        # Atomic appends can arrive in any order. Keep multiplicity and pack
        # both 17-bit vertices below the signed edge ID for a single sort.
        e, x, y = torch.cat(parts).long().T
        return words, ((e << 34) | (x << 17) | y).sort().values

    monkeypatch.setattr(replay.rips_h2.link_forest, "run", trace)
    words, records = scan()
    assert seen == {(512, 64), (1024, 64), (2048, 64)}
    seen.clear()
    # Keep the same certified algorithm and change only the compiler option.
    monkeypatch.setattr(replay, "_cap_registers", lambda graph: False)
    expected, ordinary = scan()
    assert not seen
    assert torch.equal(words, expected)
    assert torch.equal(records, ordinary)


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


@pytest.mark.parametrize("flag,message", [(1, "Incomplete"), (2, "Inconsistent"), (3, "Inconsistent")])
def test_replay_retry_flags(monkeypatch, flag, message):
    root = torch.zeros(1, dtype=torch.int32)
    state = root.new_tensor([[0, -1]])
    cache = replay._Cache(replay._Links(None, root, state, root.long(), root, root), 1)
    flags = iter((1, flag))

    def query(keys):
        cache.bad.fill_(next(flags))
        return root.new_full((len(keys),), replay._MISSING)

    monkeypatch.setattr(cache, "_query", query)
    monkeypatch.setattr(cache, "_fill", lambda *_: None)
    with pytest.raises(RuntimeError, match=message):
        cache.resolve(root.long())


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
def test_replay_widths_and_slots():
    sizes = [0, 32767] + [x + d for x in graph._WIDTHS[:-1] for d in (-1, 0, 1)]
    lengths = torch.tensor(sizes * 9, device="cuda", dtype=torch.int32)
    n = len(lengths)
    ids = torch.arange(n - 1, -1, -1, device="cuda", dtype=torch.int32)
    choice = (2 * lengths + ((ids // len(sizes)) & 1)).short()
    endpoints = torch.stack((ids, ids + 1), dim=1)
    counts = ids % 7 + 1
    ends = counts.cumsum(0, dtype=torch.int32)
    state = ids.new_zeros((n, 2))
    rows = ids.new_empty((n, 4))
    kind = ids.new_empty(n, dtype=torch.uint8)
    bins = ids.new_zeros(len(graph._WIDTHS) + 1)
    replay.kernels.prepare[(triton.cdiv(n, 128),)](
        ids, ends, choice, endpoints, state, rows, kind, bins, 77, n, N_WIDTHS=len(graph._WIDTHS), B=128)
    assert torch.equal(state[ids, 0], 77 + ends - counts)
    assert torch.equal(rows[:, 0], ids)
    assert torch.equal(rows[:, 3], lengths[ids])
    swap = (choice[ids].int() & 1) != 0
    p, q = endpoints[ids].T
    assert torch.equal(rows[:, 1], torch.where(swap, q, p))
    assert torch.equal(rows[:, 2], torch.where(swap, p, q))
    expected = torch.searchsorted(ids.new_tensor(graph._WIDTHS), lengths[ids])
    assert torch.equal(kind.long(), expected)
    assert torch.equal(bins.long(), expected.bincount(minlength=len(bins)))


@cuda
@pytest.mark.parametrize("unknown", [None, 256, 318])
def test_replay_numbering_across_blocks(unknown):
    # Exercise a sliced fill, two program boundaries and the final partial
    # block. The missing key can precede an existing key or exceed the table.
    start, total = 5, 319
    i = torch.arange(total, device="cuda", dtype=torch.int32)
    edge, vertex = (1 << 28) + i // 3, 90000 + i
    roots = i.new_tensor([0, 64, 126, 127, 128, 129, 255, 256, 257, 318])
    parent = vertex + 1
    parent[roots] = vertex[roots]
    tree = i.new_full((start + total + 7, 3), -17)
    tree[start:start + total] = torch.stack((edge, vertex, parent), 1)
    known = roots if unknown is None else roots[roots != unknown]
    keys = (edge[known].long() << 32) | vertex[known]
    labels = ~torch.arange(len(known), device=i.device, dtype=i.dtype)
    expected = tree.clone()
    expected[start + known, 2] = labels
    status = i.new_zeros(2)
    replay.kernels.number_roots[(triton.cdiv(total, 128),)](
        tree[start:], keys, labels, status, total, len(keys), len(keys).bit_length(), B=128)
    assert status.tolist() == [0, int(unknown is not None)]
    assert torch.equal(tree, expected)


@cuda
@pytest.mark.parametrize("wrong_count", [False, True])
def test_failed_replay_never_publishes_a_range(wrong_count):
    # The last edge in an octahedron has a disconnected link. With no number
    # for its second root even an otherwise successful replay must fail.
    eye = torch.eye(3, device="cuda")
    x = torch.cat((eye, -eye))
    limit = edges.squared(2.)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    words, records = replay._scan(g)
    root, state = replay._parent_state(words)
    e, v, _ = records[records[:, 0] >= 0][0]
    key = (e.long() << 17) | v
    if wrong_count:
        state[e, 1] -= 1
    empty = root[:0]
    cache = replay._Cache(replay._Links(g, root, state, empty.long(), empty, empty), 4)
    with pytest.raises(RuntimeError, match="disagrees" if wrong_count else "Unnumbered root"):
        cache.resolve(key.repeat(129))
    assert cache.n_live == cache.used == 0
    assert (state[:, 1] <= 0).all()


@pytest.fixture
def octahedra_cache():
    # Two disjoint octahedra give at least two disconnected links. Each has
    # just one exceptional vertex, a second root with a known negative label.
    eye = torch.eye(3, device="cuda")
    octahedron = torch.cat((eye, -eye))
    x = torch.cat((octahedron, octahedron + 8))
    limit = edges.squared(2.)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    words, records = replay._scan(g)
    root, state = replay._parent_state(words)
    extra = records[records[:, 0] >= 0]
    keys = ((extra[:, 0].long() << 32) | extra[:, 1]).sort().values
    edge = keys >> 32
    assert len(keys) >= 2 and (state[edge, 1] == -1).all()
    labels = ~torch.arange(len(keys), device=x.device, dtype=torch.int32)
    links = replay._Links(g, root, state, keys, labels, root[:0])
    queries = (edge << 17) | (keys & replay._VERTEX_MASK)
    return replay._Cache(links, len(keys)), queries, labels


@cuda
@pytest.mark.parametrize("sentinel", [False, True])
@pytest.mark.parametrize("miss_at,flag", [(0, 2), (128, 3)])
def test_corrupt_resident_with_cache_miss(octahedra_cache, sentinel, miss_at, flag):
    cache, queries, labels = octahedra_cache
    assert torch.equal(cache.resolve(queries[:1]), labels[:1])
    cache.tree[0, 2] = replay._MISSING if sentinel else cache.links.root[queries[0] >> 17]
    # An error dominates a miss within one program. A separate program
    # reporting only the miss sets the low bit alongside the error bit.
    batch = queries[:1].repeat(129)
    batch[miss_at] = queries[-1]
    with pytest.raises(RuntimeError, match="Inconsistent Rips H2 parent range"):
        cache.resolve(batch)
    assert int(cache.bad) == flag
    assert cache.used == cache.n_live == 1


@cuda
def test_append_missing_links_then_reuse_resident_parents(octahedra_cache, monkeypatch):
    cache, queries, labels = octahedra_cache
    assert torch.equal(cache.resolve(queries[-1:]), labels[-1:])
    assert cache.used == cache.n_live == 1
    first = cache.tree[0].clone()
    assert torch.equal(cache.resolve(queries), labels)
    assert cache.used == cache.n_live == len(queries)
    assert torch.equal(cache.tree[0], first)
    assert cache.links.state[queries[0] >> 17, 0] == 1

    def unexpected_fill(*args):
        pytest.fail("A fully resident query tried to refill the cache")

    monkeypatch.setattr(cache, "_fill", unexpected_fill)
    assert torch.equal(cache.resolve(queries), labels)


@cuda
@pytest.mark.parametrize("trials,fit_all", [(1, False), (8, False), (1, True)])
def test_reconstructed_parents_and_projection(monkeypatch, trials, fit_all):
    """Every stored exception, chord, H1 witness and projected column must match."""
    x = cloud("sphere", 80 if fit_all else 42, 3, 3)
    limit = edges.squared(1.7)
    monkeypatch.setattr(rips_stream, "_ROOT_TRIALS", trials)
    monkeypatch.setattr(rips_stream, "_root_trials", lambda _: trials)
    # The stored forest and its exact projected columns use the original
    # root choices, even when a small batch size would enable prechecking.
    monkeypatch.setattr(replay, "_cone_budget", lambda _: False)

    def build():
        tiles = edges.near_tiles(x, limit)[0]
        return rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))

    ref = build()
    ends = ref.ends(slice(len(ref.length)))
    z = rips_stream.search(ref, ends, len(ends) + 1)
    assert isinstance(z.tree, rips_stream.HostForest) and len(z.cells)
    table = z.tree.restore()
    g = build()
    monkeypatch.setattr(replay, "_BATCH", 257 if fit_all else 31)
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
    if fit_all:
        capacity = int(z.start[:, 1].sum())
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
    if fit_all:
        assert cache.used == capacity and cache.n_live > 256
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
    projected = replay._block(cache, cells, 1 << 18 if fit_all else 8) - 1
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


def _check_cone_projection(g, old, words, records, certified):
    """Compare the new star with that same star in a stored forest."""
    root, state = replay._parent_state(words.clone())
    prior = (old & replay._VERTEX_MASK) - 1
    changed = (root != prior).nonzero()[:, 0]
    assert len(changed) and certified[changed].all() and (prior[changed] >= 0).all()
    assert torch.equal(words[~certified], old[~certified])
    assert (root[certified] >= 0).all() and not state[certified, 1].any()

    # Independent of the precomputed codes and of the GPU rank lookup.
    ends = g.ends(slice(len(root)))
    seen = [dict() for _ in range(g.n)]
    faces = replay._witnesses(g, words).tolist()
    queries, expected = [], []
    for e, ((p, q), accepted, c, swap) in enumerate(zip(
            ends.tolist(), certified.tolist(), root.tolist(), (g.choice & 1).tolist())):
        if accepted:
            link = seen[p].keys() & seen[q].keys()
            assert c in link and link - {c} <= seen[c].keys()
            witness = [seen[p][c], seen[q][c]]
            assert faces[e] == (witness[::-1] if swap else witness)
            for v in sorted(link):
                queries.append((e << 17) | v)
                expected.append(c)
        seen[p][q] = seen[q][p] = e

    # A certified star never emits a root or a chord. In the stored
    # reference keep all other ranges and their original numbering.
    stored = rips_stream.search(copy(g), ends, len(ends) + 1)
    assert torch.equal(prior, stored.root) and len(stored.cells)
    start = stored.start.clone()
    start[certified] = 0
    assert torch.equal(start[:, 1], -state[:, 1])
    reference = stored._replace(tree=stored.tree.restore(), root=root, start=start)

    extra = records[records[:, 0] >= 0]
    h2.number(g, ends, extra, torch.arange(len(extra), device=root.device), lambda a, *_: a)
    keys, order = ((extra[:, 0].long() << 32) | extra[:, 1]).sort()
    labels = extra[order, 2].contiguous()
    mapping = torch.arange(1, len(extra) + 1, device=root.device, dtype=torch.int32)
    cache = replay._Cache(replay._Links(g, root, state, keys, labels, mapping), g.degree)
    assert cache.resolve(root.new_tensor(queries, dtype=torch.int64)).tolist() == expected
    assert cache.used == 0

    # Include a valid tetrahedron through every replaced root, even if
    # the ordinary chord set would never query a given edge.
    rank = g.ranks(prior[changed], root[changed])
    assert ((rank >= 0) & (rank < changed)).all()
    probes = torch.stack((changed.int(), prior[changed], root[changed]), dim=1)
    cells = torch.cat((stored.cells, probes))
    full = h2._flow(g, ends, reference, cells)
    assert torch.equal(replay._block(cache, cells, 1 << 16) - 1, full)


@cuda
@pytest.mark.parametrize("trials", [1, 8])
def test_cone_replay_with_changed_roots_and_chords(monkeypatch, trials):
    x = cloud("sphere", 42, 3, 3)
    radius = 1.7
    limit = edges.squared(radius)
    tiles = edges.near_tiles(x, limit)[0]
    g = rips_stream.build(tiles, x, lambda i, j: Rips.lengths(x, i, j, limit))
    monkeypatch.setattr(rips_stream, "_ROOT_TRIALS", trials)
    monkeypatch.setattr(rips_stream, "_root_trials", lambda _: trials)
    monkeypatch.setattr(replay, "_BATCH", 31)
    monkeypatch.setattr(replay, "_cone_budget", lambda _: False)
    old, expected = replay._scan(copy(g))
    assert (expected[:, 0] < 0).any()

    screen = replay._residual_rows
    certified = torch.zeros_like(old, dtype=torch.bool)

    def observe(graph, rows, words, index):
        left = screen(graph, rows, words, index)
        certified[rows[:, 0]] = True
        certified[left[:, 0]] = False
        return left

    monkeypatch.setattr(replay, "_cone_budget", lambda _: True)
    with monkeypatch.context() as active:
        active.setattr(replay, "_residual_rows", observe)
        words, records = replay._scan(copy(g))
    assert sorted(records.tolist()) == sorted(expected.tolist())
    _check_cone_projection(g, old, words, records, certified)
    ref = full_complex("rips", x, radius / 2, max_dim=2)
    result = rips_persistence(x, radius, 2, backend="replay")
    assert bars(result) == ref
