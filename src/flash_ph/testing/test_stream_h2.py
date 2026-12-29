"""The batched Rips H2 path, forced on small inputs with independent answers."""
import math

import pytest
import torch

from flash_ph import edges, graph, h2, planner, rips_bits, rips_persistence
from flash_ph import rips_stream as stream
from flash_ph.cech import Cech
from flash_ph.rips_h1 import Rips
from flash_ph.testing.reference import bars, cloud, full_complex

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_pack_parent_and_vertex_bits():
    vertex = torch.tensor([0, 65535, 65536, 131071, 0, 65536], dtype=torch.int32)
    parent = torch.tensor([65536, 1, 131071, -1, -65537, -(1 << 22)], dtype=torch.int32)
    word, high = stream.pack(vertex, parent)
    assert word.element_size() + high.element_size() == 5
    for i, (x, y) in enumerate(zip(vertex.tolist(), parent.tolist())):
        code = (int(high[i]) << 32) | (int(word[i]) & 0xFFFFFFFF)
        assert (code & 65535) | (((code >> 32) & 1) << 16) == x
        bits = ((code >> 16) & 65535) | ((code >> 33) << 16)
        assert bits - ((bits >> 22) << 23) == y


def test_row_batches_keep_wide_and_empty_rows(monkeypatch):
    monkeypatch.setattr(graph, "_ROW_BATCH", 4)
    lengths = torch.tensor([0, 2, 2, 0, 11, 1, 0, 1, 0])
    ptr = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
    parts = list(graph.row_batches(ptr))
    assert [s for _, _, s in parts] == [slice(0, 4), slice(4, 15), slice(15, 17)]
    rank = torch.arange(17).flip(0).int()
    keys = torch.cat([graph.row_keys(ptr, rank, *part) for part in parts])
    rows = torch.repeat_interleave(lengths)
    assert torch.equal(keys, (rows << 32) | rank)


@pytest.fixture
def force(monkeypatch):
    monkeypatch.setattr(planner, "_stream_minimum", lambda _: 1)
    monkeypatch.setattr(rips_bits, "_BIT_POINTS", 0)
    monkeypatch.setattr(stream, "_BATCH", 57)
    monkeypatch.setattr(graph, "_ROW_BATCH", 113)


@cuda
@pytest.mark.parametrize("kind,d,r", [
    ("sphere", 3, math.inf), ("grid", 4, math.sqrt(5)), ("uniform", 6, 1.05),
])
def test_compact_lookup_and_orientation(force, monkeypatch, kind, d, r):
    x = cloud(kind, 85, d, 3)
    limit = edges.squared(r)
    # Exercise multiple whole-row sorts, including a row larger than the batch.
    monkeypatch.setattr(graph, "_ROW_BATCH", 31)
    monkeypatch.setattr(graph, "_ROWS", (8,))
    full = planner.build_graph(Rips, x, limit)
    g = planner.build_h2_graph(Rips, x, limit)
    assert isinstance(g, stream.CompactGraph)
    assert g.choice.element_size() == 2 and g.vertex.numel() == 0
    assert not hasattr(g, 'slot') and not hasattr(g, 'earlier')
    for name in ("ptr", "table", "sides", "order", "length", "rank", "near", "near_rank"):
        assert torch.equal(getattr(g, name), getattr(full, name)), name
    ranks = torch.arange(len(g.length), device=x.device)
    ij = g.ends(ranks)
    assert torch.equal(ij, full.ends(ranks))
    assert torch.equal(g.ranks(*ij.T), ranks.int())
    assert torch.equal(g.ranks(*ij.T.flip(0)), ranks.int())
    at = (g.order < len(ranks)).nonzero()[:, 0]
    assert torch.equal(g.rows(at), full.rows(at))


@cuda
@pytest.mark.parametrize("kind,d,r", [
    ("sphere", 3, 1.6), ("grid", 4, math.sqrt(5)), ("grid", 4, math.nextafter(math.sqrt(5), math.inf)),
    ("clusters", 2, .6), ("uniform", 15, math.inf), ("near-grid", 3, 3.),
])
def test_streamed_diagrams(force, monkeypatch, kind, d, r):
    x = cloud(kind, 31, d, 5)
    expected = full_complex("rips", x, r / 2, max_dim=2)
    seen = []
    batch = stream._batch

    def record(*args):
        result = batch(*args)
        seen.append(len(result))
        return result

    monkeypatch.setattr(stream, "_batch", record)
    monkeypatch.setattr(stream, "_BATCH", 17)
    monkeypatch.setattr(stream, "_INITIAL_RECORDS", 0)  # force local retries
    monkeypatch.setattr(h2, "_STACK", 4)
    with torch.cuda.stream(torch.cuda.Stream()):
        assert bars(rips_persistence(x, r, 2)) == expected
    assert len(seen) > 1


@cuda
def test_no_forest_records(force):
    # A simple path. Every edge has empty link.
    x = torch.arange(80, device='cuda', dtype=torch.float32)[:, None]
    h0, h1, h2_dgm = rips_persistence(x, 1.1, 2)
    assert h0[:, 1].isinf().sum() == 1
    assert len(h1) == len(h2_dgm) == 0


@cuda
def test_stream_bounds_and_fallback(force, monkeypatch):
    x = cloud("sphere", 40, 3, 7)
    assert not planner._can_stream(Cech, x)
    assert not planner._can_stream(Rips, x.cpu())
    assert not planner._can_stream(Rips, x[:1].expand(stream.MAX_POINTS + 1, -1))
    # Only graphs with tile lookup may omit the vertex-indexed neighbour lists.
    with monkeypatch.context() as m:
        m.setattr(graph, "_TABLE_BLOCKS", 0)
        assert isinstance(planner.build_h2_graph(Rips, x, math.inf), graph.Graph)
    with monkeypatch.context() as m:
        m.setattr(stream, "_MAX_ROWS", 1)
        with pytest.raises(MemoryError, match="32-bit"):
            rips_persistence(x, math.inf, 2)
    with monkeypatch.context() as m:
        m.setattr(stream, "_MAX_CHORDS", 0)
        eye = torch.eye(3, device="cuda")
        with pytest.raises(MemoryError, match="chords"):
            rips_persistence(torch.cat((eye, -eye)), math.inf, 2)
    with monkeypatch.context() as m:
        m.setattr(stream, "_MAX_ROOTS", 0)
        with pytest.raises(MemoryError, match="parent indices"):
            rips_persistence(x, math.inf, 2)


@cuda
def test_orientation_code_at_16_bit_boundary():
    # A 32768-entry earlier list requires more than 16 bits with the swap flag.
    at = torch.arange(4, device="cuda")
    rank = at.flip(0).int()
    ends = torch.tensor([[3, 7]], dtype=torch.int32, device="cuda").expand(4, 2).contiguous()
    codes = torch.tensor([0, 1, 65534, 65535], dtype=torch.int32, device="cuda")
    for choice in (codes.short(), codes + 2):
        out = ends.new_empty((4, 4))
        graph.kernels.orient_compact[(1,)](at, rank, choice, ends, out, 4, BLOCK=32)
        expected = codes if choice.dtype == torch.int16 else codes + 2
        assert torch.equal(out[:, 3].flip(0), expected >> 1)
        assert out[:, 1:3].tolist() == [[7, 3], [3, 7], [7, 3], [3, 7]]


@cuda
def test_streamed_growth_and_cutoff(monkeypatch, force):
    # The octahedron has an H2 interval still open at the first limit.
    from types import SimpleNamespace

    monkeypatch.setattr(stream, "_BATCH", 3)
    eye = torch.eye(3, device="cuda")
    x = torch.cat((eye, -eye))
    first = edges.squared(1.5)

    def initial(late):
        lengths = SimpleNamespace(every=15, quantile=lambda _: late.cutoff)
        return planner.InitialGraph(first, x.new_empty((0, 2), dtype=torch.int32),
                                    x.new_empty(0, dtype=torch.float64), lengths, None)

    monkeypatch.setattr(planner, "initial_graph", initial)
    result = rips_persistence(x, 2.1, 2)
    assert bars(result) == full_complex("rips", x, 2.1 / 2, max_dim=2)


@cuda
def test_batch_start_offsets_above_signed_int32(force, monkeypatch):
    # Offset a small real batch as if 2^31 records had already been spilled.
    # The records for each edge remain contiguous even with interleaved chords.
    monkeypatch.setattr(stream, "_BATCH", 4096)
    x = cloud("sphere", 40, 4, 5)
    g = planner.build_h2_graph(Rips, x, math.inf)
    count = len(g.length)
    faces = g.order.new_empty((count, 2))
    root = g.order.new_empty(count)
    start = g.order.new_zeros((count, 2))
    written = (1 << 31) + 31
    tree = stream._batch(g, 0, faces, root, start, written)
    indices = (start[:, 1] > 0).nonzero()[:, 0]
    assert len(indices) and torch.all(start[indices, 0] < 0)
    first = (start[indices, 0].long() & 0xFFFFFFFF) - written
    last = first + start[indices, 1] - 1
    assert torch.equal(tree[first, 0], indices.int())
    assert torch.equal(tree[last, 0], indices.int())


def test_stream_threshold_tracks_device_budget():
    assert planner._stream_minimum(43_000_000) == 43_000_001
    assert planner._stream_minimum(300_000_000) > 120_000_000


def test_wide_parent_restore():
    # Parent fields on the host only contain unsigned vertex IDs.
    roots = torch.tensor([[0, 131071, -(1 << 22) - 1], [1, 65536, -2147483647]], dtype=torch.int32)
    word, high = stream.pack(*roots[:, 1:].T, wide=True)
    assert high.dtype == torch.int32
    assert torch.equal((word & 65535) | ((high & 1) << 16), roots[:, 1])
    assert torch.equal(((word >> 16) & 65535) | ((high >> 1) << 16), roots[:, 2])


def test_pinned_allocation_error(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("pin_memory allocation failed")

    monkeypatch.setattr(torch, "empty_like", unavailable)
    with pytest.raises(MemoryError, match="pinned host memory"):
        stream._offload(torch.zeros(1), None)


@cuda
@pytest.mark.parametrize("settled", [True, False])
def test_late_search_keeps_neighbours(monkeypatch, force, settled):
    from types import SimpleNamespace

    x = cloud("uniform", 28, 2, 9)
    seen = []

    def initial(late):
        lengths = SimpleNamespace(quantile=lambda _: late.cutoff)
        return planner.InitialGraph(2., x.new_empty((0, 2), dtype=torch.int32),
                                    x.new_empty(0, dtype=torch.float64), lengths, None)

    real_settled = h2._settled

    def check(late, g, limit):
        assert isinstance(g, stream.CompactGraph)
        assert len(g.length) == 28 * 27 // 2
        assert len(g.near) == int(g.ptr[-1]) == 2 * len(g.length)
        seen.append(limit)
        # Run the real late search on the retained state, then exercise
        # both the early exit and one more graph build.
        assert real_settled(late, g, limit)
        return settled

    monkeypatch.setattr(planner, "initial_graph", initial)
    monkeypatch.setattr(h2, "_settled", check)
    monkeypatch.setattr(stream, "_NARROW_ROOTS", 0)
    assert bars(rips_persistence(x, math.inf, 2)) == full_complex("rips", x, max_dim=2)
    assert seen == [2.]


@cuda
def test_wide_root_indices_in_projection(monkeypatch, force):
    monkeypatch.setattr(stream, "_NARROW_ROOTS", 0)
    eye = torch.eye(3, device="cuda")
    x = torch.cat((eye, -eye))
    assert bars(rips_persistence(x, math.inf, 2)) == full_complex("rips", x, max_dim=2)


@cuda
def test_overwide_link_rejected_before_scan(force, monkeypatch):
    x = cloud("sphere", 72, 3, 8)
    monkeypatch.setattr(graph, "_WIDTHS", (32,))
    with pytest.raises(MemoryError, match="close to each other"):
        planner.build_h2_graph(Rips, x, math.inf)


def test_root_trial_cost():
    assert stream._trials(100, 0, 0, 0) == 1     # first stars cover every link
    assert stream._trials(100, 6, 0, 6) == 1     # few insertions to save
    assert stream._trials(100, 1000, 950, 700) == 1  # alternatives rarely help
    assert stream._trials(100, 100, 40, 340) == 1  # too many probes per saving
    assert stream._trials(100, 500, 160, 300) == 8
    assert stream._trials(100, 500, 10, 100) == 32


@cuda
def test_better_link_root(force):
    # For pq the first candidate misses b. The second sees both a and b.
    # The chosen root must also change both faces sent to the H1 search.
    x = torch.tensor([[-1., 0.], [1., 0.], [0., .5], [0., -.7], [0., -1.6]], device="cuda")
    g = planner.build_h2_graph(Rips, x, math.inf)
    e = int(g.ranks(*g.order.new_tensor([[0], [1]])))
    for trials, expected, left in [(1, 2, 1), (8, 3, 0)]:
        faces = g.order.new_empty((len(g.length), 2))
        root = g.order.new_empty(len(g.length))
        start = torch.zeros_like(faces)
        stream._batch(g, 0, faces, root, start, 0, trials)
        assert int(root[e]) == expected
        assert int(start[e, 1]) == left
        other = g.ranks(g.endpoints[e], root[e].expand(2))
        assert torch.equal(faces[e].sort().values, other.sort().values)


@cuda
@pytest.mark.parametrize("trials", [8, 32])
@pytest.mark.parametrize("kind", ["grid", "sphere", "normal"])
def test_root_search_matches_full_complex(force, monkeypatch, trials, kind):
    x = cloud(kind, 23, 4, 37)
    if kind == "grid":
        x[-1] = x[0]
    expected = full_complex("rips", x, max_dim=2)
    monkeypatch.setattr(stream, "_root_trials", lambda _: trials)
    monkeypatch.setattr(stream, "_INITIAL_RECORDS", 0)
    assert bars(rips_persistence(x, math.inf, 2)) == expected


@cuda
def test_root_probe_matches_search(force, monkeypatch):
    # Probe every real edge, including empty links. A failed candidate must
    # never displace a better one, even when all members have been tried.
    monkeypatch.setattr(stream, "_BATCH", 1 << 15)
    x = cloud("normal", 70, 8, 11)
    g = planner.build_h2_graph(Rips, x, math.inf)
    assert len(g.order) <= stream._ROOT_SAMPLE
    faces = g.order.new_empty((len(g.length), 2))
    root = g.order.new_empty(len(g.length))
    left = []
    components = []
    for trials in (1, 8, 32):
        start = torch.zeros_like(faces)
        tree = stream._batch(g, 0, faces, root, start, 0, trials)
        left.append(start[:, 1])
        e, a, b = tree.T
        components.append(e[(e >= 0) & (a == b)].sort().values)
    assert (left[1] <= left[0]).all() and (left[1] < left[0]).any()
    assert (left[2] <= left[1]).all()
    assert torch.equal(components[0], components[1])
    assert torch.equal(components[0], components[2])

    def check(rows, initial, best, probes):
        assert rows == len(g.length)
        assert initial == int(left[0].sum()) and best == int(left[1].sum())
        open_links = int((left[0] > 0).sum())
        assert open_links <= probes <= 7 * open_links
        return 8

    monkeypatch.setattr(stream, "_trials", check)
    assert stream._root_trials(g) == 8


@cuda
@pytest.mark.parametrize("trials", [1, 8])
def test_subdivide_before_growing_output(force, monkeypatch, trials):
    # A tiny capacity forces both subdivisions and indivisible link retries.
    x = cloud("sphere", 22, 5, 8)
    expected = full_complex("rips", x, max_dim=2)
    monkeypatch.setattr(stream, "_BATCH_RECORDS", 2)
    monkeypatch.setattr(stream, "_BATCH", 64)
    monkeypatch.setattr(stream, "_root_trials", lambda _: trials)
    real = stream._batch
    failed, accepted = [], []

    def trace(g, begin, faces, root, start, written, trials, end):
        try:
            out = real(g, begin, faces, root, start, written, trials, end)
        except stream.TooMany:
            failed.append((begin, end))
            raise
        assert begin == (accepted[-1][1] if accepted else 0)
        assert written == sum(n for _, _, n in accepted)
        if len(out) > stream._BATCH_RECORDS:
            assert int((g.order[begin:end] < len(g.length)).sum()) == 1
        accepted.append((begin, end, len(out)))
        return out

    monkeypatch.setattr(stream, "_batch", trace)
    assert bars(rips_persistence(x, math.inf, 2)) == expected
    assert failed and any(n > stream._BATCH_RECORDS for _, _, n in accepted)


@cuda
@pytest.mark.parametrize("backend", ["auto", "replay"])
def test_parent_allocation_follows_strict_cutoff(monkeypatch, force, backend):
    from flash_ph import rips_replay

    # The final chord enters just above the strict cutoff of 2.
    owner, name = ((stream.HostForest, "restore") if backend == "auto"
                   else (rips_replay, "_link_state"))
    original = getattr(owner, name)
    calls = []

    def record(*args):
        calls.append(name)
        return original(*args)

    monkeypatch.setattr(owner, name, record)
    eye = torch.eye(3, device="cuda")
    x = torch.cat((eye, -eye))
    for cutoff in (2., math.nextafter(2., math.inf)):
        result = rips_persistence(x, cutoff, 2, backend=backend)
        assert bars(result) == full_complex("rips", x, cutoff / 2, max_dim=2)
        assert len(calls) == int(cutoff > 2.)
