"""Run with CUDA or TRITON_INTERPRET=1 on a CPU build with Triton installed."""
import os
from math import comb

import numpy as np
import pytest
import torch

from flash_ph.boruvka import spanning_forest
from flash_ph.gpu_reduction import reduce_with_basis
from flash_ph.rips import rips_filtration
from flash_ph.testing.test_decomposition import _reference


@pytest.fixture
def device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.importorskip("triton")
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    pytest.skip("requires CUDA or TRITON_INTERPRET=1")


def test_parallel_sparse_reduction():
    # Test the same parallel column operations on machines without Triton.
    g = torch.Generator().manual_seed(174)
    for n in (1, 8, 31, 53):
        D = torch.triu(torch.randint(2, (n, n), generator=g), diagonal=1)
        keys = torch.where(D.T.flatten())[0]
        r, v = reduce_with_basis(keys, n, n ** 3 + 1)
        R, V = torch.zeros_like(D), torch.zeros_like(D)
        R[r % n, r // n] = 1
        V[v % n, v // n] = 1
        assert torch.equal(D @ V % 2, R)
        assert not V.tril(-1).any() and V.diag().all()
        low = (R * torch.arange(1, n + 1)[:, None]).amax(0)
        assert torch.unique(low[low > 0]).numel() == (low > 0).sum()


def _cases():
    octahedron = torch.cat([torch.eye(3), -torch.eye(3)])
    yield torch.empty(0, 2), 1.
    yield torch.zeros(6, 2), 1.
    yield torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]), 1.25
    yield octahedron, 1.5
    yield octahedron, 2.1
    # The first link vertex missing an edge to the root may still kill H2.
    for seed in (11, 18, 41):
        g = torch.Generator().manual_seed(seed)
        yield torch.randint(0, 5, (10, 3), generator=g).float(), 6.5


@pytest.mark.parametrize("dim", [1, 2])
def test_gpu_identity_and_interval_parity(device, dim, monkeypatch):
    from flash_ph import gpu_pairs as gpu

    monkeypatch.setattr(gpu, "_BATCH", 3)
    for points, threshold in _cases():
        order, values, _, pairs, apparent = _reference(points, threshold, dim)
        diameter = dict(zip(order, values))
        f = rips_filtration(points.to(device), threshold)
        mst = spanning_forest(f.edge_i, f.edge_j, f.n)
        full = gpu.persistence_pairs(f, dim)
        subset = gpu.higher_apparent_pairs(f, dim)
        intervals = gpu.higher_intervals(f, dim, mst)
        for tables, expected in ((full, pairs), (subset, apparent[1:])):
            for table, lookup in zip(tables, expected):
                assert table.as_dict() == lookup
                assert list(table.as_dict()) == [s for s in order if s in lookup]
                for t in table:
                    assert t.dtype == torch.int32 and t.device == device
        for bars, lookup in zip(intervals, pairs[1:]):
            expected = [(diameter[b], diameter.get(d, float("inf")))
                        for b, d in lookup.items()
                        if d is None or diameter[b] < diameter[d]]
            ref = torch.tensor(expected, device=device).view(-1, 2)
            torch.testing.assert_close(bars, ref)


def test_gpu_dense_shortcut(device, monkeypatch):
    from flash_ph import gpu_pairs as gpu

    def unexpected(*args, **kwargs):
        pytest.fail("a fully apparent complex needs no residual columns")

    n = 12
    f = rips_filtration(torch.arange(n, device=device).float()[:, None], n)
    monkeypatch.setattr(gpu.Links, "residuals", unexpected)
    monkeypatch.setattr(gpu.Boundaries, "tetrahedra", unexpected)
    h0, h1, h2 = gpu.persistence_pairs(f, 2)
    assert len(h0.birth_vertices) == n
    assert len(h1.birth_vertices) == comb(n - 1, 2)
    assert len(h2.birth_vertices) == comb(n - 1, 3)
    assert (h2.death_vertices >= 0).all()

    # For intervals, certify that all triangles pair locally before
    # allocating a cubic table. A square still has an essential H1 bar.
    monkeypatch.setattr(gpu.Links, "materialize", unexpected)
    mst = torch.arange(n - 1, device=device)
    assert all(not len(d) for d in gpu.higher_intervals(f, 2, mst))
    square = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], device=device)
    f = rips_filtration(square, 1.1)
    diagrams = gpu.higher_intervals(f, 2, mst[:3])
    assert diagrams[0].tolist() == [[1., float("inf")]]
    assert diagrams[1].shape == (0, 2)


def test_gpu_export_limits_and_basis(device):
    from flash_ph.gpu_decomposition import decompose

    pts = torch.cat([torch.eye(3), -torch.eye(3)])
    f = rips_filtration(pts.to(device), 2.1)
    order, _, D, _, _ = _reference(pts, 2.1, 2)
    dec = decompose(f, 2, len(order), 10_000)
    assert dec.simplices == order
    np.testing.assert_array_equal(dec.D.toarray(), D)
    R, V = dec.R.toarray(), dec.V.toarray()
    np.testing.assert_array_equal((D @ V) % 2, R)
    assert not np.tril(V, -1).any() and V.diagonal().all()
    nnz = dec.D.nnz + dec.R.nnz + dec.V.nnz
    with pytest.raises(MemoryError, match="max_nnz"):
        decompose(f, 2, len(order), nnz - 1)
    with pytest.raises(MemoryError, match="max_simplices"):
        decompose(f, 2, len(order) - 1, nnz)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_public_dispatch(monkeypatch):
    from flash_ph import RipsComplex

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected CPU fallback")

    monkeypatch.setattr("flash_ph.giotto.from_filtration", unexpected)
    monkeypatch.setattr("flash_ph.cpu_reduction._cliques", unexpected)
    monkeypatch.setattr("flash_ph.rips_h1.rips_h1", unexpected)
    points = torch.cat([torch.eye(3), -torch.eye(3)]).cuda()
    obj = RipsComplex(points, 1.5)
    obj.compute_persistence(max_dim=2, backend="gpu")
    assert obj.betti_numbers() == [1, 0, 1]
    assert obj.persistence_pairs(2)[2].as_dict() == {(3, 4, 5): None}
    assert not obj.apparent_pairs(2)[2].as_dict()
    assert obj.decomposition(2).D.shape == (26, 26)


def _ordered_link(device, n, earlier, later):
    """Isolate the last-edge group uv of a weighted graph for kernel tests."""
    from flash_ph.kernels.links import Links
    from flash_ph.rips import RipsFiltration, _build_vertex_csr

    # The n link vertices are all joined to u and v before uv.
    spokes = [(x, y) for x in range(n) for y in (n, n + 1)]
    e = len(spokes) + len(earlier)
    edges = spokes + earlier + [(n, n + 1)] + later
    i, j = torch.tensor(edges, device=device, dtype=torch.int32).T.contiguous()
    ranks = torch.arange(len(edges), device=device, dtype=torch.int32)
    length = ranks.float() + 1
    csr = _build_vertex_csr(i, j, n + 2)
    f = RipsFiltration(i, j, length, *csr, n + 2)
    ptr = torch.zeros(len(edges) + 1, dtype=torch.int64, device=device)
    ptr[e + 1:] = n
    tri = (e << 32) | torch.arange(n, device=device)
    first = torch.full_like(i, -1)
    first[e] = 0
    witness = [-1] * n
    for x, w in sorted(earlier, reverse=True):
        witness[w] = x
    return Links(f, ptr, tri), first, torch.tensor(witness, device=device, dtype=torch.int32)


def test_link_components_cross_words_and_batches(device, monkeypatch):
    from flash_ph import gpu_pairs as gpu
    from flash_ph.kernels import link_components

    # 0 and 2 connect via the later vertex 65. A path through 3 is invalid
    # since it is not an extension. The edge 0-31 is too late to count.
    candidates = [0, 2, 31, 32, 40, 63, 64, 65, 66]
    earlier = [(0, 65), (2, 65), (0, 3), (3, 32), (40, 66)]
    earlier += [(x, w) for w in [67, 68, 69] for x in candidates]
    args = _ordered_link(device, 70, earlier, [(0, 31)])
    monkeypatch.setattr(gpu, "_BATCH", 3)
    monkeypatch.setattr(link_components, "_MASK_WORDS", 4)  # one 128-bit row
    batches = list(gpu._tet_batches(*args, 68))
    assert all(0 < len(batch) <= 3 for batch in batches)
    expected = [(w << 32) | x for w in (68, 69) for x in (31, 32, 40, 63, 64)]
    assert torch.cat(batches).tolist() == expected


def test_link_component_fallback_keeps_order(device, monkeypatch):
    from flash_ph import gpu_pairs as gpu
    from flash_ph.kernels import link_components

    edges = [(0, 4), (1, 4), (2, 4), (3, 4), (0, 2)]
    args = _ordered_link(device, 5, edges, [])
    monkeypatch.setattr(gpu, "_BATCH", 1)
    monkeypatch.setattr(link_components, "_MAX_WIDTH", 4)
    assert torch.cat(list(gpu._tet_batches(*args, 4))).tolist() == [
        (4 << 32) | 1, (4 << 32) | 3,
    ]


def test_mixed_link_widths_preserve_global_ranks(device, monkeypatch):
    from flash_ph import gpu_pairs as gpu
    from flash_ph.kernels import link_components

    monkeypatch.setattr(gpu, "_BATCH", 3)
    monkeypatch.setattr(link_components, "_MAX_WIDTH", 4)
    points = torch.randint(0, 5, (11, 3), generator=torch.Generator().manual_seed(11)).float()
    f = rips_filtration(points.to(device), 6.5)
    sizes = gpu.Links(f).offsets().diff()
    assert (sizes > 4).any() and ((sizes >= 3) & (sizes <= 4)).any()
    result = gpu.persistence_pairs(f, 2)
    _, _, _, pairs, _ = _reference(points, 6.5, 2)
    for table, expected in zip(result, pairs):
        assert table.as_dict() == expected


def test_noncontiguous_pivots_across_batches():
    """Sparse triangle keys can be too large to multiply by the row stride."""
    from flash_ph.gpu_reduction import reduced_batches

    stride = (2**30 - 1) << 16
    rows = [stride - (1 << 38) * (i + 1) - 1 for i in range(9)]
    g = torch.Generator().manual_seed(389)
    columns = torch.stack([torch.randperm(len(rows), generator=g)[:4] for _ in range(40)])
    faces = torch.tensor(rows)[columns]
    owners, expected = {}, {}
    for j, values in enumerate(faces.tolist()):
        col = set(values)
        while col:
            low = max(col)
            if low not in owners:
                owners[low] = col
                expected[low] = j
                break
            col ^= owners[low]

    def lookup(_batch):
        return lambda _ids, low: torch.full_like(low, -1)

    for width in (1, 3, 17, 40):
        batches = torch.arange(len(columns)).split(width)
        result = {}
        for low, death in reduced_batches(stride, lookup, batches, faces.__getitem__):
            result.update(zip(low.tolist(), death.tolist()))
        assert result == expected


def test_streamed_links_and_implicit_pivots(device):
    from flash_ph import gpu_pairs as gpu
    from flash_ph.bench.bench_crossover import _tile_stats

    points = torch.randint(0, 5, (12, 3), generator=torch.Generator().manual_seed(18)).float()
    f = rips_filtration(points.to(device), 6.5)
    links = gpu.Links(f)
    first = links.first()
    ptr, tri = links.materialize()
    # A tile may start beyond the old signed 32-bit triangle rank limit.
    offset = 1 << 34
    shifted = links._run(2, offsets=ptr + offset, out_begin=offset, size=len(tri))
    assert torch.equal(shifted, tri)
    witness = gpu.Links(f, ptr, tri).first()
    edge = tri >> 32
    root = first[edge]
    bad = (root != tri.int()) & (root != witness)
    limit = torch.full_like(first, torch.iinfo(torch.int32).max)
    limit.scatter_reduce_(0, edge[bad], tri[bad].int(), reduce="amin")
    active = limit[edge] != torch.iinfo(torch.int32).max
    assert active.any() and not active.all()

    actual_limit, tiles = links.active_tiles(first, 3)
    assert torch.equal(actual_limit, limit)
    selected = []
    for tile in tiles:
        assert 0 < tile.rows <= 3 + f.n - 2
        assert tile.tri_ptr[0] == 0 and tile.tri_ptr[-1] == tile.rows
        selected.append(tile.triangles)
    assert len(selected) > 1
    assert torch.equal(torch.cat(selected), tri[active])
    edges = zip(f.edge_i.tolist(), f.edge_j.tolist())
    sizes = list(map(len, selected))
    assert _tile_stats(f.n, edges, 3) == (sum(sizes), len(sizes), max(sizes))

    low = gpu._compact(tri)
    ids = torch.arange(len(tri), device=device)
    last = torch.full_like(low, -1)
    actual = gpu.apparent_tets(f, first, limit, last, ids, low)
    expected = (low << 16) | witness.long()
    assert torch.equal(expected, actual)
    # No implicit pivot can persist at the same low in the next round.
    stable = ids[expected < 0]
    again = gpu.apparent_tets(f, first, limit, last, stable, low[stable])
    assert (again == -1).all()


@pytest.mark.parametrize("width", [3, 1024])
def test_diagrams_skip_triangle_table(device, width, monkeypatch):
    from flash_ph import gpu_pairs as gpu
    from flash_ph.kernels import link_components

    def unexpected(*args, **kwargs):
        pytest.fail("the diagram path materialized the triangle table")

    monkeypatch.setattr(gpu.Links, "materialize", unexpected)
    monkeypatch.setattr(gpu, "_TILE_ROWS", 3)
    monkeypatch.setattr(gpu, "_BATCH", 2)
    monkeypatch.setattr(link_components, "_MAX_WIDTH", width)
    # A finite H2 bar, an essential one and tied births on a denser cloud.
    octahedron = torch.cat((torch.eye(3), -torch.eye(3)))
    points = torch.randint(0, 5, (11, 3), generator=torch.Generator().manual_seed(11)).float()
    for pts, cutoff in ((octahedron, 2.1), (octahedron, 1.5), (points, 6.5)):
        order, values, _, expected, _ = _reference(pts, cutoff, 2)
        diam = dict(zip(order, values))
        f = rips_filtration(pts.to(device), cutoff)
        mst = spanning_forest(f.edge_i, f.edge_j, f.n)
        actual = gpu.higher_intervals(f, 2, mst)
        for bars, pairs in zip(actual, expected[1:]):
            ref = [(diam[b], diam.get(d, float("inf"))) for b, d in pairs.items()
                   if d is None or diam[b] < diam[d]]
            torch.testing.assert_close(bars, torch.tensor(ref, device=device).view(-1, 2))


def test_streamed_support_offsets_and_growth():
    from flash_ph.gpu_reduction import _Pivots, _copy

    past = _Pivots()
    n = (1 << 45) + 37
    moved = 0
    expected = {}
    for b in range(64):
        # Local column numbers repeat across batches. Their low keys do not.
        low = torch.tensor([n - b - 1, 500 + b])
        ids = torch.tensor([1, 3])
        entries = torch.tensor([n + 1, n + low[0], 3 * n + 2, 3 * n + 7, 3 * n + low[1]])
        expected[int(low[0])] = [1, int(low[0])]
        expected[int(low[1])] = [2, 7, int(low[1])]
        old = getattr(past, "entries", None)
        past.append(entries, ids, low, n)
        if old is not None and old.data_ptr() != past.entries.data_ptr():
            moved += 5 * b
    assert moved < 4 * past.used
    targets = torch.arange(len(expected))
    got = _copy(past.entries, past.starts, past.sizes, targets, n)
    assert past.keys.tolist() == sorted(expected)
    assert got.tolist() == [i * n + v for i, k in enumerate(sorted(expected)) for v in expected[k]]
