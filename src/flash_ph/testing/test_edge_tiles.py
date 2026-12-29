"""Edges from tiles against all pairs, with CUDA or TRITON_INTERPRET=1."""
import math
import os

import numpy as np
import pytest
import torch

pytest.importorskip("triton")

from flash_ph import edges
from flash_ph.rips import _cpu_edge_enumerate

INF = math.inf
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


@pytest.fixture
def device():
    if INTERPRET:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    pytest.skip("requires CUDA or TRITON_INTERPRET=1")


cuda = pytest.mark.skipif(INTERPRET or not torch.cuda.is_available(), reason="CUDA required")
# Triton before 3.6 always flushes subnormals, so diagrams never use the matrix there.
matrix = pytest.mark.skipif(
    INTERPRET or not torch.cuda.is_available() or not edges._keeps_subnormals(),
    reason="requires CUDA and Triton with enable_reflect_ftz")


def _reference(points, cutoff):
    """All edges (i, j, length), by i and then j."""
    return _cpu_edge_enumerate(points.cpu(), len(points), cutoff)


def _check(points, cutoff, device, **kwargs):
    found = edges.edge_list(points.to(device), cutoff, **kwargs)
    assert all(v.device == device for v in found)
    i, j, length = (v.cpu() for v in found)
    order = (i.long() * len(points) + j).argsort()
    for actual, expected in zip((i, j, length), _reference(points, cutoff)):
        assert torch.equal(actual[order], expected)


def _line(n=133):
    points = torch.arange(n, dtype=torch.float32)[:, None]
    points[-1] = points[1]
    return points


@pytest.mark.parametrize("all_tiles, max_tiles", [
    (edges.ALL_TILES, edges._MAX_TILES),
    (1, edges._MAX_TILES),  # boxes
    (1, 1),                 # boxes, with a launch for every few tiles
])
@pytest.mark.parametrize("cutoff", [5.0, 1.0, 0.0, 4.999999999, INF])
def test_line(device, monkeypatch, all_tiles, max_tiles, cutoff):
    # Many pairs have the length of the cutoff. Two points coincide.
    monkeypatch.setattr(edges, "ALL_TILES", all_tiles)
    monkeypatch.setattr(edges, "_MAX_TILES", max_tiles)
    _check(_line(), cutoff, device)


@cuda
@pytest.mark.parametrize("boxes", [False, True])
@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 9, 40])
@pytest.mark.parametrize("kind", ["cube", "offset", "scales", "grid", "tiny", "huge", "axis"])
def test_random_clouds(device, monkeypatch, boxes, d, kind):
    rng = np.random.default_rng(d)
    x = rng.random((400, d))
    if kind == "offset":  # float32 keeps only a few bits of the differences
        x += 10.0 ** rng.integers(3, 7)
    elif kind == "scales":
        x *= 10.0 ** rng.integers(-12, 12, (400, 1))
    elif kind == "grid":
        x = np.floor(5 * x)
    elif kind == "tiny":
        x *= 2.0 ** -135
    elif kind == "huge":
        x *= 1e37
    elif kind == "axis":  # one axis without extent, one that hides the others
        x[:, 0] = 1
        x[:, -1] *= 1e20
    points = torch.from_numpy(x.astype(np.float32))
    lengths = _reference(points, INF)[2].sort().values
    if boxes:
        monkeypatch.setattr(edges, "ALL_TILES", 1)
    for share in (.001, .03, .4):
        _check(points, float(lengths[int(share * len(lengths))]), device)


@cuda
@pytest.mark.parametrize("boxes", [False, True])
@pytest.mark.parametrize("cutoff", [
    5e-324, 1e-300, 2.0 ** -150, 2.0 ** -149, 2.0 ** -140, 1e-30, 1e38, 3e38])
def test_cutoffs_far_from_the_coordinates(device, monkeypatch, boxes, cutoff):
    """Neither squares nor scaled coordinates may leave the range that decides."""
    if boxes:
        monkeypatch.setattr(edges, "ALL_TILES", 1)
    small = torch.arange(40.) * 2.0 ** -149
    x = torch.cat((small, 1e-30 * torch.arange(40.), torch.arange(40.), 1e36 * torch.arange(40.)))
    x = torch.stack((x, x.roll(7)), 1)
    x[100:] = x[60:120].clone()
    _check(x, cutoff, device)
    _, marked, unclear = edges.near_tiles(x.to(device), edges.squared(cutoff))
    assert unclear <= marked
    assert cutoff > 1 or marked < 160 * 159 // 4


@cuda
def test_boxes_rule_out_distant_tiles(monkeypatch):
    monkeypatch.setattr(edges, "ALL_TILES", 1)
    x = torch.rand(20_000, 2, generator=torch.Generator().manual_seed(0)).cuda()
    launched = []
    kernel = edges.kernels.tile_bits

    class Spy:
        def __getitem__(self, grid):
            launched.append(grid[0])
            return kernel[grid]

    monkeypatch.setattr(edges.kernels, "tile_bits", Spy())
    i, _, _ = edges.edge_list(x, .01)
    # The first launch compares blocks, the second one points.
    assert len(launched) == 2 and launched[1] < 625 * 626 // 2 // 20
    assert len(i) == len(_reference(x, .01)[0])


@cuda
def test_boxes_are_compared_in_parts(device, monkeypatch):
    monkeypatch.setattr(edges, "ALL_TILES", 1)
    monkeypatch.setattr(edges, "_MAX_TILES", 1100)
    launched = []
    mark = edges._mark
    monkeypatch.setattr(edges, "_mark", lambda f, i, j: launched.append(len(i)) or mark(f, i, j))
    x = torch.rand(50_000, 2, generator=torch.Generator().manual_seed(0))
    _check(x, .004, device)
    # 49 blocks of blocks have 1,225 pairs.
    assert launched[:2] == [1100, 125] and max(launched) == 1100


@cuda
@pytest.mark.parametrize("boxes", [False, True])
@pytest.mark.parametrize("budget", [0, 5000, 1 << 24])
def test_many_pairs_at_the_cutoff(device, monkeypatch, boxes, budget):
    """Float32 cannot rule out any pair here, but only repeated points are edges."""
    if boxes:
        monkeypatch.setattr(edges, "ALL_TILES", 1)
        monkeypatch.setattr(edges, "_MAX_TILES", 5)
    monkeypatch.setattr(edges, "_MAX_UNCLEAR", budget)
    x = torch.eye(20).repeat_interleave(21, 0)
    _check(x, math.sqrt(2), device)
    _check(x, math.nextafter(math.sqrt(2), 2), device)
    tiles, marked, unclear = edges.near_tiles(x.to(device), 2.0)
    assert marked == int(tiles.size.sum()) == 20 * 21 * 10 + unclear
    assert unclear <= budget and (budget < 1 << 24 or unclear == 190 * 21 ** 2)


@cuda
def test_excluded_pairs_need_no_memory(monkeypatch):
    """Only pairs whose rounded square is below that of the cutoff count as edges."""
    from flash_ph import cech_persistence, planner, rips_persistence

    x = torch.eye(8).repeat_interleave(4, 0)
    x = torch.cat((x, torch.arange(4.).repeat(8)[:, None] * 2. ** -42), 1).cuda()
    monkeypatch.setattr(edges, "_MAX_UNCLEAR", 0)
    monkeypatch.setattr(planner, "LARGE_PAIRS", 0)
    monkeypatch.setattr(planner, "edge_budget", lambda points: 64)
    half = math.sqrt(2) / 2
    for h0, _ in (rips_persistence(x, math.sqrt(2)), cech_persistence(x, math.nextafter(half, 0))):
        assert int(h0[:, 1].isinf().sum()) == 8
    # The square of this diameter is above 2, but not its root.
    monkeypatch.setattr(planner, "edge_budget", lambda points: 496)
    assert int(cech_persistence(x, half)[0][:, 1].isinf().sum()) == 1


@pytest.mark.parametrize("d", [1, 2, 7])
def test_spatial_order(device, d):
    x = torch.rand(300, d, generator=torch.Generator().manual_seed(d)).to(device)
    x[:50] = x[50]
    for points in (x, torch.zeros_like(x), x * 1e-40, (x - .5) * 3e38 * 2):
        order = edges.spatial_order(points)
        assert order.sort().values.tolist() == list(range(300))
        assert torch.equal(order, edges.spatial_order(points.clone()))


def test_budget_precedes_emission(device, monkeypatch):
    points = torch.zeros(67, 2, device=device)
    pairs = 67 * 66 // 2
    assert len(edges.edge_list(points, 1., max_edges=pairs)[0]) == pairs
    monkeypatch.setattr(edges, "tile_pairs", None)
    with pytest.raises(MemoryError, match="max_simplices"):
        edges.edge_list(points, 1., max_edges=pairs - 1)


def test_budget_ignores_pairs_at_the_cutoff(device):
    # Float32 cannot tell whether a pair at the cutoff is an edge.
    line = _line().to(device)
    shorter = len(_reference(line, 5.0)[0])
    assert len(edges.edge_list(line, 5.0, max_edges=shorter)[0]) == shorter
    with pytest.raises(MemoryError, match="max_simplices"):
        edges.edge_list(line, 5.0, max_edges=shorter - 1)


def test_total_count_uses_int64(monkeypatch):
    # Simulate the count of a complete graph with just over 2**30 edges.
    size = torch.full((2 ** 20 + 1,), 1024, dtype=torch.int32)
    tiles = edges.Tiles(size, size, size, size, size)
    monkeypatch.setattr(edges, "_mark", lambda launch, i, j: tiles)
    with pytest.raises(OverflowError, match="neighbour lists"):
        edges.edge_list(torch.zeros(2, 1), 1.)
    tiles = edges.Tiles(*[torch.cat((size, size))] * 5)
    with pytest.raises(OverflowError, match="Edge offsets"):
        edges.tile_pairs(tiles)


@cuda
def test_sparse_graphs_need_little_memory():
    x = 9. * torch.arange(400_000, dtype=torch.float32, device="cuda")[:, None]
    x[-1] = x[0] + 1
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    assert [v.tolist() for v in edges.edge_list(x, 2.)] == [[0], [399_999], [1.]]
    assert torch.cuda.max_memory_allocated() - before < 200e6


@cuda
def test_tiny_cutoffs_on_many_points():
    x = torch.arange(65_537, dtype=torch.float32, device="cuda")[:, None]
    assert len(edges.edge_list(x, 1e-40, max_edges=0)[0]) == 0
    x[1] = 0
    assert [v.tolist() for v in edges.edge_list(x, 1e-40, max_edges=1)] == [[0], [1], [0.]]


@cuda
def test_matrix_limits():
    for shape in ((edges.MATRIX_POINTS + 1, 1), (2, edges._MATRIX_AXES + 1)):
        x = torch.zeros(shape, device="cuda")
        assert not edges.fits_matrix(x)
        with pytest.raises(ValueError, match="no matrix"):
            edges.length_matrix(x, 1.)


@matrix
def test_versions_of_triton_that_flush_subnormals_use_lists(monkeypatch):
    from flash_ph import rips_persistence

    x = torch.rand(2000, 2, generator=torch.Generator().manual_seed(0)).cuda()
    expected = rips_persistence(x, INF)
    monkeypatch.setattr(edges, "_keeps_subnormals", lambda: False)
    monkeypatch.setattr(edges, "length_matrix", None)
    assert not edges.fits_matrix(x)
    for a, b in zip(rips_persistence(x, INF), expected):
        assert torch.equal(a, b)


@cuda
def test_lengths_of_strided_lists():
    x = torch.rand(50, 6, device="cuda")
    pairs = torch.randint(50, (40, 2), device="cuda", dtype=torch.int32)
    expected = (x[pairs[:, 0]].double() - x[pairs[:, 1]]).square().sum(1).sqrt().float()
    assert torch.equal(edges.pair_lengths(x, *pairs.unbind(1), INF), expected)
    wide = torch.rand(50, 12, device="cuda")
    wide[:, ::2] = x
    assert torch.equal(edges.pair_lengths(wide[:, ::2], *pairs.unbind(1), INF), expected)


@cuda
def test_spatial_order_with_distant_and_dense_parts():
    """Points that follow each other are close in every part, whatever its scale."""
    x = torch.rand(20_000, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    x[:5000] *= 1e-5
    x[5000:10_000] = 1e4 + 100 * x[5000:10_000]
    x[-1] = 1e9
    order = edges.spatial_order(x)
    assert torch.equal(order.sort().values, torch.arange(len(x), device="cuda"))
    step = x[order].double().diff(dim=0).norm(dim=1)
    part = (order < 5000).long() + 2 * ((order >= 5000) & (order < 10_000))
    for k, size in ((0, 1), (1, 1e-5), (2, 100)):
        inside = step[(part[1:] == k) & (part[:-1] == k)]
        assert len(inside) > 4900 and inside.median() < .1 * size
    # Points that agree do not need to be separated.
    assert len(edges.spatial_order(x[:1].expand(100, 3))) == 100


@cuda
def test_spatial_order_with_axes_for_one_point():
    """The widest axes of the whole cloud may be constant in nearly all of it."""
    x = torch.zeros(20_000, 8, device="cuda")
    x[:, :3] = torch.rand(20_000, 3, generator=torch.Generator().manual_seed(0))
    x[-1, 3:] = 10
    order = edges.spatial_order(x)
    assert torch.equal(order.sort().values, torch.arange(len(x), device="cuda"))
    assert x[order].diff(dim=0).norm(dim=1).median() < .06


@cuda
def test_too_many_edges_are_an_error_before_all_tiles_are_marked(monkeypatch):
    marks = []
    mark = edges._mark
    monkeypatch.setattr(edges, "_mark", lambda *a: marks.append(1) or mark(*a))
    x = torch.rand(200_000, 2, device="cuda")
    with pytest.raises(OverflowError, match="neighbour lists"):
        edges.edge_list(x, INF)
    # Blocks first, then two of about twenty parts.
    assert len(marks) <= 3


def _midpoints(d):
    """Points whose distances lie next to, or on, float32 rounding midpoints."""
    steps = torch.arange(150, dtype=torch.float64)
    x = torch.zeros(300, d, dtype=torch.float64)
    x[:150, 0] = 1 + steps * 2.0 ** -23
    x[150:, 0] = -2.0 ** -24 * (1 + (steps - 75) * 2.0 ** -21)
    if d > 1:
        x[150:, 1:] = 2.0 ** -38 * (steps[:, None] % 5)
    assert torch.equal(x, x.float().double())
    return x.float()


@matrix
@pytest.mark.parametrize("d", [1, 2, 6, 100])
@pytest.mark.parametrize("kind", ["midpoint", "cube", "scales", "grid", "tiny", "huge", "same"])
def test_length_matrix_equals_float64_sums(d, kind):
    rng = np.random.default_rng(d)
    x = torch.from_numpy(rng.random((300, d)).astype(np.float32))
    if kind == "midpoint":
        x = _midpoints(d)
    elif kind == "scales":
        x *= torch.from_numpy(np.float32(10.0 ** rng.integers(-15, 15, (1, d))))
    elif kind == "grid":
        x = (4 * x).floor()
    elif kind == "tiny":
        x = x * 2.0 ** -100 * 2.0 ** -35
    elif kind == "huge":
        x = x * 1e37
    elif kind == "same":
        x[:200] = x[0]
    lengths = _reference(x, INF)[2].sort().values
    some = float(lengths[len(lengths) // 3])
    following = float(np.nextafter(np.float32(some), np.float32(INF)))
    for cutoff in (INF, some, following, some * (1 + 1e-12)):
        expected = torch.full((300, 300), INF)
        i, j, length = _reference(x, cutoff)
        expected[i, j] = expected[j, i] = length
        assert torch.equal(edges.length_matrix(x.cuda(), cutoff).cpu(), expected)


def _length_matrix_edges(points, cutoff):
    lengths = edges.length_matrix(points, cutoff)
    i, j = lengths.isfinite().triu().nonzero().int().T
    return i, j, lengths[i, j]


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("find", [
    edges.edge_list, pytest.param(_length_matrix_edges, marks=matrix),
])
def test_default_dtype_does_not_matter(monkeypatch, dtype, find):
    x = torch.tensor([[0.], [1.0001], [3.]]).cuda()
    cutoff = 1.0002  # below 1.0001 in float16
    expected = _reference(x, cutoff)
    assert len(expected[0]) == 1
    monkeypatch.setattr(edges, "ALL_TILES", 1)
    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        for a, b in zip(find(x, cutoff), expected):
            assert torch.equal(a.cpu(), b)
    finally:
        torch.set_default_dtype(before)


@matrix
def test_dense_graphs_take_lengths_from_the_matrix(monkeypatch):
    x = torch.rand(300, 9, generator=torch.Generator().manual_seed(1))
    calls = []
    compute = edges.length_matrix
    monkeypatch.setattr(edges, "length_matrix", lambda *a: calls.append(1) or compute(*a))
    monkeypatch.setattr(edges, "_MATRIX_WORK", 1)
    device = torch.device("cuda", torch.cuda.current_device())
    for cutoff in (INF, 1.2, float(_reference(x, INF)[2].sort().values[20_000])):
        _check(x, cutoff, device)
    assert len(calls) == 3


@cuda
@pytest.mark.parametrize("find", [
    edges.edge_list, pytest.param(_length_matrix_edges, marks=matrix),
])
def test_overflowing_lengths_are_an_error(find):
    x = torch.tensor([[-3e38], [3e38], [2.9e38]], device="cuda")
    for cutoff in (INF, 1e39):
        with pytest.raises(OverflowError, match="float32"):
            find(x, cutoff)
    assert len(find(x, 1e38)[0]) == 1
