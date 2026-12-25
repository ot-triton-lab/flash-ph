"""Check slab sizes and output order with CUDA or TRITON_INTERPRET=1."""
import os

import pytest
import torch

pytest.importorskip("triton")

from flash_ph.kernels import edge_kernel as edges


@pytest.fixture
def device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    pytest.skip("requires CUDA or TRITON_INTERPRET=1")


@pytest.mark.parametrize("capacity", [1, 3, 11, 29, 121])
def test_tile_order_and_bounds(capacity):
    blocks = 11
    actual = []
    for row, col, (width, height) in edges._tile_slabs(blocks, capacity):
        assert 0 < width * height <= capacity
        actual.extend((i, j) for i in range(row, row + height)
                      for j in range(col, col + width) if i <= j)
    assert actual == [(i, j) for i in range(blocks) for j in range(i, blocks)]


@pytest.mark.parametrize("capacity,threshold_sq", [
    (2, 25.0),              # split a row, exclude exact ties
    (10, float("inf")),     # multiple rows per slab, all edges
    (10, 1.0),              # duplicates and empty tiles
    (25, 25.0),             # a single slab, reuse counts
    (2, 0.0),               # no output
])
def test_slab_edges(device, monkeypatch, capacity, threshold_sq):
    monkeypatch.setattr(edges, "_MAX_TILES", capacity)
    n, block = 133, 32
    points = torch.arange(n, dtype=torch.float32)[:, None]
    points[-1] = points[1]
    # Independent enumeration ordered by tile, then row within each tile.
    i, j = torch.triu_indices(n, n, offset=1)
    d2 = (points[i] - points[j]).square().sum(1)
    take = d2 < threshold_sq
    i, j, d2 = i[take], j[take], d2[take]
    order = ((i // block) * n + j // block).argsort(stable=True)
    expected = i[order].int(), j[order].int(), d2[order]

    actual = edges.direct_edge_enumerate(
        points.to(device), n, threshold_sq, block, max_edges=len(i),
    )
    for got, want in zip(actual, expected):
        assert got.device == device
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


def test_slab_budget_precedes_emission(device, monkeypatch):
    monkeypatch.setattr(edges, "_MAX_TILES", 2)
    monkeypatch.setattr(edges, "_direct_edge_emit_kernel", None)
    points = torch.zeros(67, 2, device=device)
    with pytest.raises(MemoryError, match="max_simplices"):
        edges.direct_edge_enumerate(points, 67, 1., max_edges=67 * 66 // 2 - 1)


def test_total_count_uses_int64(monkeypatch):
    # A complete graph with just over 2**31 edges. Simulate its per-tile
    # counts so the overflow check runs on CPU without computing distances.
    class CompleteGraph:
        def __getitem__(self, grid):
            width, height = grid

            def count(pts, counts, threshold, n, sn, sd, row, col, B, D):
                assert row == col
                tiles = counts[:width * height].view(height, width)
                tiles.fill_(B * B).triu_(1)
                tiles.diagonal().fill_(B * (B - 1) // 2)

            return count

    monkeypatch.setattr(edges, "_direct_edge_count_kernel", CompleteGraph())
    n = 2049 * 32
    with pytest.raises(OverflowError, match="adjacency offsets"):
        edges.direct_edge_enumerate(torch.zeros(n, 1), n, 1.)
