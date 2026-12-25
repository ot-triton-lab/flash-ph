"""Simplex budgets and bounded allocations in the adaptive H1 reducer."""
import numpy as np
import pytest
import torch

from flash_ph.cohomology_general import _general_cohomology_reduce_v2
from flash_ph.kernels import triangle_kernel
from flash_ph.rips import rips_filtration


@pytest.fixture(params=["cpu", "cuda", "cuda_fallback"])
def complete_graph(request, monkeypatch):
    device = request.param.split("_")[0]
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if request.param == "cuda_fallback":
        # Force the high-degree dispatch without building a huge clique.
        monkeypatch.setattr(triangle_kernel, "_next_power_of_2", lambda degree: 8192)
    f = rips_filtration(torch.eye(5, device=device), 2.0)
    adj = (f.vert_adj_ptr, f.vert_adj_idx, f.vert_adj_rank)
    return (f.edge_i, f.edge_j, *adj, len(f.edge_i)), adj


def test_triangle_budget(complete_graph):
    edges, _ = complete_graph
    with pytest.raises(ValueError, match="max_triangles"):
        triangle_kernel.triangle_enumerate(*edges, max_triangles=9)
    triangles = triangle_kernel.triangle_enumerate(*edges, max_triangles=10)
    assert all(len(t) == 10 and t.device == edges[0].device for t in triangles)


def test_tetrahedron_budget(complete_graph):
    edges, adj = complete_graph
    triangles = triangle_kernel.triangle_enumerate(*edges)
    args = (*triangles, *adj, len(triangles[0]))
    with pytest.raises(ValueError, match="max_tetrahedra"):
        triangle_kernel.tetrahedra_enumerate(*args, max_tetrahedra=4)
    tetrahedra = triangle_kernel.tetrahedra_enumerate(*args, max_tetrahedra=5)
    assert all(len(t) == 5 and t.device == edges[0].device for t in tetrahedra)


def test_chunk_outputs_do_not_retain_full_column_buffers():
    # Run the same code without JIT to inspect NumPy backing arrays directly.
    reduce_chunk = getattr(_general_cohomology_reduce_v2, "py_func",
                           _general_cohomology_reduce_v2)
    n = 1000
    order = np.array([901, 600, 110], dtype=np.intp)
    output = reduce_chunk(
        np.arange(n, dtype=np.int32), np.zeros(n + 1, dtype=np.int32),
        np.empty(0, dtype=np.int32), np.zeros(n, dtype=bool),
        np.zeros(n, dtype=np.float32), np.full(n, -1, dtype=np.int32),
        np.full(64, -1, dtype=np.int64), np.full(64, -1, dtype=np.int64), 64,
        np.empty(0, dtype=np.int32), np.empty(n, dtype=np.int64),
        np.empty(n, dtype=np.int32), 0, 0, order,
    )
    np.testing.assert_array_equal(output[2], order)
    for result in output[:4]:
        if result.base is not None:
            assert result.base.size <= len(order)


def test_triangle_limit_by_backend_and_device(complete_graph, monkeypatch):
    from functools import partial

    from flash_ph import reduce_h1_gpu as native
    from flash_ph._limits import TriangleLimitExceeded
    from flash_ph.boruvka import gpu_boruvka_mst

    device = complete_graph[0][0].device
    # A 5-clique exceeds the test budget. A separate square has essential H1.
    x = torch.tensor([[0., 0.]] * 5 + [[4., 0.], [5., 0.], [4., 1.], [5., 1.]],
                     device=device)
    f = rips_filtration(x, 1.2)
    mst, _ = gpu_boruvka_mst(f.edge_i, f.edge_j,
                             torch.arange(len(f.edge_i), device=device, dtype=torch.int32), f.n)
    args = (f, f.n, mst, 1.2, device)
    monkeypatch.setattr(native, "triangle_enumerate",
                        partial(triangle_kernel.triangle_enumerate, max_triangles=9))

    def unexpected(*args, **kwargs):
        pytest.fail("over-budget input reached the triangle table")

    with monkeypatch.context() as patch:
        patch.setattr(native, "_lookup_face_ranks_gpu", unexpected)
        actual = native.rips_h1_gpu_native(*args, backend="auto")
    assert actual.device == device
    assert actual.tolist() == [[1., float("inf")]]
    if device.type == "cuda":
        with pytest.raises(TriangleLimitExceeded):
            native.rips_h1_gpu_native(*args, backend="gpu", return_all_pairs=True)
    else:
        # Explicit CPU reduction is not subject to the budget.
        pairs = native.rips_h1_gpu_native(*args, backend="gpu", return_all_pairs=True)
        assert len(pairs.birth_vertices) == len(f.edge_i) - len(mst)
        assert (pairs.death_vertices[:, 0] < 0).sum() == 1

    def broken(*args):
        raise ValueError("unrelated failure")

    monkeypatch.setattr(native, "triangle_enumerate", broken)
    with pytest.raises(ValueError, match="unrelated failure"):
        native.rips_h1_gpu_native(*args, backend="auto")
