"""Simplex budgets and bounded allocations in the adaptive H1 reducer."""
import numpy as np
import pytest
import torch

from flash_ph.cpu_cohomology import reduce_columns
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
    reduce_chunk = getattr(reduce_columns, "py_func", reduce_columns)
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


@pytest.mark.parametrize("max_face", [0, -1], ids=["apparent", "residual"])
def test_filtration_table_can_only_be_omitted_for_all_pairs(max_face):
    n = 1
    args = (
        np.arange(n, dtype=np.int32), np.array([0, 1], dtype=np.int32),
        np.array([1], dtype=np.int32), np.zeros(n, dtype=bool),
        None, np.array([-1, max_face], dtype=np.int32),
        np.full(64, -1, dtype=np.int64), np.full(64, -1, dtype=np.int64), 64,
        np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int64),
        np.empty(n, dtype=np.int32), 0, 0, np.arange(n, dtype=np.intp),
    )
    with pytest.raises(ValueError, match="filtration values"):
        reduce_columns(*args)
    births, deaths, *_ = reduce_columns(*args, return_all_pairs=True)
    np.testing.assert_array_equal(births, [0])
    np.testing.assert_array_equal(deaths, [1])


def test_cpu_simplex_pairs_have_no_triangle_limit(monkeypatch):
    from flash_ph import cpu_h1_pairs, rips_persistence_pairs

    limits = []
    enumerate_ = cpu_h1_pairs.triangle_enumerate
    monkeypatch.setattr(cpu_h1_pairs, "triangle_enumerate",
                        lambda *a, **k: limits.append(k["max_triangles"]) or enumerate_(*a, **k))
    # A 5-clique and a separate square with essential H1.
    x = torch.tensor([[0., 0.]] * 5 + [[4., 0.], [5., 0.], [4., 1.], [5., 1.]])
    pairs = rips_persistence_pairs(x, 1.2)[1]
    assert limits == [torch.iinfo(torch.int64).max]
    assert (pairs.death_vertices[:, 0] < 0).sum() == 1
