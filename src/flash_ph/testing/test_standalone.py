"""Compatibility checks for standalone routines outside the diagram paths."""
import torch


def test_global_ranks_and_both_column_reducers():
    from flash_ph.cohomology_general import (
        _general_cohomology_reduce_v2, compute_global_ranks, general_cohomology_reduce,
    )
    from flash_ph.cpu_cohomology import reduce_columns

    assert _general_cohomology_reduce_v2 is reduce_columns

    points = torch.tensor([[0], [1]], dtype=torch.int32)
    edges = torch.tensor([[0, 1]], dtype=torch.int32)
    ranks, values = compute_global_ranks({0: points, 1: edges}, {0: torch.zeros(2), 1: torch.ones(1)})
    assert ranks[0].tolist() == [0, 1] and ranks[1].tolist() == [2]
    assert values.tolist() == [0., 0., 1.]
    for faces in (None, torch.tensor([-1, -1, 1], dtype=torch.int32)):
        birth, death, essential, pivots = general_cohomology_reduce(
            ranks[0], torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([2, 2], dtype=torch.int32), torch.zeros(2, dtype=torch.bool),
            values, faces,
        )
        assert birth.tolist() == [1] and death.tolist() == [2]
        assert essential.tolist() == [0] and pivots.tolist() == [2]


def test_standalone_h2_scan():
    from flash_ph.kernels.apparent_pair_h2_kernel import h2_apparent_pair_scan
    from flash_ph.kernels.triangle_kernel import triangle_enumerate
    from flash_ph.rips import rips_filtration

    # There is one tetrahedron. Its last face has an apparent cofacet.
    f = rips_filtration(torch.zeros(4, 2), 1.)
    adj = (f.vert_adj_ptr, f.vert_adj_idx, f.vert_adj_rank)
    triangles = triangle_enumerate(f.edge_i, f.edge_j, *adj, len(f.edge_i))
    found, pivots = h2_apparent_pair_scan(*triangles, *adj, 3)
    assert int(found.sum()) == 1 and pivots[found.bool()].tolist() == [0]
