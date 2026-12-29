"""Result types remain accessible under their original serialization names."""
import pickle

import pytest
import torch

from flash_ph import RipsDecomposition, SimplexPairs, rips_decomposition, rips_persistence_pairs


@pytest.mark.parametrize("result, module", [
    (SimplexPairs, "flash_ph.persistence"),
    (RipsDecomposition, "flash_ph.decomposition"),
])
def test_public_result_imports(result, module):
    assert result.__module__ == module
    assert pickle.loads(pickle.dumps(result)) is result


def test_round_trip_includes_tied_pairs_and_basis():
    points = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    pairs = rips_persistence_pairs(points, 1.5, 2)
    dec = rips_decomposition(points, 1.5, 2)
    restored, matrices = pickle.loads(pickle.dumps((pairs, dec)))
    assert len(restored) == len(pairs)
    for p, q in zip(restored, pairs):
        assert type(p) is SimplexPairs
        assert all(torch.equal(a, b) for a, b in zip(p, q))
    assert type(matrices) is RipsDecomposition
    assert matrices.simplices == dec.simplices
    assert (matrices.filtration == dec.filtration).all()
    for a, b in zip(matrices[2:], dec[2:]):
        assert (a != b).nnz == 0
