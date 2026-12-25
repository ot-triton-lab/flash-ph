"""Regression tests for the benchmark and test suite's parity checks."""
import numpy as np
import pytest
import torch

from flash_ph import rips_persistence
from flash_ph.bench.parity import check_parity, compare_diagrams


def test_essential_births_and_multiplicity():
    observed = torch.tensor([[3., torch.inf], [0., torch.inf], [0., 1.]])
    assert compare_diagrams(observed, [[0, 1], [0, np.inf], [3, np.inf]]) == (True, 3, 0.)
    assert not compare_diagrams(observed, [[0, 1], [3, np.inf]])[0]
    assert not compare_diagrams(observed, [[0, 1], [0, np.inf], [2, np.inf]])[0]
    assert not compare_diagrams(observed, [[0, 1], [0, 1], [3, np.inf]])[0]
    with pytest.raises(ValueError, match="seed=43 H1"):
        check_parity([observed, observed], [observed, observed[:2]], "seed=43")


def test_only_exact_diagonal_bars_are_ignored():
    empty = np.empty((0, 2))
    assert compare_diagrams([[0, 0], [1, 1]], empty) == (True, 0, 0.)
    assert not compare_diagrams([[0, 1e-12]], empty)[0]
    assert not compare_diagrams([[0, 1], [0, 1]], [[0, 1]])[0]


def test_tied_and_reordered_nearby_births():
    # Sorting by birth alone reverses the correspondence of the first two bars.
    a = [[1, 3], [1.00001, 2], [2, 5]]
    b = [[1, 2], [1, 3], [2, 5]]
    assert compare_diagrams(a, b)[0]
    assert not compare_diagrams(a, b, atol=1e-6)[0]
    # Every bar has a nearby candidate but there is no one-to-one match.
    assert not compare_diagrams([[1, 2], [1, 2], [3, 4]], [[1, 2], [3, 4], [3, 4]])[0]


@pytest.mark.parametrize("invalid", [
    [[0, np.nan]], [[np.inf, np.inf]], [[0, -np.inf]], [[2, 1]], [[0, 1, 2]],
])
def test_malformed_diagrams_fail(invalid):
    with pytest.raises(ValueError):
        compare_diagrams(invalid, invalid)


def test_strict_cutoff_with_prefiltered_reference():
    ripser = pytest.importorskip("ripser")
    points = torch.tensor([[0.], [1.], [1.5]])
    observed = rips_persistence(points, 1., max_dim=0)
    # Ripser includes edges at the cutoff, so remove them before comparison.
    distances = torch.cdist(points, points).numpy()
    distances[distances >= 1.] = np.inf
    ref = ripser.ripser(distances, distance_matrix=True, maxdim=0, thresh=1.)
    check_parity(observed, ref["dgms"], "strict cutoff")


def test_crossover_counts_and_strict_cutoff():
    from flash_ph.bench.bench_crossover import _counts, _cutoff

    x = torch.arange(5.)[:, None]
    assert _counts(x, _cutoff(x, 1)) == (10, 10, 5)
    assert _counts(x, _cutoff(x, 0.4)) == (4, 0, 0)
    # Two K4 subgraphs intersect in a K3, and the longest edge is excluded.
    assert _counts(x, 4.) == (9, 7, 2)
    assert _counts(x, 4., tile_stats=True) == (9, 7, 2, 0, 0, 0)
    octahedron = torch.cat((torch.eye(3), -torch.eye(3)))
    assert _counts(octahedron, 1.5, tile_stats=True) == (12, 8, 0, 2, 1, 2)
