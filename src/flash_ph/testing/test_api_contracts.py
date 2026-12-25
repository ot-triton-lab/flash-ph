"""Contracts shared by the diagram backends, simplex queries and wrapper."""
import numpy as np
import pytest
import torch

from flash_ph import (
    RipsComplex, auto_threshold, enclosing_radius, rips_apparent_pairs,
    rips_decomposition, rips_persistence, rips_persistence_pairs,
)


@pytest.mark.parametrize("query", [
    rips_persistence, rips_persistence_pairs, rips_apparent_pairs, rips_decomposition,
    RipsComplex,
])
def test_invalid_filtration(query):
    with pytest.raises(ValueError, match="max_edge_length"):
        query(torch.empty(0, 1), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        query(torch.tensor([[float("nan")]]), 1.0)


@pytest.mark.parametrize("helper", [auto_threshold, enclosing_radius])
def test_threshold_requires_finite_coordinates(helper):
    with pytest.raises(ValueError, match="finite"):
        helper(np.array([[np.inf]], dtype=np.float32))


def test_threshold_rejects_nan_percentile():
    with pytest.raises(ValueError, match="percentile"):
        auto_threshold(torch.ones(3, 1), percentile=float("nan"))


@pytest.mark.parametrize("n,dim", [(0, 0), (1, 1), (3, 0), (4, 2)])
def test_invalid_backend_before_dispatch(n, dim):
    with pytest.raises(ValueError, match="backend"):
        rips_persistence(torch.zeros(n, 2), 1.0, max_dim=dim, backend="gup")


def test_wrapper_survives_failed_recomputation():
    rips = RipsComplex(torch.arange(4.)[:, None], 1.3)
    rips.compute_persistence(0)
    original = rips.persistence_intervals_in_dimension(0)
    with pytest.raises(ValueError, match="max_dim"):
        rips.compute_persistence(3)
    assert rips.persistence_intervals_in_dimension(1).shape == (0, 2)
    np.testing.assert_array_equal(rips.persistence_intervals_in_dimension(0), original)


@pytest.mark.parametrize("device,backend", [("cpu", "auto")] + (
    [("cuda", b) for b in ("auto", "giotto", "gpu")] if torch.cuda.is_available() else []
))
def test_tied_births_and_gradient_tracked_input(device, backend):
    x = torch.tensor([[0., 0.], [2., 0.], [2., 2.], [0., 2.],
                      [10., 0.], [12., 0.], [12., 1.], [10., 1.]],
                     device=device, requires_grad=True)
    h0, h1 = rips_persistence(x, 3., backend=backend)
    assert not h0.requires_grad and not h1.requires_grad
    torch.testing.assert_close(h1.cpu(), torch.tensor([[2., 5**0.5], [2., 8**0.5]]))
    full = rips_persistence(x, float("inf"), max_dim=0)[0]
    assert torch.isposinf(full[:, 1]).sum() == 1
