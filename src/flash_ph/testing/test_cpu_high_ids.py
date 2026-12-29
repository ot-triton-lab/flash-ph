"""Large original vertex IDs need no CUDA packing in CPU Rips queries."""
import math

import pytest
import torch

from flash_ph import (
    rips_apparent_pairs, rips_decomposition, rips_persistence, rips_persistence_pairs,
)


def test_cpu_h2_high_vertex_ids():
    # The octahedron lies entirely above the 16-bit boundary.
    n = 65_542
    x = torch.zeros(n, 3, dtype=torch.float32)
    x[:-6, 0] = 10 + 2 * torch.arange(n - 6)
    x[-6:] = torch.cat((torch.eye(3), -torch.eye(3)))
    h0, h1, h2 = rips_persistence(x, 1.5, 2)
    assert h0[:, 1].isinf().sum() == n - 5 and not len(h1)
    assert torch.equal(h2, torch.tensor([[math.sqrt(2), math.inf]]))
    pairs = rips_persistence_pairs(x, 1.5, 2)
    assert pairs[2].as_dict() == {(n - 3, n - 2, n - 1): None}
    apparent = rips_apparent_pairs(x, 1.5, 2)
    assert len(apparent[1].birth_vertices) == 7 and apparent[1].birth_vertices.min() >= n - 6
    dec = rips_decomposition(x, 1.5, 2)
    assert len(dec.simplices) == n + 20
    assert not ((dec.D @ dec.V - dec.R).data % 2).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_explicit_cuda_h2_still_checks_packing():
    x = torch.zeros(65_536, 3, device="cuda")
    for query in (rips_persistence_pairs, rips_apparent_pairs, rips_decomposition):
        with pytest.raises(ValueError, match="16-bit vertex packing"):
            query(x, 1.5, 2)
    for backend in ("gpu", "giotto"):
        with pytest.raises(ValueError, match="16-bit vertex packing"):
            rips_persistence(x, 1.5, 2, backend=backend)
