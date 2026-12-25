"""The host and device spanning forests agree."""
import pytest
import torch

from flash_ph import boruvka, rips_persistence
from flash_ph.rips import rips_filtration


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cutoff", [0.01, 0.1, 0.5, 2.0])
@pytest.mark.parametrize("ties", [False, True])
def test_host_forest_matches_boruvka(device, cutoff, ties):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x = torch.rand(200, 2, generator=torch.Generator().manual_seed(3))
    if ties:
        x = (x * 8).round() / 8
    f = rips_filtration(x.to(device), cutoff)
    ranks = torch.arange(f.edge_i.numel(), dtype=torch.int32, device=device)
    expected, comp = boruvka.gpu_boruvka_mst(f.edge_i, f.edge_j, ranks, f.n)
    forest = boruvka.spanning_forest(f.edge_i, f.edge_j, f.n)
    assert forest.dtype == torch.int64 and forest.device == f.edge_i.device
    assert torch.equal(forest, expected)
    assert f.n - forest.numel() == comp.unique().numel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_diagrams_do_not_depend_on_the_forest_path(monkeypatch):
    x = torch.rand(300, 3, generator=torch.Generator().manual_seed(4)).cuda()
    host = rips_persistence(x, 0.3, max_dim=2)
    monkeypatch.setattr(boruvka, "_HOST_EDGES", 0)
    for a, b in zip(host, rips_persistence(x, 0.3, max_dim=2)):
        assert torch.equal(a, b)
