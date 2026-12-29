"""The shared Rips H1/H2 bitmap builder also runs on CPU."""
from types import SimpleNamespace

import pytest
import torch

from flash_ph import rips_bits


@pytest.mark.parametrize("held", [4, 160])
@pytest.mark.parametrize("rejected", [0, 511])
def test_adjacency_prefixes(monkeypatch, held, rejected):
    # Include sign bits, a partial last word and pairs above the precise cutoff.
    n = 65
    i, j = torch.triu_indices(n, n, 1, dtype=torch.int32)
    order = torch.randperm(len(i), generator=torch.Generator().manual_seed(37), dtype=torch.int32)
    end = len(i) - rejected
    graph = SimpleNamespace(n=n, i=i, j=j, order=order, length=torch.empty(end))
    monkeypatch.setattr(rips_bits, "_BIT_GRAPHS", held)
    place = order.argsort()
    columns = torch.arange(n)
    expected = torch.zeros((n, n), dtype=torch.bool)
    count = 0
    for edges, index, bits in rips_bits.bit_rows(graph):
        assert len(edges) == len(index)
        assert (index[1:] >= index[:-1]).all()
        for k, matrix in enumerate(bits):
            if k:
                new = edges[index == k - 1]
                at = place[new]
                assert (at[1:] > at[:-1]).all()  # Stable tile order within each group.
                assert new.sort().values.tolist() == list(range(count, count + len(new)))
                count += len(new)
                expected[i[at], j[at]] = expected[j[at], i[at]] = True
            actual = (matrix[:, columns // 32] >> (columns % 32)) & 1
            assert torch.equal(actual.bool(), expected)
    assert count == end
