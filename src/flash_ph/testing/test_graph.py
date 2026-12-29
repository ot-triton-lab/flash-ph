"""Neighbour lists and lookup tables of a graph, against its sorted edges."""
import math

import numpy as np
import pytest
import torch

from flash_ph import graph, planner
from flash_ph.edges import pair_squares
from flash_ph.rips import rips_filtration
from flash_ph.rips_h1 import Rips, squared
from flash_ph.testing.reference import cloud

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CLOUDS = [("uniform", 45, 2, .5), ("uniform", 40, 6, .9), ("grid", 40, 3, 9.), ("grid", 70, 3, 2.),
          ("grid", 70, 3, math.sqrt(5)), ("clusters", 40, 2, 99.), ("uniform", 200, 2, .3)]


@pytest.mark.parametrize("rows", [(64, 128, 256), (64,), (0,)])
@pytest.mark.parametrize("name, n, d, r", CLOUDS)
def test_neighbour_lists(monkeypatch, name, n, d, r, rows):
    # Lists longer than the widest kernel are sorted in batches of whole rows.
    monkeypatch.setattr(graph, "_ROWS", rows)
    x = cloud(name, n, d, 7)
    f, g = rips_filtration(x, r), planner.build_graph(Rips, x, squared(r))
    E = len(g.length)
    assert torch.equal(g.length, f.edge_dist)
    ends = [tuple(ab) for ab in g.ends(slice(E)).tolist()]
    assert dict(zip(ends, g.length.tolist())) == dict(zip(
        zip(f.edge_i.tolist(), f.edge_j.tolist()), f.edge_dist.tolist()))
    # Marked pairs at the cutoff are no edges and follow all others.
    total = len(g.order)
    every = torch.arange(total, device="cuda")
    assert torch.equal(g.place[g.order.long()], every)
    assert total >= E and (g.i < g.j).all()
    ptr = g.ptr.tolist()
    assert len(ptr) == n + 1 and ptr[-1] == 2 * total
    vertex, rank, near, near_rank = (
        v.tolist() for v in (g.vertex, g.rank, g.near, g.near_rank))
    pairs = [tuple(ab) for ab in g.ends(slice(total)).tolist()]
    for v in range(n):
        part = slice(ptr[v], ptr[v + 1])
        assert vertex[part] == sorted(vertex[part])
        assert near_rank[part] == sorted(near_rank[part])
        assert sorted(zip(vertex[part], rank[part])) == sorted(zip(near[part], near_rank[part]))
        assert all(pairs[e] == tuple(sorted((v, w))) for w, e in zip(vertex[part], rank[part]))
    for t, (e, a, b, size) in enumerate(g.rows(every).tolist()):
        assert e == g.order[t] and pairs[e] == tuple(sorted((a, b)))
        earlier = [sum(k < e for k in near_rank[ptr[v]:ptr[v + 1]]) for v in (a, b)]
        assert size == earlier[0] <= earlier[1]
    assert g.degree == max(np.diff(ptr))
    assert torch.equal(g.rows(every[::3]), g.rows(every)[::3])


def test_no_table_for_nearly_empty_graphs():
    for n, some in ((1 << 11, True), (1 << 17, False)):
        g = planner.build_graph(Rips, torch.arange(float(n), device="cuda")[:, None], squared(1.01))
        assert len(g.length) == n - 1 and (len(g.table) > 0) == some


@pytest.mark.parametrize("table", [True, False])
def test_ranks_of_pairs(monkeypatch, table):
    if not table:
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
    x = cloud("normal", 900, 3, 6)
    g = planner.build_graph(Rips, x, 1.)
    i, j = torch.randint(len(x), (2, 5000), device="cuda", dtype=torch.int32)
    i, j = i[i != j], j[i != j]
    rank = g.ranks(i, j)
    hit = rank >= 0
    assert torch.equal(hit, pair_squares(x, i, j) < 1)
    assert torch.equal(g.ends(rank[hit].long()),
                       torch.stack((torch.minimum(i, j), torch.maximum(i, j)), 1)[hit])


def test_kernels_by_width():
    x = cloud("normal", 900, 3, 6)
    g = planner.build_graph(Rips, x, 4.)
    rows = g.rows(torch.arange(len(g.order), device="cuda"))
    seen, last = [], 0
    for order, options in g.by_width(rows):
        size = rows[order, 3]
        assert last < options["WIDTH"] and (size <= options["WIDTH"]).all()
        assert (size > last).all() or not seen
        seen.append(order)
        last = options["WIDTH"]
    assert torch.equal(torch.cat(seen).sort().values, torch.arange(len(rows), device="cuda"))
    assert len(seen) > 3
