"""Independent empty-ball bounds and the single-graph Čech dispatch."""
from itertools import combinations
import math
import weakref

import numpy as np
import pytest
from scipy.spatial import Delaunay, cKDTree
import torch

from flash_ph import _cech_cover, automatic, cech_persistence, planner, rips_persistence


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _grid():
    # The first slab is three units wide. Other cells are unit cubes.
    t = torch.arange(6, device="cuda", dtype=torch.float32)
    return torch.cartesian_prod(t + 2 * (t > 0), t, t)


@pytest.mark.parametrize("power", [-115, 0, 115])
@pytest.mark.parametrize("translate", [0, -64])
def test_empty_ball_spans_first_slab(power, translate):
    # Each cell is covered by the balls at its corners with radius half
    # its diagonal. In the widest cell, all eight corners are equidistant
    # from the centre and no site is closer. This gives the exact maximum.
    x = (_grid() + translate) * 2.0 ** power
    for points in (x, x.flip(0).roll(1, 1)):
        limit = _cech_cover.prefix_limit(points)
        assert limit is not None and math.isfinite(limit)
        assert 11 < math.ldexp(limit, -2 * power) < 12


def _largest_empty_ball(x):
    # These random clouds are in general position. Every empty support is
    # a Delaunay face. Independently solve for its centre in the affine
    # span and require nonnegative barycentric coordinates and emptiness.
    mesh, sites = Delaunay(x), cKDTree(x)
    largest = 0.0
    for size in (2, 3, 4):
        faces = mesh.simplices[:, list(combinations(range(4), size))].reshape(-1, size)
        p = x[faces]
        edges = p[:, 1:] - p[:, :1]
        gram = edges @ edges.transpose(0, 2, 1)
        rhs = np.diagonal(gram, axis1=1, axis2=2) / 2
        weights = np.linalg.solve(gram, rhs[..., None])[..., 0]
        inside = (weights >= 0).all(1) & (weights.sum(1) <= 1)
        offset = (weights[..., None] * edges).sum(1)
        radius = np.linalg.norm(offset, axis=1)
        nearest = sites.query(p[:, 0] + offset)[0]
        empty = nearest >= radius * (1 - 1e-10)
        largest = max(largest, radius[inside & empty].max(initial=0))
    return 4 * largest ** 2


def test_random_empty_balls():
    rng = np.random.default_rng(886124)
    accepted = 0
    for scale in ((1, 1, 1), (2, 0.75, 1), (1, 1, 1.25), (1, 2, 1)):
        x = (rng.random((257, 3)) * scale).astype(np.float32)
        limit = _cech_cover.prefix_limit(torch.from_numpy(x).cuda())
        if limit is not None:
            largest = _largest_empty_ball(x.astype(np.float64))
            assert 0 < largest < limit
            accepted += 1
    assert accepted >= 2


def test_decline_invalid_or_unsupported():
    x = _grid()
    for points in (x.double(), x[:, :2], x[:3], x.cpu(), x.flatten(), torch.zeros_like(x)):
        assert _cech_cover.prefix_limit(points) is None
    for value in (math.nan, math.inf, -math.inf, 2.0 ** -140):
        invalid = x.clone()
        invalid[1, 1] = value
        assert _cech_cover.prefix_limit(invalid) is None
    # Degenerate or very thin boxes and a bin that is too crowded.
    for scale in (0.0, 1e-6):
        thin = x.clone()
        thin[:, 0] *= scale
        assert _cech_cover.prefix_limit(thin) is None
    assert _cech_cover.prefix_limit(torch.cat((x, x[:1].expand(200, 3)))) is None


@pytest.mark.parametrize("cap", ["_KEEP", "_MAX_CELLS"])
def test_never_truncate_a_proof(monkeypatch, cap):
    monkeypatch.setattr(_cech_cover, cap, 2)
    assert _cech_cover.prefix_limit(_grid()) is None


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("power", [-70, 0, 70])
def test_certified_prefix_matches_ordinary(monkeypatch, dim, power):
    x = _grid() * 2.0 ** power
    x = torch.cat((x, x[1:5]))
    expected = cech_persistence(x, max_dim=dim)
    assert len(expected[dim])
    monkeypatch.setattr(automatic, "_CECH_MIN", 4)
    monkeypatch.setattr(planner, "initial_graph", lambda *_: pytest.fail("unexpected retry"))
    for points in (x, x.flip(0).requires_grad_()):
        for a, b in zip(cech_persistence(points, max_dim=dim), expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("dim,reason", [
    (1, "budget"), (2, "marked"), (2, "decline"), (1, "disconnected"), (2, "disconnected"),
    (1, "open"), (2, "open"), (1, "allocation"), (2, "overflow"),
])
def test_retry_original_request(monkeypatch, dim, reason):
    # The octahedron has open H1 before its faces and open H2 after them.
    x = torch.eye(3, device="cuda")
    x = torch.cat((x, -x))
    expected = cech_persistence(x, max_dim=dim)
    seen, attempted, refs = [], [], []
    ordinary, original = planner.initial_graph, automatic.edges.near_tiles

    def attempt(points):
        attempted.append(True)
        if reason == "decline":
            return None
        if reason == "disconnected":
            return 1.0
        return 2.25 if dim == 1 else 3.0

    def allocate(*args, **kwargs):
        if not seen and reason == "marked":
            # Too many marked pairs even though some might later be excluded.
            return None, args[2] + 1, 2
        if not seen and reason in ("allocation", "overflow"):
            scratch = x.clone()
            refs.append(weakref.ref(scratch))
            if reason == "allocation":
                raise torch.cuda.OutOfMemoryError("optional workspace")
            raise OverflowError("optional graph")
        return original(*args, **kwargs)

    def retry(late):
        assert all(ref() is None for ref in refs)
        seen.append(late.cutoff)
        return ordinary(late)

    monkeypatch.setattr(automatic, "_CECH_MIN", 4)
    monkeypatch.setattr(_cech_cover, "prefix_limit", attempt)
    monkeypatch.setattr(planner, "initial_graph", retry)
    monkeypatch.setattr(automatic.edges, "near_tiles", allocate)
    if reason == "budget":
        monkeypatch.setattr(planner, "edge_budget", lambda _: 100)
    actual = cech_persistence(x, max_dim=dim)
    assert seen == [math.inf]
    assert len(attempted) == (reason != "budget")
    assert len(refs) == (reason in ("allocation", "overflow"))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_scope(monkeypatch):
    x = _grid()
    monkeypatch.setattr(automatic, "_CECH_MIN", 4)
    monkeypatch.setattr(_cech_cover, "prefix_limit", lambda *_: pytest.fail("unrelated request"))
    cech_persistence(x, 0.5, 1)
    cech_persistence(x, 1e6, 2)
    cech_persistence(x, max_dim=0)
    cech_persistence(x[:, :2], max_dim=2)
    cech_persistence(torch.cat((x, x[:, :1]), 1), max_dim=1)
    rips_persistence(x, math.inf, 1)
