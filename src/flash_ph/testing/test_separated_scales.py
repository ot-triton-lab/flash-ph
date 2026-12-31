"""A distant site's edges and its filling ball straddle one float32 midpoint."""

import math

import numpy as np
import pytest
import torch

from flash_ph import cech_persistence, rips_persistence

MID = 25_165_821.0
LOW, HIGH = MID - 1, MID + 1


def rays(k, count=64):
    # The first 19 coordinates are perpendicular to the rays. The squared
    # distance to an innermost point falls short of (2*MID)**2 by 1/32
    # or 23/512. Neither gap fits in a double at this magnitude.
    offset = [33554428, 33554428, 16777212, 8190, 180, 18, 4, 2, 2] + [0.625] * 10
    v = np.array([[1], [-1]] if k == 2 else [[1, -1, 0], [0, 1, -1], [-1, 0, 1]])
    x = np.zeros((count + 1, len(offset) + v.shape[1]), dtype=np.float32)
    x[-1, : len(offset)] = offset
    i = np.arange(count)
    start, step = (0.25, 2.0**-18) if k == 2 else (5 / 32, 2.0**-21)
    x[:-1, len(offset) :] = v[i % k] * (start + (i // k) * step)[:, None]
    return x


def expected(k, r, count=64):
    entered = r >= MID
    end = HIGH if r > MID else math.inf
    if k == 2:
        deaths = [2.0**-19] * (count - 2) + [0.25]
        loop = []
    else:
        birth = math.sqrt(6) * 5 / 64
        deaths = [math.sqrt(2) * 2.0**-22] * (count - 3) + [birth, birth]
        loop = [[birth, math.sqrt(2) * 5 / 32]]
    deaths += [LOW if entered else math.inf, math.inf]
    diagrams = [[[0.0, t] for t in deaths], loop, []]
    if entered:
        diagrams[k - 1].append([LOW, end])
    return [torch.tensor(a, dtype=torch.float32).reshape(-1, 2) for a in diagrams]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize(
    "r", [math.nextafter(MID, 0.0), MID, math.nextafter(MID, math.inf), math.inf]
)
def test_cech_remote_site(k, r):
    x = torch.from_numpy(rays(k)).cuda()
    truth = expected(k, r)
    for dim in range(3):
        out = cech_persistence(x, r, dim)
        assert len(out) == dim + 1
        for a, b in zip(out, truth):
            assert a.device == x.device
            torch.testing.assert_close(a.cpu(), b, atol=0, rtol=0)


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("r", [MID, MID + 1, math.inf])
def test_rips_remote_site(k, r):
    x = torch.from_numpy(rays(k))
    if torch.cuda.is_available():
        x = x.cuda()
    h0, h1, h2 = rips_persistence(x, 2 * r, 2)
    truth = 2 * expected(k, r)[0]
    if r == MID:
        # The coordinate-ordered float64 length exceeds the cutoff.
        # Its inclusion must still agree with the Rips threshold helpers.
        truth[-2, 1] = math.inf
    torch.testing.assert_close(h0.cpu(), truth, atol=0, rtol=0)
    assert not len(h1) and not len(h2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("power", [-45, 0, 45])
def test_reversed_axes_repeated_points(k, power):
    x = torch.from_numpy(rays(k, 8)).cuda()
    x = torch.cat([x, x[:1]]).flip((0, 1))
    exp = expected(k, MID, 8)
    exp[0] = torch.cat([torch.zeros((1, 2), dtype=exp[0].dtype), exp[0]])
    out = cech_persistence(x * 2.0**power, MID * 2.0**power, 2)
    for a, b in zip(out, exp):
        torch.testing.assert_close(a.cpu(), b * 2.0**power, atol=0, rtol=0)


def test_strict_distant_endpoint_and_even_rounding():
    from flash_ph._remote import separated

    # Exactly 2**25 + 2, at a midpoint. The lower neighbour is even.
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [2.0**25, 0.0]], dtype=torch.float32)
    x[:2, 0] = -2.0
    for cech, divisor in [(False, 1), (True, 2)]:
        limit = (2.0**25 + 2) / divisor
        _, missing = separated(x, limit, 0, cech=cech)
        _, found = separated(x, math.nextafter(limit, math.inf), 0, cech=cech)
        assert missing[0] == [(0, 0x7F800000)]
        assert found[0] == [(0, int(np.float32(2.0**25 / divisor).view(np.uint32)))]


def test_remote_screen_and_duplicates():
    from flash_ph._remote import separated

    small = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert separated(small, 1.0, 2, cech=True) is None
    x = torch.zeros(128, 3, dtype=torch.float32)
    x[0, 0] = 2
    _, extra = separated(x, math.nextafter(1.0, math.inf), 2, cech=True)
    assert extra == [[(0, 0x3F800000)], [], []]
    assert separated(torch.cat((x, x[-1:])), 1.0, 2, cech=True) is None


@pytest.mark.parametrize("k", [2, 3])
def test_remote_pair(k):
    from flash_ph._remote import separated

    x = torch.from_numpy(rays(k)[[0, -1]])
    for cech, scale in [(False, 2), (True, 1)]:
        _, extra = separated(x, math.inf, 2, cech=cech)
        assert extra == [[(0, int(np.float32(LOW * scale).view(np.uint32)))], [], []]


def test_halfway_grade_and_flat_supports():
    from flash_ph._remote import _grade, _tetrahedron

    # Subnormal midpoints, followed by two normal ones.
    for left in (0, 1, 2**23 - 1, 2**24, 2**24 + 2):
        shift = max(0, left.bit_length() - 24)
        midpoint = 2 * left + (1 << shift)
        lower = (shift << 23) + (left >> shift)
        assert _grade(midpoint**2, 1) == lower + (lower % 2)
        assert _grade(midpoint**2 - 1, 1) == lower
        assert _grade(midpoint**2 + 1, 1) == lower + 1
    # A regular tetrahedron of squared side 2 has squared diameter 3.
    for sides, result in [((2,) * 6, 3), ((1, 1, 2, 2, 1, 1), 2), ((0, 1, 1, 1, 1, 0), 1)]:
        n, d = _tetrahedron(*sides)
        assert n == result * d


def test_small_stars_against_rational_filtration():
    from flash_ph._remote import separated, combine
    from flash_ph.testing.reference import exact_complex

    rng = np.random.default_rng(1701)
    for d in (1, 2, 3, 5):
        for n in (4, 6, 8):
            x = np.zeros((n, d + 1), dtype=np.float32)
            x[:-1, 1:] = rng.integers(-3, 4, size=(n - 1, d)) / 128
            x[0] = 0
            x[-1, 0] = 2**18
            t = torch.from_numpy(x[rng.permutation(n)])

            # Include all remote edges. Their radii and coface events
            # are interior to one float32 bin, far from either midpoint.
            def reference(points):
                return [
                    torch.tensor(z, dtype=torch.float32).reshape(-1, 2)
                    for z in exact_complex("cech", points.numpy(), math.inf, 2)
                ]

            split = separated(t, 2.0**17 + 2.0**-24, 2, cech=True)
            assert split is not None
            out = combine(t, split, reference)
            for a, b in zip(out, reference(t)):
                torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cut,death", [(MID, math.inf), (math.inf, HIGH)])
def test_farther_edge_crosses_rounding_boundary(cut, death):
    # Squared distances to the distant point are (2*MID)**2 - 1/32
    # and that value minus 16640. The obtuse-angle test on the
    # farther edge misses the third point by 26624 in squared units.
    x = np.zeros((3, 20), dtype=np.float32)
    x[0, :-1] = [33554428, 33554428, 16777212, 8190, 109, 11, 3, 1, 0.25] + [0.625] * 10
    x[1:, -1] = [-64, 144]
    out = cech_persistence(x, cut, 2)
    assert out[1].tolist() == [[LOW, death]]
    assert not len(out[2])


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("count,copies", [(64, 1), (8, 15), (64, 64)])
@pytest.mark.parametrize("r", [MID, math.inf])
@pytest.mark.parametrize("cech", [False, True])
def test_remote_copies(k, count, copies, r, cech):
    if cech and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x = torch.from_numpy(rays(k, count))
    # Interleave copies with a repeated cluster point. A sign change at
    # zero must not turn the distant site into two distinct vertices.
    far = x[-1:].repeat(copies, 1)
    far[:, -1] = -0.0
    points = torch.cat((far[:1], x[:3], x[:1], far[1:], x[3:]))
    if torch.cuda.is_available():
        points = points.cuda()
    truth = expected(k, r, count)
    if not cech:
        truth[0] *= 2
        if r == MID:
            truth[0][-2, 1] = math.inf
        truth[1:] = [torch.empty((0, 2), dtype=torch.float32) for _ in range(2)]
    truth[0] = torch.cat((truth[0].new_zeros((copies + 1, 2)), truth[0]))
    for dim in (0, 1, 2):
        out = (cech_persistence(points, r, dim) if cech
               else rips_persistence(points, 2 * r, dim))
        assert len(out) == dim + 1
        for got, want in zip(out, truth):
            assert got.device == points.device
            torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)


@pytest.mark.parametrize("n", [128, 129, 4352])
def test_rips_copies_across_screen_limit(n):
    # The second coordinate pushes the length just above a float32 midpoint.
    x = torch.tensor([[1., 2.**-28]], dtype=torch.float32, device="cpu").repeat(n, 1)
    x[-1] = torch.tensor([-2.**-24, 0.], dtype=x.dtype)
    h0, = rips_persistence(x, math.inf, 0)
    assert h0[:, 1].tolist() == [0.] * (n - 2) + [1 + 2.**-23, math.inf]


def test_excess_site_in_last_cpu_block():
    from flash_ph._remote import separated

    x = torch.zeros((4352, 1), dtype=torch.float32, device="cpu")
    x[:127, 0] = torch.arange(127)
    x[127, 0] = 2.**28
    x[-1, 0] = 127
    cut = 2.**28 - 126
    assert separated(x[:-1], cut, 0, cech=False) is not None
    assert separated(x, cut, 0, cech=False) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n", [128, 129])
@pytest.mark.parametrize("r", [math.nextafter(.5, 0.), .5, math.nextafter(.5, math.inf)])
def test_cech_copies_across_screen_limit(n, r):
    # Exact radius 1/2 - 2**-55 lies strictly between the first two cuts.
    x = torch.ones((n, 1), dtype=torch.float32, device="cuda")
    x[0] = 2.**-54
    h0, = cech_persistence(x, r, 0)
    death = .5 if r >= .5 else math.inf
    assert h0[:, 1].tolist() == [0.] * (n - 2) + [death, math.inf]


def test_first_cluster_indices_keep_subnormals_and_merge_signed_zeros():
    from flash_ph._remote import separated

    # Use bit patterns to keep the smallest positive subnormal even if
    # the host flushes subnormal arithmetic. The input is not contiguous.
    t = torch.tensor([[2., 0., 2., 0., 0.], [-0., -0., 0., 0., 0.]], dtype=torch.float32)
    t.view(torch.int32)[1, 3] = 1
    keep, _ = separated(t.T, 1., 2, cech=True)
    assert keep.tolist() == [1, 3]


@pytest.mark.parametrize("r,death", [(1., math.inf), (math.nextafter(1., math.inf), 2.)])
def test_two_repeated_locations(r, death):
    x = torch.tensor([[2.], [0.], [2.], [-0.], [0.]], dtype=torch.float32)
    out = rips_persistence(x, 2 * r, 0)
    assert out[0][:, 1].tolist() == [0., 0., 0., death, math.inf]
