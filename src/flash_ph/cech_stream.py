"""Čech H0 and H1 on CUDA without n x n storage.

The rules are those of ``cech.py``. Pairs are enumerated from coordinates and
tested at once, and only the few that can matter are stored. Every point that
such a pair, or a triangle on it, needs to see lies near the pair. It is found
in a table of nearest neighbours or in spatial blocks of points.

Float32 tests only discard clear cases. Values, comparisons between simplices and
undecided inner points use float64.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn.functional import pad
import triton
import triton.language as tl

from flash_ph.boruvka import spanning_forest
from flash_ph.cech import _MARGIN, _ball_values, _check_capacity, _h1_bars, _odd, _radii
from flash_ph.kernels import cech_stream as kernels
from flash_ph.kernels.cech import FLOOR

_BLOCK = 64      # points per spatial block and per scan step
_TABLE = 256     # nearest neighbours per point, a multiple of _BLOCK
_NEAR = 32       # neighbours tested against every pair, a power of two
_SAMPLE = 2048   # random points tried before the blocks, a multiple of _BLOCK
# With many open pairs the matrix is faster, up to this many points.
_MAX_DENSE = 16_000
_MAX_OPEN = 0.1
_BUDGET = 1 << 26  # entries of a temporary boolean or index array


def _squared(x: Tensor, i: Tensor, j: Tensor) -> Tensor:
    """Float64 squared distances, summed as in the dense matrix."""
    out = torch.zeros(len(i), dtype=torch.float64, device=x.device)
    for c in x.unbind(1):
        delta = c[i.long()].double() - c[j.long()]
        out.addcmul_(delta, delta)
    return out


def _spatial_order(x: Tensor) -> Tensor:
    """Permutation from median splits of each part along its main direction."""
    n, d, device = *x.shape, x.device
    generator = torch.Generator(device).manual_seed(0)
    x = x.double()
    x = ((x - x.mean(0)) / (x.amax(0) - x.amin(0)).max()).float()
    order = torch.arange(n, device=device)
    part, parts = torch.zeros_like(order), 1
    while n > parts * _BLOCK:
        size = part.bincount(minlength=parts)
        y = x[order]
        y = y - (y.new_zeros(parts, d).index_add_(0, part, y) / size[:, None])[part]
        axis = torch.randn(parts, d, device=device, generator=generator)
        for _ in range(4):
            axis = torch.zeros_like(axis).index_add_(
                0, part, y * (y * axis[part]).sum(1, keepdim=True))
            axis /= axis.norm(dim=1, keepdim=True).clamp_min(1e-30)
        by = (y * axis[part]).sum(1).argsort()
        by = by[part[by].argsort(stable=True)]
        order, part = order[by], part[by]
        start = size.cumsum(0) - size
        position = torch.arange(n, device=device) - start[part]
        part = 2 * part + (2 * position >= size[part])
        parts *= 2
    return order


class _Cloud:
    """Spatially ordered points with their neighbour table and blocks."""

    def __init__(self, x: Tensor, scale: float):
        self.x = x
        self.n, self.d = x.shape
        self.X = (x.double() * scale).float().T.contiguous()
        # Eight times the bound on the relative error of a sum of d squares.
        self.margin = max(1e-5, 8 * (self.d + 4) * 2.0 ** -24)
        self.table, self.covered = self._neighbours()
        blocks = triton.cdiv(self.n, _BLOCK)
        padding = self.X[:, -1:].expand(-1, blocks * _BLOCK - self.n)
        X = torch.cat((self.X, padding), 1).view(self.d, blocks, _BLOCK).double()
        self.centre = X.mean(2)
        self.radius = (X - self.centre[:, :, None]).square().sum(0).amax(1).sqrt()
        self.centre = self.centre.T
        self.middle = self.centre.mean(0)
        generator = torch.Generator(x.device).manual_seed(0)
        self.sample = torch.randint(
            0, self.n, (_SAMPLE,), device=x.device, dtype=torch.int32, generator=generator)
        self.no_offsets = torch.zeros(2, dtype=torch.long, device=x.device)

    def _neighbours(self) -> tuple[Tensor, Tensor]:
        """Neighbour lists and a squared radius below which they are complete."""
        n, device = self.n, self.X.device
        y = self.X.T - self.X.mean(1)
        square = y.square().sum(1)
        # Matrix products lose digits, so shrink the radius by their error.
        error = 16 * (self.d + 4) * 2.0 ** -24 * float(square.max())
        size = min(_TABLE, n)
        table, covered = [], []
        for start in range(0, n, 2048):
            part = slice(start, start + 2048)
            D = torch.addmm(square[None], y[part], y.T, alpha=-2).add_(square[part, None])
            value, index = D.topk(size, 1, largest=False)
            own = torch.arange(start, start + len(index), device=device)
            table.append(torch.cat((index, own[:, None].expand(-1, _TABLE - size)), 1).int())
            covered.append(value[:, -1] - error)
        covered = torch.cat(covered)
        return torch.cat(table), covered if size < n else covered.fill_(torch.inf)

    def blocks_near(self, centre: Tensor, radius: Tensor):
        """Yield (slice, offsets, blocks): all blocks that meet each ball."""
        C = (self.centre - self.middle).float()
        cc = C.square().sum(1)
        for part in _slices(len(centre), max(1, _BUDGET // len(C))):
            m = (centre[part] - self.middle).float()
            mm = m.square().sum(1)
            D = torch.addmm(cc[None], m, C.T, alpha=-2).add_(mm[:, None])
            D -= 16 * (self.d + 4) * 2.0 ** -24 * (cc.max() + mm[:, None])
            reach = (radius[part, None] + self.radius[None]) * (1 + 1e-5)
            hit = D <= reach.square().float() * (1 + 1e-6)
            yield part, pad(hit.sum(1).cumsum(0), (1, 0)), hit.nonzero()[:, 1].int()

    def lists(self, p: Tensor, q: Tensor, settle=None):
        """Yield (positions, kernel arguments) that scan all points pairs need.

        Third vertices, inner points and useful redundancy points all lie within
        sqrt(3)/2 |pq| of the midpoint of pq, and within |pq| of p except for some
        of the last kind, which are optional. ``settle(positions)`` may drop
        pairs that a scan of the random sample has decided.
        """
        length = _squared(self.X.T, p, q)
        near = length * (1 + 4 * self.margin) < self.covered[p.long()]
        for k in near.nonzero()[:, 0].split(1 << 20):
            yield k, (self.table, self.no_offsets, _TABLE, _TABLE), True
        far = (~near).nonzero()[:, 0]
        if settle is not None:
            for k in far.split(1 << 22):
                yield k, (self.sample, self.no_offsets, 0, _SAMPLE), True
            far = far[~settle(far)]
        for k in far.split(1 << 20):
            P, Q = (self.X[:, v[k].long()].T.double() for v in (p, q))
            radius = length[k].sqrt() * 0.86603
            for part, offsets, blocks in self.blocks_near((P + Q) / 2, radius):
                if not len(blocks):
                    blocks = self.sample
                yield k[part], (blocks, offsets, 0, 0), False


def _slices(n: int, size: int):
    return (slice(a, min(n, a + size)) for a in range(0, n, size))


def _emit(launch, device, capacity: int = 1 << 22) -> tuple[Tensor, Tensor]:
    """Run a kernel that appends int32 pairs, again if they do not fit."""
    while True:
        out = [torch.empty(capacity, dtype=torch.int32, device=device) for _ in range(2)]
        count = torch.zeros(1, dtype=torch.int64, device=device)
        launch(*out, count, capacity)
        size = int(count)
        if size <= capacity:
            return out[0][:size].clone(), out[1][:size].clone()
        capacity = size


def _open_pairs(c: _Cloud, reach: float, cut: float) -> tuple[Tensor, Tensor]:
    """Pairs below the cutoff that near neighbours do not rule out."""
    device, blocks = c.X.device, len(c.centre)
    near = c.table[:, :_NEAR].contiguous()
    if math.isfinite(reach):
        chunks = c.blocks_near(c.X.T.double(), c.centre.new_full((c.n,), reach))
    else:
        every = torch.arange(blocks, dtype=torch.int32, device=device)
        chunks = ((s, torch.arange(s.stop - s.start + 1, device=device) * blocks,
                   every.repeat(s.stop - s.start))
                  for s in _slices(c.n, max(1, _BUDGET // blocks)))
    pairs = [near[:0, :2].T]
    for part, offsets, block in chunks:
        point = torch.arange(part.start, part.stop, dtype=torch.int32, device=device)
        point = point.repeat_interleave(offsets.diff())
        keep = (block + 1) * _BLOCK > point + 1
        point, block = point[keep], block[keep]
        if len(point):
            pairs.append(torch.stack(_emit(lambda a, b, count, capacity: kernels._open[
                (len(point),)](
                    c.X, near, point, block, a, b, count, c.n, c.d, cut, c.margin,
                    capacity, K=_NEAR, BQ=_BLOCK, num_warps=4), device)))
    return tuple(torch.cat(pairs, 1))


def _inner_points(c: _Cloud, p: Tensor, q: Tensor, stop: int) -> Tensor:
    """A point clearly inside the ball of each pair, -1 if there is none.

    With stop=1 also -2 for pairs that cannot be the longest edge of a critical
    triangle. The result depends on the pair only.
    """
    p, q = p.contiguous(), q.contiguous()
    out = torch.full_like(p, -3)

    def run(k, lists, table, stop, dtype):
        part = torch.empty_like(k, dtype=torch.int32)
        kernels._pair[(len(k),)](
            c.X, *lists, p[k], q[k], part, c.n, c.d, c.margin,
            TABLE=table, STOP=stop, DT=dtype, BS=_BLOCK, num_warps=4)
        out[k] = part

    settled = (lambda k: out[k] == -2) if stop == 1 else (lambda k: out[k] >= 0)
    for k, lists, table in c.lists(p, q, settled):
        run(k, lists, table, stop, tl.float32)
    # Also search again if float64 does not confirm a point.
    found = (out >= 0).nonzero()[:, 0]
    out[found[~_confirmed(c, p[found], q[found], out[found])]] = -3
    close = (out == -3).nonzero()[:, 0]
    for k, lists, table in c.lists(p[close], q[close]):
        run(close[k], lists, table, 0, tl.float64)
    inside = _confirmed(c, p[close], q[close], out[close])
    out[close[~inside]] = -1
    return out


def _confirmed(c: _Cloud, p: Tensor, q: Tensor, inner: Tensor) -> Tensor:
    """Whether float64 agrees that ``inner`` is a point clearly inside the ball."""
    m = inner.clamp_min(0)
    return (inner >= 0) & (_squared(c.x, p, m) + _squared(c.x, q, m)
                           < _squared(c.x, p, q) * (1 - _MARGIN))


def _needed(c: _Cloud, p: Tensor, q: Tensor, r: Tensor) -> Tensor:
    out = torch.ones_like(p)
    for k, lists, table in c.lists(p, q, lambda k: out[k] == 0):
        part = torch.empty_like(k, dtype=torch.int32)
        kernels._need[(len(k),)](
            c.X, *lists, p[k], q[k], r[k], part, c.n, c.d, c.margin,
            TABLE=table, BS=_BLOCK, num_warps=4)
        out[k] = part
    return out > 0


def _critical_triangles(
    c: _Cloud, p: Tensor, q: Tensor, cut: float, cutoff: float,
) -> tuple[Tensor, Tensor]:
    """Edge keys (3, T) and values of the needed triangles, ascending."""
    sides, balls = [p.new_empty((3, 0), dtype=torch.long)], [c.centre.new_empty(0)]
    for k, lists, table in c.lists(p, q):
        P, Q = p[k], q[k]
        edge, r = _emit(lambda a, b, count, capacity: kernels._tri[(len(k),)](
            c.X, *lists, P, Q, a, b, count, c.n, c.d, cut, c.margin, capacity,
            TABLE=table, K=4, BS=_BLOCK, num_warps=4), p.device)
        P, Q = P[edge.long()], Q[edge.long()]
        key = torch.stack((_key(c, P, Q), _key(c, P, r), _key(c, Q, r)))
        value = torch.stack((_squared(c.x, P, Q), _squared(c.x, P, r), _squared(c.x, Q, r)))
        # Keys break ties, so each triangle comes from exactly one longest edge.
        longest = (value[1:] < value[0]) | ((value[1:] == value[0]) & (key[1:] < key[0]))
        ball = _ball_values(*value)
        keep = longest.all(0) & (ball < cutoff)
        keep &= value[1] + value[2] >= value[0] * (1 - _MARGIN)
        keep = keep.nonzero()[:, 0]
        keep = keep[_needed(c, P[keep], Q[keep], r[keep])]
        sides.append(key[:, keep])
        balls.append(ball[keep])
    ball, order = torch.cat(balls).sort(stable=True)
    return torch.cat(sides, 1)[:, order], ball


def _key(c: _Cloud, i: Tensor, j: Tensor) -> Tensor:
    return torch.minimum(i, j).long() * c.n + torch.maximum(i, j)


def _boundary(c: _Cloud, sides: Tensor, critical: Tensor) -> Tensor:
    """Boundary over critical edges as sorted keys ``triangle * E + edge``.

    Like ``cech._critical_boundary``, with inner points found on demand.
    """
    E, T = len(critical), sides.shape[1]
    known, rank = critical.sort()
    triangle = torch.arange(T, device=sides.device).repeat(3)
    key = sides.flatten()
    done = [key[:0]]
    while len(key):
        at = torch.searchsorted(known, key).clamp_max(max(E - 1, 0))
        hit = known[at] == key
        done.append(triangle[hit] * E + rank[at[hit]])
        triangle, key = triangle[~hit], key[~hit]
        edge, back = key.unique(return_inverse=True)
        i, j = (edge // c.n).int(), (edge % c.n).int()
        m = _inner_points(c, i, j, stop=2)
        if (m < 0).any():
            raise RuntimeError("Čech gradient is inconsistent, please report this input")
        entry = torch.stack((triangle.repeat(2), torch.cat(
            (_key(c, i, m)[back], _key(c, j, m)[back]))), 1)
        entry, count = entry.unique(dim=0, return_counts=True)
        triangle, key = entry[count % 2 == 1].T.contiguous()
    return _odd(torch.cat(done))


def _to_matrix(n: int, reason: str) -> None:
    """Leave a cloud to the dense search if it is small enough."""
    if n > _MAX_DENSE:
        raise OverflowError(f"{reason}. Rescale, or split off far or nearly equal points")


def stream_diagrams(x: Tensor, max_radius: float) -> tuple[Tensor, Tensor] | None:
    """Unsorted H0 and H1 of distinct points, or None to use the dense search.

    That is the case if it is faster, or if float32 cannot resolve all lengths.
    """
    n, device = len(x), x.device
    h0 = x.new_zeros((n, 2), dtype=torch.float32)
    h0[:, 1] = torch.inf
    span = float((x.double().amax(0) - x.double().amin(0)).norm())
    scale = 2.0 ** (29 - math.ceil(math.log2(span)))
    if ((x.double() * scale).float().double() != x.double() * scale).any():
        return _to_matrix(n, "Float32 cannot hold the scaled coordinates")
    c = _Cloud(x[_spatial_order(x)], scale)
    cutoff = 4 * max_radius ** 2
    cut = min(cutoff * scale ** 2 * (1 + c.margin), 3e38)
    if cut <= 4 * FLOOR:
        return _to_matrix(n, "The radius is too small relative to the extent")
    reach = 2 * max_radius * scale * (1 + 1e-6)

    p, q = _open_pairs(c, reach if reach < 2.0 ** 30 else math.inf, cut)
    if n <= _MAX_DENSE and len(p) > _MAX_OPEN * n * (n - 1) / 2:
        return None
    value = _squared(c.x, p, q)
    # Pairs this short are never ruled out, so all of them are in the list.
    if len(value) and float(value.min()) * scale ** 2 <= 2 * FLOOR:
        return _to_matrix(n, "Some points are too close relative to the extent")
    keep = value < cutoff
    p, q, value = p[keep], q[keep], value[keep]
    inner = _inner_points(c, p, q, stop=1)
    critical = (inner == -1).nonzero()[:, 0]
    key, order = _key(c, p[critical], q[critical]).sort()
    length, by = value[critical[order]].sort(stable=True)
    key = key[by]
    forest = spanning_forest((key // n).int(), (key % n).int(), n)
    h0[:len(forest), 1] = _radii(length[forest])

    positive = torch.ones_like(key, dtype=torch.bool)
    positive[forest] = False
    births = positive.nonzero()[:, 0]
    if not len(births):
        return h0, h0[:0].clone()
    keep = inner != -2
    sides, ball = _critical_triangles(c, p[keep], q[keep], cut, cutoff)
    _check_capacity(len(key), len(ball))
    boundary = _boundary(c, sides, key)
    return h0, _radii(_h1_bars(births, length[births], boundary, len(key), ball))
