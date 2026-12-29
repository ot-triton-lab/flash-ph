"""Critical pairs and their triangles beyond the limit of a graph, for Rips and Čech.

``h1.py`` has a graph with all pairs below a limit. Of the pairs from there on, near
neighbours in the graph settle nearly all. For each other one, a program scans the
points near it. Blocks of points are skipped if the balls around them are too far away.

All lengths are float64 squares from ``edges.pair_squares``. If they agree, ``keys``
decide which pair comes first.
"""
from __future__ import annotations

from copy import copy
import math

import torch
from torch import Tensor
import triton

from flash_ph import edges
from flash_ph.edges import pair_squares
from flash_ph.geometry import Geometry
from flash_ph.kernels import late as kernels

# Coordinates are used up to this dimension.
MAX_AXES = 64
# Points times blocks of points from which lunes are also searched as a whole, and about how
# many groups of points are compared with them.
_LUNES = 1 << 12
_GROUPS = 512
# Rows that one step of a search may list. Longer steps are done in parts.
_ROWS = 1 << 26
# Most triangles on the pairs of one part.
MOST_TRIANGLES = 1 << 25
# Steps of 32 near neighbours and of 32 points of a sample that look for owners of needed
# triangles.
_STEPS = 2, 1
# Points with fewer neighbours in the graph also get some from both sides on the Z-curve.
_NEAR = 32
# Points per block in the scans.
_SIZE = 128
# Scaled squares below the first number lose digits. Those of coordinates above the second
# one could overflow.
_FLOOR = 2.0 ** -80
_LARGEST = 2.0 ** 55


class TooMany(MemoryError):
    """A search would take too long or too much memory, or float32 is too coarse for it."""

    def __init__(self):
        super().__init__("Too many simplices are needed, please set a smaller cutoff")


def coordinate_error(d: int) -> float:
    """Bound for the error of a depth from float32 coordinates, see ALGORITHM.md."""
    return (8 * d + 32) * 2.0 ** -24


def emit(launch, columns: int, device, capacity: int = 1 << 20, dtype=torch.int32,
         most: int = (1 << 31) - 1) -> Tensor:
    """Rows that a kernel appends to a list, run again if they do not fit."""
    while True:
        out = torch.empty((capacity, columns), dtype=dtype, device=device)
        count = torch.zeros(1, dtype=torch.int64, device=device)
        launch(out, count, capacity)
        size = int(count)
        if size <= capacity:
            return out[:size]
        if size > most:
            raise TooMany
        # Release the undersized output before allocating the replacement.
        del out
        capacity = size


class Late:
    """Distinct points in spatial order, for pairs with squares below ``cutoff``.

    ``kind`` supplies the Rips or Čech rules declared in ``geometry.py``.
    """

    def __init__(self, kind: Geometry[Late], points: Tensor, cutoff: float):
        self.kind, self.points = kind, points
        self.n, self.d = points.shape
        # A cutoff becomes about 1, or else the largest coordinate 2**25. Then all squared
        # lengths of interest are below 1e18.
        reach = float(points.abs().max()) * 2.0 ** -25 if cutoff == math.inf else math.sqrt(cutoff)
        reach = max(reach, 2.0 ** -118)
        self.x, *_ = edges.screened(points, reach)
        self.scale = 2.0 ** -math.frexp(reach)[1]
        self.error = coordinate_error(self.d)
        # Relative margin of sums of squares and balls.
        self.margin = max(1e-5, 8 * (self.d + 4) * 2.0 ** -24)
        self._set(cutoff)
        self.usable = (self.x.dtype == torch.float32 and self.d <= MAX_AXES
                       and float(self.x.abs().max()) <= _LARGEST)
        self._scan = None

    def _set(self, cutoff: float):
        self.cutoff, self.end = cutoff, min(cutoff * self.scale ** 2, 1e18)

    def until(self, cutoff: float) -> Late:
        """The same points with a lower cutoff."""
        other = copy(self)
        other._set(cutoff)
        return other

    def _balls(self, size: int) -> tuple[Tensor, Tensor]:
        """Centres and radii of balls around blocks of consecutive points."""
        blocks = triton.cdiv(self.n, size)
        fill = self.x[:, -1:].expand(-1, size * blocks - self.n)
        members = torch.cat((self.x, fill), 1).double().view(self.d, blocks, size)
        centre = members.mean(2)
        radius = (members - centre[:, :, None]).square().sum(0).amax(1).sqrt()
        # Room for rounding, also of the middle of a pair.
        radius = radius * (1 + self.error) + self.error * self.d * centre.abs().amax(0)
        return centre.float(), radius.float()

    def _groups(self) -> tuple[Tensor, Tensor, Tensor]:
        """Balls around groups of consecutive points, and a point of each.

        Space-filling curves jump at times. The farthest jumps separate groups.
        """
        x, n, device = self.x.double(), self.n, self.x.device
        jumps = (x[:, 1:] - x[:, :-1]).norm(dim=0).topk(min(_GROUPS, n - 1)).indices + 1
        start = torch.cat((torch.arange(0, n, triton.cdiv(n, _GROUPS), device=device), jumps))
        start = start.unique()
        size = start.diff(append=start.new_tensor([n]))
        group = torch.repeat_interleave(size)
        centre = x.new_zeros((self.d, len(start))).index_add_(1, group, x) / size
        radius = x.new_zeros(len(start)).scatter_reduce_(
            0, group, (x - centre[:, group]).norm(dim=0), "amax")
        radius = radius * (1 + self.error) + self.error * self.d * centre.abs().amax(0)
        return centre.float(), radius.float(), (start + size // 2).int()

    def blocks(self) -> tuple[Tensor, Tensor]:
        if self._scan is None:
            self._scan = self._balls(_SIZE)
        return self._scan

    def sizes(self) -> tuple[int, int, int]:
        return self.n, self.d, len(self.blocks()[1])

    def keys(self, i: Tensor, j: Tensor) -> Tensor:
        """A number for each pair, whatever the order of its ends."""
        return torch.minimum(i, j).long() * self.n + torch.maximum(i, j)

    def _near(self, graph) -> tuple[Tensor, Tensor, Tensor]:
        """Near points of each one, and where its list starts and stops.

        They are the neighbours in the graph. Points in sparse parts have few, and any point
        that is not far away serves the tests.
        """
        start, stop = graph.ptr[:-1], graph.ptr[1:]
        few, size = (stop - start < _NEAR).nonzero()[:, 0], 3 * _NEAR
        if not len(few) or not len(graph.near) or len(graph.near) + size * len(few) >= 1 << 31:
            return graph.near, start, stop
        lane, lists = torch.arange(_NEAR, device=few.device), [graph.near]
        for p in few.split(max(1, (1 << 27) // (size * self.d))):
            at = start[p, None] + lane
            listed = torch.where(at < stop[p, None], graph.near[at.clamp_max(len(graph.near) - 1)], -1)
            around = p[:, None] + torch.cat((-1 - lane, 1 + lane))
            around = torch.where(around < self.n, around, -1)
            points = torch.cat((listed, around), 1)
            square = (self.x[:, points.clamp_min(0)] - self.x[:, p, None]).square().sum(0)
            points = points.gather(1, square.masked_fill(points < 0, math.inf).argsort(1))
            lists.append(points.flatten().int())
        start, stop, near = start.clone(), stop.clone(), torch.cat(lists)
        start[few] = (len(graph.near) + size * torch.arange(len(few), device=few.device)).int()
        stop[few] = start[few] + (near[len(graph.near):].view(-1, size) >= 0).sum(1).int()
        return near, start, stop

    def _cut(self) -> float:
        return min(self.cutoff * self.scale ** 2, 1e18) if self.kind.capped else 1e30

    def open_pairs(self, graph, limit: float, most: int, owner: bool = False):
        """Parts of the pairs from ``limit`` on that near neighbours do not settle.

        They may be critical, or with ``owner`` the longest edge of a needed triangle.
        Yields pairs with their squares, at most ``most`` before the last few tests. ``graph``
        has lists with the nearest neighbours of all points.
        """
        if not self.usable or limit * self.scale ** 2 < _FLOOR:
            raise TooMany
        n, device = self.n, self.x.device
        near_steps, sample_steps = _STEPS if owner else (1, 1)
        generator = torch.Generator(device).manual_seed(0)
        sample = torch.randint(n, (32 * sample_steps,), dtype=torch.int32, device=device,
                               generator=generator)
        reach = (math.sqrt(limit) * self.scale * (1 - self.error),
                 math.sqrt(self.end) * (1 + self.error))
        rules = dict(OWNER=owner, LUNE=self.kind.lune, num_warps=1)
        near = *self._near(graph), n, self.d, self.error, self.kind.most

        def listed(kernel, items, *args, room, **options):
            """Rows that programs for some items append."""
            out = torch.empty((room, 2), dtype=torch.int32, device=device)
            count = torch.zeros(1, dtype=torch.int64, device=device)
            if len(items):
                kernel[(len(items),)](self.x, out, count, room, items, *args, **options)
            return out[:int(count)]

        def tested(blocks):
            """The pairs in listed blocks that single tests leave."""
            pairs = listed(kernels.later_pairs, blocks, *near, sample, limit * self.scale ** 2,
                           self.end, self._cut(), room=32 * len(blocks), NEAR_STEPS=near_steps,
                           SAMPLE_STEPS=sample_steps, **rules)
            if not len(pairs):
                return pairs
            keep = pairs.new_empty(len(pairs))
            kernels.other_end[(triton.cdiv(len(pairs), 32),)](
                self.x, keep, pairs, len(pairs), *near, self._cut(), NEAR_STEPS=near_steps,
                **rules)
            return pairs[keep != 0]

        def without_centre(blocks):
            """Those of the listed blocks with a lune that may have no centre."""
            groups = self._groups()
            return listed(kernels.lunes_with_centre, blocks, n, self.d, self.error,
                          *self._balls(32), *groups, len(groups[2]), room=len(blocks),
                          SIZE=_SIZE, num_warps=1)

        def open_blocks():
            """Large blocks of points first, then the small ones in those that are left.

            Yields parts of the rows and what share of all they are.
            """
            step = math.ceil(n * triton.cdiv(n, 1024) / _ROWS)
            for start in range(step):
                points = torch.arange(start, n, step, dtype=torch.int32, device=device)
                rows = listed(kernels.open_blocks, points, *near, *self._balls(1024), *reach,
                              room=len(points) * triton.cdiv(n, 1024), SIZE=1024, LISTED=False,
                              **rules)
                for part in rows.split(_ROWS // 32):
                    blocks = listed(kernels.open_blocks, part, *near, *self._balls(32), *reach,
                                    room=32 * len(part), SIZE=32, LISTED=True, **rules)
                    if self.kind.lune and len(blocks) > _LUNES:
                        # This helps on curves, where near neighbours are of little use.
                        some = torch.randint(len(blocks), (1024,), device=device,
                                             generator=generator)
                        if len(without_centre(blocks[some])) < 768:
                            blocks = without_centre(blocks)
                    yield blocks, len(part) / max(1, len(rows)) / step

        for blocks, share in open_blocks():
            if len(blocks) > 1 << 14:
                # A few blocks tell early if there will be far too many pairs.
                some = torch.randint(len(blocks), (1024,), device=device, generator=generator)
                if (len(tested(blocks[some])) - 32) * len(blocks) > 2048 * most * share:
                    raise TooMany
            for part in blocks.split(_ROWS // 32):
                pairs = tested(part)
                most -= len(pairs)
                if most < 0:
                    raise TooMany
                square = pair_squares(self.points, *pairs.T, self.cutoff)
                keep = (square >= limit) & (square < math.inf)
                yield pairs[keep], square[keep]

    def work(self, pairs: Tensor) -> float:
        """Blocks of points to read for the triangles of ``open_pairs``, from a sample."""
        if not len(pairs):
            return 0.0
        generator = torch.Generator(pairs.device).manual_seed(0)
        some = torch.randint(len(pairs), (1024,), device=pairs.device, generator=generator)
        p, q = (self.x[:, end].T for end in pairs[some].long().T)
        centre, radius = self.blocks()
        near = torch.cdist((p + q) / 2, centre.T) <= (p - q).norm(dim=1)[:, None] / 2 + radius
        # Many scans stop early. Starting one takes as long as reading about 16 blocks.
        return len(pairs) * (16 + 0.6 * float(near.sum()) / len(some))

    def _scan_pairs(self, i, j, exact=False, stop=False, owner=False) -> Tensor:
        out = torch.empty_like(i)
        if len(i):
            y = self.points.T.contiguous() if exact else self.x
            kernels.witnesses[(len(i),)](
                self.x, y, *self.blocks(), i, j, out, *self.sizes(), self._cut(), self.error,
                self.margin, self.kind.most, LUNE=self.kind.lune, OWNER=owner, STOP=stop,
                EXACT=exact, SIZE=_SIZE, num_warps=1, enable_fp_fusion=False)
        return out

    def witnesses(self, pairs: Tensor, stop: bool = False) -> Tensor:
        """A point for each pair that shows that it is not critical, or -1.

        It is the one closest to the middle, or with ``stop`` any of them.
        """
        i, j = pairs.T.contiguous()
        return self._decide(i, j, self._scan_pairs(i, j, stop=stop))

    def _decide(self, i: Tensor, j: Tensor, out: Tensor) -> Tensor:
        """Repeat the search in float64 for pairs where float32 cannot tell."""
        some = (out < -2).nonzero()[:, 0]
        if len(some):
            i, j = i[some], j[some]
            m = self._scan_pairs(i, j, exact=True)
            keep = (m >= 0) & self.kind.is_witness(self, i, j, m.clamp_min(0))
            out[some] = torch.where(keep, m, -1)
        return out

    def owners(self, pairs: Tensor) -> tuple[Tensor, Tensor]:
        """Pairs that may be the longest edge of a needed triangle, with their witnesses."""
        i, j = pairs.T.contiguous()
        m = self._scan_pairs(i, j, owner=True)
        left = (m != -2).nonzero()[:, 0]
        i, j, m = i[left], j[left], m[left]
        return torch.stack((i, j), 1), self._decide(i, j, m)
