"""Upper bound on squared diameters of empty minimum enclosing balls in 3D.

The centre of such a ball lies in the convex hull of its nearest sites.
Bound the nearest distance throughout each cell, or exclude the cell by
proving no such centre is possible. See ALGORITHM.md, section 3.8.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
import triton

from flash_ph.kernels import cech_cover as kernels

# Bounds on memory and work. Decline instead of dropping sites or cells.
_KEEP = 128
_LEVELS = 8
_MAX_CELLS = 1 << 18


def _grid(points: Tensor):
    """Enclose each coordinate in [p, p+1] on a translated dyadic grid."""
    data = points.detach().contiguous()
    bits = data.view(torch.int32) & 0x7FFFFFFF
    if ((bits >= 0x7F800000) | ((bits != 0) & (bits < 0x800000))).any():
        return None
    # Normal float32 inputs scale exactly in float64. Each initial integer
    # has magnitude at most 2**25, so translation also fits in int32.
    shift = 25 - math.frexp(float(data.abs().max()))[1]
    grid = (data.double() * (2.0 ** shift)).floor().int()
    grid -= grid.amin(0)
    span = (grid.amax(0) + 1).tolist()
    if min(span) < 256 or max(span) > 16 * min(span):
        return None

    # The guess only sets bin size and the initial target radius. Drop
    # low bits so distances in the 27 adjacent bins fit in signed int32.
    n = len(grid)
    guess = 1.12 * (3 * math.prod(span) * math.log(n) / (4 * math.pi * n)) ** (1 / 3)
    drop = max(0, math.ceil(math.log2(guess / 4096)))
    pitch = 4 * math.ceil(guess / (2 << drop))
    if not 4 * (1 << _LEVELS) <= pitch <= 8192:
        return None
    span = [(a - 1) // (1 << drop) + 1 for a in span]
    return grid >> drop, span, pitch, shift - drop


def _refine(points: Tensor, offsets: Tensor, cells: Tensor, width: int,
            ny: int, nz: int, pitch: int, span: list[int]) -> int | None:
    """Bound the squared radius on all cells left by the cheap witness test."""
    goal = pitch * pitch // 4
    if not len(cells):
        return goal
    if len(cells) > _MAX_CELLS:
        return None
    # A box stores its lower corner and the index of its root's site list.
    boxes = points.new_empty((len(cells), 4))
    choices = points.new_full((len(cells), _KEEP), -1)
    failure = points.new_zeros(())
    kernels.shortlist[(len(cells),)](points, offsets, cells, boxes, choices, failure,
                                     ny, nz, pitch, *span, WIDTH=width, KEEP=_KEEP)
    if failure:
        return None

    side = pitch // 4
    for level in range(_LEVELS):
        size = 8 * len(boxes)
        children = points.new_empty((size, 4))
        upper = points.new_empty(size)
        kernels.children[(size,)](points, choices, boxes, children, upper, side, goal,
                                  KEEP=_KEEP, num_warps=1)
        # Odd widths give two overlapping children. No part is lost.
        side -= side // 2
        if level + 1 == _LEVELS:
            return max(goal, int(upper.max()))
        found = (upper > goal).nonzero()[:, 0]
        if not len(found):
            return goal
        if len(found) > _MAX_CELLS:
            return None
        boxes = children.index_select(0, found)


def prefix_limit(points: Tensor) -> float | None:
    """Return a strict squared diameter limit or decline the single graph."""
    if (not points.is_cuda or points.dtype != torch.float32 or points.ndim != 2
            or points.shape[1] != 3 or not 4 <= len(points) <= 1 << 22):
        return None
    scaled = _grid(points)
    if scaled is None:
        return None
    grid, span, pitch, shift = scaled
    nx, ny, nz = dims = [(a - 1) // pitch + 1 for a in span]
    if math.prod(dims) > len(grid):
        return None

    # Empty padding makes the 27 neighbour indices valid even on the boundary.
    i, j, k = (grid // pitch + 1).T
    ids = (i * (ny + 2) + j) * (nz + 2) + k
    counts = ids.new_zeros((nx + 2, ny + 2, nz + 2))
    counts.view(-1).scatter_add_(0, ids.long(), torch.ones_like(ids))
    width = triton.next_power_of_2(int(counts.max()))
    if width > 128 or not counts[2:-2, 2:-2, 2:-2].all():
        return None
    offsets = torch.nn.functional.pad(counts.view(-1).cumsum(0, dtype=torch.int32), (1, 0))
    ordered = grid.index_select(0, ids.argsort())
    size = 64 * math.prod(dims)
    pending = torch.empty(size, device=grid.device, dtype=torch.bool)
    kernels.screen[(size,)](ordered, offsets, pending, ny, nz, pitch, *span,
                            BLOCK=64, num_warps=1)
    cells = pending.nonzero()[:, 0].int()
    bound = _refine(ordered, offsets, cells, width, ny, nz, pitch, span)
    if bound is None:
        return None
    # Convert grid radius to squared diameter. Leave room for the strict
    # cutoff, including the slack of the nearest-site tests.
    return math.ldexp(float(bound), 2 - 2 * shift) * (1 + 2.0 ** -20)
