"""Upper bound on the covering radius of a box by a 3D point cloud.

Every accepted leaf has a sample close to *all* its corners. The same
bound holds inside by convexity. Neighbour bins only provide candidates.
Missing a better witness can enlarge the bound or cause a fallback.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def _cover(x, span, pitch, dims, ids, offsets):
    """Return a squared cover bound in grid units or zero to decline."""
    # Counting sort by cubic bin.
    pos = offsets.copy()
    points = np.empty_like(x)
    for i in range(len(x)):
        slot = ids[i]
        for k in range(3):
            points[pos[slot], k] = x[i, k]
        pos[slot] += 1
    nx, ny, nz = dims
    goal = (pitch // 2) ** 2
    bound = goal
    # Visit the home bin first. Neighbouring bins at fixed x and y
    # are contiguous, so nine more ranges suffice.
    ranges = np.empty((10, 2), dtype=np.int32)
    # A depth-first traversal stores at most seven siblings per level.
    stack = np.empty((1 + 7 * 5, 7), dtype=np.int64)
    # Charge full candidate ranges, even if a witness is found early.
    budget = 512 * len(x)
    for slot in range(len(offsets) - 1):
        i, j, k = slot // (ny * nz), slot // nz % ny, slot % nz
        origin = (i * pitch, j * pitch, k * pitch)
        ranges[0, 0] = offsets[slot]
        ranges[0, 1] = offsets[slot + 1]
        count = 1
        for a in range(max(i - 1, 0), min(i + 2, nx)):
            for b in range(max(j - 1, 0), min(j + 2, ny)):
                at = (a * ny + b) * nz
                ranges[count, 0] = offsets[at + max(k - 1, 0)]
                ranges[count, 1] = offsets[at + min(k + 2, nz)]
                count += 1

        # Split the bin into 4 x 4 x 4 cells, clipped at the box boundary.
        for cell in range(64):
            active = True
            for axis in range(3):
                start = origin[axis] + (pitch // 4) * ((cell >> (2 * axis)) & 3)
                stack[0, axis] = start
                stack[0, axis + 3] = min(span[axis], start + pitch // 4)
                if start >= span[axis]:
                    active = False
            if not active:
                continue
            stack[0, 6] = 0
            top = 1
            while top:
                top -= 1
                x0, y0, z0, x1, y1, z1, depth = stack[top]
                best = 1 << 61
                for group in range(count):
                    first, stop = ranges[group]
                    budget -= stop - first
                    for p in range(first, stop):
                        a, b, c = points[p]
                        # A site with floor coordinate a lies in [a, a+1].
                        dx = max(x1 - a, a + 1 - x0)
                        dy = max(y1 - b, b + 1 - y0)
                        dz = max(z1 - c, c + 1 - z0)
                        best = min(best, dx * dx + dy * dy + dz * dz)
                        if best <= bound:
                            break
                    if best <= bound:
                        break
                if budget < 0 or best > 4 * goal:
                    return 0
                if best <= bound:
                    continue
                if depth == 5:
                    # Avoid proposing a very dense graph to cover a hole.
                    if 16 * best > 25 * goal:
                        return 0
                    bound = best
                    continue
                mx, my, mz = (x0 + x1) // 2, (y0 + y1) // 2, (z0 + z1) // 2
                for child in range(8):
                    stack[top, 0] = mx if child & 1 else x0
                    stack[top, 1] = my if child & 2 else y0
                    stack[top, 2] = mz if child & 4 else z0
                    stack[top, 3] = x1 if child & 1 else mx
                    stack[top, 4] = y1 if child & 2 else my
                    stack[top, 5] = z1 if child & 4 else mz
                    stack[top, 6] = depth + 1
                    top += 1
    return bound


def prefix_limit(x: np.ndarray) -> float | None:
    """Return a squared edge limit above (19/8 times the cover radius)**2.

    Return None if this optional certificate is too costly or too loose.
    """
    if (
        not isinstance(x, np.ndarray)
        or x.dtype != np.float32
        or x.ndim != 2
        or x.shape[1] != 3
        or not 4 <= len(x) <= 1 << 22
        or not x.flags.c_contiguous
        or not x.flags.aligned
    ):
        return None
    # Read bits before float promotion, even on hosts that flush subnormals.
    bits = x.view(np.uint32) & 0x7FFFFFFF
    if bits.max() >= 0x7F800000 or ((bits != 0) & (bits < 0x800000)).any():
        return None
    # The dyadic rescaling is exact in binary64. All three coordinate
    # differences are at most 2**27+1, hence the sum of squares fits int64.
    shift = 26 - math.frexp(float(np.abs(x).max()))[1]
    grid = np.floor(np.ldexp(x.astype(np.float64), shift)).astype(np.int32)
    grid -= grid.min(axis=0)
    span = tuple(int(v) + 1 for v in grid.max(axis=0))
    if min(span) < 256 or max(span) > 16 * min(span):
        return None

    # Typical nearest-site scale near large empty regions. This heuristic
    # controls work only. Acceptance requires a cover of the whole box.
    guess = 1.24 * (3 * math.prod(span) * math.log(len(x)) / (4 * math.pi * len(x))) ** (1 / 3)
    pitch = 4 * math.ceil(guess / 2)
    dims = tuple((v + pitch - 1) // pitch for v in span)
    if pitch < 128 or math.prod(dims) > len(x):
        return None
    # Reject holes in the interior and very dense bins before trying to
    # prove coverage. The outer bins may have only a sliver in the box.
    nx, ny, nz = dims
    i, j, k = (grid // pitch).T
    ids = (i * ny + j) * nz + k
    counts = np.bincount(ids, minlength=nx * ny * nz)
    if counts.max() > 512 or not counts.reshape(dims)[1:-1, 1:-1, 1:-1].all():
        return None
    offsets = np.empty(len(counts) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    squared = _cover(grid, span, pitch, dims, ids, offsets)
    if not squared:
        return None
    # Round outwards for the strict edge cutoff and the FP64 distance sums.
    return math.ldexp(float(squared), -2 * shift) * (19 / 8) ** 2 * (1 + 2.0**-20)
