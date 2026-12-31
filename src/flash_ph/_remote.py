"""A small, ill-conditioned case of the diagram APIs.

One distant point F can meet a tight cluster at a radius almost exactly
halfway between two output values. Rounding the squared distances even to
float64 can then lose a whole interval, or the last H0 merge at a strict cut.
The cluster is already a simplex when F first meets it. Only the faces
containing F need the expensive arithmetic. The screen checks incident Čech edges or
the nearest Rips edge near a strict cut or a binary32 midpoint. It is not a bound
on the rounding of arbitrary events elsewhere in the filtration.
"""

from itertools import combinations
import math

import numpy as np
import torch

# A remote star has at most C(n-1, 3) tetrahedra. Bound both the host
# transfer and the work of the exceptional path independently of GPU memory.
_MAX_POINTS = 128
_MAX_AXES = 256
_INF = 0x7F800000


def _candidate(x, cutoff, cech):
    """Cheap screen only. A suspected remote star is checked below."""
    y = x.astype(np.float64)
    distance = ((y - y.mean(axis=0)) ** 2).sum(axis=1)
    f = int(distance.argmax())
    rest = np.delete(y, f, axis=0)
    edges = ((rest - y[f]) ** 2).sum(axis=1)
    nearest = float(edges.min())
    # The cluster's box diagonal bounds its diameter. This guard also
    # leaves a large margin for the separation check in floating point.
    box = float(np.square(np.ptp(rest, axis=0)).sum())
    if nearest <= 2.0**32 * box:
        return None
    # If the longest edge of a remote simplex has squared length L,
    # the ball about its midpoint covers all vertices at squared radius
    # L/4 + box/2. Its true radius is therefore within box/L (relative)
    # of sqrt(L)/2. A farther edge can cross a boundary that the nearest
    # misses. Allow for up to 256 additions in the floating-point screen.
    length = np.sqrt(edges) / 2 if cech else np.array([math.sqrt(nearest)])
    tol = length * (2.0**-40 + (box / nearest if cech else 0.0))
    if np.any(np.abs(length - cutoff) <= tol):
        return f
    if length.min() > cutoff:
        return None
    with np.errstate(over="ignore", under="ignore"):
        a = length.astype(np.float32)
        direction = np.where(length > a, np.inf, -np.inf).astype(np.float32)
        b = np.nextafter(a, direction)
    midpoint = (a.astype(np.float64) + b) / 2
    return f if np.any(np.abs(length - midpoint) <= tol) else None


def _units(word):
    """Signed integral units of 2**-149, including binary32 subnormals."""
    e = (word >> 23) & 255
    m = word & 0x7FFFFF
    v = ((m | (1 << 23)) << (e - 1)) if e else m
    return -v if word >> 31 else v


def _grade(num, den):
    """Round half a diameter directly to a positive binary32 bit pattern.

    num/den is the squared diameter in squared integer units. Compare it
    with the squared diameter at the exact midpoint, breaking ties to even.
    """
    a = math.isqrt(num // (4 * den))
    shift = max(0, a.bit_length() - 24)
    i = a >> shift
    diff = num - den * (((2 * i + 1) << shift) ** 2)
    code = (shift << 23) + i + int(diff > 0 or (diff == 0 and i & 1))
    if code >= _INF:
        raise OverflowError("some values of the diagrams exceed float32")
    return code


def _triangle(a, b, c):
    """Squared diameter of the smallest ball from three squared sides."""
    a, b, c = sorted((a, b, c))
    t = a + b - c
    if t <= 0:
        return c, 1
    return 4 * a * b * c, 4 * a * b - t * t


def _tetrahedron(a, b, c, d, e, f):
    """Use the circumsphere only when its centre lies inside the tetrahedron."""
    # Twice the Gram matrix at F has diagonal 2a, 2b, 2c. Solve against
    # (a,b,c) by cofactors for the three non-F barycentric weights.
    x, y, z = a + b - d, a + c - e, b + c - f
    u, v, w = 4 * b * c - z * z, 4 * a * c - y * y, 4 * a * b - x * x
    h, i, j = y * z - 2 * c * x, x * z - 2 * b * y, x * y - 2 * a * z
    det = 2 * a * u + x * h + y * i
    p, q, s = a * u + b * h + c * i, a * h + b * v + c * j, a * i + b * j + c * w
    if min(p, q, s, det - p - q - s) > 0:
        return 2 * (a * p + b * q + c * s), det
    best = (0, 1)
    for n, m in (_triangle(a, b, d), _triangle(a, c, e), _triangle(b, c, f), _triangle(d, e, f)):
        if n * best[1] > m * best[0]:
            best = n, m
    return best


def _relative(sites, far, limit, dim):
    """Reduce the star relative to the cluster over F2, omitting F in keys.

    Once any incident edge enters, the cluster is contractible. Relative
    homology therefore gives precisely the additional positive bars. Apply
    the strict cut *before* grouping events into their displayed grades.
    """

    def grade(pair):
        n, d = pair
        if limit is not None and n * limit[1] >= d * limit[0]:
            return None
        return _grade(n, d)

    def square(i, j):
        return sum((a - b) ** 2 for a, b in zip(sites[i], sites[j]))

    def value(verts):
        i = verts[0]
        if len(verts) == 1:
            return grade((far[i], 1))
        if len(verts) == 2:
            j = verts[1]
            return grade(_triangle(far[i], far[j], side[i, j]))
        j, l = verts[1:]
        return grade(_tetrahedron(far[i], far[j], far[l], side[i, j], side[i, l], side[j, l]))

    included = [i for i, a in enumerate(far) if grade((a, 1)) is not None]
    side = {(i, j): square(i, j) for i, j in combinations(included, 2)}
    # At every scale, collapse a site i onto a nearer site z if adding z
    # preserves every ball through F and i. After translating i to zero,
    # the inequalities below give z.x >= |z|^2 for all other vertices,
    # including F. In a support of a minimum ball, the weight of i is at
    # most half, so the centre c satisfies 2 z.c >= |z|^2. Thus z is in
    # the ball. Recheck against the remaining sites after each deletion.
    side.update({(j, i): v for (i, j), v in side.items()})
    for i in sorted(included, key=far.__getitem__, reverse=True):
        if len(included) == 1:
            break
        z = min((j for j in included if i != j), key=lambda j: side[i, j])
        d = side[i, z]
        if d + far[z] <= far[i] and all(
            d + side[z, j] <= side[i, j] for j in included if j != i and j != z
        ):
            included.remove(i)
    intervals = [[] for _ in range(dim + 1)]
    # Try short remote edges first in ties and in the top-dimensional pass.
    included.sort(key=far.__getitem__)

    def boundary(verts, pivots):
        column = {previous[face] for face in combinations(verts, len(verts) - 1)}
        while column and max(column) in pivots:
            column ^= pivots[max(column)]
        return column

    # A vertex at the remote site is the only relative zero-cell.
    previous = {(): 0}
    births = {0: 0}
    for k in range(1, dim + 2):
        if k > dim and not births:
            break
        cols, pivots = [], {}
        for verts in combinations(included, k):
            t = value(verts)
            if t is None:
                continue
            if k > dim:
                # A pivot at its own birth grade can be cleared immediately.
                # Every column using that row arrives at this grade or later.
                column = boundary(verts, pivots)
                if not column:
                    continue
                top = max(column)
                if births[top] == t:
                    pivots[top] = column
                    del births[top]
                    if not births:
                        return intervals
                    continue
            cols.append((t, verts))
        current, new = {}, {}
        for index, (death, verts) in enumerate(sorted(cols, key=lambda item: item[0])):
            if k > dim and not births:
                break
            column = boundary(verts, pivots)
            if column:
                top = max(column)
                pivots[top] = column
                birth = births.pop(top)
                if k == 1 or birth < death:
                    intervals[k - 1].append((birth, death))
            elif k <= dim:
                new[index] = death
            if k <= dim:
                current[verts] = index
        intervals[k - 1].extend((birth, _INF) for birth in births.values())
        previous, births = current, new
    return intervals


def _first_rows(x):
    """Indices of distinct locations in input order."""
    # Compare raw words so that subnormals survive host flush-to-zero.
    words = x.view(np.uint32).copy(order="C")
    words[words == 0x80000000] = 0  # signed zeros coincide
    keys = words.view(np.dtype((np.void, words.strides[0])))
    _, first = np.unique(keys, return_index=True)
    first.sort()
    return first


def _cpu_sites(x):
    """Find at most 128 representatives without sorting an entire large cloud."""
    # Usually the first 129 rows already rule out the small-site path.
    first = _first_rows(x[:_MAX_POINTS + 1])
    if len(first) > _MAX_POINTS:
        return None
    block = 4096
    for start in range(_MAX_POINTS + 1, len(x), block):
        indices = np.concatenate((first, np.arange(start, min(start + block, len(x)))))
        first = indices[_first_rows(x[indices])]
        if len(first) > _MAX_POINTS:
            return None
    return first


def separated(points, cutoff, max_dim, *, cech):
    """Return cluster indices and extra diagrams, or None for the normal path."""
    n, d = points.shape
    if n < 2 or d > _MAX_AXES or not cutoff:
        return None
    # CUDA already removes duplicates before solving. Never copy a large
    # input to the host here. Only CPU Rips needs to find representatives.
    if n > _MAX_POINTS and (cech or points.device.type != "cpu"):
        return None
    x = points.detach().resolve_neg().cpu().numpy()
    # Copies of the remote site can move the mean and leave the site
    # inside the cluster box. Screen distinct locations, in input order.
    first = _cpu_sites(x) if n > _MAX_POINTS else _first_rows(x)
    if first is None or len(first) < 2:
        return None
    if len(first) < n:
        x = x[first]
    f = _candidate(x, cutoff, cech)
    if f is None:
        return None
    sites = [tuple(_units(int(v)) for v in row) for row in x.view(np.uint32)]
    point = sites.pop(f)
    far = [sum((a - b) ** 2 for a, b in zip(row, point)) for row in sites]
    # The box must fit in a ball strictly smaller than every incident edge's
    # diameter ball. Check again exactly before decomposing the filtration.
    if sum((max(xs) - min(xs)) ** 2 for xs in zip(*sites)) >= min(far):
        return None
    # Rips cutoff helpers use a binary64 sum in coordinate order and
    # compare its square root. Preserve eligibility even if the exact
    # length lies on the other side. Only refine the displayed death.
    limit = None
    if math.isfinite(cutoff):
        if cech:
            p, q = cutoff.as_integer_ratio()
            limit = ((p * p) << 300, q * q)
        else:
            y = x.astype(np.float64)
            squares = (np.delete(y, f, axis=0) - y[f]) ** 2
            lengths = np.sqrt(np.cumsum(squares, axis=1)[:, -1])
            far = [a for a, keep in zip(far, lengths < cutoff) if keep]
    if cech and max_dim:
        extra = _relative(sites, far, limit, max_dim)
    else:
        # For Rips, every nonempty link of F is a simplex on the neighbours
        # that have already arrived. Only the nearest edge affects persistence.
        death = _INF
        if far:
            m = min(far)
            if limit is None or m * limit[1] < limit[0]:
                death = _grade(m if cech else 4 * m, 1)
        extra = [[(0, death)]] + [[] for _ in range(max_dim)]
    return np.delete(first, f), extra


def combine(points, split, solve):
    keep, extra = split
    core = solve(points.index_select(0, torch.as_tensor(keep, device=points.device)))
    for k, pairs in enumerate(extra):
        if not pairs:
            continue
        add = np.array(sorted(pairs), dtype=np.uint32).view(np.float32)
        added = torch.from_numpy(add).to(points.device)
        if k == 0:
            # Every copy merges at zero for positive cutoffs, including
            # copies of the remote site. The final component stays open.
            zeros = core[k].new_zeros((len(points) - len(keep) - 1, 2))
            core[k] = torch.cat((zeros, core[k][:-1], added, core[k][-1:]))
        else:
            core[k] = torch.cat((core[k], added))
    return core


def refine(points, cutoff, max_dim, *, cech):
    """Solve a separated star and its cluster, or let the normal solver continue."""
    split = separated(points, cutoff, max_dim, cech=cech)
    if split is None:
        return None
    from flash_ph.persistence import cech_persistence, rips_persistence

    solve = cech_persistence if cech else rips_persistence
    return combine(points, split, lambda x: solve(x, cutoff, max_dim))
