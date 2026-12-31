"""Čech H2 on CUDA, by empty minimum enclosing balls.

All simplices with the same ball enter together. If a point lies inside the ball,
adding or removing it pairs them all, even if several of them support the ball (Bauer
and Edelsbrunner, arXiv:1312.1231, and Bjerkevik et al., arXiv:2612.07128, treat points
in general position). So only tetrahedra around their centre without inner points are needed.

Each edge pq has an inner point m, if there is one, as the parent of all clearly obtuse
triangles on it. Triangle pqm drops out with pq, and pqx becomes pxm + qxm. Other triangles
get their own inner point s, so pqx becomes pqs + pxs + qxs, or they have no parent.
A tetrahedron is found from its longest edge and a third point, whose triangle may
have a parent. ALGORITHM.md has the proofs and the margins for rounding.
"""
from __future__ import annotations

from itertools import combinations
import math

import torch
from torch import Tensor
import triton

from flash_ph import h1
from flash_ph.cech_geometry import ball_values, margin, radius
from flash_ph.graph import Graph
from flash_ph.h2 import Search, number
from flash_ph.kernels import cech_h2 as kernels
from flash_ph.late import emit


# Limit temporary common-neighbour records. A whole edge fits in one batch:
# each lane of bases can emit at most one record, and no edge is split.
_MEMBERS = 1 << 26
# On small clouds the extra launch can cost more than the rows it removes.
_FILTER_MIN = 256


def _witnesses(graph: Graph, limit: float) -> int:
    """Use two witnesses only on complete unbounded graphs in four or more dimensions."""
    n, d = graph.points.shape
    if (n >= _FILTER_MIN and limit == math.inf and 4 <= d <= 1 << 20
            and 2 * len(graph.length) == n * (n - 1)):
        return 2
    return 0


def _exact(points) -> float:
    """Squared ball diameter of a tetrahedron by integer products, rounded once.

    Scale the float32 coordinates to integers. Clear denominators in
    the two perpendicular equations of ``kernels.grow``. A non-interior
    maximum needs just the largest face, taken by the caller.
    """
    corners = [[int(x * 2 ** 149) for x in p] for p in points]
    L, a, r, b, s, t = (sum((x - y) ** 2 for x, y in zip(p, q))
                         for p, q in combinations(corners, 2))
    g, j, u, v = a + b - L, r + s - L, a - b, r - s
    f, k = L * (L + 2 * g) - u * u, L * (L + 2 * j) - v * v
    c = L * (L + g + j - 2 * t) - u * v
    D, A, B = f * k - c * c, g * k - j * c, j * f - g * c
    if min(A, B) <= 0 or L * (A + B) + abs(u * A + v * B) >= D:
        return 0.0
    return L * (D + g * A + j * B) / (D << 298)


def search(graph: Graph, ends: Tensor, limit: float, size: int) -> Search:
    """Parents of all triangles, and the tetrahedra with an empty ball."""
    E, d = len(graph.length), graph.points.shape[1]
    witnesses = _witnesses(graph, limit)
    faces = ends.new_empty((size, 2))
    root = ends.new_empty(E)
    start = ends.new_zeros((E, 2))
    bounds = graph.length.new_tensor([limit, margin(d)])
    span = ends.new_empty((E, 2))
    points = graph.points.contiguous()
    lists = graph.length, *graph.lookup(), bounds
    args = graph.near, graph.near_rank, points, *lists, faces, root, start, span, E
    dense = E > 24 * graph.n
    if dense:
        # Start at the end with fewer earlier neighbours. The probe marks
        # settled edges with -1 and gives a safe scan width for the rest.
        at = graph.place[:E]
        if d == 3:
            # Nearby programs can reuse the same points and lists in tile order.
            # Marks outside the strict cutoff have ranks >= E, in arbitrary slots.
            if len(graph.order) == E:
                at = torch.arange(E, dtype=torch.int32, device=ends.device)
            else:
                at = (graph.order < E).nonzero()[:, 0].int()
        rows = graph.rows(at)
        del at
        kernels.bases[(E,)](
            None, rows, *args, None, None, 0, SPACE=d == 3, PROBE=True, WIDTH=32 if d == 3 else 64,
            num_warps=1, LOOKUP=len(graph.table) > 0, enable_fp_fusion=False)
        rows = rows[rows[:, 3] >= 0]
    else:
        # Start at the end with fewer neighbours, later ones included.
        rank = torch.arange(E, dtype=torch.int32, device=ends.device)
        degree = graph.ptr.diff()[ends]
        swap = degree[:, :1] > degree[:, 1:]
        rows = torch.column_stack((
            rank, torch.where(swap, ends.flip(1), ends), degree.min(dim=1).values))

    def collect(order: Tensor, options: dict, offset: int) -> tuple[Tensor, Tensor]:
        # All common neighbours of these edges are available to every grow
        # program on the same edge. Their indices are local to this batch.
        capacity = len(order) * options["WIDTH"]
        members = ends.new_empty((capacity, 4))
        count = ends.new_zeros(1, dtype=torch.int64)
        partner = ends.new_full((len(order),), -1) if witnesses else None
        kernels.bases[(len(order),)](
            order, rows, *args, members, count, capacity,
            PROBE=False, SPACE=d == 3, PARTNER=partner, enable_fp_fusion=False, **options)
        if witnesses:
            kernels.filter_bases[(len(order),)](
                order, rows, partner, *lists, faces, root, start, span, members, E, WIDTH=64,
                LOOKUP=options["LOOKUP"], WITNESSES=witnesses, num_warps=1,
                enable_fp_fusion=False)
        del partner
        members = members[:int(count)]
        at = (members[:, 0] >= 0).nonzero()[:, 0]
        if offset + len(at) >= 1 << 31:
            raise MemoryError("Too many triangle bases for exact Čech H2")
        tree = ends.new_empty((len(at), 3))
        if not len(at):
            return tree, tree
        bases = members[at]
        bases[:, 3] = span[bases[:, 0], 1].clamp_max(1024)
        launches = list(graph.by_width(bases))
        del bases

        def grow(*out):
            for indices, config in launches:
                kernels.grow[(len(indices),)](
                    indices, at, members, span, start, tree, root, ends, points, d,
                    *lists, E, *out, FILTERED=witnesses > 0, enable_fp_fusion=False, **config)

        reserve = max(1 << 16, len(tree))
        tetra = emit(grow, 3, ends.device, reserve)
        if offset:
            # grow stores a local position for each nonempty edge. A zero
            # count makes the position immaterial to the subsequent flow.
            start[rows[order, 0], 0] += offset
        # emit returns a view. Avoid retaining its unused tail for other batches.
        if len(tetra) < reserve:
            tetra = tetra.clone()
        return tree, tetra

    trees, cells = [], []
    offset = 0
    for indices, options in graph.by_width(rows):
        for part in indices.split(max(1, _MEMBERS // options["WIDTH"])):
            tree, tetra = collect(part, options, offset)
            trees.append(tree)
            cells.append(tetra)
            offset += len(tree)
            del tree, tetra
    if sum(map(len, cells)) >= 1 << 31:
        raise MemoryError("Too many tetrahedra for exact Čech H2")
    tree = torch.cat(trees) if trees else ends.new_empty((0, 3))
    del trees
    tetra = torch.cat(cells) if cells else ends.new_empty((0, 3))
    del cells, rows, collect, args, span

    whole = tetra[:, 2] < 0
    if whole.any():
        # All common neighbours of the corners. Tetrahedra that are not needed change nothing.
        e, x, _ = tetra[whole].T
        p, q = ends[e].T
        size = graph.ptr[p + 1] - graph.ptr[p]
        row = torch.repeat_interleave(size)
        lane = torch.arange(len(row), device=row.device) - (size.cumsum(0) - size)[row]
        y = graph.vertex[graph.ptr[p][row] + lane]
        joined = torch.stack([graph.ranks(v[row], y) for v in (p, q, x)]).amin(0) >= 0
        more = torch.stack((e[row], x[row], y), 1)[joined]
        tetra = torch.cat((tetra[~whole], more))
    at = (tree[:, 2] < 0).nonzero()[:, 0]
    first = h1.Search(faces, *number(graph, ends, tree, at, ball_values))

    values = graph.length.new_empty(len(tetra))
    if len(tetra):
        face = torch.empty_like(values)
        kernels.values[(triton.cdiv(len(tetra), 128),)](
            tetra, ends, graph.length, *graph.lookup(), values, face, len(tetra), WIDTH=128,
            LOOKUP=len(graph.table) > 0, enable_fp_fusion=False)
        # Integers decide near the cutoff, and near the middle between two float32 radii.
        low, high = values * (1 - 1e-12), values * (1 + 1e-12)
        unsure = (low < limit) & (limit <= high) | (radius(low) < radius(high))
        near = (unsure & (face < limit)).nonzero()[:, 0]
        for part in near.split(1 << 12) if len(near) else ():
            corners = torch.cat((ends[tetra[part, 0]], tetra[part, 1:]), 1)
            exact = values.new_tensor([_exact(x) for x in graph.points[corners].tolist()])
            values[part] = torch.maximum(face[part], exact)
    keep = (values < limit).nonzero()[:, 0]
    if len(keep) >= 1 << 31:
        raise MemoryError("Too many tetrahedra for exact Čech H2")
    # Tie order by edge and the other two points, independent of atomic additions.
    keep = keep[(tetra[keep, 1].long() << 32 | tetra[keep, 2]).argsort()]
    keep = keep[tetra[keep, 0].argsort(stable=True)]
    value, order = values[keep].sort(stable=True)
    return Search(first, root, start, tree, tetra[keep[order]], value)
