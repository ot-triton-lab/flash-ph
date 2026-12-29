"""Tetrahedra of a Rips filtration for ``h2.py``, from the links of edges.

An edge pq brings pq joined to its link, the common neighbours by earlier edges. Grow a
forest of the link: start with a point near the middle and all its neighbours, then add
one point at a time. The new point x has some earlier points as neighbours. They form one
or more components. Its parent is a point of the first one. A further component with a
point y gives the chord xy, which closes a cycle in the link, and without any the point
starts a new tree.

- Triangle pqx is paired with the tetrahedron on the parent of x. The first triangle of
  the forest is paired with pq itself, and each further tree has a triangle without parent.
- Any cycle in the link is a sum of cycles of chords and boundaries of triangles in the
  link. So only the tetrahedra pqxy on chords are needed.

Koyama, Mémoli, Robins and Turner keep one coface per component of a lune
(arXiv:2307.16333, Theorems 4.1 and A.5). Following matched faces to compute
boundaries is based on the distilled filtration of Koyama, Robins and Turner
(arXiv:2412.07805, Section 3).
"""
from __future__ import annotations

import torch
from torch import Tensor
import triton

from flash_ph import h1, rips_stream
from flash_ph.graph import Graph
from flash_ph.h2 import Search, number
from flash_ph.kernels import rips_h2 as kernels
from flash_ph.late import emit
from flash_ph.rips_bits import bit_rows, rank_matrix

# Fewest edges times the degree by which a graph is too dense for lists.
_BIT_WORK = 1 << 24
# With that many edges, one of so many is searched first to size the output.
_MANY, _SAMPLE = 1 << 20, 64


def search(graph: Graph, ends: Tensor, limit: float, size: int) -> Search:
    """Forests of all links, with one row per point that the first one does not see."""
    if isinstance(graph, rips_stream.CompactGraph):
        return rips_stream.search(graph, ends, size)
    E = len(graph.length)
    faces = ends.new_empty((size, 2))
    root = ends.new_empty(E)
    start = ends.new_zeros((E, 2))
    ranks = rank_matrix(graph, ends, 1 / 8, _BIT_WORK)
    saved = None
    if ranks is None:
        rows = graph.rows((graph.order < E).nonzero()[:, 0])
        launches = list(graph.by_width(rows))

        def launch(*out):
            for order, options in launches:
                kernels.link_forest[(len(order),)](
                    order, rows, graph.near, graph.near_rank, graph.length, *graph.lookup(),
                    faces, root, start, *out, **options)
    else:
        words = (graph.n + 31) // 32
        lanes = max(32, triton.next_power_of_2(words))

        def run(edges, index, bits, *out, step=1):
            if step > 1:
                edges, index = edges[::step].contiguous(), index[::step].contiguous()
            kernels.dense_forest[(len(edges),)](
                edges, ends, index, bits, ranks, graph.ptr, graph.near,
                faces, root, start, *out, graph.n, words,
                WORDS=lanes, num_warps=max(1, lanes // 256))

        def launch(*out, step=1):
            nonlocal saved
            left = E
            # Each link uses edge ranks and its own matrices. Search the final
            # sample batch first, then rebuild only the preceding batches.
            if saved is not None:
                run(*saved, *out)
                left -= len(saved[0])
                if not left:
                    return  # The same single batch also suffices for retries.
                saved = None
            for edges, index, bits in bit_rows(graph):
                left -= len(edges)
                if step > 1 and not left:
                    saved = edges, index, bits
                run(edges, index, bits, *out, step=step)
                del edges, index, bits
                if not left:
                    break

    room = E + E // 8 if ranks is None else 3 * E
    if ranks is not None and E > _MANY:
        count = torch.zeros(1, dtype=torch.int64, device=ends.device)
        launch(ends.new_empty((1, 3)), count, 0, step=_SAMPLE)
        room = int(1.1 * _SAMPLE * int(count))
    tree = emit(launch, 3, ends.device, max(1 << 16, room))
    # Release both buffers captured by the launch closures before sorting.
    saved = ranks = None
    if len(tree) >= 1 << 31:
        raise MemoryError("Too many link edges for exact H2")
    edge, x, parent = tree.T
    chords = tree[edge < 0]
    chords[:, 0].bitwise_not_()
    chords = chords[chords[:, 0].argsort()]
    # The first point of a further tree is its own parent.
    at = ((edge >= 0) & (x == parent)).nonzero()[:, 0]
    first = h1.Search(faces, *number(graph, ends, tree, at, lambda longest, *_: longest))
    return Search(first, root, start, tree, chords, graph.length[chords[:, 0]])
