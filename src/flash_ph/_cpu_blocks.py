"""Split large CPU Rips graphs into vertex-biconnected blocks.

Every simple cycle belongs to one block, as does every simplex of dimension
two or higher. This remains true at each earlier filtration value, using the
same final blocks. Thus the H1 and H2 persistence modules split as direct sums.
H0 still needs the forest of the original graph.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _blocks(row, col, n):
    """Tarjan's edge stack, iteratively. Return -1 on bridges."""
    # Each edge has two entries in the adjacency lists. Consume the lists
    # from the front so that returning to a vertex needs no extra cursor.
    head = np.full(n, -1, dtype=np.int32)
    link = np.empty(2 * len(row), dtype=np.int32)
    for e in range(len(row)):
        u, v = row[e], col[e]
        link[2 * e], link[2 * e + 1] = head[u], head[v]
        head[u], head[v] = 2 * e, 2 * e + 1

    first = np.full(n, -1, dtype=np.int32)
    low = np.empty(n, dtype=np.int32)
    parent = np.full(n, -1, dtype=np.int32)
    stack = np.empty(len(row), dtype=np.int32)
    block = np.full(len(row), -1, dtype=np.int32)
    clock, top, label = 0, 0, 0
    for root in range(n):
        if first[root] >= 0:
            continue
        u = root
        first[u] = low[u] = clock
        clock += 1
        while True:
            arc = head[u]
            if arc >= 0:
                head[u] = link[arc]
                e = arc // 2
                v = col[e] if arc % 2 == 0 else row[e]
                if e == parent[u] or first[v] > first[u]:
                    continue
                stack[top] = e
                top += 1
                if first[v] < 0:
                    parent[v] = e
                    first[v] = low[v] = clock
                    clock += 1
                    u = v
                else:
                    low[u] = min(low[u], first[v])
                continue

            e = parent[u]
            if e < 0:
                break
            p = col[e] if row[e] == u else row[e]
            low[p] = min(low[p], low[u])
            if low[u] >= first[p]:
                # The entire suffix through the edge to u is one block.
                if stack[top - 1] == e:
                    top -= 1  # A single edge is a bridge.
                else:
                    while True:
                        top -= 1
                        block[stack[top]] = label
                        if stack[top] == e:
                            break
                    label += 1
            u = p
    return block


def batches(row, col, values, n, limit):
    """Yield disjoint unions of whole blocks with private articulation vertices."""
    labels = _blocks(row, col, n)
    active = np.flatnonzero(labels >= 0)
    if not len(active):
        return
    order = active[labels[active].argsort(kind="stable")]
    # Distinguish the copies of each articulation point by its block.
    offset = labels[order].astype(np.int64) * n
    keys = np.stack((row[order], col[order])) + offset
    nodes, inverse = np.unique(keys, return_inverse=True)
    i, j = inverse.reshape(keys.shape)
    del keys, offset, active, inverse
    # Nodes and edges are both grouped by block. Cut only at block boundaries.
    block = nodes // n
    ends = np.bincount(labels[order]).cumsum()
    del nodes, labels
    start = begin = 0
    while start < len(block):
        stop = min(start + limit, len(block))
        if stop < len(block) and block[stop] == block[stop - 1]:
            stop = int(np.searchsorted(block, block[stop]))
            if stop == start:
                stop = int(np.searchsorted(block, block[start], side="right"))
        end = int(ends[block[stop - 1]])
        yield i[begin:end] - start, j[begin:end] - start, values[order[begin:end]], stop - start
        start, begin = stop, end


@njit(cache=True)
def _has_triangle(row, col, n):
    """Orient by (degree, vertex ID) and check the two forward edges of each wedge."""
    degree = np.zeros(n, dtype=np.int32)
    for e in range(len(row)):
        degree[row[e]] += 1
        degree[col[e]] += 1
    head = np.full(n, -1, dtype=np.int32)
    link = np.empty(len(row), dtype=np.int32)
    dest = np.empty(len(row), dtype=np.int32)
    for e in range(len(row)):
        a, b = row[e], col[e]
        if degree[a] > degree[b] or (degree[a] == degree[b] and a > b):
            a, b = b, a
        link[e], dest[e] = head[a], b
        head[a] = e
    # In each triangle the minimum vertex has both others as out-neighbours.
    mark = np.full(n, -1, dtype=np.int32)
    for u in range(n):
        i = head[u]
        while i >= 0:
            mark[dest[i]] = u
            i = link[i]
        i = head[u]
        while i >= 0:
            j = head[dest[i]]
            while j >= 0:
                if mark[dest[j]] == u:
                    return True
                j = link[j]
            i = link[i]
    return False
