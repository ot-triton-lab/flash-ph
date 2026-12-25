"""Sparse F2 column reduction with a bit-tree working column.

The working column is a bit set under a 64-ary tree of occupancy words.
Adding a column flips one bit per entry and usually touches one or two words.
Finding the pivot reads one word per level, so long columns are never
merged or copied while they are being reduced.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _first_bit(word):
    pos = 0
    for shift in (32, 16, 8, 4, 2, 1):
        if not word & ((np.uint64(1) << np.uint64(shift)) - np.uint64(1)):
            word >>= np.uint64(shift)
            pos += shift
    return pos


@njit(cache=True)
def _flip(tree, base, levels, i):
    for level in range(levels):
        w = base[level] + (i >> 6)
        old = tree[w]
        new = old ^ (np.uint64(1) << np.uint64(i & 63))
        tree[w] = new
        if old != 0 and new != 0:
            return
        i >>= 6


@njit(cache=True)
def _first(tree, base, levels):
    if tree[base[levels - 1]] == 0:
        return -1
    i = 0
    for level in range(levels - 1, -1, -1):
        i = (i << 6) | _first_bit(tree[base[level] + i])
    return i


@njit(cache=True)
def reduce_columns(columns, offsets, rows, owner, max_work, max_pool):
    """Reduce ``columns`` in order, with the smallest row as pivot.

    Column c has entries ``rows[offsets[c]:offsets[c + 1]]``. ``owner[r]``
    names an unreduced column whose pivot is already row r, or is -1. It is
    updated in place.

    Returns the pivot row per reduced column (-1 if it vanished) and a status:
    0 when complete, 1 after ``max_work`` added entries, 2 if the reduced
    columns need more than ``max_pool`` stored entries. After status 1 or 2 the
    remaining columns are unreduced and also read -1.
    """
    sizes = []
    size = len(owner)
    while True:
        size = max(1, (size + 63) >> 6)
        sizes.append(size)
        if size == 1:
            break
    levels = len(sizes)
    base = np.zeros(levels + 1, np.int64)
    for level in range(levels):
        base[level + 1] = base[level] + sizes[level]
    tree = np.zeros(base[levels], np.uint64)

    pivots = np.full(len(columns), -1, np.int64)
    pool = np.empty(min(max_pool, 1 << 16), np.int32)
    ptr = np.zeros(len(columns) + 1, np.int64)
    top = 0
    work = 0
    for c in range(len(columns)):
        for k in range(offsets[columns[c]], offsets[columns[c] + 1]):
            _flip(tree, base, levels, np.int64(rows[k]))
        while True:
            pivot = _first(tree, base, levels)
            if pivot < 0 or owner[pivot] == -1:
                break
            other = owner[pivot]
            if other >= 0:
                begin, end = np.int64(offsets[other]), np.int64(offsets[other + 1])
                for k in range(begin, end):
                    _flip(tree, base, levels, np.int64(rows[k]))
            else:
                # Reduced columns are stored in the pool and encoded as -2 - c.
                begin, end = ptr[-2 - other], ptr[-1 - other]
                for k in range(begin, end):
                    _flip(tree, base, levels, np.int64(pool[k]))
            work += end - begin
            if work > max_work:
                return pivots, 1
        row = pivot
        while row >= 0:
            if top == len(pool):
                if top >= max_pool:
                    return pivots, 2
                grown = np.empty(min(max_pool, 2 * top), np.int32)
                grown[:top] = pool
                pool = grown
            pool[top] = row
            top += 1
            _flip(tree, base, levels, row)
            row = _first(tree, base, levels)
        ptr[c + 1] = top
        if pivot >= 0:
            owner[pivot] = -2 - c
            pivots[c] = pivot
    return pivots, 0
