"""Pairing of births with the simplices that end them, for Rips and Čech filtrations.

The names are those for H1, with edges as births and triangles that end their classes. For
H2, births are triangles, and tetrahedra or chords take the place of triangles.

Triangles are added in filtration order. Each one ends the youngest class that is left
in its boundary. The graphics card first removes pairs that are visible in short rows
and columns (``kernels/pairing.py``). The CPU reduces what is left. There, births are
numbered from 1, and a birth whose class has ended is a sum of older ones.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import leading_zeros
import torch
from torch import Tensor
import triton

from flash_ph.kernels import pairing as kernels

# The lower half of a key ``triangle << 32 | edge``.
LOW = (1 << 32) - 1
_INT32_MAX = (1 << 31) - 1
_BLOCK = 256


def cancel_pairs(entries: Tensor) -> Tensor:
    """Sorted entries that occur an odd number of times."""
    entries = entries.sort().values
    start = torch.ones_like(entries, dtype=torch.bool)
    torch.ne(entries[1:], entries[:-1], out=start[1:])
    start = start.nonzero()[:, 0]
    count = torch.diff(start, append=start.new_full((1,), len(entries)))
    return entries[start[count % 2 == 1]]


@njit(cache=True)
def _packed(keys, n):
    """Reduce with a full table of reduced rows as bits, for few births."""
    pivots = np.full(n, -1, np.int64)
    width = (n >> 6) + 1
    basis = np.empty((n + 1, width), np.uint64)
    bits = np.zeros(width, np.uint64)
    i, left = 0, n
    while i < len(keys) and left:
        t = keys[i] >> 32
        w = 0
        while i < len(keys) and keys[i] >> 32 == t:
            x = keys[i] & LOW
            i += 1
            w = max(w, x >> 6)
            bits[x >> 6] ^= np.uint64(1) << np.uint64(x & 63)
        while w >= 0:
            word = bits[w]
            if not word:
                w -= 1
                continue
            p = (w << 6) + 63 - np.int64(leading_zeros(word))
            if pivots[p - 1] < 0:
                pivots[p - 1] = t
                left -= 1
                for j in range(w + 1):
                    basis[p, j] = bits[j]
                    bits[j] = 0
                break
            for j in range(w + 1):
                bits[j] ^= basis[p, j]
    return pivots


@njit(cache=True)
def _words(keys, n):
    """Reduce rows of bits that are stored from their first to their last word."""
    bits = np.zeros((n >> 6) + 1, np.uint64)
    pivots = np.full(n, -1, np.int64)
    owner = np.zeros(n + 1, np.int64)
    # A dense row ends at the pivot word. A sparse one has pairs (index, word).
    basis = [np.empty(0, np.uint64)]
    i = 0
    while i < len(keys):
        t = keys[i] >> 32
        hi, lo = 0, len(bits)
        while i < len(keys) and keys[i] >> 32 == t:
            v = keys[i] & LOW
            i += 1
            w = v >> 6
            bits[w] ^= np.uint64(1) << np.uint64(v & 63)
            hi, lo = max(hi, w), min(lo, w)
        while hi >= lo:
            word = bits[hi]
            if not word:
                hi -= 1
                continue
            p = (hi << 6) + 63 - np.int64(leading_zeros(word))
            tag = owner[p]
            if tag > 0:
                row = basis[tag]
                first = hi + 1 - len(row)
                lo = min(lo, first)
                for j in range(len(row)):
                    bits[first + j] ^= row[j]
            elif tag < 0:
                row = basis[-tag]
                lo = min(lo, np.int64(row[0]))
                for j in range(0, len(row), 2):
                    bits[np.int64(row[j])] ^= row[j + 1]
            else:
                pivots[p - 1] = t
                width = hi + 1 - lo
                count = np.count_nonzero(bits[lo:hi + 1])
                if 2 * count >= width:
                    owner[p] = len(basis)
                    basis.append(bits[lo:hi + 1].copy())
                else:
                    owner[p] = -len(basis)
                    row = np.empty(2 * count, np.uint64)
                    j = 0
                    for w in range(lo, hi + 1):
                        if bits[w]:
                            row[j], row[j + 1] = w, bits[w]
                            j += 2
                    basis.append(row)
                bits[lo:hi + 1] = 0
                break
    return pivots


@njit(cache=True, inline="always")
def _cancel(terms, start, end, index):
    """Cancel equal terms in place. ``index`` is -1 before and after."""
    if end <= start + 1:
        return end
    stop = start
    for k in range(start, end):
        x = terms[k]
        j = index[x]
        if j < 0:
            index[x] = stop
            terms[stop] = x
            stop += 1
        else:
            stop -= 1
            y = terms[stop]
            terms[j] = y
            index[y] = j
            index[x] = -1
    for j in range(start, stop):
        index[terms[j]] = -1
    return stop


@njit(cache=True)
def _sparse(keys, n, limited=False):
    """Express ended births by older ones only when a triangle needs them.

    Each simplified sum is stored again, like the paths of a union-find. Returns None
    on exhausting storage or the optional budget for following links and saved sums.
    No partial answer escapes and the caller can retry on the original keys.
    Everything is in one function because Numba passes arrays to helpers slowly.
    """
    # parent[x] is 0 for the empty sum, x for an active birth, or another positive
    # birth for a singleton. A negative link points to a length and terms in pool.
    parent = np.arange(n + 1, dtype=np.int32)
    pivots = np.full(n, -1, np.int64)
    # In a trial, allow one int32 per eight keys, clamped to 32 KiB–32 MiB.
    room = min(1 << 23, len(keys) // 8) if limited else 3 * len(keys)
    pool = np.empty(min(_INT32_MAX, max(8192, room)), np.int32)
    charged, left = 0, n
    used = 1
    stack = np.empty((512, 4), np.int64)
    terms = np.empty(8192, np.int32)
    index = np.full(n + 1, -1, np.int32)

    i = 0
    while i < len(keys):
        t = keys[i] >> 32
        k = i
        while i < len(keys) and keys[i] >> 32 == t:
            i += 1

        # The trial cannot spend the whole budget on the first few columns.
        allowance = min(len(pool), 8192 + i)

        # Discard trailing zeros and equal pairs. An active largest term already
        # gives the pivot. Save its tail as is and simplify it only if needed.
        end = i
        while end > k:
            x = keys[end - 1] & LOW
            if parent[x] == 0:
                end -= 1
            elif end >= k + 2 and keys[end - 1] == keys[end - 2]:
                end -= 2
            else:
                break
        if end == k:
            continue
        if parent[x] == x:
            pivots[x - 1] = t
            left -= 1
            if not left:
                return pivots
            if end == k + 1:
                parent[x] = 0
            elif end == k + 2:
                parent[x] = keys[k] & LOW
            else:
                if used + end - k > len(pool):
                    return None
                parent[x] = -used
                pool[used] = end - k - 1
                for h in range(end - k - 1):
                    pool[used + 1 + h] = keys[k + h] & LOW
                used += end - k
            continue

        # Evaluate the row depth first. The root reads keys, inner frames read pool.
        # Each frame accumulates its answer in terms[start:stop].
        depth = start = stop = 0
        while True:
            while k < end:
                v = keys[k] & LOW if depth == 0 else np.int64(pool[k])
                k += 1
                link = parent[v]
                if link == 0:
                    continue
                if link > 0:
                    if link != v:
                        # Compress a chain of singleton substitutions.
                        x = link
                        while parent[x] > 0 and parent[x] != x:
                            if limited:
                                charged += 1
                                if charged > allowance:
                                    return None
                            x = parent[x]
                        link = parent[x]
                        parent[v] = 0 if link == 0 else x
                        if link == 0:
                            continue
                        v = x
                    if link > 0:
                        terms[stop] = v
                        stop += 1
                        if stop == len(terms):
                            return None
                        continue

                # Bypass the stack if the cached terms are all active or zero.
                p = -np.int64(link)
                if limited:
                    # Charge the whole sum even if the fast path stops early.
                    charged += pool[p]
                    if charged > allowance:
                        return None
                if stop + pool[p] < len(terms):
                    saved = stop
                    for h in range(p + 1, p + 1 + pool[p]):
                        u = pool[h]
                        x = parent[u]
                        if x != u and x != 0:
                            break
                        terms[stop] = u
                        stop += x != 0
                    else:
                        if stop - saved <= 1:
                            parent[v] = 0 if stop == saved else terms[saved]
                        continue
                    stop = saved

                # Save the caller and descend into the expression for v.
                if depth == len(stack):
                    return None
                stack[depth, 0] = start
                stack[depth, 1] = k
                stack[depth, 2] = end
                stack[depth, 3] = v
                depth += 1
                k = p + 1
                end = k + pool[p]
                start = stop

            stop = _cancel(terms, start, stop, index)
            if depth == 0:
                if stop == 0:
                    break
                # Extract the largest surviving birth from the triangle.
                x = terms[0]
                at = 0
                for h in range(1, stop):
                    if terms[h] > x:
                        at, x = h, terms[h]
                pivots[x - 1] = t
                left -= 1
                if not left:
                    return pivots
                stop -= 1
                terms[at] = terms[stop]
            else:
                x = stack[depth - 1, 3]

            # Save the simplified expression, leaving the summands for the caller.
            size = stop - start
            if size <= 1:
                parent[x] = terms[start] if size else 0
            else:
                ptr = -np.int64(parent[x])
                if ptr <= 0 or size > pool[ptr]:
                    if used + size + 1 > len(pool):
                        return None
                    ptr = used
                    used += size + 1
                    parent[x] = -ptr
                pool[ptr] = size
                for h in range(size):
                    pool[ptr + 1 + h] = terms[start + h]
            if depth == 0:
                break
            depth -= 1
            start = stack[depth, 0]
            k = stack[depth, 1]
            end = stack[depth, 2]
    return pivots


def _reduce(keys, n, dense=False):
    """Triangle that ends the class of each birth, or -1, from sorted keys."""
    # A long projection can contain mostly terms that have already vanished.
    # Try sparse substitution before allocating a large bit matrix.
    if not dense or 8192 <= n < _INT32_MAX:
        result = _sparse(keys, n, dense)
        if result is not None:
            return result
    # A full table takes at most 32 MiB.
    return _packed(keys, n) if n <= 16_384 else _words(keys, n)


def _remove_pairs(births: Tensor, boundary: Tensor, E: int, T: int, passes: int):
    """Eliminate short rows and columns in turn.

    Returns the keys that are left, sorted, the pairs found, the births that are left if
    they got new numbers, and whether a chain was too long.
    """
    n, count, device = len(births), len(boundary), births.device
    number = torch.zeros(E, dtype=torch.int32, device=device)
    number[births] = torch.arange(1, n + 1, device=device, dtype=torch.int32)
    keys = torch.empty(count, dtype=torch.int64, device=device)
    pairs = torch.full((n,), -1, device=device, dtype=torch.int32)
    overflow = torch.zeros(1, device=device, dtype=torch.int32)
    stats = torch.empty((4, max(n, T)), device=device, dtype=torch.int32)
    remove = torch.empty_like(stats[0])
    link = torch.empty(max(n, T), device=device, dtype=torch.int64)

    def clear():
        stats[:2].fill_(_INT32_MAX)
        stats[2:].zero_()

    clear()
    kernels.number_keys[(triton.cdiv(count, _BLOCK),)](
        boundary, number, keys, *stats.unbind(), count, n, BLOCK=_BLOCK)
    for step in range(passes):
        columns, final = step % 2 == 1, step == passes - 1
        length = n if columns else T
        link.fill_(torch.iinfo(torch.int64).max)
        kernels.short_vectors[(triton.cdiv(length, _BLOCK),)](
            *stats.unbind(), remove, link, pairs, length, n, COLUMNS=columns, BLOCK=_BLOCK)
        if not final:
            clear()
        kernels.replace_entries[(triton.cdiv(count, _BLOCK),)](
            keys, remove, link, overflow, *stats.unbind(), count, n, COLUMNS=columns,
            FINAL=final, BLOCK=_BLOCK)
        if final or (step == 1 and count >= 500_000):
            keys = keys[keys >= 0]
            count = len(keys)
            if not count:
                break
    # Fewer births need less CPU cache and a smaller transfer back.
    left = None
    if n >= 80_000:
        left = (pairs < 0).nonzero()[:, 0]
        number = torch.empty(n + 1, dtype=torch.int32, device=device)
        number[left + 1] = torch.arange(1, len(left) + 1, dtype=torch.int32, device=device)
        keys = (keys & ~LOW) | number[keys & LOW]
    return keys.sort().values, pairs, left, bool(overflow)


def killing_triangles(births: Tensor, boundary: Tensor, E: int, T: int, *, compact=False) -> Tensor:
    """Triangle that ends the class of each birth, or -1.

    ``births`` are ascending edge ranks below E. ``boundary`` has a key
    ``triangle << 32 | edge`` for each edge of each of the T triangles, which are in
    filtration order. Edges other than births are paired in H0 and ignored.
    With compact=True, rows are already numbered from 0 to n-1 in birth order,
    with all other rows dropped and boundary keys in sorted order.
    """
    n, count, device = len(births), len(boundary), births.device
    if not n or not count:
        return torch.full((n,), -1, device=device, dtype=torch.long)
    span = max(n, T)
    dense = count > 32 * span
    # On large, already numbered projections, try eliminating short columns
    # even in dense matrices if there is room for the GPU work arrays.
    try_dense = False
    if compact and dense and births.is_cuda and n >= 80_000:
        from flash_ph.edges import free_bytes

        try_dense = count <= free_bytes(device) // 96
    if (births.is_cuda and (n > 8192 or count > 1 << 17) and count <= _INT32_MAX
            and (not dense or try_dense)
            and span <= min(_INT32_MAX, 8 * count) and E <= 256 * count):
        passes = 3 if count < 64_000 else 5 if count < 600_000 else 11
        keys, pairs, left, overflow = _remove_pairs(
            births.contiguous(), boundary.contiguous(), E, T, passes)
        if not overflow:
            rest = _reduce(keys.cpu().numpy(), n if left is None else len(left), dense=dense)
            rest = torch.from_numpy(rest).to(device)
            if left is None:
                return torch.maximum(rest, pairs)
            pairs = pairs.long()
            pairs[left] = rest
            return pairs
    if compact:
        # CPU reduction uses one-based rows. The column number cannot change.
        keys = boundary.cpu().numpy() + 1
        return torch.from_numpy(_reduce(keys, n, dense=dense)).to(device)
    edge = boundary & LOW
    at = torch.searchsorted(births, edge).clamp_max(n - 1)
    keys = (boundary - edge | at + 1)[births[at] == edge].sort().values.cpu().numpy()
    return torch.from_numpy(_reduce(keys, n, dense=len(keys) > 32 * span)).to(device)
