"""Parallel sparse F2 column operations for simplex queries on CUDA.

Each support entry is a sorted int64 (column * n_rows + row). No padding
to a maximum column length, dense boundary, or fixed reduction pool.
"""
from __future__ import annotations

import torch
from torch import Tensor


def _columns(support, source, target, n):
    """Copy selected sparse columns, allowing repeated source indices."""
    start = torch.searchsorted(support, source * n)
    size = torch.searchsorted(support, (source + 1) * n) - start
    return _copy(support, start, size, target, n)


def _copy(support, start, size, target, n):
    index = torch.repeat_interleave(
        torch.arange(len(size), device=size.device), size,
    )
    offset = start + size - size.cumsum(0)
    entries = support[offset[index] + torch.arange(len(index), device=size.device)]
    return target[index] * n + entries % n


def _xor(parts):
    # Each target gets at most one addition. Cancel both copies of a duplicate.
    entries = torch.cat(parts).sort().values
    duplicates = entries[1:] == entries[:-1]
    keep = torch.ones_like(entries, dtype=torch.bool)
    keep[1:] &= ~duplicates
    keep[:-1] &= ~duplicates
    return entries[keep]


def _owners(ids, low):
    """Choose the earliest active column with each low."""
    rows, inverse = torch.unique(low, return_inverse=True)
    first = torch.full_like(rows, torch.iinfo(torch.long).max)
    first.scatter_reduce_(0, inverse, ids, reduce="amin")
    source = first[inverse]
    adding = ids != source
    return source[adding], ids[adding]


def _pivots(entries, n):
    last = torch.ones_like(entries, dtype=torch.bool)
    group = entries // n
    last[:-1] = group[:-1] != group[1:]
    return group[last], entries[last] % n


class _Pivots:
    """Sparse lookup of prior columns by low, independent of the row key range.

    A streamed triangle key can use 46 bits. Multiplying two row keys to
    index past columns would overflow int64. Sort just the pivot directory
    and leave the variable-length supports in insertion order.
    """

    def __init__(self):
        self.keys = None

    def append(self, entries, ids, low, n):
        starts = torch.searchsorted(entries, ids * n)
        sizes = torch.diff(starts, append=torch.full_like(starts[:1], len(entries)))
        if self.keys is not None:
            starts = torch.cat((self.starts, starts + len(self.entries)))
            sizes = torch.cat((self.sizes, sizes))
            low = torch.cat((self.keys, low))
            entries = torch.cat((self.entries, entries))
        self.keys, order = low.sort()
        self.starts, self.sizes = starts[order], sizes[order]
        self.entries = entries


def _reduce_batch(entries, n, apparent, past, boundary):
    """Triangular additions preserve all prefix spans, even in parallel.

    Every addition strictly decreases the target's low. An apparent pivot
    is saved implicitly because its raw boundary has that low, and it is
    the earliest column containing that row. Earlier batches contribute
    only their reduced, non-apparent pivot columns, indexed by low.
    """
    while entries.numel():
        ids, low = _pivots(entries, n)
        partner = apparent(ids, low)
        implicit = partner >= 0
        known = implicit
        if past.keys is not None:
            slot = torch.searchsorted(past.keys, low).clamp_max_(len(past.keys) - 1)
            previous = past.keys[slot] == low
            known = implicit | previous
        source, target = _owners(ids[~known], low[~known])
        parts = [entries]
        if source.numel():
            parts.append(_columns(entries, source, target, n))
        fixed_ids = ids[implicit]
        if fixed_ids.numel():
            faces = boundary(partner[implicit])
            parts.append((fixed_ids[:, None] * n + faces).flatten())
        if past.keys is not None:
            prior_ids = ids[previous]
            if prior_ids.numel():
                selected = slot[previous]
                parts.append(_copy(past.entries, past.starts[selected],
                                   past.sizes[selected], prior_ids, n))
        if len(parts) == 1:
            return entries, ids, low
        entries = _xor(parts)
    return entries, entries, entries


def reduced_batches(n, make_lookup, batches, boundary):
    """Yield pivot rows and death keys. Only index a batch if another follows."""
    past = _Pivots()
    saved = None
    for batch in batches:
        if not batch.numel():
            continue
        if saved is not None:
            past.append(*saved, n)
            saved = None
        columns = torch.arange(len(batch), device=batch.device)
        entries = (columns[:, None] * n + boundary(batch)).flatten().sort().values
        entries, ids, low = _reduce_batch(entries, n, make_lookup(batch), past, boundary)
        if ids.numel():
            yield low, batch[ids]
            saved = entries, ids, low


def reduce_pairs(first: Tensor, unresolved: Tensor, batches, boundary):
    """Return ordered deaths only for non-apparent births, -1 if essential."""
    result = torch.full_like(unresolved, -1)
    remaining = len(unresolved)
    if not remaining:
        return result

    def apparent(_ids, low):
        # A missing witness sign-extends to -1.
        return (low << 32) | first[low].long()

    for low, deaths in reduced_batches(len(first), lambda _: apparent, batches, boundary):
        result[torch.searchsorted(unresolved, low)] = deaths
        remaining -= len(low)
        if not remaining:
            break
    return result


def reduce_with_basis(boundary, n, max_nnz):
    """Reduce all columns in parallel, applying the same additions to V."""
    reduced = boundary
    basis = torch.arange(n, device=boundary.device) * (n + 1)
    while reduced.numel():
        ids, low = _pivots(reduced, n)
        source, target = _owners(ids, low)
        if not target.numel():
            break
        reduced = _xor([reduced, _columns(reduced, source, target, n)])
        basis = _xor([basis, _columns(basis, source, target, n)])
    if len(boundary) + len(reduced) + len(basis) > max_nnz:
        raise MemoryError("Combined D, R, V storage exceeds max_nnz")
    return reduced, basis
