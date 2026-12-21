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


def _reduce_batch(entries, first, past, boundary):
    """Triangular additions preserve all prefix spans, even in parallel.

    Every addition strictly decreases the target's low. An apparent pivot
    is saved implicitly because its raw boundary has that low, and it is
    the earliest column containing that row. Earlier batches contribute
    only their reduced, non-apparent pivot columns, indexed by low.
    """
    n = len(first)
    while entries.numel():
        ids, low = _pivots(entries, n)
        implicit = first[low] >= 0
        known = implicit
        if past.numel():
            previous = (torch.searchsorted(past, (low + 1) * n)
                        != torch.searchsorted(past, low * n))
            known = implicit | previous
        source, target = _owners(ids[~known], low[~known])
        parts = [entries]
        if source.numel():
            parts.append(_columns(entries, source, target, n))
        fixed_ids = ids[implicit]
        if fixed_ids.numel():
            rows = low[implicit]
            faces = boundary((rows << 32) | first[rows].long())
            parts.append((fixed_ids[:, None] * n + faces).flatten())
        previous = known & ~implicit
        prior_ids = ids[previous]
        if prior_ids.numel():
            parts.append(_columns(past, low[previous], prior_ids, n))
        if len(parts) == 1:
            return entries, ids, low
        entries = _xor(parts)
    return entries, entries, entries


def reduce_pairs(first: Tensor, unresolved: Tensor, batches, boundary):
    """Return ordered deaths only for non-apparent births, -1 if essential."""
    n = len(first)
    result = torch.full_like(unresolved, -1)
    remaining = len(unresolved)
    if not remaining:
        return result
    past = result.new_empty(0)
    for batch in batches:
        if not batch.numel():
            continue
        columns = torch.arange(len(batch), device=batch.device)
        entries = (columns[:, None] * n + boundary(batch)).flatten().sort().values
        entries, ids, low = _reduce_batch(entries, first, past, boundary)
        if not ids.numel():
            continue
        result[torch.searchsorted(unresolved, low)] = batch[ids]
        remaining -= len(ids)
        if not remaining:
            break
        by_low = torch.empty_like(batch)
        by_low[ids] = low
        new = by_low[entries // n] * n + entries % n
        past = torch.cat((past, new)).sort().values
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
