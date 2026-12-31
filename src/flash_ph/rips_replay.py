"""Exact CUDA Rips H2 with a bounded working set of link parents.

The scan retains a root and exception count per edge, additional roots (H1
relations) and chords (H2 relations). Only a column that reaches an exception
needs its link's parent table. Replay uses the same orientation, rank, width and
insertion order. See ALGORITHM.md for the space and filtration constraints.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
import triton

from flash_ph import edges, h1, h2, rips_stream
from flash_ph._h1_pairs import cancel_pairs
from flash_ph.graph import table_size
from flash_ph.kernels import rips_h2, rips_replay as kernels
from flash_ph.late import Late, TooMany, emit
from flash_ph.rips_stream import CompactGraph

_BATCH = 1 << 20
_RECORDS = 1 << 23
_COLUMNS = 1 << 14
_LAYER = 1 << 22
_SLOTS = 1 << 24
_VERTEX_MASK = (1 << 17) - 1
_EDGE_MASK = (1 << 29) - 1
_MISSING = -(1 << 31)


def _check_layout(n: int, count: int, degree: int) -> None:
    # Zero denotes an empty link, so the largest root is one less than the mask.
    if n > _VERTEX_MASK:
        raise ValueError("Rips H2 replay requires fewer than 131072 distinct points")
    if count > _EDGE_MASK:
        raise MemoryError("Rips H2 replay needs fewer than 2^29 edges")
    if degree >= 1 << 15:
        raise MemoryError("Rips H2 replay needs graph degree below 32768")


def _cone_budget(g: CompactGraph) -> bool:
    """Keep this scan-only acceleration out of small and tight solves."""
    if len(g.length) <= _BATCH:
        return False
    free, _ = torch.cuda.mem_get_info(g.order.device)
    return g.near.nbytes <= free // 4


def _cone_index(g: CompactGraph):
    """Two anchors at the start of each incident list. One word per directed pair."""
    from flash_ph.kernels import cones
    unit = max(1, triton.cdiv(len(g.length), (1 << 15) - 1))
    codes = torch.empty_like(g.near, dtype=torch.int32)
    if len(codes):
        cones.make_codes[(g.n,)](
            g.ptr, g.near, g.table, g.sides, g.rank, triton.cdiv(g.n, 32), codes, unit,
            K=2, BITS=15, BLOCK=256, num_warps=4)
    return codes, unit


def _residual_rows(g, rows, words, index):
    from flash_ph.kernels import cones
    if not len(rows):
        return rows
    codes, unit = index
    keep = g.order.new_empty(len(rows), dtype=torch.bool)
    cones.screen[(len(rows),)](
        rows, g.near, g.table, g.sides, g.ptr, g.rank, triton.cdiv(g.n, 32),
        codes, unit, g.near_rank, words, keep, K=2, BITS=15, BLOCK=256, num_warps=4)
    return rows[keep]


def _scan(g: CompactGraph) -> tuple[Tensor, Tensor]:
    result = None
    if _cone_budget(g):
        try:
            result = _scan_ranges(g, _cone_index(g))
        except torch.cuda.OutOfMemoryError:
            # The graph is still intact. Leave the failed frame before retrying.
            pass
    words, parts = _scan_ranges(g, None) if result is None else result
    g.order = g.near_rank = words.new_empty(0)
    return words, torch.cat(parts) if parts else words.new_empty((0, 3))


def _scan_ranges(g: CompactGraph, index) -> tuple[Tensor, list[Tensor]]:
    """Save rank-indexed decision words and the unpaired roots and chords."""
    words = g.order.new_empty(len(g.length))
    parts = []
    begin, batch = 0, _BATCH
    while begin < len(g.order):
        end = min(len(g.order), begin + batch)
        ranks = g.order[begin:end]
        rows = g.rows((ranks < len(words)).nonzero()[:, 0] + begin)
        if index is not None:
            rows = _residual_rows(g, rows, words, index)
            if not len(rows):
                begin = end
                batch = min(2 * batch, _BATCH)
                continue
        launches = list(g.by_width(rows))

        def launch(*out):
            for order, options in launches:
                # The centre mask lives through the search. Avoid increasing
                # register pressure on rows with more than four lanes per thread.
                certify = (1 < rips_stream._ROOT_TRIALS <= 8 and
                           options["WIDTH"] <= 128 * options["num_warps"])
                rips_h2.link_forest[(len(order),)](
                    order, rows, g.near, g.near_rank, g.length, *g.lookup(),
                    None, words, None, *out, TRIALS=rips_stream._ROOT_TRIALS,
                    CERTIFY=certify, **options)

        try:
            capacity = min(_RECORDS, max(1 << 14, len(rows) // 32))
            records = emit(launch, 3, words.device, capacity, most=_RECORDS)
        except TooMany:
            if end - begin == 1:
                raise MemoryError("One Rips link exceeds the replay output budget") from None
            batch = (end - begin) // 2
            continue
        if len(records):
            parts.append(records.clone())
        del records, rows, launches
        begin = end
        batch = min(2 * batch, _BATCH)
    return words, parts


def _witnesses(g: CompactGraph, words: Tensor) -> Tensor:
    """Read the first roots in batches, keeping the packed decisions intact for H2."""
    count = len(words)
    faces = words.new_empty((count + 1, 2))
    for start in range(0, count, _BATCH):
        # choice also has entries for candidates outside the strict cutoff.
        section = slice(start, min(start + _BATCH, count))
        p, q = g.endpoints[section].T
        center = (words[section] & _VERTEX_MASK) - 1
        on = center >= 0
        v = center.clamp_min(0)
        a, b = g.ranks(p.contiguous(), v), g.ranks(q.contiguous(), v)
        rank = torch.arange(start, start + len(p), device=v.device, dtype=torch.int32)
        if (on & ((a < 0) | (b < 0) | (a >= rank) | (b >= rank))).any():
            raise RuntimeError("Invalid replay witness")
        swap = (g.choice[section].int() & 1) != 0
        faces[section, 0] = torch.where(on, torch.where(swap, b, a), -1)
        faces[section, 1] = torch.where(on, torch.where(swap, a, b), -1)
    return faces


def _parent_state(words: Tensor) -> tuple[Tensor, Tensor]:
    """Consume the scan words, reusing their storage for the decoded first roots."""
    state = words.new_empty((len(words), 2))
    state[:, 0] = 0
    for start in range(0, len(words), _BATCH):
        section = slice(start, start + _BATCH)
        state[section, 1] = -((words[section] >> 17) & 32767)
    root = words.bitwise_and_(_VERTEX_MASK).sub_(1)
    return root, state


class _Links(NamedTuple):
    graph: CompactGraph
    root: Tensor
    state: Tensor
    keys: Tensor
    labels: Tensor
    mapping: Tensor


class _Cache:
    """A positive count means a complete, numbered parent range is resident."""

    def __init__(self, links: _Links, capacity: int):
        if not 0 < capacity < 1 << 29:
            raise ValueError("Invalid parent cache capacity")
        counts = links.state[:, 1]
        if len(counts) and int(counts.min()) < -capacity:
            raise MemoryError("One Rips link exceeds the parent cache")
        self.links = links
        self.capacity = capacity
        self.tree = links.root.new_empty((capacity, 3))
        self.live = links.root.new_empty(capacity)
        self.bad = links.root.new_zeros(1)
        self.n_live = self.used = 0

    def clear(self):
        state = self.links.state
        for ids in self.live[:self.n_live].split(_BATCH):
            state[ids, 1] = -state[ids, 1]
            state[ids, 0] = 0
        self.n_live = self.used = 0

    def _query(self, keys: Tensor) -> Tensor:
        t = self.links
        y = t.root.new_empty(len(keys))
        kernels.parents[(triton.cdiv(len(keys), 128),)](
            keys, t.root, t.state, self.tree, *t.graph.lookup(), y, self.bad, len(keys), B=128)
        if int(self.bad):
            raise RuntimeError("Inconsistent Rips H2 parent range")
        return y

    def _fill(self, ids: Tensor, counts: Tensor, total: int):
        t = self.links
        g = t.graph
        if self.used + total > self.capacity:
            self.clear()
        start = self.used
        t.state[ids, 0] = (start + counts.cumsum(0) - counts).int()
        code = g.choice[ids].int() & 65535
        p, q = g.endpoints[ids].T
        swap = (code & 1) != 0
        rows = torch.stack((ids, torch.where(swap, q, p), torch.where(swap, p, q), code >> 1), 1)
        for order, options in g.by_width(rows):
            kernels.replay[(len(order),)](
                order, rows, g.near, *g.lookup(), t.root, t.state,
                self.tree, self.bad, self.capacity, **options)
        if int(self.bad):
            raise RuntimeError("Rips H2 replay disagrees with the scanned link")
        added = self.tree[start:start + total]
        roots = (added[:, 1] == added[:, 2]).nonzero()[:, 0]
        if len(roots):
            value = (added[roots, 0].long() << 32) | added[roots, 1]
            index = torch.searchsorted(t.keys, value)
            if int(index.max()) >= len(t.keys) or not torch.equal(t.keys[index], value):
                raise RuntimeError("Unnumbered root in Rips H2 replay")
            added[roots, 2] = t.labels[index]
        # Publish only after every kernel and the root relabelling on this stream.
        t.state[ids, 1] = counts.int()
        self.live[self.n_live:self.n_live + len(ids)] = ids
        self.n_live += len(ids)
        self.used += total

    def resolve(self, keys: Tensor) -> Tensor:
        # Keep answers by value: a later sub-batch may evict their entire table.
        y = self._query(keys)
        missing = (y == _MISSING).nonzero()[:, 0]
        if not len(missing):
            return y
        todo = keys[missing]
        ids = ((todo >> 17) & _EDGE_MASK).int().unique()
        counts = -self.links.state[ids, 1].long()
        if int(counts.min()) <= 0:
            raise RuntimeError("Inconsistent Rips H2 cache miss")
        total = int(counts.sum())
        if total > self.capacity:
            if len(ids) == 1:
                raise MemoryError("One Rips link exceeds the parent cache")
            mid = len(missing) // 2
            del counts, ids
            y[missing[:mid]] = self.resolve(todo[:mid])
            y[missing[mid:]] = self.resolve(todo[mid:])
        else:
            self._fill(ids, counts, total)
            y[missing] = self._query(todo)
            if (y == _MISSING).any():
                raise RuntimeError("Incomplete Rips H2 replay")
        return y


class _Split(Exception):
    """Retry a smaller column batch after releasing the overfull layer."""


def _project(cache: _Cache, cells: Tensor, limit: int) -> Tensor:
    t = cache.links
    g = t.graph
    n = len(cells)
    if not 0 < n <= 1 << 17:
        raise ValueError("Invalid number of local Rips H2 columns")
    pending = t.root.new_empty(4 * n, dtype=torch.int64)
    kernels.seed[(triton.cdiv(n, 128),)](
        cells, g.endpoints, *g.lookup(), pending, cache.bad, n, B=128)
    if int(cache.bad):
        raise RuntimeError("Invalid Rips H2 chord")
    result = pending[:0].clone()
    while len(pending):
        size = len(pending)
        if size > limit:
            raise _Split
        parent = cache.resolve(pending)
        following = pending.new_empty(3 * size)
        hits = pending.new_empty(size)
        kernels.expand[(triton.cdiv(size, 128),)](
            pending, parent, t.root, g.endpoints, *g.lookup(), t.mapping, following, hits,
            cache.bad, size, len(t.mapping), B=128)
        if int(cache.bad):
            raise RuntimeError("Invalid Rips H2 face descent")
        active = following[following >= 0]
        keep = hits[hits >= 0]
        del following, hits, parent, pending
        if len(keep):
            result = torch.cat((result, keep))
            if len(result) >= limit:
                result = cancel_pairs(result)
                if len(result) >= limit:
                    raise _Split
        pending = cancel_pairs(active) if len(active) else active
        del active, keep
    return cancel_pairs(result)


def _block(cache: _Cache, cells: Tensor, limit: int) -> Tensor:
    while True:
        try:
            return _project(cache, cells, limit)
        except _Split:
            pass
        if len(cells) > 1:
            mid = len(cells) // 2
            first = _block(cache, cells[:mid], limit)
            other = _block(cache, cells[mid:], limit)
            return torch.cat((first, other + (mid << 32)))
        # A single column cannot be split. Leave space for three faces per
        # entry, sorting and temporaries, and keep all kernel offsets in int32.
        if limit >= 1 << 28 or 2 * limit > edges.free_bytes(cells.device) // 128:
            raise MemoryError("One Rips H2 column exceeds the replay workspace")
        limit *= 2


def _columns(cache: _Cache, cells: Tensor) -> Tensor:
    """Return sorted zero-based birth-row keys for this part of the filtration."""
    return torch.cat([
        (_block(cache, cells[i:i + _COLUMNS], _LAYER) - 1) + (i << 32)
        for i in range(0, len(cells), _COLUMNS)
    ])


def _solve(g: CompactGraph):
    _check_layout(g.n, len(g.length), g.degree)
    words, records = _scan(g)
    ends = g.ends(slice(len(words)))
    extra = records[records[:, 0] >= 0]
    cells = records[records[:, 0] < 0]
    del records
    if len(extra) > rips_stream._MAX_ROOTS or len(cells) > rips_stream._MAX_CHORDS:
        raise MemoryError("Rips H2 replay numbering exceeds signed boundary keys")
    cells[:, 0].bitwise_not_()
    key = (cells[:, 0].long() << 34) | (cells[:, 1].long() << 17) | cells[:, 2]
    cells = cells[key.argsort()]
    del key
    triangles, values = h2.number(g, ends, extra, torch.arange(len(extra), device=ends.device),
                                  lambda longest, *_: longest)
    keys, order = ((extra[:, 0].long() << 32) | extra[:, 1]).sort()
    labels = extra[order, 2].contiguous()
    del extra, order
    faces = _witnesses(g, words)
    search = h1.Search(faces, triangles, values)
    pairs = h1.pair_edges(g, ends.new_empty((0, 2)), values.new_empty(0), search)
    first = h1.intervals(pairs.birth, pairs.killer, pairs.value)
    merges = pairs.merges
    starts = torch.ones_like(values, dtype=torch.bool)
    starts[pairs.killer[pairs.killer >= 0]] = False
    births = starts.nonzero()[:, 0]
    death = g.length[cells[:, 0]]
    g.length = g.length.new_empty(0)
    del search, faces, triangles, pairs, starts
    killer = torch.full_like(births, -1)
    if len(births) and len(cells):
        root, state = _parent_state(words)
        mapping = root.new_zeros(len(values))
        mapping[births] = torch.arange(1, len(births) + 1, device=root.device, dtype=torch.int32)
        links = _Links(g, root, state, keys, labels, mapping)
        cache = _Cache(links, _SLOTS)
        rows = torch.arange(len(births), device=root.device)
        killer = h2._killers(rows, len(rows), len(cells),
                             lambda a, b: _columns(cache, cells[a:b]), compact=True)
    return merges, first, h1.intervals(values[births], killer, death)


def solve(late: Late):
    """One complete finite-cutoff graph. Never use partial graphs or late edges."""
    _check_layout(late.n, 0, 0)
    marked, n, _ = edges.near_tiles(late.points, late.cutoff, _EDGE_MASK)
    _check_layout(late.n, n, 0)
    if not table_size(late.n, n):
        # Empty and very sparse graphs need no dense tile lookup.
        return h2.h0_h1_h2(late)
    g = rips_stream.build(marked, late.points,
                          lambda i, j: late.kind.lengths(late.points, i, j, late.cutoff))
    del marked
    return _solve(g)
