"""CUDA simplex identities on the original Rips graph."""
from __future__ import annotations

import torch
from torch import Tensor

from flash_ph._limits import H2_TILE_ROWS as _TILE_ROWS, H2_VERTEX_BITS, H2_VERTEX_MASK
from flash_ph._results import SimplexPairs
from flash_ph.boruvka import forest_death_ranks, spanning_forest
from flash_ph.gpu_reduction import reduce_pairs, reduced_batches
from flash_ph.kernels.implicit import apparent_tets
from flash_ph.kernels.link_components import component_batches
from flash_ph.kernels.links import Links
from flash_ph.rips import RipsFiltration, _edge_vertices

_BATCH = 65_536


def _triangle_key(i, j, k, ij, ik, jk):
    last = torch.maximum(ij, torch.maximum(ik, jk))
    extra = torch.where(last == ij, k, torch.where(last == ik, j, i))
    return (last << 32) | extra.long()


class Boundaries:
    """Reconstruct a batch of boundaries from last-facet keys on demand."""

    def __init__(self, filt: RipsFiltration):
        self.filt = filt
        self.tri = None
        self._edges = None

    def _rank(self, i, j):
        f = self.filt
        if self._edges is None:
            self._edges = (f.edge_i.long() * f.n + f.edge_j).sort()
        keys, ranks = self._edges
        lookup = torch.minimum(i, j).long() * f.n + torch.maximum(i, j)
        return ranks[torch.searchsorted(keys, lookup)]

    def edges(self, ranks):
        return _edge_vertices(self.filt, ranks).long()

    def triangles(self, keys):
        e, w = keys >> 32, keys.int()
        i, j = self.filt.edge_i[e], self.filt.edge_j[e]
        return torch.stack((e, self._rank(i, w), self._rank(j, w)), 1)

    def _other_faces(self, e, w, x):
        i, j = self.filt.edge_i[e], self.filt.edge_j[e]
        wx = self._rank(w, x)
        return torch.stack((
            (e << 32) | x.long(),
            _triangle_key(i, w, x, self._rank(i, w), self._rank(i, x), wx),
            _triangle_key(j, w, x, self._rank(j, w), self._rank(j, x), wx),
        ), 1)

    def tetrahedra(self, keys):
        t, x = keys >> 32, keys.int()
        tri = self.tri[t]
        other = self._other_faces(tri >> 32, tri.int(), x)
        ranks = torch.searchsorted(self.tri, other)
        return torch.cat((t[:, None], ranks), dim=1)

    def streamed_tetrahedra(self, keys):
        # No dense triangle ranks. Each face has an ordered (edge, vertex) key.
        e = keys >> (2 * H2_VERTEX_BITS)
        w = (keys >> H2_VERTEX_BITS).int() & H2_VERTEX_MASK
        x = keys.int() & H2_VERTEX_MASK
        other = self._other_faces(e, w, x)
        return torch.cat(((keys >> H2_VERTEX_BITS)[:, None], _compact(other)), dim=1)

    def vertices(self, dim, keys):
        if dim == 0:
            return keys.int()[:, None]
        if dim == 1:
            return _edge_vertices(self.filt, keys)
        tri = keys if dim == 2 else self.tri[keys >> 32]
        parts = [_edge_vertices(self.filt, tri >> 32), tri.int()[:, None]]
        if dim == 3:
            parts.append(keys.int()[:, None])
        return torch.cat(parts, 1).sort(dim=1).values

    def pairs(self, dim, rows, deaths):
        """Bound temporary vertex decoding space, including for dense H2."""
        birth = self.filt.edge_i.new_empty((len(rows), dim + 1))
        death = self.filt.edge_i.new_full((len(rows), dim + 2), -1)
        for start in range(0, len(rows), _BATCH):
            sl = slice(start, start + _BATCH)
            selected = rows[sl]
            keys = self.tri[selected] if dim == 2 else selected
            birth[sl] = self.vertices(dim, keys)
            finite = deaths[sl] >= 0
            death[sl][finite] = self.vertices(dim + 1, deaths[sl][finite])
        return SimplexPairs(birth, death)


def _edge_intervals(length, birth_edge, death_edge):
    # All implicit pairs have equal endpoints. No vertex table is needed.
    birth = length[birth_edge]
    death = torch.full_like(birth, float("inf"))
    finite = death_edge >= 0
    death[finite] = length[death_edge[finite]]
    return torch.stack((birth, death), 1)[birth < death]


def _apparent(b, dim, first):
    rows = torch.where(first >= 0)[0]
    return b.pairs(dim, rows, (rows << 32) | first[rows].long())


def _tet_batches(tets, first, witness, earliest):
    # Before the first vertex in a link that is not adjacent to its root,
    # every extra tetrahedron is redundant. Skip those whole rows as well
    # as rows before the first unresolved birth in the filtration.
    infinity = torch.iinfo(torch.int32).max
    limit = torch.full_like(first, infinity)
    for keys, a in zip(tets.triangles.split(_BATCH), witness.split(_BATCH)):
        e, w = keys >> 32, keys.int()
        root = first[e]
        bad = (w != root) & (a != root)
        limit.scatter_reduce_(0, e, torch.where(bad, w, infinity), reduce="amin")
    yield from component_batches(tets, witness, limit, int(earliest), _BATCH)


def _solve(b, dim, births, first, batches, boundary):
    unknown = torch.where(births & (first < 0))[0]
    missing = reduce_pairs(first, unknown, batches(unknown), boundary)
    rows = torch.where(births)[0]
    deaths = first[rows].long()
    deaths |= rows << 32
    deaths[deaths < 0] = missing
    return b.pairs(dim, rows, deaths), missing


def _h1_intervals(b, mst, first, batches):
    births = torch.ones_like(first, dtype=torch.bool)
    births[mst] = False
    unknown = torch.where(births & (first < 0))[0]
    missing = reduce_pairs(first, unknown, batches, b.triangles)
    return _edge_intervals(b.filt.edge_dist, unknown, missing >> 32), missing


def _compact(tri):
    """Pack a (last edge, vertex) triangle in 46 bits, preserving its order."""
    return ((tri >> 32) << H2_VERTEX_BITS) | (tri & H2_VERTEX_MASK)


def _join(pieces):
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


def _coalesce(chunks):
    """Collect small ordered outputs from adjacent tiles into one reduction."""
    pieces = []
    count = 0
    for chunk in chunks:
        if count and count + len(chunk) > _BATCH:
            batch = _join(pieces)
            pieces.clear()
            count = 0
            yield batch
            del batch
        pieces.append(chunk)
        count += len(chunk)
    if count:
        yield _join(pieces)


def _stream_h2(b, links, first):
    """Resolve H2 deaths while streaming links, then classify the births.

    Over F2, a reduced tetrahedron boundary is a cycle. Its last triangle
    must therefore be a birth, independent of the H1 reduction. H1 only
    needs the non-root triangles with no apparent tetrahedron. Keep these
    provisional births until the H1 deaths can be removed.
    """
    limit, tiles = links.active_tiles(first, _TILE_ROWS)
    candidates = []

    def tetrahedra():
        for tets in tiles:
            tri = tets.triangles
            missing = torch.empty_like(tri, dtype=torch.bool)
            for batch in component_batches(tets, missing, limit, 0, _BATCH, stream=True):
                # Convert local ranks to stable (edge, w, x) identities before
                # releasing the tile. The two vertex fields use 16 bits each.
                yield (_compact(tri[batch >> 32]) << H2_VERTEX_BITS) | (batch & H2_VERTEX_MASK)
            pending = tri[missing]
            if pending.numel():
                candidates.append(pending)
            del tets, tri, missing

    def lookup(batch):
        last = torch.full_like(batch, -1)
        return lambda ids, low: apparent_tets(b.filt, first, limit, last, ids, low)

    # The bidirectional CSR has int32 offsets, so E < 2**30. Together with
    # 16 vertex bits and up to 16 batch-index bits this fits signed int64.
    pivots = list(reduced_batches(
        len(first) << H2_VERTEX_BITS, lookup, _coalesce(tetrahedra()), b.streamed_tetrahedra,
    ))
    return candidates, pivots


def _stream_intervals(b, links, mst, first):
    candidates, pivots = _stream_h2(b, links, first)
    pending = _join(candidates) if candidates else links.empty
    del candidates
    h1, killed = _h1_intervals(b, mst, first, pending.split(_BATCH))
    if not pending.numel():
        return [h1, h1.new_empty((0, 2))]
    keep = torch.ones_like(pending, dtype=torch.bool)
    keep[torch.searchsorted(pending, killed[killed >= 0])] = False
    rows = _compact(pending[keep])
    del pending, keep, killed
    deaths = torch.full_like(rows, -1)
    for low, keys in pivots:
        deaths[torch.searchsorted(rows, low)] = keys >> (2 * H2_VERTEX_BITS)
    return [h1, _edge_intervals(b.filt.edge_dist, rows >> H2_VERTEX_BITS, deaths)]


def higher_intervals(filt: RipsFiltration, max_dim: int, mst: Tensor) -> list[Tensor]:
    """Stream positive-dimensional intervals without simplex identity tables."""
    b, links = Boundaries(filt), Links(filt)
    first = links.first()
    if max_dim == 2:
        return _stream_intervals(b, links, mst, first)
    h1, _ = _h1_intervals(b, mst, first, links.residuals(first, _BATCH))
    return [h1]


def _triangle_links(b: Boundaries, links: Links):
    """Index all triangles once for H2 queries that require simplex identities."""
    ptr, b.tri = links.materialize()
    nonempty = torch.where(ptr[1:] > ptr[:-1])[0]
    first = torch.full_like(b.filt.edge_i, -1)
    implicit = ptr[nonempty]
    first[nonempty] = b.tri[implicit].int()
    tets = Links(b.filt, ptr, b.tri)
    return first, tets, tets.first(), implicit


def higher_apparent_pairs(filt: RipsFiltration, max_dim: int) -> list[SimplexPairs]:
    """First cofacets suffice. No forest or column reduction is needed."""
    b, links = Boundaries(filt), Links(filt)
    if max_dim == 1:
        return [_apparent(b, 1, links.first())]
    first, _, witness, _ = _triangle_links(b, links)
    return [_apparent(b, 1, first), _apparent(b, 2, witness)]


def _higher_pairs(filt: RipsFiltration, max_dim: int, mst: Tensor) -> list[SimplexPairs]:
    """Recover all simplex identities, including zero-length pairs."""
    b, links = Boundaries(filt), Links(filt)
    if max_dim == 2:
        first, tets, witness, implicit = _triangle_links(b, links)
    else:
        first = links.first()

    births = torch.ones_like(first, dtype=torch.bool)
    births[mst] = False

    def triangles(_unknown):
        if max_dim == 1:
            yield from links.residuals(first, _BATCH)
        else:
            # An apparent H2 birth has a dependent boundary, so it cannot
            # kill H1. Reuse the link scan even on a very dense complex.
            for keys, extra in zip(b.tri.split(_BATCH), witness.split(_BATCH)):
                yield keys[(extra < 0) & (keys.int() != first[keys >> 32])]

    h1, missing = _solve(b, 1, births, first, triangles, b.triangles)
    result = [h1]
    if max_dim == 2:
        births = torch.ones_like(witness, dtype=torch.bool)
        births[implicit] = False  # implicit H1 deaths
        births[torch.searchsorted(b.tri, missing[missing >= 0])] = False

        def tetrahedra(unknown):
            yield from _tet_batches(tets, first, witness, unknown[0])

        h2, _ = _solve(b, 2, births, witness, tetrahedra, b.tetrahedra)
        result.append(h2)
    return result


def persistence_pairs(filt, max_dim):
    mst = spanning_forest(filt.edge_i, filt.edge_j, filt.n)
    deaths = forest_death_ranks(filt.edge_i, filt.edge_j, mst, filt.n)
    vertices = torch.arange(filt.n, dtype=torch.int32, device=mst.device)
    edges = filt.edge_i.new_full((filt.n, 2), -1)
    finite = deaths >= 0
    edges[finite] = _edge_vertices(filt, deaths[finite])
    result = [SimplexPairs(vertices[:, None], edges)]
    if max_dim:
        result.extend(_higher_pairs(filt, max_dim, mst))
    return result
