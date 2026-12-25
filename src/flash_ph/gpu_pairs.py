"""CUDA simplex identities on the original Rips graph."""
from __future__ import annotations

import torch

from flash_ph.boruvka import forest_death_ranks, gpu_boruvka_mst
from flash_ph.gpu_reduction import reduce_pairs
from flash_ph.kernels.links import Links
from flash_ph.persistence import SimplexPairs, _edge_vertices
from flash_ph.rips import RipsFiltration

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

    def tetrahedra(self, keys):
        t, x = keys >> 32, keys.int()
        tri = self.tri[t]
        e, w = tri >> 32, tri.int()
        i, j = self.filt.edge_i[e], self.filt.edge_j[e]
        wx = self._rank(w, x)
        other = torch.stack((
            (e << 32) | x.long(),
            _triangle_key(i, w, x, self._rank(i, w), self._rank(i, x), wx),
            _triangle_key(j, w, x, self._rank(j, w), self._rank(j, x), wx),
        ), 1)
        ranks = torch.searchsorted(self.tri, other)
        return torch.cat((t[:, None], ranks), dim=1)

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


def _intervals(b, dim, rows, deaths):
    # All implicit pairs have equal endpoints. No vertex table is needed.
    d2 = b.filt.edge_dist_sq
    birth_edge = rows if dim == 1 else b.tri[rows] >> 32
    birth = d2[birth_edge].sqrt()
    death = torch.full_like(birth, float("inf"))
    finite = deaths >= 0
    latest = deaths[finite] >> 32
    death_edge = latest if dim == 1 else b.tri[latest] >> 32
    death[finite] = d2[death_edge].sqrt()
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
    active = witness.clone()
    active[:int(earliest)] = -1
    for keys, a in zip(tets.triangles.split(_BATCH), witness.split(_BATCH)):
        e, w = keys >> 32, keys.int()
        root = first[e]
        bad = (w != root) & (a != root)
        limit.scatter_reduce_(0, e, torch.where(bad, w, infinity), reduce="amin")
    for keys, a in zip(tets.triangles.split(_BATCH), active.split(_BATCH)):
        a.masked_fill_(keys.int() < limit[keys >> 32], -1)
    yield from tets.residuals(active, _BATCH)


def _solve(b, dim, births, first, batches, boundary, intervals):
    unknown = torch.where(births & (first < 0))[0]
    missing = reduce_pairs(first, unknown, batches(unknown), boundary)
    if intervals:
        return _intervals(b, dim, unknown, missing), missing
    rows = torch.where(births)[0]
    deaths = first[rows].long()
    deaths |= rows << 32
    deaths[deaths < 0] = missing
    return b.pairs(dim, rows, deaths), missing


def higher(filt, max_dim, mst=None, *, intervals=False):
    """Without an MST only the apparent pairs are requested."""
    b = Boundaries(filt)
    links = Links(filt)
    if max_dim == 2 and intervals:
        # If every nonempty link has its smallest vertex adjacent to all
        # the others, the first triangle kills H1 and every later triangle
        # has an apparent tetrahedron. No triangle table is needed.
        first = links.first()
        if int(links.offsets(first)[-1]) == 0:
            essential = first < 0
            essential[mst] = False
            rows = torch.where(essential)[0]
            h1 = _intervals(b, 1, rows, torch.full_like(rows, -1))
            return [h1, h1.new_empty((0, 2))]
    if max_dim == 2:
        ptr, b.tri = links.materialize()
        nonempty = torch.where(ptr[1:] > ptr[:-1])[0]
        first = torch.full_like(filt.edge_i, -1)
        first[nonempty] = b.tri[ptr[nonempty]].int()
        tets = Links(filt, ptr, b.tri)
        witness = tets.first()
    else:
        first = links.first()

    if mst is None:
        result = [_apparent(b, 1, first)]
        if max_dim == 2:
            result.append(_apparent(b, 2, witness))
        return result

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

    h1, missing = _solve(b, 1, births, first, triangles, b.triangles, intervals)
    result = [h1]
    if max_dim == 2:
        births = torch.ones_like(witness, dtype=torch.bool)
        births[ptr[nonempty]] = False  # implicit H1 deaths
        births[torch.searchsorted(b.tri, missing[missing >= 0])] = False

        def tetrahedra(unknown):
            yield from _tet_batches(tets, first, witness, unknown[0])

        h2, _ = _solve(b, 2, births, witness, tetrahedra, b.tetrahedra, intervals)
        result.append(h2)
    return result


def persistence_pairs(filt, max_dim):
    ranks = torch.arange(len(filt.edge_i), dtype=torch.int32, device=filt.edge_i.device)
    mst, _ = gpu_boruvka_mst(filt.edge_i, filt.edge_j, ranks, filt.n)
    deaths = forest_death_ranks(filt.edge_i, filt.edge_j, mst, filt.n)
    vertices = torch.arange(filt.n, dtype=torch.int32, device=mst.device)
    edges = filt.edge_i.new_full((filt.n, 2), -1)
    finite = deaths >= 0
    edges[finite] = _edge_vertices(filt, deaths[finite])
    result = [SimplexPairs(vertices[:, None], edges)]
    if max_dim:
        result.extend(higher(filt, max_dim, mst))
    return result
