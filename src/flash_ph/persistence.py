"""Public API for Vietoris-Rips persistent homology (H0 + H1 + H2).

Automatic diagrams on CUDA use the edge links in ``rips_h1.py`` and ``rips_h2.py``.
Pair queries and explicit GPU diagram requests use batched boundary reduction.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from flash_ph.rips import (
    RipsFiltration, _as_points, _validate_cutoff, rips_filtration, sorted_edges,
)
from flash_ph.boruvka import spanning_forest

_VERTEX_PACK_BITS = 16
_VALID_BACKENDS = ("auto", "gpu", "giotto")


class SimplexPairs(NamedTuple):
    """Paired simplex vertices in one homology dimension.

    For dimension d and P pairs, birth_vertices and death_vertices have
    shapes (P, d + 1) and (P, d + 2). Both are int32 tensors on the point
    tensor's device. Vertices are ascending, zero-based input row indices.
    A death row filled with -1 represents an essential birth.
    """

    birth_vertices: Tensor
    death_vertices: Tensor

    def as_dict(self) -> dict[tuple[int, ...], tuple[int, ...] | None]:
        """Copy to a Python lookup. A present key with value None is essential."""
        return {
            tuple(b): None if d[0] == -1 else tuple(d)
            for b, d in zip(self.birth_vertices.tolist(), self.death_vertices.tolist())
        }


def _edge_vertices(filt: RipsFiltration, ranks: Tensor) -> Tensor:
    ranks = ranks.long()
    return torch.stack((filt.edge_i[ranks], filt.edge_j[ranks]), dim=1)


# ---------------------------------------------------------------------------
# giotto-ph C++ backend
# ---------------------------------------------------------------------------

# giotto-ph 0.2.4 builds a tetrahedron index table even for triangle-free
# graphs. This is the largest n for which C(n, 4) fits in signed int64.
_H2_VERTICES = 121_977


def _rips_h1h2_giotto(filt, n, max_dim, max_edge_length, device):
    """H1 (+H2) via giotto-ph C++ lockfree reduction engine.

    Edges are collapsed on CUDA if possible, then passed to
    ``gph.ripser_parallel`` as a COO sparse distance matrix.

    The C++ reduction runs on one thread. With giotto-ph 0.2.4, 8 or more
    threads occasionally lose intervals on large sparse inputs.
    """
    graph = None
    if filt.edge_i.is_cuda:
        from flash_ph.kernels.collapse import collapse_edges

        with torch.cuda.device(filt.edge_i.device):
            graph = collapse_edges(filt)
    collapsed = graph is not None
    return _giotto_diagrams(
        *(graph if collapsed else (filt.edge_i, filt.edge_j, filt.edge_dist)),
        n, max_dim, max_edge_length, device, collapse=not collapsed,
    )


def _giotto_diagrams(
    edge_i, edge_j, dist, n, max_dim, max_edge_length, device, *, collapse,
):
    # Isolated vertices only affect H0. Dropping them keeps indices small.
    touched = torch.zeros(n, dtype=torch.bool, device=edge_i.device)
    touched[edge_i] = True
    touched[edge_j] = True
    label = touched.cumsum(0) - 1
    edge_i, edge_j, n = label[edge_i], label[edge_j], max(1, int(touched.sum()))

    # COO upper-triangle sparse distance matrix
    row = edge_i.cpu().numpy().astype(np.int64)
    col = edge_j.cpu().numpy().astype(np.int64)
    dist = dist.cpu().numpy()

    if max_dim == 2 and n > _H2_VERTICES and device.type == "cpu":
        return _block_diagrams(row, col, dist, n, max_edge_length, device, collapse)
    return _batch(row, col, dist, n, max_dim, max_edge_length, device, collapse)


def _block_diagrams(row, col, dist, n, cutoff, device, collapse):
    """Combine positive-dimensional bars. The caller sorts across batches."""
    from flash_ph._cpu_blocks import batches

    parts = [[], []]
    for i, j, lengths, size in batches(row, col, dist, n, _H2_VERTICES):
        if size > _H2_VERTICES:
            # A nontrivial biconnected block with E = V is a single cycle.
            # Above three vertices it creates one essential H1 class.
            if len(i) != size or size <= 3:
                raise OverflowError(
                    f"A biconnected block has {size} vertices, exceeding the "
                    f"giotto-ph H2 limit of {_H2_VERTICES}. Please set a smaller cutoff."
                )
            parts[0].append(torch.tensor([[lengths.max(), torch.inf]],
                                         dtype=torch.float32, device=device))
            continue
        diagrams = _batch(i, j, lengths, size, 2, cutoff, device, collapse)
        for group, bars in zip(parts, diagrams):
            group.append(bars)
    return [torch.cat(group) if group else torch.empty((0, 2), dtype=torch.float32, device=device)
            for group in parts]


def _batch(row, col, dist, n, max_dim, max_edge_length, device, collapse):
    """A single sparse giotto-ph call on local vertex IDs."""
    from gph import ripser_parallel
    import scipy.sparse

    # Zero diagonal (vertex birth = 0)
    diag = np.arange(n, dtype=np.int64)
    row = np.concatenate([row, diag])
    col = np.concatenate([col, diag])
    dist = np.concatenate([dist, np.zeros(n, dtype=np.float32)])

    dm = scipy.sparse.coo_matrix((dist, (row, col)), shape=(n, n))
    # Every edge is already below the cutoff. Rounding the cutoff like the
    # lengths keeps those that round up past it.
    result = ripser_parallel(
        dm, maxdim=max_dim, thresh=torch.tensor(max_edge_length, dtype=torch.float32).item(),
        metric="precomputed", collapse_edges=collapse, n_threads=1,
    )

    diagrams = []
    for d in range(1, max_dim + 1):
        dgm_np = result["dgms"][d]
        if len(dgm_np) > 0:
            t = torch.from_numpy(dgm_np).float().to(device)
        else:
            t = torch.empty(0, 2, dtype=torch.float32, device=device)
        diagrams.append(t)
    return diagrams  # [H1] or [H1, H2]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _validate_dim(max_dim) -> int:
    if max_dim not in (0, 1, 2):
        raise ValueError(f"max_dim must be 0, 1, or 2, got {max_dim}")
    return int(max_dim)


def _prepare_rips_points(points, max_dim, *, auto=False):
    points = _as_points(points)
    _validate_dim(max_dim)
    if max_dim == 2 and points.is_cuda and not auto and (
            points.shape[0] >= (1 << _VERTEX_PACK_BITS)):
        raise ValueError(
            f"This CUDA H2 query requires n < {1 << _VERTEX_PACK_BITS} (16-bit vertex packing), "
            f"got n={points.shape[0]}. Automatic diagrams of points on CUDA have no such limit."
        )
    return points


def _sort_diagram(diagram: Tensor) -> Tensor:
    """Lexicographic order, without mixing the two keys arithmetically."""
    if len(diagram) < 2:
        return diagram
    by_death = diagram[diagram[:, 1].argsort(stable=True)]
    return by_death[by_death[:, 0].argsort(stable=True)]


def _h0_diagram(merges: Tensor, n: int) -> Tensor:
    """A finite bar for each length that joins components, ascending, and the rest."""
    diagram = merges.new_zeros((n, 2))
    diagram[:len(merges), 1] = merges
    diagram[len(merges):, 1] = torch.inf
    return diagram


@torch.no_grad()
def rips_persistence(
    points,
    max_edge_length: float,
    max_dim: int = 1,
    backend: str = 'auto',
) -> list[Tensor]:
    """Exact Vietoris-Rips persistent homology (H0 + H1 + optional H2).

    Parameters
    ----------
    points : (n, d) array-like
        Point cloud coordinates (any d >= 1). Accepts numpy arrays
        (auto-converted to CUDA tensor) or PyTorch tensors.
        CUDA recommended for speed.
    max_edge_length : float
        Maximum edge length (strict < inequality), or ``math.inf``. Automatic
        diagrams on CUDA are often fast without a cutoff, up to 64 coordinates.
        With H2, distant clusters need one. All other backends need a sparse graph.
    max_dim : int
        0 (H0 only), 1 (H0 + H1), or 2 (H0 + H1 + H2). Default 1.
        Explicit CUDA backends require n < 65536 for H2.
    backend : str
        On CUDA, ``'auto'`` (default) searches edge links on the GPU and
        reduces the remaining boundaries on the GPU and CPU. ``'giotto'``
        collapses edges on the GPU, then reduces with giotto-ph.
        Use ``'gpu'`` for Triton link scans and sparse GPU reduction
        through H2. CPU diagrams use giotto-ph throughout.

    Returns
    -------
    list[Tensor]
        [H0_diagram, ...] each (K, 2) float32 on same device.
        H0 includes one (0, inf) per surviving connected component.
        H1/H2 include essential (birth, inf) features.
        Diagrams sorted by (birth, death) for stable parity comparison.

    Notes
    -----
    - Diagrams are computed without autograd, including for gradient-tracked inputs.
    - Coefficients: Z/2Z
    - Metric: Euclidean, computed in float64 from float32 coordinates and
      rounded once to float32
    - Filtration: strict ``< max_edge_length``
    - Output: ``(birth, death)`` float32, ``inf`` for essential features
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {backend!r}")
    max_edge_length = _validate_cutoff(max_edge_length)
    points = _prepare_rips_points(points, max_dim, auto=backend == "auto")
    max_dim = int(max_dim)
    device = points.device
    n = points.shape[0]

    # Edge cases
    if n == 0:
        return [
            torch.empty(0, 2, dtype=torch.float32, device=device)
            for _ in range(max_dim + 1)
        ]

    if n == 1:
        h0 = torch.tensor(
            [[0.0, float('inf')]], dtype=torch.float32, device=device,
        )
        return [h0] + [
            torch.empty(0, 2, dtype=torch.float32, device=device)
            for _ in range(max_dim)
        ]

    if device.type == "cuda" and backend == "auto":
        from flash_ph.rips_h1 import rips_h1

        with torch.cuda.device(device):
            return rips_h1(points, max_edge_length, max_dim)

    if max_dim == 0 or device.type == "cpu":
        # The CPU backend consumes only the sorted edge list and its forest.
        edge_i, edge_j, dist = sorted_edges(points, max_edge_length)
        h0 = _h0_diagram(dist[spanning_forest(edge_i, edge_j, n)], n)
        if max_dim == 0:
            return [h0]
        diagrams = _giotto_diagrams(
            edge_i, edge_j, dist, n, max_dim, max_edge_length, device, collapse=True,
        )
        return [h0] + [_sort_diagram(diag) for diag in diagrams]

    filt = rips_filtration(points, max_edge_length)
    mst_idx = spanning_forest(filt.edge_i, filt.edge_j, n)
    h0 = _h0_diagram(filt.edge_dist[mst_idx], n)

    # Apply the same public ordering to all higher-dimensional backends.
    if device.type == "cuda" and backend == "gpu":
        from flash_ph.gpu_pairs import higher

        with torch.cuda.device(device):
            diagrams = higher(filt, max_dim, mst_idx, intervals=True)
    else:
        diagrams = _rips_h1h2_giotto(filt, n, max_dim, max_edge_length, device)
    return [h0] + [_sort_diagram(diag) for diag in diagrams]


@torch.no_grad()
def cech_persistence(
    points, max_radius: float = float("inf"), max_dim: int = 1,
) -> list[Tensor]:
    """Exact Čech persistent homology through H2 over Z/2 on CUDA.

    A simplex enters at the radius of its minimum enclosing ball. This is the
    filtration of the union of balls of that radius around the points.
    Values are radii, so an edge enters at half its length. ``rips_persistence``
    uses the full edge length instead.

    Parameters
    ----------
    points : (n, d) array-like
        Point cloud coordinates. NumPy arrays are moved to CUDA.
    max_radius : float
        Maximum radius (strict < inequality). Default: no limit. With H2, outliers
        and distant clusters need one, and so do large clouds with more than 64
        coordinates, except for H0.
    max_dim : int
        Highest dimension, 0, 1 or 2. Default 1.

    Returns
    -------
    list[Tensor]
        One diagram per dimension, each (K, 2) float32, sorted by (birth, death).
        Classes alive at ``max_radius`` have death ``inf``. H1 and H2 bars whose
        endpoints agree in float32 are omitted.

    Notes
    -----
    The search uses neighbour lists of a graph, which take about 140 bytes per edge.
    Without a radius, or with a large one, the shortest pairs usually suffice for H1.
    H2 needs all pairs up to its last death, and lists of their common neighbours.

    Squared lengths are float64 sums. Values that differ by less than their rounding
    error may change their order, also with the cutoff.
    """
    radius = _validate_cutoff(max_radius, "max_radius")
    max_dim = _validate_dim(max_dim)
    points = _as_points(points)
    if not points.is_cuda:
        raise RuntimeError("cech_persistence requires CUDA, please move the points there")
    from flash_ph.cech import Cech
    from flash_ph.h1 import diagrams

    # Repeated points meet at radius 0, also if this square underflows.
    cutoff = max(4 * radius * radius, 5e-324) if radius else 0.0
    with torch.cuda.device(points.device):
        return diagrams(Cech, points, cutoff, max_dim)


def _pair_filtration(points, max_edge_length, max_dim) -> RipsFiltration:
    max_edge_length = _validate_cutoff(max_edge_length)
    points = _prepare_rips_points(points, max_dim)
    return rips_filtration(points, max_edge_length)


@torch.no_grad()
def rips_persistence_pairs(
    points, max_edge_length: float, max_dim: int = 1,
) -> list[SimplexPairs]:
    """Return simplex pairs by dimension, including zero-length pairs.

    CUDA uses implicit apparent pivots and batched sparse reduction.
    The CPU path streams tetrahedra for H2. Rows follow birth rank
    within each dimension. Vertices have input row order. Edges are sorted by
    (length, colex), triangles by (max edge rank, colex).
    See SimplexPairs for the essential-birth convention.
    """
    filt = _pair_filtration(points, max_edge_length, max_dim)
    device = filt.edge_i.device
    if device.type == "cuda":
        from flash_ph.gpu_pairs import persistence_pairs

        with torch.cuda.device(device):
            return persistence_pairs(filt, max_dim)

    mst_idx = spanning_forest(filt.edge_i, filt.edge_j, filt.n)

    from flash_ph._numba_utils import _mst_persistence_deaths

    mst_edges = _edge_vertices(filt, mst_idx).cpu().numpy()
    deaths = _mst_persistence_deaths(mst_edges, filt.n)
    births = torch.arange(filt.n, dtype=torch.int32, device=device)
    result = [SimplexPairs(births[:, None], torch.from_numpy(deaths).to(device))]
    if max_dim >= 1:
        from flash_ph.reduce_h1_gpu import h1_simplex_pairs

        result.append(h1_simplex_pairs(filt, mst_idx))
    if max_dim == 2:
        from flash_ph.decomposition import _h2_pairs

        result.append(_h2_pairs(filt, result[1]))
    return result


@torch.no_grad()
def rips_apparent_pairs(
    points, max_edge_length: float, max_dim: int = 1,
) -> list[SimplexPairs]:
    """Return mutual latest-facet/earliest-cofacet pairs in native order.

    Uses the same output and ordering as rips_persistence_pairs. Includes
    zero-length apparent pairs. Works from the filtration and skips
    the spanning forest and column reduction.
    """
    filt = _pair_filtration(points, max_edge_length, max_dim)
    device = filt.edge_i.device
    E = filt.edge_i.numel()
    edge_ranks = torch.arange(E, dtype=torch.int32, device=device)
    first_edge = torch.full((filt.n,), E, dtype=torch.int32, device=device)
    for endpoint in (filt.edge_i, filt.edge_j):
        first_edge.scatter_reduce_(0, endpoint.long(), edge_ranks, reduce="amin")

    vertices = (first_edge < E).nonzero(as_tuple=True)[0]
    ranks = first_edge[vertices].long()
    apparent = filt.edge_j[ranks] == vertices
    result = [SimplexPairs(
        vertices[apparent].to(torch.int32)[:, None],
        _edge_vertices(filt, ranks[apparent]),
    )]
    if max_dim and device.type == "cuda":
        from flash_ph.gpu_pairs import higher

        with torch.cuda.device(device):
            return result + higher(filt, max_dim)
    if max_dim >= 1:
        from flash_ph.reduce_h1_gpu import _h1_apparent_pairs

        result.append(_h1_apparent_pairs(filt))
    if max_dim == 2:
        from flash_ph.decomposition import _h2_pairs

        result.append(_h2_pairs(filt))
    return result
