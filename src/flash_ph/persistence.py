"""Public API for Vietoris-Rips persistent homology (H0 + H1 + H2).

Automatic diagrams on CUDA use the edge links in ``rips_h1.py`` and ``rips_h2.py``.
Pair queries and explicit GPU diagram requests use batched boundary reduction.
"""
from __future__ import annotations

import torch
from torch import Tensor

from flash_ph import giotto
from flash_ph._limits import H2_VERTEX_BITS as _VERTEX_PACK_BITS
from flash_ph._results import SimplexPairs
from flash_ph.boruvka import spanning_forest
from flash_ph.rips import (
    RipsFiltration, _as_points, _edge_vertices, _validate_cutoff, rips_filtration, sorted_edges,
)

_VALID_BACKENDS = ("auto", "gpu", "giotto", "replay")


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
            f"This CUDA H2 query requires n < {1 << _VERTEX_PACK_BITS} "
            f"({_VERTEX_PACK_BITS}-bit vertex packing), "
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
        The 'gpu' and 'giotto' CUDA backends require n < 65536 for H2.
    backend : str
        On CUDA, ``'auto'`` (default) searches edge links on the GPU and
        reduces the remaining boundaries on the GPU and CPU. ``'giotto'``
        collapses edges on the GPU, then reduces with giotto-ph.
        Use ``'gpu'`` for Triton link scans and sparse GPU reduction
        through H2. With a finite cutoff and CUDA H2, 'replay' reconstructs
        link parents on demand. It requires fewer than 131072 distinct points,
        fewer than 2^29 marked pairs and a maximum degree below 32768.
        Very sparse inputs without a tile index use the ordinary H2 path.
        CPU diagrams use giotto-ph throughout.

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
    - Metric: Euclidean, computed in float64 from float32 coordinates.
      For small clouds with a distant point, auto may refine the displayed
      merge length on the host. Cutoff tests still use float64 lengths.
    - Filtration: strict ``< max_edge_length``
    - Output: ``(birth, death)`` float32, ``inf`` for essential features
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {backend!r}")
    max_edge_length = _validate_cutoff(max_edge_length)
    points = _prepare_rips_points(points, max_dim, auto=backend in ("auto", "replay"))
    if backend == "replay" and (
            not points.is_cuda or max_dim != 2 or max_edge_length == float("inf")):
        raise ValueError("Replay requires CUDA points, max_dim=2 and a finite cutoff")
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

    if backend == "auto":
        from flash_ph._remote import combine, separated

        split = separated(points, max_edge_length, max_dim, cech=False)
        if split is not None:
            return combine(points, split, lambda x: rips_persistence(x, max_edge_length, max_dim))

    if backend == "replay":
        from flash_ph.automatic import diagrams
        from flash_ph.edges import squared
        from flash_ph.rips_h1 import Rips

        with torch.cuda.device(device):
            return diagrams(Rips, points, squared(max_edge_length), max_dim, replay=True)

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
        diagrams = giotto.from_edges(
            edge_i, edge_j, dist, n, max_dim, max_edge_length, device, collapse=True,
        )
        return [h0] + [_sort_diagram(diag) for diag in diagrams]

    filt = rips_filtration(points, max_edge_length)
    mst_idx = spanning_forest(filt.edge_i, filt.edge_j, n)
    h0 = _h0_diagram(filt.edge_dist[mst_idx], n)

    # Apply the same public ordering to all higher-dimensional backends.
    if device.type == "cuda" and backend == "gpu":
        from flash_ph.gpu_pairs import higher_intervals

        with torch.cuda.device(device):
            diagrams = higher_intervals(filt, max_dim, mst_idx)
    else:
        diagrams = giotto.from_filtration(filt, n, max_dim, max_edge_length, device)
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

    For small clouds with one very distant point, the solver can compute its
    incident events on the host with integer arithmetic near a rounding boundary.
    Other squared lengths use float64. Values that differ by less than their rounding
    error may change their order, also with the cutoff.
    """
    radius = _validate_cutoff(max_radius, "max_radius")
    max_dim = _validate_dim(max_dim)
    points = _as_points(points)
    if not points.is_cuda:
        raise RuntimeError("cech_persistence requires CUDA, please move the points there")
    from flash_ph._remote import combine, separated

    split = separated(points, radius, max_dim, cech=True)
    if split is not None:
        return combine(points, split, lambda x: cech_persistence(x, radius, max_dim))

    from flash_ph.cech import Cech
    from flash_ph.automatic import diagrams

    # Repeated points meet at radius 0, also if this square underflows.
    cutoff = max(4 * radius * radius, 5e-324) if radius else 0.0
    with torch.cuda.device(points.device):
        return diagrams(Cech, points, cutoff, max_dim, prefer_prefix=radius == float("inf"))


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
        from flash_ph.cpu_h1_pairs import h1_simplex_pairs

        result.append(h1_simplex_pairs(filt, mst_idx))
    if max_dim == 2:
        from flash_ph.cpu_reduction import h2_pairs

        result.append(h2_pairs(filt, result[1]))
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
        from flash_ph.gpu_pairs import higher_apparent_pairs

        with torch.cuda.device(device):
            return result + higher_apparent_pairs(filt, max_dim)
    if max_dim >= 1:
        from flash_ph.cpu_h1_pairs import h1_apparent_pairs

        result.append(h1_apparent_pairs(filt))
    if max_dim == 2:
        from flash_ph.cpu_reduction import h2_pairs

        result.append(h2_pairs(filt))
    return result
