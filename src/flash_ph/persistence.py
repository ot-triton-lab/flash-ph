"""Public API for Vietoris-Rips persistent homology (H0 + H1 + H2).

CUDA uses tiled edge enumeration and a Boruvka spanning forest. Pair
queries and explicit GPU diagram requests use batched boundary reduction.
Automatic diagrams collapse edges on CUDA before giotto-ph reduction.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from flash_ph.rips import RipsFiltration, _as_points, _validate_cutoff, rips_filtration
from flash_ph.boruvka import gpu_boruvka_mst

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

# giotto-ph indexes triangles in int64, which allows 3,810,779 vertices for H1.
_GIOTTO_MAX_H1_VERTICES = 3_810_779

# Longest prefix, as a fraction of the edges, worth reducing before all of them.
_MAX_PREFIX = 0.6


def _last_edge_without_triangle(filt, begin, end=None):
    """Last edge rank in the range that closes no triangle on insertion, or -1."""
    from flash_ph.kernels.links import Links

    links = Links(filt)
    end, size = filt.edge_i.numel() if end is None else end, 1024
    while end > begin:
        # Sparse graphs usually have such an edge among the last few.
        start = max(begin, end - size)
        none = (links.first(start, end)[start:end] < 0).nonzero()
        if none.numel():
            return start + int(none[-1])
        end, size = start, 8 * size
    return -1


def _filtration_prefix(filt, size):
    """Keep the first ``size`` edges."""
    keep = filt.vert_adj_rank < size
    kept = torch.nn.functional.pad(keep.cumsum(0, dtype=torch.int32), (1, 0))
    return filt._replace(
        edge_i=filt.edge_i[:size], edge_j=filt.edge_j[:size],
        edge_dist_sq=filt.edge_dist_sq[:size],
        vert_adj_ptr=kept[filt.vert_adj_ptr.long()],
        vert_adj_idx=filt.vert_adj_idx[keep], vert_adj_rank=filt.vert_adj_rank[keep],
        vert_adj_dist_sq=filt.vert_adj_dist_sq[keep],
    )


def _rips_h1_auto(filt, n, mst_idx, max_edge_length, device):
    """Automatic H1 on CUDA, on a prefix of the filtration if that is enough.

    An edge that closes a triangle on insertion starts no H1 interval. Once
    all later edges are of that kind and no class is alive, H1 is complete.
    """
    E = filt.edge_i.numel()
    limit = int(_MAX_PREFIX * E)
    sizes = []
    if _last_edge_without_triangle(filt, limit // 2) < 0:
        sizes = [2 * (_last_edge_without_triangle(filt, 0, limit // 2) + 1)]
        # Large loops can outlive the first guess by far.
        if sizes[0] <= limit // 2:
            sizes.append(2 * sizes[0])
        if 2 * sizes[0] <= limit // 2:
            sizes.append(limit)
    for size in sizes:
        if not size:
            break
        # Include every edge tied with the last one.
        size = int(torch.searchsorted(
            filt.edge_dist_sq, filt.edge_dist_sq[size - 1], right=True))
        if size == E:
            break
        h1, = _rips_h1h2_giotto(
            _filtration_prefix(filt, size), n, 1, max_edge_length, device, mst_idx)
        if h1[:, 1].isfinite().all():
            return h1
    return _rips_h1h2_giotto(filt, n, 1, max_edge_length, device, mst_idx)[0]


def _rips_h1h2_giotto(filt, n, max_dim, max_edge_length, device, mst_idx=None):
    """H1 (+H2) via giotto-ph C++ lockfree reduction engine.

    Edges are collapsed on CUDA if possible, then passed to
    ``gph.ripser_parallel`` as a COO sparse distance matrix.

    The C++ reduction runs on one thread. With giotto-ph 0.2.4, 8 or more
    threads occasionally lose intervals on large sparse inputs.

    With ``mst_idx`` given and ``max_dim=1``, a graph that hardly collapses on
    CUDA goes to the native H1 reducer first. Graphs that giotto-ph cannot
    index stay on CUDA.
    """
    if mst_idx is not None and max_dim == 1 and n > _GIOTTO_MAX_H1_VERTICES:
        touched = int((filt.vert_adj_ptr.diff() > 0).sum())
        if touched > _GIOTTO_MAX_H1_VERTICES:
            from flash_ph.gpu_pairs import higher
            from flash_ph.reduce_h1_gpu import rips_h1_gpu_native

            return [rips_h1_gpu_native(
                filt, n, mst_idx, max_edge_length, device,
                fallback=lambda: higher(filt, 1, mst_idx, intervals=True)[0],
            )]
    edge_i, edge_j, dist_sq = filt.edge_i, filt.edge_j, filt.edge_dist_sq
    collapsed = False
    if edge_i.is_cuda:
        from flash_ph.kernels.collapse import POOR_COLLAPSE, collapse_edges

        with torch.cuda.device(edge_i.device):
            result = collapse_edges(filt)
        if result is not None:
            edge_i, edge_j, dist_sq = result
            collapsed = True
            poor = edge_i.numel() > POOR_COLLAPSE * filt.edge_i.numel()
            if mst_idx is not None and max_dim == 1 and poor:
                from flash_ph.reduce_h1_gpu import rips_h1_gpu_native

                with torch.cuda.device(edge_i.device):
                    return [rips_h1_gpu_native(
                        filt, n, mst_idx, max_edge_length, device,
                        fallback=lambda: _giotto_diagrams(
                            *result, n, 1, max_edge_length, device, collapse=False,
                        )[0],
                    )]
    return _giotto_diagrams(
        edge_i, edge_j, dist_sq, n, max_dim, max_edge_length, device,
        collapse=not collapsed,
    )


def _giotto_diagrams(
    edge_i, edge_j, dist_sq, n, max_dim, max_edge_length, device, *, collapse,
):
    from gph import ripser_parallel
    import scipy.sparse

    # Isolated vertices only affect H0. Dropping them keeps indices small.
    touched = torch.zeros(n, dtype=torch.bool, device=edge_i.device)
    touched[edge_i] = True
    touched[edge_j] = True
    label = touched.cumsum(0) - 1
    edge_i, edge_j, n = label[edge_i], label[edge_j], max(1, int(touched.sum()))

    # COO upper-triangle sparse distance matrix
    row = edge_i.cpu().numpy().astype(np.int64)
    col = edge_j.cpu().numpy().astype(np.int64)
    dist = torch.sqrt(dist_sq).cpu().numpy().astype(np.float32)

    # Zero diagonal (vertex birth = 0)
    diag = np.arange(n, dtype=np.int64)
    row = np.concatenate([row, diag])
    col = np.concatenate([col, diag])
    dist = np.concatenate([dist, np.zeros(n, dtype=np.float32)])

    dm = scipy.sparse.coo_matrix((dist, (row, col)), shape=(n, n))
    result = ripser_parallel(
        dm, maxdim=max_dim, thresh=max_edge_length,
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

def _prepare_rips_points(points, max_edge_length, max_dim):
    _validate_cutoff(max_edge_length)
    points = _as_points(points)
    if max_dim not in (0, 1, 2):
        raise ValueError(f"max_dim must be 0, 1, or 2, got {max_dim}")
    if max_dim == 2 and points.shape[0] >= (1 << _VERTEX_PACK_BITS):
        raise ValueError(
            f"H2 requires n < {1 << _VERTEX_PACK_BITS} (16-bit vertex packing), "
            f"got n={points.shape[0]}. Use max_dim=1 or reduce n."
        )
    return points


def _sort_diagram(diagram: Tensor) -> Tensor:
    """Lexicographic order, without mixing the two keys arithmetically."""
    if len(diagram) < 2:
        return diagram
    by_death = diagram[diagram[:, 1].argsort(stable=True)]
    return by_death[by_death[:, 0].argsort(stable=True)]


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
        Maximum edge length (strict < inequality).
        Must keep the graph sparse for efficiency.
    max_dim : int
        0 (H0 only), 1 (H0 + H1), or 2 (H0 + H1 + H2). Default 1.
        H2 uses 16-bit vertex packing internally, requiring n < 65536.
    backend : str
        Higher-dimensional reduction on CUDA. ``'auto'`` (default) and
        ``'giotto'`` collapse edges on the GPU, then reduce with giotto-ph.
        If few edges collapse, ``'auto'`` H1 uses the native reducer instead.
        It also skips long edges once they cannot change H1.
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
    - Metric: Euclidean (squared internally, sqrt at output)
    - Filtration: strict ``< max_edge_length``
    - Output: ``(birth, death)`` float32, ``inf`` for essential features
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {backend!r}")
    points = _prepare_rips_points(points, max_edge_length, max_dim)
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

    # Step 1: Build Rips filtration
    filt = rips_filtration(points, max_edge_length)
    E = filt.edge_i.shape[0]
    edge_rank = torch.arange(E, dtype=torch.int32, device=device)

    # Step 2: GPU Boruvka MST for H0
    mst_idx, final_comp = gpu_boruvka_mst(
        filt.edge_i, filt.edge_j, edge_rank, n,
    )

    # Build H0 diagram
    h0_parts = []

    # Finite bars: (0, sqrt(dist_sq)) for each MST edge, sorted
    if mst_idx.numel() > 0:
        mst_deaths = torch.sqrt(filt.edge_dist_sq[mst_idx]).sort().values
        finite_h0 = torch.stack([
            torch.zeros_like(mst_deaths),
            mst_deaths,
        ], dim=1)
        h0_parts.append(finite_h0)

    # Infinite bars: one per surviving component
    n_components = final_comp.unique().numel()
    if n_components > 0:
        inf_h0 = torch.zeros(
            n_components, 2, dtype=torch.float32, device=device,
        )
        inf_h0[:, 1] = float('inf')
        h0_parts.append(inf_h0)

    h0 = torch.cat(h0_parts, dim=0) if h0_parts else torch.empty(
        0, 2, dtype=torch.float32, device=device
    )

    if max_dim == 0:
        return [h0]

    # Apply the same public ordering to all higher-dimensional backends.
    if device.type == "cuda" and backend == "gpu":
        from flash_ph.gpu_pairs import higher

        with torch.cuda.device(device):
            diagrams = higher(filt, max_dim, mst_idx, intervals=True)
    elif device.type == "cuda" and max_dim == 1 and backend == "auto":
        with torch.cuda.device(device):
            diagrams = [_rips_h1_auto(filt, n, mst_idx, max_edge_length, device)]
    else:
        diagrams = _rips_h1h2_giotto(filt, n, max_dim, max_edge_length, device)
    return [h0] + [_sort_diagram(diag) for diag in diagrams]


def _pair_filtration(points, max_edge_length, max_dim) -> RipsFiltration:
    points = _prepare_rips_points(points, max_edge_length, max_dim)
    return rips_filtration(points, max_edge_length)


@torch.no_grad()
def rips_persistence_pairs(
    points, max_edge_length: float, max_dim: int = 1,
) -> list[SimplexPairs]:
    """Return simplex pairs by dimension, including zero-length pairs.

    CUDA uses implicit apparent pivots and batched sparse reduction.
    The CPU path streams tetrahedra for H2. Rows follow birth rank
    within each dimension. Vertices have input row order. Edges use the filtration's stable (squared distance,
    low 32 bits of colex) sort. Triangles use (max edge rank, colex).
    See SimplexPairs for the essential-birth convention.
    """
    filt = _pair_filtration(points, max_edge_length, max_dim)
    device = filt.edge_i.device
    if device.type == "cuda":
        from flash_ph.gpu_pairs import persistence_pairs

        with torch.cuda.device(device):
            return persistence_pairs(filt, max_dim)

    mst_idx = gpu_boruvka_mst(
        filt.edge_i, filt.edge_j,
        torch.arange(filt.edge_i.numel(), dtype=torch.int32, device=device), filt.n,
    )[0]

    from flash_ph._numba_utils import _mst_persistence_deaths

    mst_edges = _edge_vertices(filt, mst_idx.sort().values).cpu().numpy()
    deaths = _mst_persistence_deaths(mst_edges, filt.n)
    births = torch.arange(filt.n, dtype=torch.int32, device=device)
    result = [SimplexPairs(births[:, None], torch.from_numpy(deaths).to(device))]
    if max_dim >= 1:
        from flash_ph.reduce_h1_gpu import rips_h1_gpu_native

        result.append(rips_h1_gpu_native(
            filt, filt.n, mst_idx, max_edge_length, device,
            backend="gpu", return_all_pairs=True,
        ))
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
