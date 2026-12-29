"""Pairs of points below a cutoff on CUDA, the edges of Rips and Čech filtrations.

Boxes around blocks of points rule out distant pairs. Float32 differences or
INT8 dot products mark every pair that may be an edge. Float64 sums
over the marked pairs decide and give the lengths. For dense graphs of moderate
size, ``length_matrix`` computes all lengths at once.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
import triton

from flash_ph.kernels import tiles as kernels

# With at most this many tiles, all are tested. Otherwise points are sorted in
# space, and boxes around the blocks rule out most tiles.
ALL_TILES = 1 << 15
# Tiles per launch. Each needs 200 bytes until the empty ones are dropped.
_MAX_TILES = 1 << 20
# Marked pairs near the cutoff that may be listed before float64 decides.
_MAX_UNCLEAR = 1 << 24
# Quantization and setting up the Tensor Core search pay off on large clouds.
_TENSOR_POINTS = 8192
# Points in a matrix of all lengths, and axes its error bound is proved for.
MATRIX_POINTS = 1 << 15
_MATRIX_AXES = 10_000
# Coordinate pairs from which a dense graph is worth a matrix for its lengths.
_MATRIX_WORK = 1 << 28
_INT32_MAX = torch.iinfo(torch.int32).max


class Tiles(NamedTuple):
    """Pairs (i, j) of blocks of 32 points, i <= j, in a fixed order.

    Bit c of ``bits[t, r]`` stands for points 32 i[t] + r and 32 j[t] + c.
    ``counts`` holds the marked pairs per column and per row, ``size`` per tile.
    """
    i: Tensor
    j: Tensor
    bits: Tensor
    counts: Tensor
    size: Tensor


def uses_boxes(n: int) -> bool:
    """Whether there are so many tiles that points should be in spatial order."""
    blocks = triton.cdiv(n, 32)
    return blocks * (blocks + 1) // 2 > ALL_TILES


def _upper(blocks: int, device) -> tuple[Tensor, Tensor]:
    return torch.triu_indices(blocks, blocks, device=device, dtype=torch.int32).unbind()


def _mark(launch, i: Tensor, j: Tensor) -> Tiles:
    """Run a kernel that marks pairs, and drop the tiles without any."""
    count, new = len(i), i.new_empty
    out = new((count, 32)), new((count, 64), dtype=torch.uint8), new(count)
    launch((count,), i, j, *out)
    keep = out[2].nonzero()[:, 0]
    return Tiles(i[keep], j[keep], *(v[keep] for v in out))


@lru_cache(maxsize=None)
def _spread(axes: int, bits: int, device) -> Tensor:
    """Each number below 2**bits with ``axes - 1`` zeros between its bits."""
    value = np.arange(1 << bits, dtype=np.int64)
    out = sum(((value >> b) & 1) << (b * axes) for b in range(bits))
    return torch.from_numpy(out).to(device)


def spatial_order(points: Tensor) -> Tensor:
    """Permutation of the points along a Z-curve through their five widest axes.

    Cells with many points get a finer curve through the widest axes there. They occur in
    very dense parts, and everywhere if there is a distant point.
    """
    n, d = points.shape
    size = min(5, d)
    bits = min(16, 62 // size)
    spread = _spread(size, bits, points.device)
    order = torch.arange(n, device=points.device)
    # The positions to sort, their cells, and the box of each cell.
    at, cell, x = order.clone(), torch.zeros_like(order), points
    low, high = (corner[None] for corner in points.aminmax(dim=0))
    for _ in range(4):
        width, axes = (high.double() - low).topk(size, dim=1)
        scale = ((1 << bits) - 1) / width[:, :1].clamp_min(1e-300)
        y = x.gather(1, axes[cell]).double() - low.gather(1, axes)[cell]
        part = spread[(y * scale[cell]).long()]
        key = part[:, 0]
        for k in range(1, size):
            key = key | (part[:, k] << k)
        key, by = key.sort(stable=True)
        if len(low) > 1:
            cell, again = cell[by].sort(stable=True)
            key, by = key[again], by[again]
        order[at] = order[at[by]]
        new = (key.diff() != 0) | (cell.diff() != 0)
        cell = torch.cat((cell.new_zeros(1), new.cumsum(0)))
        many = cell[32:][cell[32:] == cell[:-32]]
        if not len(many):
            break
        crowded = torch.zeros(int(cell[-1]) + 1, dtype=torch.bool, device=points.device)
        crowded[many] = True
        keep = crowded[cell]
        at, cell = at[keep], (crowded.cumsum(0) - 1)[cell[keep]]
        x = points[order[at]]
        index, box = cell[:, None].expand_as(x), x.new_empty((int(cell[-1]) + 1, d))
        low, high = (box.scatter_reduce(0, index, x, end, include_self=False)
                     for end in ("amin", "amax"))
    return order


def squared(cutoff: float) -> float:
    """The least number whose root is not below the cutoff."""
    square = cutoff * cutoff
    while square and math.sqrt(square) >= cutoff:
        square = math.nextafter(square, 0)
    while math.sqrt(square) < cutoff:
        square = math.nextafter(square, math.inf)
    return square


def _screen(cutoff: float, d: int) -> tuple[float, float]:
    """Float32 squares <= the first bound are edges, > the second are not.

    The cutoff is infinite or near 1.
    """
    # Twice the bound (d + 2) * 2**-24 on the relative error of the sum.
    margin = (d + 4) * 2.0 ** -23
    if cutoff < math.inf and margin > 0.25:
        return -1.0, math.inf
    return cutoff * cutoff * (1 - min(margin, 0.5)), cutoff * cutoff * (1 + margin)


def screened(points: Tensor, cutoff: float) -> tuple[Tensor, float, float]:
    """Coordinates with one row per axis, and the bounds for their squares.

    A power of two scales the cutoff to about 1. In float32 this is exact, except
    for tiny coordinates that cannot matter then. Coordinates that would overflow
    are returned in float64.
    """
    # Distinct float32 numbers differ by at least 2**-149.
    cutoff = max(cutoff, 2.0 ** -149)
    largest = float(points.abs().max())
    exponent = -math.frexp(cutoff if cutoff < math.inf else largest)[1]
    x = points.T.contiguous()
    if max(abs(exponent), exponent + math.frexp(largest)[1]) >= 120:
        x = x.double()
    return x * 2.0 ** exponent, *_screen(cutoff * 2.0 ** exponent, points.shape[1])


def _box_pairs(low: Tensor, high: Tensor, above: float):
    """Pairs of blocks whose bounding boxes are close enough."""
    d, blocks = low.shape
    unused = low.new_zeros(1, dtype=torch.int64)

    def launch(grid, i, j, *out):
        kernels.tile_bits[grid](
            low, high, i, j, *out, unused, blocks, d, above, above, BOXES=True)

    pairs = (v.split(_MAX_TILES) for v in _upper(triton.cdiv(blocks, 32), low.device))
    outer = (_mark(launch, i, j) for i, j in zip(*pairs))
    return map(tile_pairs, _slabs(Tiles(*map(torch.cat, zip(*outer)))))


def _quantize(
    points: Tensor, radius: float, origin: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """INT8 rows, their lower bounds and inverse scales. See ALGORITHM.md, Section 3.1."""
    n, d = points.shape
    q = torch.empty((n, d), device=points.device, dtype=torch.int8)
    bias, inv = points.new_empty(n), points.new_empty(n)
    # Bound the scratch space for float64 even on large clouds.
    batch = (1 << 22) // d
    for start in range(0, n, batch):
        rows = slice(start, start + batch)
        x = points[rows].double()
        if origin is not None:
            x -= origin
        peak = x.abs().amax(1).clamp_min(2.0 ** -26)
        exponent = torch.frexp(peak / 127).exponent
        scale = torch.ldexp(torch.ones_like(peak), exponent)
        x /= scale[:, None]
        rounded = x.round().clamp_(-127, 127)
        q[rows] = rounded
        # Each squared norm is an exact integer. Inflate the allowance for the
        # two float64 sums, then round the per-row threshold outwards.
        norm = rounded.square().sum(1)
        error = (x - rounded).norm(dim=1)
        allowance = 2 * (radius / (2 * scale) + error).square() * (1 + 2.0 ** -30)
        lower = ((norm - allowance) * scale).float()
        bias[rows] = torch.nextafter(lower, torch.full_like(lower, -math.inf))
        inv[rows] = scale.reciprocal()
    return q, bias, inv


def _tensor_pairs(points: Tensor, radius: float) -> tuple[Tensor, Tensor] | None:
    """A superset of the edges, or None to run the ordinary tile search."""
    n, d = points.shape
    if (n < _TENSOR_POINTS or not 256 <= d <= 16_384
            or not 2.0 ** -16 <= radius <= 2.0 ** 16 or points.dtype != torch.float32
            or not points.is_cuda or torch.version.cuda is None
            or torch.cuda.get_device_capability(points.device)[0] < 8):
        return None

    # A block spans four ordinary tiles. Reduce a short final block separately.
    block = 128
    end = n // block * block
    low, high = points[:end].view(-1, block, d).aminmax(dim=1)
    if end < n:
        lo, hi = points[end:].aminmax(dim=0, keepdim=True)
        low, high = torch.cat((low, lo)), torch.cat((high, hi))
    lo, hi = low.amin(0).double(), high.amax(0).double()
    if torch.maximum(hi.max(), -lo.min()) > 2.0 ** 22:
        return None
    scale = 2.0 ** -math.frexp(radius)[1]
    _, above = _screen(radius * scale, d)
    blocks = _box_pairs(low.T.contiguous() * scale, high.T.contiguous() * scale, above)

    # A shared offset can consume all the bits of a row. Shift only axes whose
    # endpoints have the same sign and differ by at most a factor of two.
    # Their midpoint and every subtraction are exact in float64 (Sterbenz).
    origin = torch.where((hi <= 2 * lo) | (lo >= 2 * hi), (lo + hi) / 2, 0.)
    q, bias, inv = _quantize(points, radius, origin if origin.any() else None)
    capacity = min(_MAX_UNCLEAR, max(1 << 20, 64 * n))
    pairs = points.new_empty(capacity, dtype=torch.int64)
    count = pairs.new_zeros(1)
    for i, j in blocks:
        kernels.tensor_pairs[(len(i),)](
            q, bias, inv, i, j, pairs, count, capacity, n, d,
            BLOCK=block, K=64, num_warps=4, num_stages=3, enable_fp_fusion=False)
        # A dense graph or a loose bound can fill the buffer. Discard the whole
        # attempt so no edge is lost and the usual memory checks still apply.
        if int(count) > capacity:
            return None
    pairs = pairs[:int(count)]
    return (pairs // n).int(), (pairs % n).int()


def _pack_pairs(n: int, i: Tensor, j: Tensor) -> Tiles:
    """Restore deterministic tile order and row masks for the graph lookups."""
    blocks = triton.cdiv(n, 32)
    key = (i.long() // 32) * blocks + j // 32
    key, order = key.sort()
    key, tile, size = torch.unique_consecutive(key, return_inverse=True, return_counts=True)
    row, col = i[order] % 32, j[order] % 32
    bits = i.new_zeros((len(key), 32))
    counts = i.new_zeros((len(key), 64), dtype=torch.uint8)
    bits.view(-1).scatter_add_(0, tile * 32 + row, 1 << col)
    one = torch.ones_like(row, dtype=torch.uint8)
    counts.view(-1).scatter_add_(0, tile * 64 + col, one)
    counts.view(-1).scatter_add_(0, tile * 64 + 32 + row, one)
    return Tiles((key // blocks).int(), (key % blocks).int(), bits, counts, size.int())


def near_tiles(
    points: Tensor, limit: float, max_edges: int | None = None,
) -> tuple[Tiles, int, int]:
    """Tiles that mark all edges, the marked pairs, and those that may be no edges.

    Edges have a squared length below ``limit`` in float64. Float32 sums cannot decide pairs
    near it. If there are many, float64 sums do, so that they cannot outnumber the edges by far.
    """
    pairs = _tensor_pairs(points, math.sqrt(limit))
    if pairs is None:
        return _float_tiles(points, limit, max_edges)
    i, j = pairs
    keep = pair_squares(points, i, j, limit).isfinite()
    i, j = i[keep], j[keep]
    check_count(len(i), max_edges)
    return _pack_pairs(len(points), i, j), len(i), 0


def _float_tiles(
    points: Tensor, limit: float, max_edges: int | None,
) -> tuple[Tiles, int, int]:
    """Mark pairs by direct float32 differences, with an exact fallback for ties."""
    n, d = points.shape
    device = points.device
    x, below, above = screened(points, math.sqrt(limit))
    unclear = torch.zeros(1, dtype=torch.int64, device=device)
    blocks = triton.cdiv(n, 32)

    if uses_boxes(n):
        # A gap between boxes has the same relative error as a coordinate difference.
        corners = torch.cat((x, x[:, -1:].expand(-1, 32 * blocks - n)), 1)
        corners = corners.view(d, blocks, 32)
        low, high = corners.amin(2), corners.amax(2)
        tiles = _box_pairs(low, high, above)
    else:
        tiles = [_upper(blocks, device)]
    bound = torch.tensor([limit], dtype=torch.float64, device=device)
    parts, marked, unsure = [], 0, 0
    for i, j in tiles:
        part = _mark(lambda grid, i, j, *out: kernels.tile_bits[grid](
            x, x, i, j, *out, unclear, n, d, below, above, BOXES=False), i, j)
        found = int(unclear)
        if found > _MAX_UNCLEAR:
            part = _mark(lambda grid, *tiles: kernels.exact_bits[grid](
                points.contiguous(), *tiles, bound, n, d, enable_fp_fusion=False),
                part.i, part.j)
            unclear.fill_(unsure)
        else:
            unsure = found
        parts.append(part)
        marked += int(part.size.sum())
        check_count(marked - unsure, max_edges)
    return Tiles(*map(torch.cat, zip(*parts))), marked, unsure


def _slabs(tiles: Tiles):
    """Consecutive parts with about ``_MAX_TILES`` marked pairs."""
    start = tiles.size.cumsum(0) - tiles.size
    # Each tile adds at most 1024 pairs.
    step = max(1, _MAX_TILES - 1024)
    total = int(tiles.size.sum())
    cuts = torch.searchsorted(start, torch.arange(0, total, step, device=start.device))
    cuts = cuts.tolist() + [len(start)]
    for begin, end in zip(cuts, cuts[1:]):
        if begin < end:
            yield Tiles(*(v[begin:end] for v in tiles))


def tile_pairs(tiles: Tiles) -> tuple[Tensor, Tensor]:
    """The marked pairs, tile by tile."""
    stop = tiles.size.cumsum(0)
    total = int(stop[-1]) if len(stop) else 0
    if total > _INT32_MAX:
        raise OverflowError("Edge offsets exceed int32, please set a smaller cutoff")
    i, j = tiles.i.new_empty(total), tiles.i.new_empty(total)
    if total:
        kernels.tile_pairs[(len(stop),)](
            tiles.i, tiles.j, tiles.bits, (stop - tiles.size).int(), i, j)
    return i, j


def tile_distances(x: Tensor, y: Tensor) -> Tensor:
    """Float64 distances for threshold estimation, with the same rounding as edges."""
    m, d = x.shape
    n = len(y)
    out = x.new_empty((m, n), dtype=torch.float64)
    if m and n:
        grid = (triton.cdiv(m, 32), triton.cdiv(n, 32))
        kernels.tile_distances[grid](
            x.contiguous(), y.contiguous(), out, m, n, d, enable_fp_fusion=False)
    return out


def pair_lengths(points: Tensor, i: Tensor, j: Tensor, cutoff: float, squares=False) -> Tensor:
    """Float64 lengths, rounded once to float32, or -1 from the cutoff on."""
    out = points.new_empty(len(i), dtype=torch.float64 if squares else torch.float32)
    if len(i):
        # Triton passes Python floats as float32, so the cutoff goes by pointer.
        cutoff = torch.tensor([cutoff], dtype=torch.float64, device=points.device)
        kernels.pair_lengths[(triton.cdiv(len(i), 128),)](
            points.contiguous(), i.contiguous(), j.contiguous(), out, cutoff,
            len(i), points.shape[1], BLOCK=128, SQUARES=squares, enable_fp_fusion=False)
    return out


def pair_squares(points: Tensor, i: Tensor, j: Tensor, cutoff: float = math.inf) -> Tensor:
    """Float64 squares of the same lengths, infinite from the squared cutoff on."""
    return pair_lengths(points, i, j, cutoff, squares=True)


@lru_cache(maxsize=None)
def _keeps_subnormals() -> bool:
    """Whether kernels can keep subnormal numbers. Older versions of Triton cannot."""
    from triton.backends.nvidia.compiler import CUDAOptions

    return "enable_reflect_ftz" in CUDAOptions.__dataclass_fields__


def free_bytes(device) -> int:
    """GPU memory that is free or cached by PyTorch."""
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return torch.cuda.mem_get_info(device)[0] + cached


def fits_matrix(points: Tensor) -> bool:
    """Whether a matrix of all lengths takes at most a quarter of the free memory."""
    n, d = points.shape
    if n > MATRIX_POINTS or d > _MATRIX_AXES or not _keeps_subnormals():
        return False
    return 16 * n * n <= free_bytes(points.device)


def length_matrix(points: Tensor, cutoff: float) -> Tensor:
    """Symmetric matrix of the lengths below the cutoff, with infinity elsewhere."""
    n, d = points.shape
    if n > MATRIX_POINTS or d > _MATRIX_AXES:
        raise ValueError(f"no matrix of lengths for {n} points with {d} coordinates")
    x = points.T.contiguous()
    i, j = _upper(triton.cdiv(n, 32), points.device)
    out = points.new_empty((n, n))
    # Error of the sum, the root and the reference, see ALGORITHM.md.
    tolerance = (129 + 5 * triton.cdiv(d, 4) + d / 16) * 2.0 ** -48
    # The nearest float32 number decides, except for lengths equal to it.
    nearest = torch.tensor(cutoff, dtype=torch.float32).item()
    capacity = 1 << 20
    while True:
        queue = i.new_empty(capacity)
        count = i.new_zeros(1)
        kernels.tile_lengths[(len(i),)](
            x, i, j, out, queue, count, capacity, n, d, nearest, tolerance,
            num_stages=1, enable_fp_fusion=False, enable_reflect_ftz=False)
        found = int(count)
        if found <= capacity:
            break
        capacity = found
    i, j = queue[:found] // n, queue[:found] % n
    length = pair_lengths(points, i, j, cutoff)
    check_finite(length, cutoff)
    length[length < 0] = math.inf
    out[i, j] = length
    out[j, i] = length
    return out.fill_diagonal_(math.inf)


def lengths(points: Tensor, i: Tensor, j: Tensor, cutoff: float) -> Tensor:
    """Lengths of distinct pairs i < j in float32, infinite from the cutoff on."""
    n, d = points.shape
    if len(i) * d >= _MATRIX_WORK and len(i) >= n * n // 8 and fits_matrix(points):
        return length_matrix(points, cutoff)[i, j]
    length = pair_lengths(points, i, j, cutoff)
    check_finite(length, cutoff)
    return length.masked_fill_(length < 0, math.inf)


def check_finite(length: Tensor, cutoff: float) -> None:
    """Finite float32 points can be farther apart than float32 can express."""
    if cutoff > torch.finfo(torch.float32).max and length.isinf().any():
        raise OverflowError("Rips edge lengths exceed float32")


def check_count(edges: int, max_edges: int | None = None) -> None:
    if max_edges is not None and edges > max_edges:
        raise MemoryError(f"More than {max_edges} edges exceed max_simplices or the memory, "
                          "please set a smaller cutoff")
    # Kernels read up to 32 entries beyond the end of a list, which a mask leaves out.
    if 2 * edges > _INT32_MAX - 32:
        raise OverflowError("Offsets of neighbour lists exceed int32, please set a smaller cutoff")


def edge_list(
    points: Tensor, cutoff: float, max_edges: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """All pairs i < j with a length below the cutoff, in no particular order."""
    n = len(points)
    if n < 2 or cutoff == 0:
        i = torch.empty(0, dtype=torch.int32, device=points.device)
        return i, i, points.new_empty(0)
    order = spatial_order(points) if uses_boxes(n) else None
    x = points if order is None else points[order]
    pairs = _tensor_pairs(x, cutoff)
    if pairs is None:
        tiles, _, unclear = _float_tiles(x, squared(cutoff), max_edges)
        i, j = tile_pairs(tiles)
    else:
        i, j = pairs
        unclear = len(i)
    length = lengths(x, i, j, cutoff)
    if unclear:
        keep = length < math.inf
        i, j, length = i[keep], j[keep], length[keep]
        check_count(len(i), max_edges)
    if order is not None:
        i, j = order[i], order[j]
        i, j = torch.minimum(i, j).int(), torch.maximum(i, j).int()
    return i, j, length
