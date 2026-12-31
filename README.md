# flash-ph

**GPU-accelerated exact Rips and Čech persistent homology**

flash-ph computes exact Vietoris-Rips and Čech persistent homology (H0, H1, H2) over Z/2Z using PyTorch + Triton kernels on NVIDIA GPUs. Use `rips_persistence` for intervals, `rips_persistence_pairs` or `rips_apparent_pairs` for simplex identities, and `rips_decomposition` for sparse boundary matrices. The `RipsComplex` class provides the same queries.

## Install

```bash
# From source (development)
pip install -e ".[dev]"
```

**Requirements:**

| Package | Version | Notes |
|---------|---------|-------|
| Python | >= 3.10 | Tested on 3.11 |
| PyTorch | >= 2.5 | With CUDA (tested: 2.10.0+cu128) |
| Triton | >= 3.1 | Auto-installed with PyTorch (tested: 3.6.0, and the kernels of automatic diagrams with 3.1, 3.2, 3.4 and 3.5) |
| Numba | >= 0.60 | Last part of the reduction, CPU simplex pairs (tested: 0.63.1) |
| NumPy | >= 1.24 | Tested: 2.3.5 |
| SciPy | | Sparse matrices |
| giotto-ph | | Diagrams on the CPU and with `backend="giotto"` |

**Dev extras (for testing and benchmarks):**

| Package | Notes |
|---------|-------|
| pytest | Test runner |
| ripser | CPU reference for parity checks |

## Quick Start

### Functional API

```python
from flash_ph import rips_persistence, auto_threshold
import torch

pts = torch.randn(1000, 10, device="cuda")
thresh = auto_threshold(pts, k=20, percentile=95)
diagrams = rips_persistence(pts, max_edge_length=thresh, max_dim=1)
# diagrams = [H0_tensor, H1_tensor]  -- each (K, 2) float32
```

### GUDHI-style API

```python
from flash_ph import RipsComplex

rips = RipsComplex(points=pts, max_edge_length=thresh)
rips.compute_persistence(max_dim=1)

h1 = rips.persistence_intervals_in_dimension(1)   # numpy (K, 2) float64
betti = rips.betti_numbers()                        # [1, 3]
pbetti = rips.persistent_betti_numbers(0.1, 0.5)   # [1, 2]

# Or compute + return in one call (GUDHI's persistence() pattern)
pairs = rips.persistence(max_dim=1)
# [(0, (0.0, inf)), (1, (0.3, 0.7)), ...]
```

### Reconstructing Rips H2 parents on demand

For a large CUDA graph at a fixed cutoff, request the replay backend when
keeping the complete link forest would take too much memory.

```python
diagrams = rips_persistence(pts, thresh, max_dim=2, backend="replay")
```

Replay retains the ordered graph and reconstructs parents from each
link's first root as needed. It uses a 192 MiB cache and a 64 MiB index.
This bounds only the cached parents. The graph, critical cells, projection
and final reduction need additional space. Replay may be slower and can
use more memory when a stored forest is small. It runs on the input GPU
with CPU reduction of residual rows. It does not schedule other GPUs
or write checkpoints. See [the algorithm](ALGORITHM.md#reconstructing-link-parents).

Above 1,048,576 true edges, Replay can test up to two possible cone
vertices at each endpoint, starting with the shorter prefix. This may
change the chosen forest. Both tests share a temporary index of eight
bytes per candidate pair. The index can increase peak memory and is
skipped if it would exceed a quarter of the available driver memory.
If allocation fails while building or using the index, Replay retries
without it. The retry still needs enough memory for the original scan.

Use a finite cutoff and `max_dim=2`. Replay supports fewer than 131,072
distinct points, fewer than 2^29 candidate pairs and graph degree below
32,768, including candidates later excluded at the cutoff. Very sparse
graphs without a tile index use the ordinary H2 solver. The default
backend remains `auto`.

### Čech persistence

```python
from flash_ph import cech_persistence

h0, h1 = cech_persistence(pts)                                   # full filtration
h0, h1, h2 = cech_persistence(pts, max_radius=0.5, max_dim=2)    # strict cutoff
```

`cech_persistence` computes exact Čech H0, H1 and H2 over Z/2 on CUDA. A simplex
enters at the radius of its minimum enclosing ball, so the filtration has the
homology of the union of balls. Values are radii: an edge enters at half its
length, whereas `rips_persistence` uses the full length. The time mainly grows with the
intrinsic dimension. More coordinates only make each distance slower, up to 64 of them (see
Limits).

The search is the same as for Rips. Without `max_radius`, a graph with a small part of
all pairs is usually enough to find every H1 bar, and the few later pairs that matter are
searched separately. On an A40, 100,000 points near a sphere in space take 0.11 s
without a radius, and 29,339 conformations of a ring of 11 atoms (33 coordinates, 2.5
million edges) take 0.06 s. The slowest inputs are large unbounded clouds of high
intrinsic dimension.

With H2, the graph must have all pairs up to the last H2 death. For uniform points that is
fast: without a radius, 20,000 points in the unit cube take 0.06 s, and 0.23 s in four
dimensions. Set a radius if there are several outliers, distant clusters or a large void. In up to
three dimensions, an alpha complex has the same diagrams and may be faster.

### Simplex pairs

```python
from flash_ph import rips_persistence_pairs, rips_apparent_pairs

h0, h1 = rips_persistence_pairs(pts, max_edge_length=thresh)
apparent_h0, apparent_h1 = rips_apparent_pairs(pts, max_edge_length=thresh)
birth_edges = h1.birth_vertices
death_triangles = h1.death_vertices
```

Each dimension returns a `SimplexPairs` table. For `P` pairs in dimension `d`,
the birth and death tensors have shapes `(P, d+1)` and `(P, d+2)`. They
contain ascending zero-based input vertex indices, use `torch.int32`, and
live on the same device as the point tensor. An all-`-1` death row marks
a birth that survives the truncated filtration. Both queries include
zero-length pairs and sort rows by birth rank.

Use `h1.as_dict()` for a Python lookup keyed by birth vertex tuples. A
value of `None` means an essential birth. A missing key means the simplex
is absent from that table. The conversion copies data to the CPU.

Vertices use input order. Edges use
`(float32 length, colex)` order. Triangles and
tetrahedra use `(maximum edge rank, colex)`. Ties affect simplex identities.
An apparent pair joins a simplex to its earliest cofacet when that simplex
is the cofacet's latest facet. Equal endpoints alone do not imply this.

Both queries accept `max_dim` in `{0, 1, 2}` and work on demand through
`RipsComplex.persistence_pairs()` and `RipsComplex.apparent_pairs()`.
Full CPU H2 pair queries stream one tetrahedron per component of each triangle's ordered link.

### CUDA simplex queries and intervals

```python
import torch
from flash_ph import rips_persistence, rips_persistence_pairs, rips_apparent_pairs

x = torch.randn(40, 3, device="cuda")
bars = rips_persistence(x, 2.0, max_dim=2, backend="gpu")
pairs = rips_persistence_pairs(x, 2.0, max_dim=2)
apparent = rips_apparent_pairs(x, 2.0, max_dim=2)
```

CUDA H0 pairs use the ranked spanning forest. The algorithm contracts
earlier edge ranges to identify the oldest component on each side of
a merge. This avoids reducing a sparse boundary column for every H0 death.

Higher-dimensional CUDA pair queries use Triton to intersect sorted neighbour lists and find
the first qualifying cofacet. The apparent query ends there. Full pairs
use those pivots implicitly, skip provably dependent columns, and reduce
the remaining candidates in batches of at most 65,536 columns. The
filtration, sparse supports and pair tensors stay on the GPU. Dynamic
output sizes and loop decisions require some host synchronization.

CUDA H2 pair queries and explicit CUDA H2 diagrams keep the first extension
in each connected component of a triangle's ordered link. The first
component supplies the implicit apparent pivot. Only the other components
send candidates to sparse reduction. CUDA uses tiled adjacency bitmaps for
edge links of up to 1,024 vertices. Larger links use the original sorted
intersection with first-witness pruning. Both paths preserve the original
simplex identities, including ties. Matrix export keeps every column.

For CUDA H2 intervals, `backend="gpu"` skips vertex tables and streams
triangles. Each edge whose first link vertex joins all others via earlier
edges can be resolved without emitting triangles. Remaining edge links
stay intact in tiles of at most 131,072 + n − 2 triangle keys, eight bytes
per key. Earlier apparent pivots can be recovered from the graph even
after a tile has been released. The graph, pending births, sparse supports
and output still need separate storage. This bound covers only the
triangle keys in one tile.

CUDA H2 pair queries still index the full triangle table, with a limit
of 2,147,483,647 triangles. They avoid the full tetrahedron table and V.
Dense inputs can still require quartic scanning, and reduced columns can
grow. A complete graph on 1,000 vertices has 165,668,499 H2 pairs including
zero-length pairs, about 4.64 GB for the two output tensors alone.

To measure median wall time and peak additional PyTorch allocation on
your GPU, run `python -m flash_ph.bench.bench_gpu_pairs --points 40`.
Add `--intervals-only` to skip the vertex tables. With Triton installed, check the edge and pair kernels on CPU using

```bash
TRITON_INTERPRET=1 python -m pytest -q src/flash_ph/testing/test_edge_tiles.py src/flash_ph/testing/test_gpu_pairs.py
```

### Sparse boundary decomposition

```python
import torch
from flash_ph import RipsComplex

square = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
rips = RipsComplex(square, 1.5)
assert rips.persistence_pairs()[1].as_dict()[(2, 3)] == (1, 2, 3)
dec = rips.decomposition(max_dim=1)
assert dec.D.shape == (14, 14)  # 4 vertices, 6 edges, 4 triangles
assert not ((dec.D @ dec.V - dec.R).data % 2).any()
```

`rips_decomposition(points, max_edge_length, max_dim=1)` and the method
above reduce on the point device. CUDA computes the sparse boundary
and applies parallel column additions to R and V before copying the
results to the host. Both paths return CPU SciPy CSC matrices `D`, `R`, `V` with uint8 entries. Apply arithmetic modulo
two. `V` is unit upper triangular. Each nonempty column of `R` has a distinct
last nonzero row. For column `j` with last row `i`, the pair is
`(dec.simplices[i], dec.simplices[j])`. `dec.filtration` gives the diameters
in the same order. Simplices are interleaved by diameter, then
dimension, then the within-dimension order above.

All columns through dimension `max_dim + 1` are included. Zero columns in
the highest dimension may still die in a larger skeleton. Export is meant
for small complexes. The default limits are `max_simplices=100_000` and
`max_nnz=5_000_000` across all three matrices. Exceeding either raises
`MemoryError`. Temporary storage is additional, and sparse factors can grow
quadratically. Neither the diagram API nor pair queries pay for this export.

## Scope and Guarantees

- **Exact** Vietoris-Rips and Čech persistent homology over Z/2Z.
- **Euclidean metric** from float32 coordinates. Squared differences are summed in float64 and each length is rounded once to float32. It does not depend on the device or coordinate order, except for sums within float64 rounding error of a float32 rounding boundary or the cutoff.
- `max_dim` in {0, 1, 2}. H2 is opt-in (`max_dim=2`). On CUDA, simplex queries and the `gpu` and `giotto` backends require n < 65536 for H2. CPU diagrams can still exceed the giotto-ph simplex index range when many vertices have neighbours. `cech_persistence` requires CUDA.
- **Strict filtration** includes a Rips simplex when its diameter is below `max_edge_length` and a Čech simplex when its minimum enclosing ball has radius below `max_radius`.
- **Diagram queries** return a list of `(K, 2)` float32 tensors of `(birth, death)` pairs. Essential features have `death = inf`.
- **Inputs** must be real, finite NumPy arrays or PyTorch tensors of shape `(n, d)` with `d >= 1`. Coordinates are converted to float32 before distance calculations. Center large-offset float64 coordinates before conversion if float32 would round distinct points together. NumPy inputs move to CUDA when available.
- **Autograd** is disabled for persistence queries. Tensors with `requires_grad=True` are accepted and the returned diagrams are detached.
- **Cutoffs** accept nonnegative values, including positive infinity, and are compared with lengths in float64. A length just below the cutoff can equal it after rounding to float32. Lengths beyond the float32 range raise `OverflowError`. The threshold helpers retain float64 through their distance reductions, independently of the default PyTorch dtype.
- **GPU (CUDA) required** for speed. CPU fallback is available but not the target use case.

For CPU H2 diagrams with more than 121,977 non-isolated vertices, Flash-PH
splits the final graph at articulation vertices. A block above that limit
can still be processed when it has no triangles. A larger block with a
triangle raises `OverflowError`. Try a smaller cutoff in that case.

## Choosing `max_edge_length`

Automatic diagrams on CUDA often need no cutoff, and `math.inf` gives the whole diagram. A cutoff
helps if loops or voids die much later than most others, if there are distant clusters and
`max_dim=2`, with more than 64 coordinates (except for H0), and for all other backends. Two built-in strategies:

- **`auto_threshold(pts, k=20, percentile=95)`** -- returns the 95th percentile of k-nearest-neighbor distances. Keeps the Rips graph sparse; recommended for d > 3 where distance concentration makes the full complex unnecessary.
- **`enclosing_radius(pts)`** -- returns min_x max_y d(x, y). With a strict cutoff, use a threshold above this value to include deaths at the radius. Subsampling gives only an estimate.

Both helpers return distances. An edge exactly at the cutoff is excluded. For example, on the corners of a unit square, `auto_threshold(pts, k=1)` returns 1. Use `math.nextafter(1.0, math.inf)` to include all four sides. For a full diagram, use `math.inf` when feasible.

In high dimensions, pairwise distances concentrate around their mean, so `auto_threshold` with moderate k usually keeps memory and runtime manageable. Classes that live on at the cutoff have infinite death.

## Architecture Overview

For persistence diagrams, the execution path depends on the device and dimension.

- **Edge enumeration** works on tiles of 32 x 32 pairs of points. For more than about 8,000 points, bounding boxes of spatially sorted blocks rule out distant tiles first. One float32 pass marks the pairs that may be edges, prefix sums give their places in the output, and float64 sums decide.
- **Automatic CUDA diagrams** never list all triangles or tetrahedra. One Triton program per edge searches the common neighbours of its ends and keeps only what can end a class. For Rips H1 this uses a theorem of [Koyama et al.](https://arxiv.org/abs/2307.16333), for Rips H2 a spanning forest of the link of each edge, and for Čech the balls without inner points. The GPU then finds the spanning forest of the critical edges for H0, writes the boundaries as sums of births and pairs most of them. One CPU thread reduces what is left.
- **Without a cutoff**, H0 and H1 can start with a graph of short edges. The solver checks later edges for component merges and any remaining H1 deaths. Long loops in thick shapes can make the later Rips search expensive. For H2 the solver can grow the graph until every remaining class has a known fate.
- **Three-dimensional clouds** can use a geometric bound to finish an unbounded Rips H2 or Čech H1/H2 query in one graph. If the solver cannot certify the bound or the graph exceeds the memory budget, it resumes the usual search. For unbounded Čech H2 in four or more dimensions, the solver can also test whether a graph built with a sampled threshold suffices before adding more edges.
- **giotto-ph runs on one thread.** With version 0.2.4 we saw runs on 8 or more threads occasionally lose intervals on a sparse 50,000-point input.
- **Explicit Rips queries on CUDA** use the original graph for `backend="gpu"`, simplex pairs and matrix export. The `giotto` backend tries to collapse edges on CUDA and falls back to collapse in giotto-ph. Simplex queries on both CPU and CUDA keep zero-length pairs.

All Triton kernels pay a one-time JIT compilation cost on first invocation (see Warmup below).

## Benchmarks

### Automatic diagrams on an A40

| Points | Cutoff | Rips H0-H1 | Rips H0-H2 | Čech H0-H1 | Čech H0-H2 |
|---|---:|---:|---:|---:|---:|
| sphere with noise, 1,000 points | none | 8 ms | 15 ms | 10 ms | 27 ms |
| sphere with noise, 100,000 points | none | 270 ms |  | 110 ms |  |
| plane, normal distribution, 100,000 points | none | 116 ms |  | 125 ms |  |
| torus in 4D, 5,000 points | 0.25 | 7 ms | 10 ms | 9 ms | 13 ms |
| torus in 4D, 200,000 points | 0.04 | 18 ms | 23 ms | 22 ms | 51 ms |
| cube, 20,000 points | 0.12 | 13 ms | 18 ms | 16 ms | 44 ms |
| cube, 100,000 points | 0.06 | 27 ms | 39 ms | 33 ms | 149 ms |
| 5D cube, 5,000 points | 0.45 | 11 ms | 17 ms | 14 ms | 107 ms |
| 9D cube, 1,000 points | 0.9 | 6 ms | 15 ms | 10 ms | 40 ms |
| cube, 20,000 points | none | 16 ms | 116 ms | 23 ms | 58 ms |
| 4D cube, 20,000 points | none | 48 ms | 1407 ms | 38 ms | 230 ms |

These are medians after a first call, which compiles the kernels, with 16 CPU threads
available. Čech diagrams use half of the cutoff as radius, so both filtrations have the
same edges. Run them with

```bash
python -m flash_ph.bench.bench_automatic
```

### Comparing H2 backends at fixed density

```bash
python -m flash_ph.bench.bench_crossover --density 0.23 --points 64 128 256 512
```

This compares CPU diagrams, CUDA `auto`, and
CUDA `gpu` with sparse reduction on nested Clifford torus samples. The
benchmark checks intervals against the CPU result, reports median time
after warm-up and measures peak additional PyTorch allocation on CUDA.
Each row includes actual edge density and full graph clique counts.
Pruning can avoid processing many of those cliques. The fastest backend
depends on the input, memory available and reduction work.

Use `--cutoff 1.1` in place of `--density 0.23` to hold the scale fixed.
Use `--cpu-only` for the CPU baseline and counts. Add `--tile-stats` to
predict the explicit CUDA path's active triangle count, number of tiles
and largest tile from the CPU graph. Multiply `max_tile_rows` by eight
for the largest tile's key storage in bytes. The separate
`extra_cuda_MiB` column measures peak additional PyTorch allocation on
hardware. Start small. Density selection uses pairwise distances on CPU
and counting visits every triangle outside the timed region.

### Limits

| Constraint | Limit | Reason |
|-----------|-------|--------|
| Edges | fewer than 2^30 | int32 offsets of the neighbour lists |
| Neighbours | 32,768 earlier ones at one end of each edge | Widest Triton program. Near neighbours or bit rows settle most edges without this limit. Otherwise `MemoryError` is raised. |
| Coordinates | 64 for a part of all pairs | With more, the graph has all pairs below the cutoff from the start. Without a cutoff, that fits about 20,000 points on 48 GB. H0 alone has no such limit. |
| n for CUDA H2 simplex queries and `gpu` or `giotto` diagrams | < 65,536 | 16-bit vertex packing in int64 keys |
| n for CUDA H2 replay | < 131,072 distinct points | 17 bits for a root plus one |
| GPU memory | about 140 bytes per edge for ordinary graphs | Neighbour lists and their search. Without a cutoff, only a part of the pairs becomes edges. |

## Related Work

flash-ph builds on and complements several lines of work in computational persistent homology:

| Method | Year | Key Idea | GPU? | Sparsity Structure |
|--------|------|----------|------|--------------------|
| **Ripser** (Bauer) | 2021 | Cohomology + apparent pairs (~98% of columns) | No | Implicit coboundary matrix |
| **Ripser++** (Zhang et al.) | 2020 | GPU apparent pair detection via hashmap | CUDA | Dense distance matrix → GPU hashmap |
| **giotto-ph** (Burella Perez et al.) | 2021 | Lockfree parallel C++ + edge collapse | No (multicore) | Edge collapse on 1-skeleton |
| **Edge Collapse** (Boissonnat & Pritam) | 2020 | Remove dominated edges preserving PH | No | Graph-only preprocessing |
| **Reduced Rips** (Koyama et al.) | 2023 | H1 needs one triangle per connected component of an edge's link | No | Subset of the triangles |
| **SpecSeq++** | 2025 | GPU-parallel boundary matrix reduction via spectral sequences | CUDA | Dynamic block partition of boundary matrix |
| **Sparse Rips** (Sheehy; Cavanna et al.) | 2013/2015 | O(n)-size approximate filtration via greedy nets | No | Geometric net-based sparsification |
| **Flood Complex** | 2025 | Delaunay of landmarks + ball flooding | PyTorch | Witness-based subcomplex |
| **flash-ph** | 2025 | One GPU program per edge finds the few simplices that matter, for Rips and Čech | **Triton** | **Neighbour lists of a part of all pairs** |

**What flash-ph contributes that no prior method does:**
- GPU edge enumeration (Triton) that skips distant tiles, screens the others in one pass and derives the neighbour lists for H1 without a global sort of the adjacency
- Exactly rounded lengths from float32 arithmetic on GPUs with slow float64
- Links of all edges searched on the GPU, for H1 and H2 of Rips and Čech filtrations, and for H1 also the pairs that no graph has to hold
- Exact parallel edge collapse on the GPU (Triton) for the giotto-ph backend

The CUDA boundary reducer uses simultaneous additions from the first
column with each pivot. See [ALGORITHM.md](ALGORITHM.md) for the order
and the exact pruning criterion.

## Warmup

The first call to `rips_persistence` or `cech_persistence` pays Triton JIT compilation costs, plus Numba for the reduction. That takes about 5 to 15 seconds for each kind of diagram, and later inputs with longer neighbour lists compile a few more kernels. Other calls reuse cached kernels, also from earlier processes. All benchmark numbers exclude warmup.

## Run the current benchmarks

```bash
pip install -e ".[dev]"
python -m flash_ph.bench.bench_persistence
```

## License

MIT
