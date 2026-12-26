# flash-ph

**GPU-accelerated exact Rips persistent homology**

flash-ph computes exact Vietoris-Rips persistent homology (H0, H1, H2) over Z/2Z using PyTorch + Triton kernels on NVIDIA GPUs. Use `rips_persistence` for intervals, `rips_persistence_pairs` or `rips_apparent_pairs` for simplex identities, and `rips_decomposition` for sparse boundary matrices. The `RipsComplex` class provides the same queries.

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
| Triton | >= 3.0 | Auto-installed with PyTorch (tested: 3.6.0) |
| Numba | >= 0.60 | CPU fallback for cohomology reduction (tested: 0.63.1) |
| NumPy | >= 1.24 | Tested: 2.3.5 |
| SciPy | | Sparse matrices |
| giotto-ph | | Diagram reduction on CPU and in the automatic CUDA path |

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

### Čech persistence

```python
from flash_ph import cech_persistence

h0, h1 = cech_persistence(pts)                    # full filtration
h0, h1 = cech_persistence(pts, max_radius=0.5)    # strict cutoff
```

`cech_persistence` computes exact Čech H0 and H1 over Z/2 on CUDA. A simplex
enters at the radius of its minimum enclosing ball, so the filtration has the
homology of the union of balls. Values are radii: an edge enters at half its
length, whereas `rips_persistence` uses the full length. The ambient dimension
hardly matters, but time grows with the intrinsic dimension.

Small clouds use dense distance matrices. Above 2,000 points with a radius, or
5,000 without, the search works from coordinates and stores only the few pairs
and triangles that can matter. Set `max_radius` for large clouds. On an A40,
100,000 points near a surface in 50 dimensions take 1.4 s and 2.3 GB at a radius
where each point has about 900 neighbours. Unbounded clouds of high intrinsic
dimension still use matrices up to 16,000 points and get slow beyond that.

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

Vertices use input order. Edges use the stable
`(float32 length, low 32 bits of colex)` order. Triangles and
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

- **Exact** Vietoris-Rips persistent homology over Z/2Z.
- **Euclidean metric** from float32 coordinates. Squared differences are summed in float64 and each length is rounded once to float32. It does not depend on the device or coordinate order, except for sums within float64 rounding error of a float32 rounding boundary.
- `max_dim` in {0, 1, 2}. H2 is opt-in (`max_dim=2`) and requires n < 65536.
- **Strict filtration**: only simplices with diameter < `max_edge_length` are included.
- **Output format**: list of `(K, 2)` float32 tensors of `(birth, death)` pairs. Essential features have `death = inf`.
- **Inputs** must be real, finite NumPy arrays or PyTorch tensors of shape `(n, d)` with `d >= 1`. Coordinates are converted to float32 before distance calculations. Center large-offset float64 coordinates before conversion if float32 would round distinct points together. NumPy inputs move to CUDA when available.
- **Autograd** is disabled for persistence queries. Tensors with `requires_grad=True` are accepted and the returned diagrams are detached.
- **Cutoffs** accept nonnegative values, including positive infinity, and are compared with lengths in float64. A length just below the cutoff can equal it after rounding to float32. Lengths beyond the float32 range raise `OverflowError`. The threshold helpers use direct differences within each distance tile to reduce cancellation at large coordinate offsets.
- **GPU (CUDA) required** for speed. CPU fallback is available but not the target use case.

## Choosing `max_edge_length`

Two built-in strategies:

- **`auto_threshold(pts, k=20, percentile=95)`** -- returns the 95th percentile of k-nearest-neighbor distances. Keeps the Rips graph sparse; recommended for d > 3 where distance concentration makes the full complex unnecessary.
- **`enclosing_radius(pts)`** -- returns min_x max_y d(x, y). With the strict cutoff, use a threshold above this value to include features dying at the radius. Subsampling gives only an estimate.

In high dimensions, pairwise distances concentrate around their mean, so `auto_threshold` with moderate k is usually sufficient to capture all relevant features while keeping memory and runtime manageable.

## Architecture Overview

For persistence diagrams, the execution path depends on the device and dimension.

- **Edge enumeration** processes the upper triangle of the distance grid in slabs. Two int32 buffers for tile counts and prefixes use at most 8 MiB plus 8 bytes together, excluding outputs and temporary storage used by PyTorch. Large grids recompute counts for each slab. Distance work remains quadratic in the number of points.
- **H0** uses the Borůvka spanning forest with edge ranks as weights. Each round contracts all selected edges, including conflicting proposals for the same root. For diagrams, graphs of up to 524,288 edges use a union-find on the CPU instead, which avoids the device synchronizations and gives the same forest.
- **Automatic CUDA diagrams** collapse edges with a Triton kernel, then reduce H1 and H2 with giotto-ph. If more than half of the edges survive, H1 uses a native reducer on the original graph instead. H1 requests also skip long edges that can no longer change the diagram. Graphs with a vertex degree above 2,048 use the serial giotto-ph collapse. CPU diagrams use giotto-ph for both steps.
- **giotto-ph runs on one thread.** With version 0.2.4 we saw runs on 8 or more threads occasionally lose intervals on a sparse 50,000-point input.
- **Explicit CUDA diagrams** with `backend="gpu"`, simplex queries and matrix export use the original graph without collapse. The timings below predate the sparse GPU reduction path.

All Triton kernels pay a one-time JIT compilation cost on first invocation (see Warmup below).

## Benchmarks

### Comparing H2 backends at fixed density

```bash
python -m flash_ph.bench.bench_crossover --density 0.23 --points 64 128 256 512
```

This compares CPU diagrams, CUDA `auto` with giotto-ph reduction, and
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

### Historical end-to-end measurements

The following A100-80GB results used the earlier automatic H0+H1+H2
pipeline and an eight-thread giotto-ph baseline. They predate the bounded
edge workspace, explicit GPU reduction and current parity checks. Cutoffs
change with point count, so graph density and the number of higher simplices
also change.

| Config | Threshold | flash-ph | ripser | giotto-ph | vs ripser | vs giotto-ph |
|--------|-----------|----------|--------|-----------|-----------|--------------|
| n=500 d=10 | 2.8 | 73 ms | 134 ms | 100 ms | 1.8x | 1.4x |
| n=1K d=10 | 2.5 | 68 ms | 218 ms | 153 ms | 3.2x | 2.2x |
| n=2K d=10 | 2.2 | 69 ms | 372 ms | 280 ms | 5.4x | 4.0x |
| n=5K d=10 | 1.8 | 61 ms | 1,259 ms | 535 ms | 20.5x | 8.7x |
| n=10K d=10 | 1.6 | 49 ms | 4,938 ms | 1,409 ms | 101x | 29x |
| n=20K d=10 | 1.4 | 43 ms | 19,161 ms | 3,406 ms | 445x | 79x |
| n=500 d=50 | 8.0 | 21 ms | 24 ms | 134 ms | 1.1x | 6.2x |
| n=1K d=50 | 7.5 | 17 ms | 35 ms | 158 ms | 2.0x | 9.2x |

The current comparison scripts give each baseline the same point cloud.
The giotto-ph baseline uses `n_threads=-1` and edge collapse. Each timed result is
checked against Ripser outside the timing window. The checks preserve
multiplicity, compare finite endpoints and essential births with absolute
tolerance `1e-4`, and ignore only exact diagonal bars. At a cutoff tie,
Ripser can include an edge that flash-ph excludes. Use identical prefiltered
graphs to isolate reduction parity in that case.

### Historical scaling (H0+H1, A100-80GB)

How large can flash-ph go? The practical limit is **n x graph density**, not n alone. flash-ph targets d >= 4, where Alpha complexes are unavailable and Rips is the standard approach.

**High-dimensional data (sparse regime — flash-ph sweet spot):**

In d >= 10, distance concentration keeps the Rips graph naturally sparse at moderate thresholds. This is where flash-ph scales to very large n:

| n | d | threshold | edges | time | GPU mem |
|---|---|-----------|-------|------|---------|
| 10K | 10 | 1.60 | 26K | 19ms | 19MB |
| 100K | 10 | 1.10 | 81K | 114ms | 266MB |
| 500K | 10 | 0.90 | 298K | 2.0s | 6.5GB |
| 50K | 50 | 6.20 | 31K | 134ms | 75MB |
| 200K | 50 | 6.00 | 176K | 1.7s | 1.1GB |

**d=4 with sparse thresholds** (local structure, not full manifold topology):

| n | threshold | edges | time | GPU mem |
|---|-----------|-------|------|---------|
| 50K | 0.35 | 566K | 942ms | 857MB |
| 200K | 0.23 | 1.7M | 3.3s | 2.0GB |
| 500K | 0.15 | 2.0M | 3.0s | 6.5GB |
| **1M** | **0.11** | **2.3M** | **4.9s** | **26GB** |

**Important: manifolds vs random data.** The n=1M result above uses random Gaussian data with a sparse threshold. For **low-dimensional manifolds** (e.g., Clifford torus T² in R⁴) where capturing topology requires a large threshold, the Rips graph is much denser:

| Data | n | threshold | edges | density | H1 correct? |
|------|---|-----------|-------|---------|-------------|
| Clifford torus | 500 | 1.10 | 29K | 23% | Yes (H1_ess=2) |
| Clifford torus | 1,000 | 1.10 | 117K | 23% | Yes (H1_ess=2) |
| Clifford torus | 2,000 | 1.10 | — | 23% | Triangle count exceeds 42M |

On a 2D manifold, edge density is **fixed by the threshold** (not by n), so E grows as O(n²) at any topology-preserving threshold. This is a fundamental limitation of Rips complexes, not specific to flash-ph — ripser and giotto-ph hit the same wall. For large-scale manifold data, use the **Flood complex** (available in flash-tda) or **Alpha complex** (d <= 3) instead.

**Implementation limits and historical examples**

| Constraint | Limit | Reason |
|-----------|-------|--------|
| n for H2 | < 65,536 | 16-bit vertex packing in int64 keys |
| Native H1 enumeration | ≤ 10,000,000 triangles | Applies to the native H1 reducer, which automatic CUDA diagrams use when few edges collapse. Larger triangle counts then fall back to giotto-ph. CPU simplex-pair queries have no triangle limit, but raise `MemoryError` if stored columns exceed 100 million entries. The explicit GPU link scanner has separate limits. |
| GPU memory | Device dependent | Account for the graph, requested outputs, support growth and temporary storage. |
| High-d random data | **~1M points** | 5s, 26GB on A100-80GB (d=4, sparse threshold) |
| Low-d manifold (topology-preserving) | **~1K points** | Density fixed by manifold geometry |

## Related Work

flash-ph builds on and complements several lines of work in computational persistent homology:

| Method | Year | Key Idea | GPU? | Sparsity Structure |
|--------|------|----------|------|--------------------|
| **Ripser** (Bauer) | 2021 | Cohomology + apparent pairs (~98% of columns) | No | Implicit coboundary matrix |
| **Ripser++** (Zhang et al.) | 2020 | GPU apparent pair detection via hashmap | CUDA | Dense distance matrix → GPU hashmap |
| **giotto-ph** (Burella Perez et al.) | 2021 | Lockfree parallel C++ + edge collapse | No (multicore) | Edge collapse on 1-skeleton |
| **Edge Collapse** (Boissonnat & Pritam) | 2020 | Remove dominated edges preserving PH | No | Graph-only preprocessing |
| **SpecSeq++** | 2025 | GPU-parallel boundary matrix reduction via spectral sequences | CUDA | Dynamic block partition of boundary matrix |
| **Sparse Rips** (Sheehy; Cavanna et al.) | 2013/2015 | O(n)-size approximate filtration via greedy nets | No | Geometric net-based sparsification |
| **Flood Complex** | 2025 | Delaunay of landmarks + ball flooding | PyTorch | Witness-based subcomplex |
| **flash-ph** | 2025 | GPU sparse edge enum + edge collapse + apparent pairs | **Triton** | **Thresholded sparse COO/CSR** |

**What flash-ph contributes that no prior method does:**
- GPU edge enumeration (Triton) that produces a pre-thresholded sparse COO — never materializes the full O(n²) distance matrix
- GPU Boruvka MST for H0 (parallel union-find)
- Exact parallel edge collapse on the GPU (Triton), so giotto-ph only reduces the collapsed graph

The CUDA boundary reducer uses simultaneous additions from the first
column with each pivot. See [ALGORITHM.md](ALGORITHM.md) for the order
and the exact pruning criterion.

## Warmup

The first call to `rips_persistence` pays Triton JIT compilation costs, plus Numba for the native H1 reducer and CPU simplex pairs (typically 5--15 seconds depending on GPU and kernel configuration). Subsequent calls reuse cached kernels. All benchmark numbers above exclude warmup.

## Run the current benchmarks

```bash
pip install -e ".[dev]"
python -m flash_ph.bench.bench_persistence
```

## License

MIT
