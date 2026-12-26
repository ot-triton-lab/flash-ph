# flash-ph: Algorithm Design and Theory

## 1. Background: Vietoris-Rips Persistent Homology

Given a point cloud $X = \{x_1, \dots, x_n\} \subset \mathbb{R}^d$ and a threshold $\varepsilon > 0$, the **Vietoris-Rips complex** $\mathrm{VR}(X, \varepsilon)$ is the simplicial complex where a $k$-simplex $[v_0, \dots, v_k]$ is included iff all pairwise distances $d(v_i, v_j) < \varepsilon$. This strict cutoff excludes edges at exactly $\varepsilon$. Ripser uses an inclusive cutoff.

**Persistent homology** tracks how homology groups $H_k$ change as $\varepsilon$ increases from 0 to some maximum threshold. Each topological feature (connected component, loop, void) is born at some $\varepsilon_b$ and dies at $\varepsilon_d$, recorded as a bar $(b, d)$ in the **persistence diagram**.

- **H0**: connected components. Born when a vertex appears, dies when two components merge.
- **H1**: loops/tunnels. Born when a cycle forms that doesn't bound a filled region.
- **H2**: voids/cavities. Born when a void is enclosed.

### Computational Complexity

The naive approach builds the full filtration (all simplices ordered by diameter) and applies the **persistence algorithm** — essentially column reduction on the boundary matrix. For $n$ points:

- Number of edges: $\binom{n}{2} = O(n^2)$
- Number of triangles: $\binom{n}{3} = O(n^3)$
- Number of tetrahedra: $\binom{n}{4} = O(n^4)$
- Reduction work also depends on the number of pivot collisions and the growth of column supports. Clique counts alone do not bound the cost per column.

This is why persistent homology is expensive. The art is in **never building most of this**.

## 2. Ripser's Key Insights (What We Build On)

Ripser (Bauer, 2021) introduced three optimizations that made Rips persistence practical:

### 2.1 Cohomology Instead of Homology

The persistence algorithm can be run on the **coboundary** matrix (cohomology) instead of the boundary matrix (homology). The algebraic result is identical (persistence diagrams match), but the computational structure differs:

- **Homology H1**: reduces over triangle columns (cofacets of edges). There are $T$ triangles.
- **Cohomology H1**: reduces over edge columns (faces of triangles). There are $E$ edges.

Since $T \gg E$ in typical Rips complexes (e.g., $T = 354K$ vs $E = 33K$ for a 1024-point O(3) dataset), cohomology processes far fewer columns.

**The pivot convention reverses**: in cohomology, the pivot is the **smallest** element (lowest filtration cofacet), not the largest. This is the dual of the standard homology reduction.

### 2.2 Apparent Pairs (~98% of Columns)

An edge $e$ and triangle $t$ form an **apparent pair** when both conditions hold.

1. $t$ is the earliest cofacet of $e$ under the full simplex order.
2. $e$ is the latest facet of $t$ under the same order.

If both conditions hold, $e$ and $t$ form a persistence pair without any column reduction — we know immediately that $e$ creates a cycle at birth and $t$ fills it at death.

In practice, **~98% of edges** in a Rips complex are apparent pairs. Only ~2% require actual column reduction. This is why ripser is fast: it avoids almost all matrix algebra.

### 2.3 Edge Collapse

Before column reduction, the complex can be simplified by **edge collapse**: removing edges that provably don't affect persistence. giotto-ph implements this as a preprocessing step that can reduce the edge count by 66-86%.

## 3. flash-ph Pipeline: GPU Acceleration

The automatic CUDA diagram pipeline runs edge enumeration, forest construction and edge collapse on the GPU, then reduces the collapsed graph with giotto-ph on the CPU. Explicit GPU queries use the original graph and the sparse column operations described in Section 8.

```
                    ┌─────────────────────────────────┐
                    │        Point Cloud (GPU)         │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
         Stage 1    │   Triton Edge Kernel             │  O((n/B)²) tiles
                    │   threshold: dist < ε            │  sparse output
                    │   → E edges, CSR adjacency       │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
         Stage 2    │   GPU Boruvka MST                │  O(log n) selection rounds
                    │   parallel union-find            │  → H0 diagram
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
         Stage 4    │   Triton Edge Collapse           │  blocks of descending
                    │   exact, parallel within a block │  edge rank
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │   COO matrix → giotto-ph (CPU)   │  one thread
                    │   collapse_edges=False           │  → H1, H2 diagrams
                    └─────────────────────────────────┘
```

### Stage 1: GPU Edge Enumeration

Triton computes Euclidean distances in $32 \times 32$ tiles.
Only entries with $i < j$ and $d(x_i,x_j) < \varepsilon$ qualify. The kernels
sum squares in float32 and repeat a tile in float64 only if a pair lies within
the rounding error of the cutoff. The lengths of the emitted edges are then
computed in float64.
The kernel visits the upper triangle in row-major slabs of at most
$2^{20}$ tiles. A slab can cover several rows or part of one wide row.

1. Count each tile's qualifying edges and sum the slab totals in int64 on the device.
2. Read the total once and check the edge budget and CSR index capacity before allocating output.
3. For a single slab, reuse its counts. For larger grids, recount each slab and scan its counts with the preceding slab's end offset. This keeps the offsets on device and preserves tile order.
4. Skip empty tiles during emission. Within each remaining tile, a prefix scan assigns distinct output positions to qualifying pairs.

Sorting the edges gives their filtration ranks. A CSR adjacency table stores
each edge in both endpoint rows, with neighbours sorted by vertex index.

### Stage 2: Borůvka spanning forest and H0 pairs

Diagram queries on graphs of up to 524,288 edges copy the ranked edges to the host
and run Kruskal's algorithm there. Ranks are unique, so the forest is the same.
Larger graphs and CUDA pair queries use the device algorithm below.

Each component nominates its lowest-ranked crossing edge. Unique ranks
make the distinct nominations a forest. In any proposed cycle, the
highest-ranked edge would have a lower-ranked alternative at each endpoint.

Several nominated edges may try to merge the same higher-numbered root
into different lower roots. A minimum reduction accepts one target at a
time. After pointer jumping, the algorithm retries any nominated edges
whose endpoints still differ. Only after all nominated edges have been
contracted does the next selection round begin. Each active component
merges with at least one other component, giving $O(\log n)$ selection
rounds. Contraction within a round can take multiple passes. The algorithm
stops when one component remains or no edge crosses between components.

For the H0 diagram, each forest edge contributes a finite death and each
surviving component an infinite interval. Pair queries also need the
identity of the dying vertex. The elder rule keeps the smallest vertex
of each merged component. CPU queries replay the forest in rank order.

CUDA pair queries split the sorted forest edges into progressively
smaller ranges. At each level the endpoints represent the oldest vertices
after all edges before their range. Contracting the left half updates the
endpoints in the right half only. A distinct offset per range lets these
contractions run together. At singleton ranges the larger representative
dies at that edge. If every larger endpoint is distinct, the algorithm
can assign those deaths directly.

### Stage 3a: Triton Triangle Enumeration

**Problem**: enumerate all triangles in the Rips complex with their maximum edge rank.

**Algorithm**: CSR merge-intersection. For each edge $(i,j)$:

```
For each edge (i,j):
    N(i) = neighbors of i (from CSR adjacency)
    N(j) = neighbors of j (from CSR adjacency)
    Triangles = {(i,j,k) : k ∈ N(i) ∩ N(j), k > j}
```

The intersection $N(i) \cap N(j)$ is computed via merge of sorted adjacency lists — a classic CSR operation.

**Triton implementation**:
- BLOCK_E=128 edges per Triton program
- Masked neighbour loads from the two adjacency rows
- Merge-intersection via two-pointer scan
- Outputs: triangle vertices $(v_0, v_1, v_2)$ and max edge rank

**Why Triton, not just PyTorch?** The merge-intersection has data-dependent control flow (pointer advances depend on comparison results). PyTorch has no efficient primitive for this. The Triton kernel expresses it naturally with `tl.where` and masked loads.

### Stage 3b: GPU Apparent Pair Pre-Detection

The native H1 reduction builds a list of incident triangle ranks for
each edge, sorted in ascending order. For each edge outside the forest,
it takes the first incident triangle and compares the triangle's maximum
edge rank with the edge's own rank. Every match is an apparent pair.

The standalone H1 apparent query can skip triangle enumeration. For a
fixed edge uv, find the first common neighbour w for which both uw and vw
rank below uv. This makes uv the last edge. The first qualifying w in
vertex order gives the earliest triangle in colex order for this edge.
The scan needs no spanning forest, since an edge with this witness cannot
be a forest edge. The CUDA simplex query runs the intersection to its
first match or exhaustion, with no fixed degree cap.

### Stage 3c: Residual Column Reduction on the CPU

`rips_h1_gpu_native` reduces the edges that are not apparent pairs. Automatic
H1 diagrams use it when more than half of the edges survive the collapse in
Stage 4, as in high-dimensional random data. They also use it when more than
3,810,779 vertices have an edge, because giotto-ph's int64 triangle indices
overflow there. In that case the explicit GPU reducer replaces giotto-ph as
the fallback.

```
For each edge e outside the forest that is not apparent (in reverse filtration order):
    column = coboundary of e
    While column has a pivot that collides with an existing column:
        XOR with the existing column (Z/2Z coefficients)
    If column is non-zero:
        Record pivot as a persistence pair
    Else:
        e is an essential feature (never killed)
```

For diagrams, the working column is a bit set over all triangles under a
64-ary tree of occupancy words (Bauer, Kerber, Reininghaus and Wagner, PHAT).
An XOR flips one bit per entry of the added column, and finding the pivot reads
one word per tree level. The working column is never merged or copied during
the reduction. Apparent columns are read directly from the cofacet table, so
only reduced columns are stored.

The cost depends on the topology and no static metric predicts it. `auto`
therefore stops once it has added more than 200 entries per edge of the graph,
checked after each added column, and reduces the collapsed graph with giotto-ph. It does the same above 10,000,000 triangles.
The limit counts work, not time, so the choice is reproducible.

CPU simplex-pair queries keep the merge-based Numba reducer, which combines
sorted supports by symmetric difference. It has no work limit, but raises
`MemoryError` if stored columns exceed 100 million entries.

### Stage 3d: Stopping H1 Early (Automatic Diagrams)

An edge that closes a triangle when it enters starts no H1 interval. Let $L$ be
the last edge that closes none. After $L$, H1 classes can only die. If a prefix
of the filtration contains $L$, includes every edge tied with its last one and
has no essential H1 class, its H1 diagram is therefore the full one.

`auto` finds $L$ by scanning witnesses from the longest edge back, which ends
within 1,024 edges on most sparse graphs. It then tries prefixes of $2(L+1)$,
$4(L+1)$ and 60% of the edges, and falls back to all edges. The later sizes are
used only if the previous one is at most 30%. Nothing is tried if $2(L+1)$ exceeds 60%.

A complete graph on 1,000 random points on the sphere needs about 3% of its
edges. If a loop survives to the cutoff, every attempt is wasted work. The rule
holds for H1 only, so H1 + H2 requests always use all edges.

### Stage 4: Edge Collapse and giotto-ph Reduction (Automatic Diagrams)

At time $t$, edge $uv$ is dominated if one common neighbour is adjacent to
every other common neighbour. While the edge stays dominated its insertion
can be postponed without changing persistence. An edge that stays dominated
from its insertion onward can be deleted.

giotto-ph applies this rule serially. The Triton kernel instead takes
blocks of descending edge rank. The first pass uses about 64 blocks per
graph, of at least 1,024 edges except for the last:

1. One program per edge finds how far that edge can be postponed, using binary searches in the sorted CSR rows. No $n \times n$ table is needed.
2. No edge of the current block may support the domination of another. Its earliest possible time still counts as a neighbour arrival.
3. Each decision therefore stays valid after any subset of the others, so applying the block at once equals applying its edges one after another.
4. Each edge tries at most eight supporting neighbours. Stopping early only leaves collapses unused.
5. Consecutive ranks can hold a whole clique, for example with tied distances, and then no edge finds support outside its block. If more than half of the edges survive, a second pass forms blocks by lower endpoint instead.

The diagrams are exact, but the collapsed graph can keep more edges than
the serial result. Graphs with at most 512 edges form a single block and
are not collapsed. Graphs with a vertex degree above 2,048 skip the kernel
and use giotto-ph's own collapse.

For H1, if more than half of the edges survive, `auto` uses Stage 3c on the
original graph. Otherwise the surviving edges form a COO matrix for
`gph.ripser_parallel`, without isolated vertices. It runs on one thread. With giotto-ph 0.2.4 we saw runs on 8 or more threads
occasionally lose intervals on a sparse 50,000-point input.

## 3b. Čech H0 and H1

`cech_persistence` uses the squared diameter of the minimum enclosing ball as
filtration value $v$. It keeps only edges and triangles that can matter.

1. **Critical edges.** If a point $m$ lies inside the ball of $pq$, triangle
   $pqm$ enters together with $pq$, so $pq$ is replaced by the path $pm + mq$
   of shorter edges. The remaining edges form the Gabriel graph, which contains
   the minimum spanning forest (Bjerkevik, Giunti, Schenfisch and Scolamiero, 2026).
2. **Obtuse triangles.** If $r$ is inside the ball of $pq$, the replacement above
   turns the boundary of $pqr$ into those of $prm$ and $qrm$, which have smaller values.
3. **Redundant triangles.** If $v(pqc)$, $v(prc)$ and $v(qrc)$ are all below
   $v(pqr)$ for some point $c$, the three boundaries add up to that of $pqr$.
   Strict inequality makes the removals well founded, in any order. Every point
   inside the ball of an acute triangle is such a $c$.
4. **Pairs without triangles.** A non-obtuse triangle with longest edge $pq$ has
   its circumcentre within $|pq|/\sqrt{12}$ of the midpoint of $pq$. If one point
   is inside all balls through $p$ and $q$ centred there, $pq$ needs no scan.

Triton kernels test all pairs, all third points and all $c$ in float32, and drop
a simplex only beyond the rounding error. If edges below the cutoff differ in length
by more than about $10^{24}$, the matrix is rescaled for the short ones, so that their
squares do not underflow. Float64 confirms every inner point. Keeping a redundant simplex does not
change the diagram. On 1,000 points near the 19-sphere, 21.1 million empty acute
triangles shrink to about 393,000 for 324,650 classes.

The boundary matrix of the remaining triangles is reduced as in Rips H1: forest
edges are dropped, apparent pairs are found on CUDA, and the bit-tree reducer
handles the other edges. Rips edge collapse and the early stop for H1 do not
apply, since they need the value of a triangle to be its longest edge.

The pair scan is $O(n^3)$ in the worst case but usually ends early for data of
low intrinsic dimension. The matrices take $O(n^2)$ memory. Triangles can take more,
up to $O(n^3)$ for many cocircular points, since rule 3 needs strictly smaller values.

### Search without a distance matrix

Larger clouds apply the same rules to coordinates and store only pairs that
survive rule 4, plus the needed triangles (`cech_stream.py`).

1. **Order.** Median splits along principal directions put nearby points into
   blocks of 64, each with an enclosing ball. Every point also gets a table of its
   256 nearest points, itself included, up to rounding, and a radius within which
   that table is surely complete.
2. **Pairs.** Only block pairs within reach of `max_radius` are enumerated. For a
   point $p$ and a neighbour $s$, the inner product $(s-p) \cdot (q-p)$ decides rule
   4 for all $q$ of a block at once. Pairs ruled out by one of the 32 nearest
   neighbours of $p$ are never stored.
3. **Scans.** Inner points of $pq$ and third vertices of triangles with longest edge
   $pq$ lie within $\frac{\sqrt 3}{2}|pq|$ of its midpoint. The scan reads the
   neighbour table if it is complete up to $|pq|$, otherwise the blocks that meet
   this ball. Long pairs first try 2,048 random points, which settle most of them.
   The table can miss a point $c$ of rule 3, which only keeps a redundant triangle.
4. **Gradient.** Inner points of the edges on replacement paths are found on demand.
   The choice depends only on the edge.

Float32 sums from coordinates have a relative error of about $d \cdot 2^{-24}$, so the
margins grow with $d$. For triangles the bounds on $v$ are directed: the error of
$a + b - c$ is relative to the longest side and can exceed a very short one. If
float32 cannot tell whether an edge has an inner point, or float64 does not confirm
the point it found, a float64 scan decides.
Dropping obtuse triangles relies on that decision.

If more than 10% of all pairs survive step 2, as in unbounded clouds of high
intrinsic dimension, clouds of up to 16,000 points use the matrix instead. So do
clouds whose shortest lengths or radius are below about $10^{-24}$ of the extent. Larger
ones raise an error in that case.

Both searches first merge repeated points, which only add zero H0 bars. Squared
lengths are float64 sums, so values that agree within their rounding error count as
tied, also at the cutoff.

## 4. Complexity Analysis

### Per-Stage Costs

| Stage | CPU (ripser) | flash-ph | Improvement |
|-------|-------------|----------|-------------|
| Edge enumeration | $O(n^2 d)$ | $O(n^2 d)$ total work | $B \times B$ tiles with bounded workspace |
| H0 forest | $O(E \log E)$ serial | $O(\log n)$ edge-selection rounds plus contraction passes | Parallel component minima |
| Triangle enumeration | implicit | $O(E \cdot \bar{d})$ parallel | GPU parallel |
| Apparent pairs | $O(E)$ serial | $O(E)$ GPU scatter/search | GPU-parallel |
| Edge collapse | — | one Triton program per edge, about 64 blocks | GPU parallel |
| Reduction | $O(E_{res} \cdot \bar{c})$ | giotto-ph on the collapsed graph (CPU) | Fewer columns |

Where:
- $B$ = block size for edge enumeration (32)
- $B_E$ = edges per Triton program for apparent pairs (128)
- $\bar{d}$ = average vertex degree
- $\bar{c}$ = average column density in reduction
- $E_{res} \approx 0.02 E$ = residual (non-apparent) edges

### Where flash-ph Wins and Loses

**Wins** (sparse regime, density < 30%):
- The GPU evaluates many distance tiles concurrently and emits only qualifying edges.
- Apparent pair detection is embarrassingly parallel
- Boruvka MST has $O(E)$ parallelism per round
- Parallel edge collapse leaves giotto-ph a much smaller graph when many edges are dominated

**Loses** (dense regime, density > 40%, or high-dimensional random data where few edges collapse):
- Column reduction becomes the bottleneck: $O(E_{res} \cdot \bar{c})$
- $\bar{c}$ grows with density (longer XOR chains)
- The CPU reduction is the same in flash-ph and ripser
- GPU preprocessing overhead (kernel launches, data transfers) adds latency with little benefit

**Crossover**: at ~30% edge density, the GPU preprocessing advantage is fully consumed by the column reduction cost. Above this, CPU methods with optimized BLAS win.

## 5. Correctness Guarantees

### Diagram comparisons with Ripser

The persistence benchmark checks each timed cloud against Ripser, outside
the timing window. For each dimension it compares positive-length finite
intervals and the births of infinite intervals separately. Both groups must
match one-to-one, including multiplicity, with an absolute endpoint tolerance
of `1e-4`. Exactly zero-length bars are excluded from this comparison. They
remain available in simplex pair queries.

This tolerance applies to interval endpoints only. An edge at the cutoff
can change the graph and its Betti numbers. For tests involving exact
threshold ties, give the reference the same strictly filtered graph.

### Threshold and Essential Bars

When computing with a finite threshold $\varepsilon$, features born below $\varepsilon$ whose death time is at or above $\varepsilon$ appear as **essential bars** (death = $\infty$). These represent:
- H0: connected components that persist beyond $\varepsilon$ (always exactly 1 for a connected point cloud)
- H1: loops that are never filled by triangles within the threshold
- H2: voids that are never filled by tetrahedra within the threshold

For the Clifford torus $T^2 \subset \mathbb{R}^4$ with $n=500$:
- H1 features die at filtration ~1.23
- H2 feature dies at filtration ~1.28
- At threshold 1.1: H1 essential bars = 2, H2 essential bars = 1 → correct Betti numbers $(\beta_0, \beta_1, \beta_2) = (1, 2, 1)$

**Caveat**: The threshold at which essential bars stabilize to true Betti numbers is sample-dependent — it must exceed the birth time of the last significant feature, which varies with $n$ and the random seed.

## 6. Memory Model

### GPU Memory

The explicit tile count and prefix buffers each hold at most $2^{20}+1$
int32 entries, including the carry between slabs. Together these buffers
use at most **8 MiB plus 8 bytes**. This bound excludes framework scratch
space, inputs, outputs and downstream allocations.

The edge list and CSR adjacency require $O(n+E)$ storage. Native H1
enumeration also stores four int32 arrays of length $T$ and a cofacet
table with $3T$ entries. Explicit CUDA reduction has additional costs for
sparse supports, simplex keys and requested outputs.

### CPU Memory

The giotto-ph handoff stores $O(n+E)$ COO entries, including the diagonal.
The accumulated output of native H1 reduction scales with the number of
residual columns. The diagram reducer also needs about one bit per triangle
for its working column, plus a pool for reduced columns that grows on demand.
If the pool exceeds its capacity, `auto` falls back to giotto-ph and the other
modes raise `MemoryError`.

### CUDA reduction tradeoffs

Automatic diagrams collapse edges on CUDA and reduce on the CPU.
Explicit GPU diagrams and simplex queries use parallel sparse column
operations. Their cost depends on the number of unresolved pivots, the
length of dependent chains, and the size of intermediate supports.
A small residual problem may be dominated by kernel launches.

### Historical scaling results (A100-80GB, automatic H0+H1 diagrams)

These timings and memory measurements predate the bounded edge slabs,
full forest contraction and explicit sparse CUDA reduction. They describe
the earlier automatic diagram pipeline. Measure the current implementation
on the target GPU before using these figures for capacity planning.

flash-ph targets $d \geq 4$ where Alpha complexes are unavailable. The practical ceiling depends critically on **graph density**, which in turn depends on the interplay between the data geometry and the threshold.

#### High-Dimensional Data (Sparse Regime)

In $d \geq 10$, distance concentration keeps the Rips graph naturally sparse at moderate thresholds. This is flash-ph's sweet spot:

| n | d | threshold | edges | time | GPU mem |
|---|---|-----------|-------|------|---------|
| 10,000 | 10 | 1.60 | 26K | 19ms | 19MB |
| 100,000 | 10 | 1.10 | 81K | 114ms | 266MB |
| 500,000 | 10 | 0.90 | 298K | 2.0s | 6.5GB |
| 50,000 | 50 | 6.20 | 31K | 134ms | 75MB |
| 200,000 | 50 | 6.00 | 176K | 1.7s | 1.1GB |

$d = 4$ with sparse thresholds (local structure, not full manifold topology):

| n | threshold | edges | time | GPU mem |
|---|-----------|-------|------|---------|
| 50,000 | 0.35 | 566K | 942ms | 857MB |
| 200,000 | 0.23 | 1.7M | 3.3s | 2.0GB |
| 1,000,000 | 0.11 | 2.3M | 4.9s | 26GB |

#### Low-Dimensional Manifolds (Dense Regime)

For data sampled from a low-dimensional manifold (e.g., the Clifford torus $T^2 \subset \mathbb{R}^4$, a 2D manifold in 4D ambient space), topology-preserving thresholds produce **dense** Rips graphs. This is a fundamental limitation of the Rips complex, not specific to flash-ph.

On the Clifford torus with threshold $\varepsilon = 1.10$ (needed for correct $\beta_1 = 2$ via essential bars):

| n | edges | density | triangles | topology correct? |
|---|-------|---------|-----------|-------------------|
| 500 | 29K | 23% | ~1.5M | Yes ($H_1$ ess = 2) |
| 1,000 | 117K | 23% | ~12M | Yes ($H_1$ ess = 2) |
| 2,000 | ~470K | 23% | ~42M | Triangle limit exceeded |

**Why**: the torus is a 2D manifold, so for a fixed threshold the number of neighbors per point is $O(n \cdot \varepsilon^2 / \text{area})$ — density stays at ~23% regardless of $n$. Edge count grows as $O(n^2)$ and triangle count as $O(n^3)$. All Rips-based methods (ripser, giotto-ph, flash-ph) hit this wall.

**Practical limits by data type:**

| Data type | Max n (correct topology) | Max n (sparse threshold) | Recommended alternative |
|-----------|------------------------|-------------------------|------------------------|
| Random $d \geq 10$ | ~500K | ~500K (same) | — |
| Random $d = 4$ | ~1K (topology-preserving) | ~1M (local features) | — |
| 2D manifold in $\mathbb{R}^4$ | **~1K** | ~1M (no topology) | Flood complex, Alpha ($d \leq 3$) |
| 1D manifold (circle) | ~500 (topology-preserving) | ~1M (local) | Alpha complex |

For large-scale manifold data where global topology matters, use the **Flood complex** (available in flash-tda as `flood_persistence`) which avoids the dense Rips problem by flooding a Delaunay triangulation of landmarks.

#### Hard Constraints

1. **H2 vertex limit**: $n < 65{,}536$ (16-bit packing in int64 keys). Does not apply to H0/H1.
2. Native H1 triangle enumeration checks its internal `max_triangles` limit (10,000,000 by default) before allocating the output arrays. This applies to the internal reducer on CUDA, its `auto` mode on CPU and the Numba fallback for degrees above 4,096. The explicit CPU reducer, including simplex-pair queries, has no triangle limit, but raises `MemoryError` if stored columns exceed 100 million entries. The CUDA link scanner and giotto-ph follow separate paths.
3. CSR adjacency uses signed int32 offsets and requires $2E \leq 2^{31}-1$. Available memory can impose a tighter limit.

## 7. Historical roofline analysis (A100-80GB, automatic backend)

The A100-80GB has peak FP32 throughput of 19.5 TFLOPS and memory bandwidth of 2.0 TB/s, giving a **ridge point of 9.75 FLOP/byte**. Operations below this arithmetic intensity (AI) are memory-bound; above it, compute-bound.

### Per-Stage Characterization

| Stage | Arithmetic Intensity | Bound | Why |
|-------|---------------------|-------|-----|
| **Edge enumeration** | $\sim n \cdot d / 2$ FLOP/B (260–21,000) | **Compute** | Pairwise distance is pure arithmetic; output is sparse (few bytes written per n² comparisons). At n=100K d=10: 1.2 TFLOP/s attained (6% of peak). |
| **Boruvka MST** | ~0.2 FLOP/B | **Memory** | Dominated by scattered reads/writes to union-find arrays. Each round scans all edges but does minimal arithmetic per edge. |
| **Triangle enumeration** | ~0.3–0.8 FLOP/B | **Memory** | CSR merge-intersection is pointer-chasing: load two sorted adjacency lists, advance pointers based on comparisons. Irregular access patterns prevent coalescing. |
| **Apparent pair detection** | ~1–2 FLOP/B | **Memory** | `scatter_reduce(min)` + `searchsorted` over cofacet CSR. Reduction is memory-bound; searchsorted has good locality but low arithmetic. |
| **Numba residual** | ~0.1 FLOP/B | **Memory (CPU)** | Serial XOR chain-chasing on CPU. Completely latency-bound — each step depends on the previous pivot. |
| **giotto-ph C++ reduction** | ~0.5 FLOP/B | **Memory (CPU)** | Lockfree parallel column reduction. Better than Numba but still memory-bound due to sparse column access patterns. |

### Roofline Diagram (Conceptual)

```
                    A100-80GB Roofline
  GFLOP/s
  19,500 |..................................................... peak FP32
         |                                              .
         |                                         .
   1,165 |  - - - - - - - - - - - - - - - - - ★ edge enum (n=100K d=10)
         |                                .
         |                           .
         |                      .     ridge: 9.75 FLOP/byte
         |                 .
         |            .
      52 |  - - ★ edge enum (n=10K d=10)
         |       .
      15 |  ★ edge enum (n=10K d=4)
         |  .
         | .
         |.
   2,000 |★ mem BW ceiling (2 TB/s)
         |
         | ★ Boruvka (0.2)       AI (FLOP/byte) →
         | ★ Triangle enum (0.3-0.8)
         | ★ Apparent pairs (1-2)
         |___________________________________________________
         0.1    1      10     100    1000   10000   100000
```

### Key Observations

1. **Edge enumeration is compute-bound** and scales well with n and d. At n=100K d=10, it attains 1.2 TFLOP/s — respectable but only 6% of A100 peak. The gap is due to the threshold comparison + compaction (irregular output writes) preventing full utilization. Higher d increases AI linearly (more FLOPs per distance computation).

2. **All other GPU stages are memory-bound.** Boruvka, triangle enumeration, and apparent pair detection are dominated by irregular memory access patterns (pointer chasing in CSR, scattered union-find updates, sparse scatter_reduce). These operations are fundamentally hard to compute-optimize on GPUs.

3. **The CPU stages are latency-bound.** Numba residual reduction and giotto-ph C++ reduction chase pivot chains where each step depends on the previous result. No amount of memory bandwidth helps — it's serial data dependency.

4. **The pipeline is balanced by design.** The compute-bound stage (edge enumeration) runs first and outputs a sparse representation. The memory-bound stages (Boruvka, triangles, apparent pairs) operate on this sparse output, keeping total data movement proportional to E, not n². The CPU stages handle only ~2% of columns.

### Optimization Opportunities

| Stage | Current bottleneck | Potential improvement |
|-------|--------------------|----------------------|
| Edge enum | Irregular output compaction | Warp-ballot compaction, two-pass (count then write) |
| Boruvka | Scattered union-find updates | Path-halving, root compression in shared memory |
| Triangle enum | Pointer chasing in CSR | Blocked CSR with shared-memory merge |
| Apparent pairs | scatter_reduce atomics | Warp-level reduction, deterministic merge |
| Residual reduction | Serial pivot chains (CPU) | **SpecSeq++ GPU parallel reduction** |

Use `python -m flash_ph.bench.bench_gpu_pairs` to measure end-to-end CUDA query time and peak additional PyTorch allocation on the target GPU.

## 8. Numerical Considerations

### Precision

flash-ph converts input coordinates to `float32`. Edge enumeration and
the threshold helpers use direct coordinate differences to avoid losing
small distances through cancellation at large offsets. Coordinates that
round to the same float32 value during conversion remain indistinguishable.

- Squared differences are summed in float64. The length is compared with the
  cutoff in float64, then rounded once to float32. That value orders the edges,
  goes to every reducer and is the reported endpoint.
- Rounding is monotone, so the diagram is that of the float64 lengths with
  rounded endpoints. Bars whose endpoints then agree have zero length.
- Equal lengths stay equal if their squared sums are exact in float64, for
  example for integer coordinates below $2^{24}$ in moderate dimension. Other
  sums carry a relative error of about $d \cdot 2^{-53}$, which can matter for
  exact ties and at the cutoff.
- A stable sort resolves equal lengths using the packed edge key.

### Simplex ordering and matrix export

The native queries order edges by length and the low 32 bits
of colex, using a stable sort. Higher simplices of the same dimension
are ordered by maximum edge rank, then colex. For each last edge uv,
earlier common neighbours w in increasing order generate all triangles
uvw. For x < w adjacent to u, v and w via earlier edges, the tetrahedron
uvxw has latest facet uvw. The first such x gives its apparent partner.

### Pruning and CUDA column operations

Let S be the latest facet, either uv or uvw. The link scan visits valid
extra vertices in increasing order. Its first match a gives an apparent
pair with S. For a later match x, suppose ax is an edge earlier than uv.
Then S together with a and x is a simplex. Over F2, its boundary has zero
boundary. The column for S plus x therefore equals the sum of the other
facet columns. All those columns precede it. Removing u or v lowers the
last edge, removing x gives the first match, and removing w (if present)
lowers colex because a < x < w. Discarding such a column preserves every
prefix span, including at ties.

For H2 the earlier common neighbours of uv form an ordered link. Up to
the first vertex missing an earlier edge to the smallest vertex, every
tetrahedron beyond each apparent match satisfies the rule above. The
first vertex missing that edge must itself be processed. A triangle
with an apparent tetrahedron is an H2 birth and cannot kill H1.
When all nonempty links have this smallest vertex adjacent to every
other link vertex, H1 deaths are exactly the first triangles and every
H2 birth is apparent. Interval queries then need only the edge graph.

### Component pruning for H2

Fix the last triangle uvw of a tetrahedron and let e be the rank of uv.
Take the earlier common neighbours of u and v, restrict to x < w with
rank(wx) < e, and join x to y exactly when rank(xy) < e. Keep the
smallest x in each connected component. This is the representative rule
for a [reduced Rips filtration](https://arxiv.org/abs/2412.07805) with
the package's ordering of ties.

To see why the simplex identities survive, take adjacent x and y.
The boundaries of uvwx and uvwy differ by a sum of earlier columns,
using the boundary of the boundary of uvwxy over F2. Dropping u or v
decreases the last edge rank. Dropping w gives uvxy, earlier because
both x and y precede w. Along a path the intermediate columns cancel,
even if some path vertices follow the endpoint being discarded.
The component minimum therefore spans the same prefix together with
earlier columns. Each omitted column would have reduced to zero.
All triangle rows stay available for later boundaries.

CPU H2 pairs traverse these components as sets. CUDA packs each
edge link into 32-bit adjacency words for widths up to 1,024.
One bitmap describes adjacency and another records representatives
other than the implicit first partner. They use at most 8 MiB each
plus at most 1,023 preceding adjacency rows when a tile cuts a link.
These figures exclude the triangle table, compacted indices, sparse
supports and output. For wider links only the affected ranges use
the first-witness intersection. Both paths preserve triangle order
across tiles and batches.

### Streaming explicit CUDA H2 diagrams

For each edge, the scan counts its earlier common neighbours and finds
the first one missing an earlier edge to the smallest neighbour. If
there is no such exception, the first triangle kills H1 and every later
triangle pairs with a tetrahedron at the same diameter. This edge
needs no triangle storage even if another edge has an exception.

A 64-bit prefix sum counts triangles in the remaining links. Move each
cut at a multiple of 131,072 back to the start of its link and merge
repeated cuts. Each tile contains complete links and at most 131,072
plus n − 2 triangle keys. The component scan emits residual tetrahedra
and marks non-first triangles with no apparent tetrahedron. Only these
marked triangles still need classification.

The reduction uses (edge rank, w) as a stable triangle row and
(edge rank, w, x) as a tetrahedron key. Each vertex uses 16 bits.
The two directed CSR entries per edge fit in signed 32-bit offsets,
leaving at most 30 bits for the rank. A local column index uses at most
16 more bits, so a sparse support entry occupies at most 62 bits.
An apparent pivot from an earlier tile can be reconstructed from the
first neighbour before the exception, or by intersecting the three
sorted adjacency lists. A column with unchanged last row can skip this
lookup on the next round since an apparent pivot would have lowered it.

H2 deaths can be computed before H1. Every reduced tetrahedron boundary
is a cycle over F2. If nonzero, its last triangle has boundary equal to
a sum of earlier triangle boundaries, so that triangle must be an H2
birth. Reduce the marked triangles for H1 and remove those that kill H1.
The remaining triangles give H2 births, with infinite death for rows
without a pivot. This removes the need for a global triangle table in
diagram queries. The number of marked triangles, reduced supports and
output intervals can still grow with the input.

### Sparse reduction

Each residual batch stores sorted (column, row) entries. In each round,
columns with a shared last nonzero row add the earliest such column.
Already established pivots take precedence. Their supports come from
earlier batches or the implicit apparent boundary. Every addition comes
from an earlier column and strictly lowers the target pivot. Hence the
rounds terminate, preserving the span of each prefix and the pair order.
Only reduced non-apparent pivots survive between batches. A sorted
index maps each pivot row to the offset and length of its support.
This avoids multiplying two potentially 46-bit row keys and keeps
the supports in insertion order. Sparse fill and scans over candidate
cofacets can still be large.

Matrix export interleaves dimensions by diameter, then dimension.
It retains every column through dimension max_dim + 1 and disables pruning.
Every column addition to R also applies to V, which starts at the identity.
This preserves R = DV over F2. CPU and CUDA may choose different valid
bases and reduced columns with the same pivots. The diagram and pair
paths have no basis matrix.

## 8. Related Work and Landscape

### 8.1 Ripser (Bauer, 2021)

The foundational algorithm that flash-ph builds on. Introduced three key optimizations: cohomology instead of homology (process $E$ columns instead of $T$), apparent pairs (~98% resolved without reduction), and implicit coboundary matrix (never materializes the boundary matrix). All subsequent Rips PH software builds on these ideas.

- Bauer, U. "Ripser: efficient computation of Vietoris-Rips persistence barcodes." *JACT*, 2021.

### 8.2 Ripser++ (Zhang et al., SoCG 2020)

The first GPU-accelerated Rips PH software. Parallelizes apparent pair detection on GPU using a 2-layer hashmap data structure. Achieves **30x over ripser**. Non-apparent columns fall back to CPU "submatrix reduction."

**Key difference from flash-ph**: Ripser++ still constructs the full $O(n^2)$ distance matrix on CPU before GPU processing. flash-ph moves edge enumeration itself to GPU (Triton), producing a pre-thresholded sparse edge list. Ripser++ also uses CUDA C++ (harder to modify/extend), while flash-ph uses Triton/PyTorch. Ripser++ is unmaintained (last commit 2021).

- Zhang, S. et al. "GPU-Accelerated Computation of Vietoris-Rips Persistence Barcodes." *SoCG*, 2020.

### 8.3 giotto-ph (Burella Schiavo et al., 2021)

Lockfree multicore C++ implementation of ripser + GUDHI edge collapse. Establishes the CPU state-of-the-art, surpassing Ripser++ with 5-10 CPU cores. flash-ph uses giotto-ph as its C++ reduction backend for automatic diagrams.

- Burella Perez, J., Hauke, S., Lupo, U., Caorsi, M., and Dassatti, A. "giotto-ph: A Python Library for High-Performance Computation of Persistent Homology of Vietoris-Rips Filtrations." *arXiv:2107.05412*, 2021.

### 8.4 Edge Collapse (Boissonnat & Pritam, SoCG 2020)

Shows that "dominated" edges in a flag complex can be removed using only the 1-skeleton, preserving persistent homology. Reduces edge count by 66-86% as a preprocessing step. Implemented in GUDHI and giotto-ph.

flash-ph runs its own exact parallel version on CUDA (Stage 4). CPU diagrams use giotto-ph's `collapse_edges=True`.

- Boissonnat, J.-D. and Pritam, S. "Edge Collapse and Persistence of Flag Complexes." *SoCG*, 2020.

### 8.5 SpecSeq++ (JPDC 2025)

The first fully GPU-parallelized *explicit* boundary matrix reduction. Uses spectral sequence decomposition to partition the boundary matrix into blocks with dynamic load balancing. Reports **62-88x average speedup** (up to 775x peak) over serial reduction.

This is the most promising complement to flash-ph: SpecSeq++ parallelizes the *reduction* stage (the part flash-ph delegates to CPU). Combining flash-ph's GPU sparse complex construction with SpecSeq++-style GPU reduction could eliminate the dense-regime bottleneck entirely.

- Li, Q., Huang, Z., Chen, Y., Hu, D., Dai, Z., Yu, M., and Liu, Z. "SpecSeq++: A high parallel boundary matrix reduction to support real large-scale point clouds." *JPDC*, Vol. 198, 2025.

### 8.6 Sparse Rips Approximations (Sheehy, 2013; Cavanna et al., 2015)

Constructs an $O(n)$-size filtered complex whose persistence diagram $(1+\epsilon)$-approximates the full Rips filtration. Uses greedy permutations and growing/shrinking balls. The constant depends on doubling dimension.

**Relation**: This is an *approximation* with linear complexity, while flash-ph computes *exact* persistence on a thresholded subcomplex. The sparsity structures differ fundamentally — geometric net-based sparsification vs threshold-based pruning.

- Sheehy, D. "Linear-Size Approximations to the Vietoris-Rips Filtration." *DCG*, 2013.
- Cavanna, N., Jahanseir, M., and Sheehy, D. "A Geometric Perspective on Sparse Filtrations." *CCCG*, 2015. arXiv:1506.03797.

### 8.7 Flood Complex (NeurIPS 2025)

Computes PH on millions of points by flooding a Delaunay triangulation of a small landmark subset. GPU-accelerated via PyTorch. Scales to $n > 10^6$ in 3D. flash-tda (the parent project) implements the Flood complex as `flood_persistence`.

- Graf, F., Pellizzoni, P., Uray, M., Huber, S., and Kwitt, R. "The Flood Complex: Large-Scale Persistent Homology on Millions of Points." *NeurIPS*, 2025. arXiv:2509.22432.

### 8.8 Differentiable PH — TopologyLayer, torchph

TopologyLayer and torchph support backpropagation through persistence diagrams. flash-ph accepts tensors with `requires_grad=True` and computes diagrams, simplex pairs, decompositions and threshold estimates with autograd disabled. These outputs provide no gradient path to the input.

- Brüel-Gabrielsson, R. et al. "A Topology Layer for Machine Learning." *AISTATS*, 2020.
- Hofer, C. et al. "torchph: PyTorch extensions for persistent homology."

### 8.9 Summary: Where flash-ph Sits

| Technique | Ripser | Ripser++ | giotto-ph | SpecSeq++ | Sparse Rips | flash-ph |
|-----------|--------|----------|-----------|-----------|-------------|----------|
| Edge enumeration | CPU $O(n^2)$ | CPU $O(n^2)$ | CPU $O(n^2)$ | CPU | CPU $O(n)$ approx | **GPU Triton** |
| H0 (MST) | CPU serial | CPU serial | CPU serial | — | — | **GPU Boruvka** |
| Apparent pairs | CPU serial | **GPU CUDA** | CPU parallel | — | — | **GPU PyTorch** |
| Boundary reduction | CPU serial | CPU serial | CPU lockfree | **GPU parallel** | CPU serial | CUDA sparse or CPU (Numba/giotto) |
| Edge collapse | No | No | **Yes (C++)** | No | N/A | **Yes (GPU Triton)** |
| Exact? | Yes | Yes | Yes | Yes | No (approx) | **Yes** |
| Sparse input? | COO | COO | Dense/COO | Dense | Geometric net | **Thresholded COO/CSR** |
