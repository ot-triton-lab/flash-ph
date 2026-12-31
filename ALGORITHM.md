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

## 2. Ripser's Key Insights

Ripser (Bauer, 2021) introduced three optimizations that made Rips persistence practical. In
flash-ph, simplex pairs on the CPU still use the first two, and giotto-ph all of them. Automatic
diagrams follow Section 3 instead.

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

Automatic diagrams on CUDA never list all simplices of a filtration. Rips and Čech
filtrations share one pipeline and differ only in the rules of the search:

```
points ──► tiles ──► graph of all pairs below a limit ──► search per edge
                     (sorted neighbour lists)              │ critical edges
                                                           │ needed triangles
   ┌───────────────────────────────────────────────────────┘
   ▼
spanning forest ──► gradient flow ──► pairing ──► any class left at the limit?
     H0             boundaries as     H1           no:  the diagram is complete
                    sums of births                 yes: scan later pairs, or extend the graph
```

| Module | Content |
|---|---|
| `edges.py`, `kernels/tiles.py` | Tiles, exact lengths |
| `graph.py` | Neighbour lists, lookup of edges |
| `rips_h1.py`, `kernels/critical.py` | Rules and search for Rips |
| `cech.py`, `kernels/cech.py` | Rules and search for Čech |
| `automatic.py` | Preprocessing, dimension dispatch, H0-only queries and output units |
| `planner.py` | First graph, sampled lengths, edge budgets and graph growth |
| `h1.py` | H1 stopping rules, boundaries and pairing |
| `late.py`, `kernels/late.py` | Search beyond the graph, for both |
| `boruvka.py`, `kernels/gradient.py` | Spanning forest, gradient flow |
| `_h1_pairs.py`, `kernels/pairing.py` | Pairing of births with triangles or tetrahedra |
| `h2.py`, `kernels/h2.py` | The same for H2: flow through tetrahedra, second pairing |
| `rips_h2.py`, `kernels/rips_h2.py` | Links of edges for Rips H2 |
| `cech_h2.py`, `kernels/cech_h2.py` | Balls without inner points for Čech H2 |

Section 3.9 describes the other backends: giotto-ph after an edge collapse, and explicit
simplex queries.

### 3.1 Tiles, lengths and neighbour lists

The ordinary search cuts points into blocks of 32. A tile is a pair of blocks with its
$32 \times 32$ pairs of points, and one Triton program handles one tile. One pass
screens each tile. Only pairs that pass are computed again, exactly.

1. **Boxes.** With more than 1.5 million pairs, the points are first sorted along a
   Z-curve through their five widest axes. Cells of the curve with more than 32 points, as in
   dense parts or next to a distant point, get a finer curve through the widest axes there. With more than 32,768 tiles, one program
   compares the bounding boxes of $32 \times 32$ pairs of blocks. The gap between two boxes is at most each
   distance between their points, and it has the same relative rounding error.
   Tiles whose gap exceeds $\varepsilon$ by more than that are never visited. For 200,000 points in
   the unit square and $\varepsilon = 0.012$, 80 thousand of 19.5 million remain.
2. **Bits.** Squared distances are summed in float32. Each pair gets a bit unless
   its square exceeds $\varepsilon^2$ by more than the rounding error. A tile
   stores 32 words and the number of bits per row and column. Empty tiles are
   dropped. The pairs that must be edges are checked against the edge budget and
   the index range before any edge is written, and the final edges once more. If
   more than $2^{24}$ pairs are too close to $\varepsilon$ for float32, float64 sums
   decide the bits, so that such pairs cannot outnumber the edges by far.
3. **Edges.** Prefix sums of the counts give each tile its place in the output, and
   a second program expands the bits. The order is always the same, and no output
   size has to be guessed.
4. **Lengths.** Float64 sums over the marked pairs decide which of them are edges
   and give the lengths (Section 7).

**High-dimensional points.** On NVIDIA GPUs of compute capability 8.0 and up,
the search can screen $128 \times 128$ pairs at once with INT8 Tensor Cores.
It tries this for at least 8,192 points, $256 \le d \le 16{,}384$, cutoff
$2^{-16} \le r \le 2^{16}$ and coordinates of magnitude at most $2^{22}$.
The box test uses the larger blocks. Only the surviving blocks need dot products.

A large common offset on even one axis can make the quantization too coarse
to discard distant pairs. For the screen only, subtract the midpoint of an
axis if its endpoints have the same sign and the larger magnitude is at most
twice the smaller one. The midpoint of those float32 endpoints is exact in
float64. Every coordinate is within a factor of two of that midpoint, so
Sterbenz's lemma makes the subtraction exact too. Denote the shifted points
by $x_i$. Their distances are unchanged.

Choose a power of two $s_i$ in $[2^{-32}, 2^{16}]$ from the largest magnitude
in row $i$. Round $x_i/s_i$ to signed bytes $q_i$. Write $y_i=s_i q_i$ and
$e_i=\lVert x_i-y_i\rVert_2$. For every edge, the triangle inequality gives

$$
\lVert y_i-y_j\rVert_2^2 \le (r+e_i+e_j)^2
\le 2(r/2+e_i)^2+2(r/2+e_j)^2.
$$

Expand the square on the left and divide by $s_i s_j$. The squared norm of
each row is computed once and folded into a bound $b_i$. Each block only
needs the integer matrix product and two cached float32 values per row,

$$
b_i=s_i\left(\lVert q_i\rVert_2^2-2\left(\frac{r/2+e_i}{s_i}\right)^2\right),
\qquad 2 q_i^\top q_j \ge b_i/s_j+b_j/s_i.
$$

The dot product and its double fit in int32 since $2d\cdot128^2 \le 2^{29}$.
The squared norms are exact integers. For the error and the reference length,
summing at most $2^{14}$ nonnegative squares in float64 incurs relative error
below $2^{-38}$, including the differences and products. We inflate the
subtracted allowance by $1+2^{-30}$ to cover both sums and the scalar
arithmetic, then move each float32 bound one step down. The inverse scales
are exact powers of two. Scaling preserves the bounds in the supported range,
and rounding both sides of the comparison to float32 preserves the weak
inequality. Equality must pass this screen.

Each nonempty block appends its candidates to a buffer of at most $2^{24}$ pairs.
If the count exceeds capacity, the search discards the candidates and repeats
with the ordinary tiles. This can happen even for a sparse graph if the
quantization errors are large. Otherwise float64 differences of the original
coordinates decide the strict cutoff. Explicit filtrations sort by length and
colex. Automatic diagrams pack the surviving edges back into the usual
$32 \times 32$ tiles in block order for the neighbour lists.

**Neighbour lists.** The searches need the neighbours of each point by index and by
edge rank. Diagrams do not depend on the names of the points, so the spatial order
stays. Only the lengths are sorted globally. The counts of a row, added up over the
tiles of its block, give the position of every entry in the lists by index. Each list
is then sorted by rank on its own, in the registers of one program with up to 4,096
lanes. If a point has more neighbours, one global sort replaces this.

**Lookup.** The bits of the tiles also serve as an index. A table names the tile of any
two blocks, the tile has the neighbours of a point among 32 others as a mask, and
counting the bits before the wanted one gives its position in the list. These three
reads replace a binary search in the list. The table takes 1 GiB for 524,288
points. Beyond that, or with more than 32 entries per edge, binary searches remain.

### 3.2 Edges and triangles that matter

Order the edges by length, and equal ones by their place in the tiles, or beyond the graph by the
numbers of their points. An edge is **critical** if it joins two
components or starts an H1 class. Every other edge $pq$ has a **witness** $s$: triangle
$pqs$ has the same value, and $ps$ and $qs$ come earlier. Then $\partial(pqs)$ replaces
$pq$ by $ps + qs$ in every later boundary, and the pair of $pq$ and $pqs$ has length zero.
Further triangles are **needed** unless their boundary is a sum of earlier ones. Keeping
too many of them never changes the diagram.

**Rips.** The link of $pq$ is the graph of the common neighbours of $p$ and $q$ by earlier
edges, joined by the earlier edges among them. Any point of the link is a witness. If edge
$xy$ is in the link, tetrahedron $pqxy$ gives
$\partial(pqy) = \partial(pqx) + \partial(pxy) + \partial(qxy)$, where the last two come
before $pq$. Along paths, all triangles on one component of the link follow from one of
them. One needed triangle for each component without the witness is enough. This is
Theorem 4.1 of Koyama, Mémoli, Robins and Turner
([arXiv:2307.16333](https://arxiv.org/abs/2307.16333)), which the CPU programs PCPH and
ASAph use as well. It holds for any order of the edges and needs no metric.

**Čech.** The value $v$ of a simplex is the squared diameter of its smallest enclosing ball.

1. A witness of $pq$ is a point inside the ball with diameter $pq$. The critical edges form
   the Gabriel graph, which contains the minimum spanning forest (Bjerkevik, Giunti,
   Schenfisch and Scolamiero, 2026).
2. An obtuse triangle $pqr$ with longest edge $pq$ has the same ball as $pq$, and with a
   witness $s$ the boundary of $pqr$ turns into those of $prs$ and $qrs$, which have
   smaller values. A right triangle counts like an obtuse one if $pq$ has such a witness.
   Otherwise it is kept.
3. If three triangles $pqs$, $prs$ and $qrs$ have smaller values than $pqr$ for some fourth
   point $s$, their boundaries add up to that of $pqr$. Every point $s$ inside the ball of an
   acute triangle does this. Their balls are not larger than that one, and an equal one would
   be the same ball. As $s$ is not on its sphere, it would have two of the corners at opposite
   ends of a diameter, which excludes an acute triangle. Any total order of the triangles that refines their values
   makes the removals well founded, in any order.

**One point can settle an edge.** Let $u$ be the coordinate of a point $s$ along $pq$ from
the middle $o$, and $h$ its distance from the line, both in units of $|pq|$. Let
$\delta = \frac14 - u^2 - h^2$, which is positive inside the ball of $pq$.

> If $\delta > 0$ and $\delta^2 > w\,h^2$, then $s$ is a witness and $pq$ is the longest
> edge of no needed triangle. Here $w = 3$ for Rips, and for Čech with cutoff $T$ on the
> values $w = \min(\frac13, T / |pq|^2 - 1)$.

*Rips.* The condition says $u^2 + (h + \frac{\sqrt3}{2})^2 < 1$. Let $x$ be at most $|pq|$
away from $p$ and $q$, with coordinate $t$ along $pq$ and orthogonal part $z$. The farther
end gives $t^2 + |t| + |z|^2 \le \frac34$, so $|z| \le \frac{\sqrt3}{2}$, and $|u| < \frac12$.
Hence $|x - s|^2 \le (t - u)^2 + (|z| + h)^2 \le \frac34 + (2|u| - 1)\,|t| + u^2 + h^2 +
\sqrt3\,h < 1$. So $s$ sees the whole link, which is a cone and has one component. The bound
is sharp. Points near $p$ in a direction within 30° of $pq$ satisfy it.

*Čech.* An acute triangle with longest edge $pq$ and $v < T$ has its centre at $o + c$ with
$c \perp pq$ and $4|c|^2 = v - |pq|^2 < w\,|pq|^2$, because $v \le \frac43 |pq|^2$. Its ball
contains $s$ if $\delta\,|pq|^2 + 2\,c \cdot z > 0$ for the orthogonal part $z$ of $s - o$,
which holds if $\delta^2 > w h^2$. By rule 3 the triangle is not needed. The angle is 60° here.

### 3.3 Search in the graph

All pairs below a limit form a graph, and one Triton program searches the common
neighbours of one edge. For Čech, all points that rules 1 to 3 look at are at most $|pq|$
away from $p$ and $q$. Rule 3 also holds for some points further away, which are not tried.

**Rips links in lists.** The lanes hold the earlier neighbours of the end that has fewer of
them, nearest first. The search starts at the vertex whose longer edge to $p$ or $q$
is shortest. It usually sees most of the link, so few steps are needed. Each step looks up
the edges between one vertex and all lanes. Programs are grouped by list length, from 32 to
32,768 lanes.

**Rips links from coordinates.** With up to four coordinates and at least $2^{20}$ edges, one
program per point $a$ handles 32 of its edges $ab$ at a time, together with 32 of its
neighbours. The coordinates of 32 neighbours serve all 1,024 combinations from registers.
The first pass finds the member of each link closest to the middle of $ab$, or none. The
second one tests whether that member sees all others. Comparisons within the rounding error
count against a decision, and the edges that are left go to the search in lists. If more than half
of them are left, that search takes all. H2 needs more than one member of each link and always
uses the lists or the rows below.

**Rips links in dense graphs.** If the average degree is well above $n / 16$, links have thousands
of vertices, but almost all are connected. For up to 32,768 points, rows of adjacency bits prove
this. The edges are cut into ranges that each add 4% to the graph. For an edge between graphs
$G_0 \subset G_1$, common neighbours in $G_0$ are certain members of the link, and every
member is a common neighbour in $G_1$. If edges of $G_0$ connect all possible members to one
certain member through certain ones, the link is connected. A second pass repeats the test
with exact rows, which it derives from a matrix of edge ranks. Only the rest is searched.

**Čech.** One program per point $p$ takes 32 of its edges $pq$ at a time and tests the 32
nearest neighbours $s$ of $p$ from coordinates. This settles most edges in low dimension. Every
other edge gets a program whose lanes hold the list of one end. The point closest to the
middle is its witness. The three points closest to the middle are tried as $s$ in rule 3 for all
triangles at once. Then every triangle $pqr$ that is left takes one step: the distances
from $r$ to all lanes show whether any of them is such an $s$.

**Balls that nearly agree.** For points on a circle, all triangles that contain the centre have
nearly the same ball. Float32 cannot order them, and none of them could be dropped. If more than
eight triangles are left on an edge after the first three steps, the program repeats the search
in float64. Triangles on $pq$ are then ordered by their float64 values, and equal ones by
the third point. The earliest one, $pqy$, makes the others redundant at once if the triangles
$pry$ and $qry$ are clearly smaller. It is redundant itself if the point deepest in its ball
gives three earlier triangles in the same order, where triangles that differ in one point are
compared by that point if their values agree. This is a total order of all triangles, so rule 3
applies. For 4,000 points on a circle without noise, of 2.7 billion triangles that contain the
centre, fewer than 50,000 remain.

### 3.4 Forest, gradient flow and pairing

**Forest.** In each round, every component chooses its first edge to another component, with
one atomic minimum per edge and end. Following the choices, edges come earlier and earlier
until two components choose each other. That edge is marked once, the others at their
components, and the smaller of the last two components names the union
(`kernels/gradient.py`). Below 32,000 edges, or 200,000 for fewer than 4,096 points, Kruskal's
algorithm on the CPU is faster. It also takes over if a chain of choices has more than 32 edges.
Critical edges outside the forest are the H1 births.

**Gradient flow.** The boundary of each needed triangle is brought down to births: an edge
with a witness is replaced by the two edges to it, and forest edges drop out. This is the
gradient flow of a discrete Morse function, as in the distilled filtration of Koyama, Robins
and Turner ([arXiv:2412.07805](https://arxiv.org/abs/2412.07805)). One warp handles one
triangle, with its pending edges in registers. The last pair of
edges goes first, so that a path of 4,000 edges needs 13 slots. Equal births cancel at the
end. Rows that need more than 32 slots are finished with sorts over all of them.

**Pairing.** The result has a row per needed triangle and a column per birth. Pairs of births
and triangles do not change if an earlier row or column is added to a later one. The GPU does
this with short rows and short columns in turn (`kernels/pairing.py`). If a triangle has two
births, the younger one is replaced by the older one in all later triangles. If it has a single
birth, that birth drops out of them. If it is also the first triangle with its youngest birth,
the two are a pair, and both leave the matrix. Columns are treated in the same way, the latest
birth first.

One CPU thread reduces what is left, the first triangle first. Each triangle ends the
youngest class that is left in its boundary. From then on, that birth stands for the sum of the
other ones there. Such a sum is expanded only when a triangle needs it, and stored again in its
simplified form, like a path in a union-find. If the sums get too long, reduced rows are stored
as bits instead. Matrices with at most 8,192 births and 131,072 entries skip the passes on the
GPU.

Many terms in long columns can drop out immediately. The density test can also
precede GPU elimination, so the CPU may receive a smaller matrix under the
same dense classification. For a dense classification and $8192 \le n < 2^{31}-1$
births at the CPU, the solver first tries sparse substitution with limits.
For $m$ keys, the trial reserves
$B = \max(8192,\min(2^{23},\lfloor m/8\rfloor))$ 32-bit slots for saved sums.
The trial charges the full length of each requested sum and one per extra link followed
on a singleton chain. The cumulative charge
may reach at most $\min(B,8192+i)$ after reading $i$ input keys. If the trial hits a
limit it discards all its local state and starts the bit reduction from the unchanged
keys. Once every birth has a pivot, later columns cannot change any pair.

The input scan, charged substitutions and copies of new or simplified sums take
$O(m+B)$ work in total. Each new sum occupies fresh slots, and a rewritten sum fits
in a previously charged range. The trial also initializes $O(n)$ storage for $n$
births. These empirical limits exclude the work and memory of a possible restart.

### 3.5 Stopping early

> If no H1 class is left at a limit $T$, and every later critical edge joins two components,
> then no class starts after $T$. The H1 diagram up to $T$ is that of the whole filtration,
> and only these critical edges still change H0.

An edge with a witness maps H1 onto H1, so zero stays zero, and an edge that joins two
components adds no cycle. The second case matters in practice, because the longest critical
edges often join an outlier or a distant cluster. For Rips with different lengths, the
critical edges form the relative neighbourhood graph, and Koyama et al. count them to stop once
all classes are dead.

The trial graph normally targets 24 edges per point, with a minimum target of 262,144.
For unbounded Rips through H1 on CUDA, a larger trial can avoid building and searching
a second graph. With three varying coordinates, $2^{17}$ through $2^{20}$ distinct points,
no removed outliers and room for twice the target, try 40 edges per point. If the larger
attempt runs out of space or overflows, retry the ordinary schedule. Retain the original
24-edge floor when comparing the cost of including distant pairs. Both schedules need
at most 64 coordinates and more than eight times the target in pairs below the cutoff.
Otherwise there is only one graph with all of them. Later critical edges are found without listing the pairs
(Section 3.6). Then the limit is set a little behind the last one, unless leaving out the last
$n / 64$ makes the graph much smaller. If classes are left at the limit, the triangles
that end them are searched among later pairs. If that would take longer than a larger graph,
the graph is extended. The triangles found are used in parts, the earliest first, until all
classes have ended. For 16,000 points on a circle, several 100,000 balls that are almost equal
follow the first one that matters.

**H0 alone.** If the shortest pairs connect all points, no other pair matters. So the first
graph often suffices, without a search and in any number of dimensions.

**Distant points.** Without a cutoff, single points far away are left out first. Let all other
points be within $b$ of a point $c$, and this one at a distance $a > 3b$. The others form a
simplex at the length $2b$, before the first edge to it. In a Rips filtration its link is then
always a simplex, so it only joins the others with its shortest edge. In a Čech filtration, balls of
the same size around two points can meet the ball around the distant one in two parts, which
makes a very short loop. All simplices with that point have diameters from $a - b$ to $a + 2b$. It
is left out if this range has a single radius in float32. That holds for values such as
$10^{30}$ in place of missing data.

**A bound for the last death.** 512 sampled points often tell when the last class dies. The
complex of a sample is a part of that of all points, so a cycle that bounds in the sample
bounds in the whole cloud at the same value. If the late triangles up to the last death in the
sample end all classes, later ones do not matter. Otherwise the search goes on from there.
With up to 16,384 points, a short search among all later pairs is tried before.
The sample only saves time. The result is always that of the whole filtration.

### 3.6 Pairs beyond the graph

Let $T$ be the limit of the graph. A critical edge from there on has at least length $T$. A
needed triangle with a value from $T$ on has a longest edge of at least that length for Rips,
and of at least $\sqrt{3/4}$ of it for Čech. The graph has the nearest neighbours of every
point, and one point may settle a pair by the rule of Section 3.2. If a point has fewer than 32
neighbours there, as in the sparse parts of a cloud of uneven density, 32 points on both sides of it
on the Z-curve are added to its list. All tests run from float32
coordinates with up to 64 axes, and pairs that no test settles are scanned. With more axes, a cloud
without a cutoff must fit into one graph with all pairs, which limits it to about 20,000 points.

1. **Blocks.** One program per point $p$ compares its 32 nearest neighbours with balls around
   blocks of 1,024 and then 32 consecutive points $q$. With $t$ the angle between $ps$ and
   $pq$ and $\rho = |ps| / |pq|$, the rule is $\cos t - \rho > \sqrt w \sin t$. It holds for
   all points of a ball if it does for the largest $t$ and the largest $\rho$ there. So one
   neighbour settles pairs of any length, also those with a very distant point.
2. **Lunes with a centre.** On a curve, chords leave the directions of near neighbours. For
   Rips, take a point $p$, a block of points $q$, and a point $s$ near the middle. If every
   group of points that may meet the lune of any pair $pq$ is closer to $s$ than $|pq|$, all
   these links are cones with apex $s$. Balls around about 512 groups decide this. A sample of
   the blocks tells whether it is worth the time. For 16,000 points on a circle this reduces
   the time from 11 to 0.4 s.
3. **Pairs.** For the blocks that are left, one program tests 32 pairs against 32 near
   neighbours of $p$, or 64 if triangles are wanted, and 32 points of a sample. Then it tests them
   against near neighbours of $q$.
4. **Scans.** A program per pair reads blocks of 128 points whose balls meet the region of
   possible witnesses, the nearest one to the middle first. It returns a witness, or that a
   point settles the pair. For Rips, up to eight points of the link that do not see each other
   are marked, and the others join them. If eight are not enough, the graph is extended.
   For Čech, one pass finds the earliest triangle on the pair in float64. A second one lists
   those below the cutoff that this one and four points close to the middle do not make
   redundant, and further programs test each against all points near its ball.
5. **Equal balls.** If more than 65,536 pairs are left and a sample bounds the last death, the
   Čech rule is tested in float64 before the scans, with that bound as cutoff. A witness of
   each pair and a few points next to it on the Z-curve are tried. On a circle, this
   settles nearly all of the pairs whose triangles contain the centre.

Edges in the boundaries of late triangles that are not in the graph get witnesses in the same
way, and rows behind those of the graph. Then the flow of Section 3.4 handles them like others.

Reading a block for one pair takes about 4 ns on an A40, and so does an edge of a graph, or more
if points have many neighbours. The number of blocks near the open pairs, estimated from a
sample, decides between the scans and a larger graph.

### 3.7 Rips H2

A new simplex at edge $pq$ is $pq$ joined to a simplex of its link $L$ (with the empty one for
$pq$ itself). Here $L$ also has all triangles and larger simplices of earlier edges between common
neighbours. Modulo earlier simplices, the boundary is that of the link simplex, so the
relative homology of this step in dimension $k$ is the reduced homology of $L$ in dimension
$k - 2$. This holds in any order of the edges that refines the lengths. A triangle is **critical**
if it ends an H1 class or starts an H2 class. There is one for each further component of $L$, the
same as the needed ones of Section 3.2, and tetrahedra are only needed for generators
of $H_1(L)$. If one point sees all others, $L$ is a cone, and $pq$ adds nothing.

**Forest of a link.** One program per edge starts at a member near the middle. All
members that it sees are its children. The others are inserted one by one, each next to the
members that are already there. The neighbours of a new vertex $x$ among them may form several
components. One edge to the first of them makes a parent, and one edge to each further component
is a **chord**. Edges to other vertices of the same component differ from the kept one by
triangles on $x$ along a path. So the fundamental cycles of the chords span $H_1(L)$. A vertex
without such neighbours waits, and starts a new component once no other vertex has any.

In dense graphs the link is a row of bits, as in Section 3.3. The first of the growing graphs
in which $p$ and $q$ have a common neighbour gives one near the middle. If it does not see all
others in the last graph without $pq$, the neighbours next to $p$ and $q$ are tried as well,
which see more on spheres. Many points then join the parent of the point before. If
that one also sees all their other neighbours, one row of bits per point settles it. For 4,000
points on a sphere without a cutoff this reduces the time from 13.6 to 0.23 s.
For other points, two matrices bound the neighbours: the older one has only sure ones, and the
newer one all that are possible. If edges of the older one lead from a sure neighbour to all
possible ones, through sure ones only, the exact neighbours are connected as well, and no rank is
read. That settles 99.9 % of the points left in the activity of grid cells (5,000 points
near a torus in six dimensions), and takes 1.0 s for all diagrams in place of 4.4 s.

**Flow of triangles.** $pq$ is paired with the triangle on the first root $a$, and every
triangle $pqx$ of a vertex that is no root with the tetrahedron $pqxw$ on its parent $w$. In boundaries, $pqx$
is replaced by $pqw + pxw + qxw$, where the last two have an earlier longest edge. $pqa$ drops
out, and further roots are the critical triangles. For a chord $xy$, the four faces of $pqxy$
flow down in this way, with one warp and a stack in memory per chord. Only parents other than
the first root are stored.

Each stack belongs to one column. An overflow invalidates every partial
answer for that column. We double the stack and retry the batch if it
still fits in 64 MiB of stack space and within the batch limit. For larger
retries we retain completed columns and split the failed indices to fit
the next batch. A retry uses the original column numbers in its output
keys. After cancelling
equal keys in pairs, all remaining entries of a column occupy one
contiguous interval in one successful batch. Prefix sums of their lengths
give the final offsets. Moving those intervals preserves the row order
within each column and needs no sort of the combined output.

**Two reductions.** The boundaries of the critical triangles are reduced as in H1. Those that end
a class have independent boundaries, and every other critical triangle has a unique completion
to a cycle by such triangles before it. So cycles are determined by their other coordinates, and the
rows of the triangles that end H1 classes can be dropped. What is left are the H2 births, and the
pairing of Section 3.4 is run a second time, with chords in place of triangles. The chords
are used in parts, the earliest first, until every H2 birth in the graph has its death. Later
ones can have very long boundaries. On a sphere, many of them surround it.

For 20,000 points in the unit cube with 1.3 million edges and 318 million tetrahedra, 3,382
chords remain, and H0, H1 and H2 take 20 ms on an A40.

**Covering a three-dimensional box.** For a large unbounded Rips H2 request,
the solver can try one graph before the ordinary growth loop. Let $\delta$
bound the distance from every point in the bounding box to its nearest
sample. For an edge $pq$ of length $L \ge 19\delta/8$ its earlier link
is nonempty and connected. To see this, fix a sample within $\delta$ of
the midpoint $m$. Both incident edges are strictly shorter than $L$.

For any earlier common neighbour $x$, take the centre $z$ of the smallest
ball containing $p,q,x$. If the angle at $x$ is at least a right angle,
$z=m$. Otherwise it is the largest angle and at least 60 degrees. The
circumradius is then at most $L/\sqrt{3}$. In both cases $z$ is in the
triangle, $|z-m| \le L/\sqrt{12}$, and the segment $zm$ lies in the
perpendicular bisector inside the box. Divide the segment into four
equal parts. At each division point, including both ends, choose a sample
within $\delta$, using the fixed sample at $m$. The distance to either
endpoint $p,q$ is at most $L/\sqrt{3}+\delta<L$, and this also bounds
the distance from $x$ to the first sample. Consecutive samples have
distance at most $L/(4\sqrt{12})+2\delta<L$. Dropping repeated samples
gives a path in the earlier link, even with ties.

Consequently such an edge can neither join components nor create a new
H1 or H2 class. For H2, a cycle uses an even number of triangles through
$pq$. For each pair, a link path gives tetrahedra whose boundaries
remove the pair, introducing only earlier triangles. Older classes
can still die. The solver checks for one component and no surviving
higher classes before returning.

A host traversal encloses binary32 coordinates in integer grid cells.
Each subbox needs a sample with an upper distance bound at all eight
corners. Convexity gives the bound throughout the box. Binning and
search budgets can only reject a certificate or enlarge the bound.
The squared limit is rounded outwards. A loose or unavailable bound,
excess edge count, allocation failure or surviving class leaves the
ordinary unbounded solve available.

**Stopping early.** Only an edge with a disconnected link can start an H2 class or end an H1
class. If no later link is disconnected and no H2 class is left, the later critical edges
complete all three diagrams. The search of Section 3.6 looks for such links. It also lists
connected ones when float32 is too coarse, so those that it finds are searched once more in float64,
one by one. On closed surfaces, links of long pairs are wide rings without a centre, and very many
pairs stay open. For up to 8,192 points, when the full graph fits the edge budget and
the prefix is dense enough, an H1 search on all pairs can decide this with the bit
rows of Section 3.3. It orders later edges in another way if their lengths agree, so
equal ones rule it out.

**Checking later links without their forests.** For unbounded Rips on up to
32,768 distinct points, a connectivity check can follow an inconclusive search
when the full graph exceeds the fixed pair limit or the memory-dependent edge
budget. The check has its own space estimate.
This is tried only after all current H2 classes have died and
when the next graph would bring all pairs within the density budget. The check
sorts the upper triangle stably by float64 squared distance. Its row-major order
breaks ties by endpoint number, as in `Late.keys`. This matters because earlier
steps have already accounted for critical edges beyond the graph.

The first bitmap contains exactly the edges below the current squared limit.
Successive bitmaps bracket the earlier neighbours of every later edge.
The test of Section 3.3 must prove that each such link is nonempty and connected,
using exact rank comparisons for links left open by the bitmaps. A nonempty link
prevents a new H0 merge or H1 birth. A connected link leaves no critical triangle
to end H1 or start H2. Induction over the later edges therefore proves that the
diagrams are complete. The check still takes quadratic space. It keeps an
eight-byte witness slot per pair and builds no parent forests for later links.

When the estimated 72 bytes per pair for a single sort do not fit, the check
can sort two consecutive halves of the upper triangle. It releases the endpoints
after computing the squares and regenerates them after sorting. The rank of a
pair within its half increases by the number of earlier pairs in the other half.
This counts strictly smaller squares for the left half and smaller or equal
squares for the right half, so the stable order is unchanged. Each pair needs one
binary search in the other half.
The two-run path estimates 44 bytes per pair and holds fewer adjacency bitmaps.
These estimates select a schedule. A failed allocation or an inconclusive
check leaves the ordinary graph growth in charge.

If a link is disconnected, or if no search proves completion,
the graph is extended to about four times as many edges. If all H2 classes left started below half
of the current limit, it is extended at least up to the last H2 death in a sample. So clouds
without a cutoff are fast if no void lives long. A distant cluster may
need a graph with all pairs up to its distance. For 20,000 uniform points in the unit cube and no
cutoff, 2 million of 200 million pairs are enough, and all three diagrams take 0.12 s.

### 3.8 Čech H2

The proofs here hold for any points, also if several subsets of them have the same ball.

**Balls.** Simplices with the same minimum enclosing ball enter together. They are exactly
the subsets of the points in that ball that contain one of its supports. If a point $s$ lies
strictly inside the ball, it belongs to no support, so adding or removing $s$ pairs all of them
(Bauer and Edelsbrunner, [arXiv:1312.1231](https://arxiv.org/abs/1312.1231); Bjerkevik,
Giunti, Schenfisch and Scolamiero, [arXiv:2612.07128](https://arxiv.org/abs/2612.07128)).
For points in general position and up to dimension three, this leaves edges, acute triangles, and
tetrahedra around their centre, whose balls have no point inside. With ties, right triangles and
flat tetrahedra can remain as well.

**First limit for unbounded higher-dimensional Čech H2.** When the
sampled estimate exceeds half the available pairs, the usual planner can
round up to a full graph. With four or more active coordinates, if the
estimate is still below the total and the graph fits the existing pair
budget, try the sampled prefix instead. This can avoid enumerating many
tetrahedra on long edges. Edges exactly at the limit stay in the tail.

The estimate only sets the first search limit. The search still keeps the
critical edges outside the graph. An open H2 class requires another graph.
Otherwise the usual suffix search must rule out later critical triangles,
including ones whose longest edge is already in the graph. If it cannot,
the planner raises the limit as before. A failed attempt can therefore do
more work than a full graph alone.

**A single graph for unbounded three-dimensional Čech.** For H1 and H2,
`_cech_cover.py` can bound all changes by bounding empty support balls.
The pairing above works even if several faces have the same ball. Within
the group for one ball, toggle a fixed interior point, processing larger
cofaces first. This preserves the ball since the point lies on no support.
A face and coface of equal value have the same ball by uniqueness of
the minimum enclosing ball. It suffices to include every empty ball whose
centre is in the convex hull of its nearest sites. This condition concerns
Čech simplices only. The Rips argument in section 3.7 requires a bound on
the nearest distance everywhere in the box.

A power-of-two scaling and integer translation enclose each site coordinate
in $[p,p+1]$. The initial floor is exact after promotion from normal float32
to float64. Shifting all translated integers right by $k$ gives the floor
at the coarser scale. Invalid or subnormal inputs skip this optimization.
A heuristic picks the integer bin width $P$ and a target radius $P/2$.
The following checks establish the bound independently of that choice.

1. Split each bin into $4^3$ cells. For each site compute an upper bound
   on its squared distance from every point of a cell by summing the
   squares of the farthest endpoint differences on all axes. Any one
   witness at or below the target covers the entire cell.
2. For each remaining cell, inspect the bin and its 26 neighbours in full.
   With $U$ the smallest of the upper bounds, retain every site with a
   squared distance lower bound at most $U+\lfloor U/2^{23}\rfloor+1$.
   Every site outside these bins is at least $P$ away. Decline if the
   retained threshold reaches $P^2$ or any list would overflow. The list
   now contains all nearest sites throughout the cell, including ties.
   For $P\le8192$, $3(2P+1)^2<2^{30}$ bounds every squared sum used here.
3. Bisect each remaining cell on all axes. Reuse its original site list,
   testing distance bounds again on each child. For a positive radius
   $R$ with centre $c=\sum_i w_i p_i$ supported on the sphere, each
   $w_i R=\lVert\sum_{j\ne i}w_j(p_j-c)\rVert\le(1-w_i)R$, so
   $w_i\le1/2$. In any projection, twice the projected centre must lie
   between the sums of the two smallest and two largest site projections.
   Test the 13 directions in $\{-1,0,1\}^3$ up to sign, excluding zero,
   enclosing both the site and centre coordinates. Disjoint intervals
   rule out this child. Unresolved children at the depth limit contribute
   their full upper bounds.

Use the larger of the target and the surviving bounds, in squared units.
Convert to squared diameter and enlarge by a factor $1+2^{-20}$ for the
strict cutoff. Only the prefix search sees this limit. As a consistency
check, require a connected graph with no open positive-dimensional bars.
The bound itself rules out bars born and killed later. If a check fails or the
workspace would exceed the budget, the original request continues through
the ordinary planner.

**Budget and retry for both 3D bounds.** Given a planner budget of $B$
edges, `certificates.py` caps the marked pairs for Čech at the smaller of
$128n$ and $\lfloor 7B/8\rfloor$. For Rips the cap is the smaller of $320n$
and $\lfloor 3B/4\rfloor$. Skip the bound if the cap is below $64n$ for
Čech or $128n$ for Rips. Count ambiguous marks toward the cap before
expanding the tiles. These limits reserve workspace and affect scheduling
only. Each proof supplies its own strict squared limit. If either bound
is unavailable, its graph does not fit, or the reduction leaves multiple
components or open higher classes, release the attempt and retry with
the original cutoff.

**Parents.** In boundaries, a triangle $abc$ with a point $s$ inside its ball becomes
$abs + acs + bcs$, which have smaller balls. Only if $abc$ has a right angle at $c$, $abs$ is an
obtuse triangle with the same ball. An obtuse triangle $abx$ with the longest edge $ab$
has the ball of $ab$. With a point $m$ inside, it becomes $axm + bxm$, and $abm$ drops out with
$ab$. These choices need not agree with one point per ball. A parent may have longer edges to
the triangle than its own, so the longest edge of each new triangle is found again.

**Tetrahedra that can be left out.** Let $s$ lie strictly inside the ball of a tetrahedron $Q$, and
let all triangles with this ball have parents or drop out. Add to $Q$ the tetrahedra that are
paired with triangles in its boundary, the latest first. What is left of this ball in the
boundary are triangles $pqm$ that drop out with their longest edge. Modulo smaller balls, the
boundary of each is just $pq$, and these edges differ. The sum has no boundary, so there are no such
triangles in it. It is then a cycle modulo smaller balls, and joining it to $s$ bounds
it. So the boundary of $Q$, after replacing triangles by parents, is a sum of earlier ones.

**The rule for H1 is not enough.** If three earlier triangles through a fourth point have the same
boundary as a triangle, it ends no H1 class. But the four of them bound a tetrahedron, whose
H2 class can start right there. So only inner points can rule out triangles here. For a
tetrahedron $Q$ and any fifth point, it is enough that the other four tetrahedra come earlier,
because their boundaries add up to $\partial Q$.

**Coordinates.** Let $pq$ be the longest edge of a tetrahedron, $L = |pq|^2$, and $T$ the limit for
squared diameters. Take $|pq|$ as unit, the midpoint as origin, and write a point as $(u, z)$ with
$q$ at $(1/2, 0)$. With its squares $a, b$ to $p, q$,

$$ u = \tfrac{a-b}{2}, \qquad g = \tfrac{a+b-1}{2}, \qquad f = |z|^2 = \tfrac14 + g - u^2, \qquad
c_{xy} = z_x \cdot z_y = \tfrac14 + \tfrac{g_x + g_y - |xy|^2}{2} - u_x u_y. $$

A ball with $p$ and $q$ on its sphere has the centre $(0, h)$ and the squared diameter $1 + 4|h|^2$,
and a point is strictly inside if $g < 2 h \cdot z$. For the smallest ball of four points,
$4|h|^2 \le W = \min(1/2, T/L - 1)$. For two points $x, y$ let

$$ D = f_x f_y - c^2, \qquad A = g_x f_y - g_y c, \qquad B = g_y f_x - g_x c, \qquad
P = g_x A + g_y B. $$

If $p, q, x, y$ support a ball, the weights of $x$ and $y$ in the centre are $A / 2D$ and $B / 2D$,
all four weights are positive, and $4|h|^2 = P / D$. If not, the ball is that of a face.

**Search.**

1. A point with $g < 0$ and $g^2 > W f$ is inside all these balls, and settles $pq$. In dense
   graphs, one warp per edge first tries 32 near neighbours of $p$, or 64 with more than three
   coordinates. In three dimensions the warps visit edges in spatial tile order so nearby
   searches can reuse points and lists. The original ranks still decide all ties. The warp
   evaluates the inequality on coordinates in float64 and nominates the first passing point.
   Only that point needs a lookup at $q$. The probe settles the edge only after verifying both
   earlier ranks and repeating the test with stored lengths. Without a verified witness the
   full search still follows.
2. One program per other edge takes the common neighbours up to $4L/3$. Let $s$ be the point deepest
   in the ball of $pq$, and consider balls with neither $s$ nor $x$ inside. Write $A_s$ and $A_x$ for
   $A$ and $B$ of the points $s$ and $x$. If $A_s < 0$, and $x$ is on the sphere or $A_x < 0$, then $2h \cdot (A_s z_s + A_x z_x) \ge P$. This vector has
   the squared length $DP$, so $4|h|^2 \ge P / D$. On the other hand, each weight is at most
   $(1 - 4|h|^2) / 2$, because the distances to a point of the support are at most 1. If $x$ has
   a larger $g$ than $y$, this gives $4|h|^2 \le 2 g_x / (1 + 2 g_x)$. So $pqx$ is only
   tried as a base if both bounds leave room.
3. In space, $h$ has two coordinates, along $z_s$ and perpendicular to it. Every point of the list
   that is not inside gives a linear inequality for them. Three rounds of intersecting intervals
   often leave nothing.
4. Bases without a chance also need $s$ inside their own ball, as a parent. The points that
   gave the best bounds stay in the list, because one of them is inside the ball of every triangle
   that violates them.
5. One program per base $pqx$ finds the deepest point in its ball, and tries each point $y$ with
   $g_y \le g_x$ as fourth vertex. A point $s$ is inside the ball of $pqxy$ if
   $D g_s < A c_{xs} + B c_{ys}$. One look-up of $|ys|$ tests $s$ against $y$ and $y$ against $s$.

Steps 2–5 run in batches of edges with the same scan width. Each lane can emit at most
one common neighbour, so a batch of $b$ edges of width $w$ needs at most $bw$ records.
We keep $bw \le 2^{26}$, or 1 GiB for four 32-bit integers per record. All bases of an
edge use the same local list. Once the batch has finished, its parent records and
tetrahedra are kept, the parent offsets advance by the number of bases in preceding
batches, and the common-neighbour storage can be reused.

**Two witnesses on complete graphs.** For at least 256 distinct points, a
separate pass runs when the current limit is infinite, all $n(n-1)/2$ squared
lengths are finite and the number of retained
coordinates is between 4 and $2^{20}$ inclusive. The limit here is the internal
one. A finite cutoff beyond the bounding-box test can already have been replaced
by infinity. This pass can rule out all fourth points of a base $pqx$ at once.

Write $g=g_x$, $f=f_x$, $a=1-2g$, $b=2|u_x|$. Restrict the test to
$1/4\le g\le1/2$ and $0\le b\le a$. For a possible fourth point $y$,
$g_y\le g$ and every squared distance is at most 1. Put
$H=4-(a-b)^2$ and $U=4g^2 H/(4gH-(a+b)^2)$. Then $4|h|^2\le U$
for any minimum ball supported by $p,q,x,y$.

To see this, take nonnegative barycentric weights $w$ of the centre and put
$r=w_x+w_y$, $v=w_x-w_y$, $t=|w_p-w_q|$. The squared diameter is
$4\sum_{i<j} w_i w_j |ij|^2$. The two squared distances from $x$ to the endpoints
sum to $1+2g$ and differ by $b$. Those from $y$ have at most this sum and are
each at most 1. Giving the heavier endpoint the larger distance in both pairs yields

$$4|h|^2\le 4gr(1-r)-t^2-v^2+t[(a+b)r+(b-a)v].$$

Maximizing the right side over $v$, then $t$, gives
$4gr-[4g-(a+b)^2/H]r^2$. Maximizing over $r$ gives $U$.

First use the actual edge root $s$. For a second test take the first neighbour
$w$ attaining the largest positive pair lower bound in step 2, breaking ties by
lane. Use $D,A,B$ for $s,w$ as in **Coordinates**. If $D>8192m$ and
$A,B<-128m$, give $s,w$ the weights $\alpha=A/(A+B)$ and $1-\alpha$,
requiring $0<\alpha<1$. For either test let $Z,G$ be the same convex
combination of the witnesses' perpendicular vectors and of their $g$ values.
If neither point is inside the ball, $2h\cdot Z\le G$. A sphere through
$p,q,x$ requires $2h\cdot z_x=g$. Set
$C=z_x\cdot Z$, $D=f|Z|^2-C^2$ and $A=Gf-gC$. When $A<0$, projecting off
$z_x$ and applying Cauchy–Schwarz gives the necessary inequality

$$A^2\le (Uf-g^2)D.$$

Consequently a strict violation puts a real witness inside every candidate
ball. This also covers a witness equal to $y$ on the candidate sphere.
Its constraint then holds with equality. The convex combination only tests
the inequality. The replacement in
the boundary uses $s$ itself, which must also lie strictly inside the ball of
$pqx$. This can change the parent and the projected columns. The argument
under **Tetrahedra that can be left out** applies with either valid parent.

The bounds above are in exact arithmetic. The float64 tests use $\eta=8192m$
with $m$ as in **Margins** below. Require $4gH-(a+b)^2\ge 2.75$, $f>\eta$,
and both normalized squared sides of $x$ at least $0.001$, so the usual
triangle slope applies. For the root alone require $D>\eta$,
$A<-\max(\eta,2^{-18})$ and the same $8m$ triangle interior test as in step 5.
Only then can either test exclude the base. For the pair also require
$\eta<|Z|^2\le 1$, $D>\eta$ and $A<-\eta$ with the combined vector.
In both tests exclusion requires $A^2>\max(Uf-g^2,0)D+\eta$.

The slack is dimensionless. Treat the computed $\alpha$ as a proposed
convex weight. Its accuracy as an optimizer is immaterial. For normalized
sites on earlier edges, $f, |Z|^2, |C|$ are bounded by 0.751 allowing for
roundoff. To check sensitivity, hold the height bound $U$ fixed and allow
a perturbation of $2\delta$ in each of the right sides $g,G$ of the two
projection constraints, with $\delta=512m$. This moves $A$ by at most
$2(f+|C|)\delta<3.01\delta$. With $|A|<0.753$, $|g|<0.501$ and
$D<0.565$, the change in the squared test is bounded by
$3.01\delta(2|A|+3.01\delta)+2\delta(2|g|+2\delta)D<6\delta$.
The remaining slack accommodates rounding of the normalized quantities
and the cap. The cap denominator is at least 2.75 and the test avoids
division by a near-zero determinant.

For the original squared diameter $V$ of $pqx$, the float32 radii obtained
from $V$ and $V(1+m)$ must agree and lie in $[2^{-125},2^{126}]$. Also
require $V<T(1-m)$. This keeps any base that could trigger the rounding
repair below. Failed tests leave the original search in place.

The pass stores one extra 32-bit witness index per edge in the batch and
clears only a base's active marker. The same vertex stays available
as a witness and fourth point for other bases. Within a batch the retained
indices increase in the original member array. The first retained index of
each nonempty edge either starts this index array or follows an index smaller
than the edge's original span start. This identifies the correct writer of
each parent offset even when the first base was removed.

Triangles without a parent are the rows of the first matrix. The flow and the two reductions
are those of Section 3.7, with tetrahedra in place of chords.

**Margins.** Points count as inside only if they are so by a multiple of
$m = (d + 8)\, 2^{-47}$, in units of $L$. That is 64 times the error of the float64 squares.

| Decision (`kernels/cech_h2.py`) | Margin |
|---|---:|
| $s$ is inside the ball of $pq$, and the parent of its obtuse triangles | $m$ |
| $s$ is inside the ball of a triangle, and its parent | $8m$ |
| $pqx$ is so obtuse that it needs no search of its own | $64m$ |
| $s$ is inside all balls on $pq$, or no ball on $pqx$ is left | $128m$ |
| $s$ is inside the ball of a tetrahedron, which is left out | $256m$ |
| Additional slack on the squared projection test for a complete graph | $8192m$ |

They grow from the edge to the triangle and then to the tetrahedron, so that a
tetrahedron is only left out if all triangles with the same ball have parents or drop out. If a
margin kept more triangles than tetrahedra, false classes would live on. So near ties, as for
points on a common sphere, only cost time. Section 7 describes the rounding of the values.

For a nearly right triangle, $s$ can be inside the ball by such a margin while the balls of the three
other faces are smaller by less than one digit of float64. If the rounded value of one of them is
larger and lies beyond the cutoff or the next float32 radius, the triangle stays without
a parent, and all tetrahedra on it go to the reduction.

**Stopping early.** Only a triangle without a point inside its ball can end an H1 class or start an
H2 class. The graph is enough if no H2 class is left and no such triangle follows. The search of
Section 3.6 decides that, if only points inside the ball of a triangle rule it out. Rule 3 is not
allowed here. With the squares $L = |pq|^2$, $a = |qr|^2$ and $b = |pr|^2$ of an acute triangle, the
corners have the weights $a(L + b - a)$, $b(L + a - b)$ and $L(a + b - L)$ for the centre, and $s$
is inside the ball if its squares to $p$, $q$ and $r$, multiplied by them, add up to less than $2Lab$.
Finding every death needs a graph up to the last one, whose size grows with the
dimension of the data. With fewer than three coordinates, a union of balls has no H2.

For 100,000 points in the unit cube and a radius of 0.03, there are 171,734 H2 bars, and all three
diagrams take 0.14 s on an A40. In float32 they equal those of an alpha complex in exact
arithmetic.

### 3.9 Other backends

**Edge collapse and giotto-ph.** `backend="giotto"` collapses the edges on the GPU first. At
time $t$, edge $uv$ is dominated if one common neighbour is adjacent to every other common
neighbour. An edge that stays dominated from its insertion onward can be deleted. giotto-ph
applies this rule serially. The Triton kernel takes blocks of descending edge rank, about 64 per
graph:

1. One program per edge finds how far that edge can be postponed, using binary searches in the sorted CSR rows.
2. No edge of the current block may support the domination of another. Its earliest possible time still counts as a neighbour arrival.
3. Each decision therefore stays valid after any subset of the others, so applying the block at once equals applying its edges one after another.
4. Each edge tries at most eight supporting neighbours. Stopping early only leaves collapses unused.
5. Consecutive ranks can hold a whole clique, for example with tied distances, and then no edge finds support outside its block. If more than half of the edges survive, a second pass forms blocks by lower endpoint instead.

Graphs with at most 512 edges are not collapsed, and graphs with a vertex degree above 2,048 use
giotto-ph's own collapse. `gph.ripser_parallel` runs on one thread, because with giotto-ph 0.2.4 we
saw runs on 8 or more threads occasionally lose intervals on a sparse 50,000-point input. CPU
diagrams use giotto-ph for both steps.

**Pair queries on the CPU** list all triangles by intersecting the sorted neighbour lists of
each edge's ends, and sort them by their last edge and third vertex. For each edge
outside the forest, the first incident triangle is compared with the edge. If the
edge is its last one, the two are an apparent pair. The other columns are reduced
by cohomology in reverse filtration order, with sorted supports that are combined
by symmetric difference. Three int32 offsets per triangle limit their number to
$(2^{31}-1)/3$. Stored columns beyond 100 million entries raise `MemoryError`.

The standalone H1 apparent query can skip triangle enumeration. For a
fixed edge uv, find the first common neighbour w for which both uw and vw
rank below uv. This makes uv the last edge. The first qualifying w in
vertex order gives the earliest triangle in colex order for this edge.
The scan needs no spanning forest, since an edge with this witness cannot
be a forest edge. The CUDA simplex query runs the intersection to its
first match or exhaustion, with no fixed degree cap.

**H0 pairs.** Pair queries also need the identity of the dying vertex. The elder rule keeps the
smallest vertex of each merged component. CPU queries replay the forest in rank order. CUDA
queries split the sorted forest edges into progressively smaller ranges. At each level the
endpoints represent the oldest vertices after all edges before their range. Contracting the left
half updates the endpoints in the right half only. A distinct offset per range lets these
contractions run together. At singleton ranges the larger representative dies at that edge.

## 4. Complexity Analysis

### Per-Stage Costs

| Stage | CPU (ripser) | flash-ph | Improvement |
|-------|-------------|----------|-------------|
| Edge enumeration | $O(n^2 d)$ | $O(n^2 d / B^2)$ for boxes, $O(B^2 d)$ per remaining tile | Far tiles are skipped, pairs that pass are computed again in float64 |
| Neighbour lists | — | one sort of $E$ lengths, then one sort per list | No global sort of $2E$ entries for degrees up to 4,096 |
| Links | implicit | per edge, $O(\bar{d})$ lookups or $O(n / 32)$ words per step. Up to four coordinates for Rips, and near neighbours for Čech: float32 tests, 32 edges at once | No list of triangles or tetrahedra |
| Forest | $O(E \log E)$ serial | critical edges only, $O(\log n)$ rounds | Two atomic operations per edge and round |
| Gradient flow | — | one warp per needed triangle or chord | No sort |
| Reduction | $O(E_{res} \cdot \bar{c})$ | births, needed triangles and chords only | Fewer and shorter columns, most of them paired on the GPU |
| Pairs beyond the graph | all $n^2 / 2$ pairs | blocks of points per open pair | Without a cutoff, usually below 1% of all pairs become edges |

Where:
- $B$ = block size for edge enumeration (32)
- $\bar{d}$ = average vertex degree
- $\bar{c}$ = average column density in reduction
- $E_{res} \approx 0.02 E$ = residual (non-apparent) edges

### Where flash-ph Wins and Loses

**Wins**
- The GPU evaluates many distance tiles concurrently and emits only qualifying edges.
- The link of every edge is searched independently, and few triangles and tetrahedra are needed.
- Without a cutoff, most pairs of points are never listed if the classes die early.

**Loses**
- A few hundred points take 5 to 8 ms, because every step waits for the GPU. CPU programs are faster for clouds that small.
- In high intrinsic dimension, a large share of the edges has needed triangles, and the pairing becomes the bottleneck. One CPU thread reduces what the GPU leaves of the matrix.
- H2 classes that die late need a graph with all edges up to their death.

## 5. Correctness Guarantees

### Independent references

The tests compare automatic diagrams with other computations of the same filtration, in every
digit of the float32 endpoints. `testing/reference.py` reduces the boundary matrix of all simplices,
with rational arithmetic for about a dozen points and float64 values for about a hundred. Larger
Rips clouds are compared with giotto-ph, and Čech clouds with alpha complexes that GUDHI
computed in exact arithmetic. Results for a part of all pairs must agree with those of one graph
with all pairs, whatever the internal limits are. Edges, triangles, links and boundaries are also checked
against their definitions.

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

Each launch over tiles or boxes handles at most $2^{20}$ of them, which need 200
bytes each, **200 MiB** in all. Afterwards only tiles with a marked pair are kept.
This bound excludes framework scratch space, inputs, outputs and downstream
allocations. Pairs of boxes need another 8 bytes per $2^{20}$ pairs of points, which
is 0.4 GB for 10 million points.

The edge list and CSR adjacency require $O(n+E)$ storage. The graph of automatic diagrams and
its search take about 140 bytes per edge, and the table of tiles 4 bytes per $32^2$ pairs of
points, up to 1 GiB. If the pairs below the cutoff do not fit, the largest graph takes up to 70%
of the free memory at an assumed 200 bytes per edge, and the rest is left to the scans of Section 3.6.
With more than 64 coordinates, a matrix of $n^2$ float32 lengths is used if it takes at most a
quarter of the free memory. The bit rows of Section 3.3 need a matrix of $n^2$ int32 edge ranks
and at most 4 GiB for the growing graphs. CPU simplex pairs store four int32 arrays of length $T$
and a cofacet table with $3T$ entries. Explicit CUDA reduction has additional costs for sparse
supports, simplex keys and requested outputs.

### Streaming large Rips H2 graphs

On CUDA, automatic Rips H2 can stream the list search when there are more
than 32,768 and at most 131,072 distinct points, a tile lookup table is
available, and the graph would use at least 70% of the ordinary pair budget.
The usual minimum is $2^{26}$ marked pairs. On smaller GPUs the planner can
switch earlier if the graph exceeds the ordinary budget. It estimates
104 bytes per marked pair for this path. The actual peak depends on the
links. A graph still has to fit in device memory.

The table locates a neighbour directly, so only its rank needs to be
stored in vertex order. The other list is sorted by rank in batches of
whole rows. At rank $e$ let $i,j$ be the earlier-neighbour counts at its
two ends. Store $\min(2i,2j+1)$ to recover the shorter list and the chosen
end, keeping the first end on a tie. This takes two bytes per pair for
degree at most 32,768, four otherwise. With two-byte codes, the persistent
graph arrays cost 42 bytes per marked pair plus row pointers and lookup
tables. The link search adds 20 bytes per edge for faces, roots and offsets.

The streamed search tests up to eight candidate roots on at most 4,096
evenly spaced positions in tile order. It skips positions without an edge.
For $m$ sampled links let $A,B$ be the total numbers of vertices outside
the first and best closed stars. Use one candidate throughout the graph if
$4(A-B) \le m+A$ or if the probe costs at least two extra candidate checks
per insertion saved. Count the full probe budget for a link that runs out
of candidates with uncovered vertices. Otherwise try up to eight, or up to
32 when $8B<A$. These thresholds affect running time and memory use.

For each edge, visit candidates by the same midpoint score as in Section 3.7.
Keep the first candidate unless a later star covers strictly more vertices.
Stop at a covering star or when the candidates run out. Every selected
root belongs to the link by exact edge ranks. Its closed star is a cone,
so the same forest argument applies. Both H1 witness edges and H2 parents
use the chosen root. The number of vertices still to insert cannot increase.
The chords can change, so this gives no bound on the total record count.

One batch handles at most $2^{21}$ candidate edges. The temporary output
holds at most $2^{24}$ triples (192 MiB) for multiple links. If a count
exceeds that limit, the solver retries half the range before committing
any offsets or copies. After a batch that uses at most a quarter of the
limit it can double the range again. A single link can still need a larger
buffer. The GPU retains extra roots and chords, and copies exceptions
to pinned host memory on a transfer stream. Each record uses 17 bits for
the vertex and 23 signed bits for its parent. If more than $2^{22}$ extra
roots need complemented triangle IDs, the GPU widens the high byte to an
int32 on restore, giving eight bytes per record.
The batch offsets are accumulated as unsigned 32-bit indices. After H1,
the solver releases its face array before restoring the packed parents.
Their offsets still refer to the original order, so a projected boundary
can follow a parent from any batch. If the graph can still grow, the solver
retains the neighbour lists needed for the late search.

### Reconstructing link parents

The optional `replay` backend uses one complete graph below a finite Rips
cutoff. It skips prefix growth. Graphs too sparse to index by tiles use
the ordinary solver. The scan chooses a star using up to eight candidates
and runs in batches of at most $2^{20}$ marked pairs. One 32-bit word
per true edge stores the first root plus one (zero for an empty link)
and the number of vertices outside its closed star. Ordinary parent rows
are discarded. Extra roots and chords each need a triple of 32-bit
integers. For $E$ true edges, $R$ extra roots and $C$ chords the data
passed from scan to decode occupy $4E + 12(R+C)$ bytes before allocator
overhead. This is only one part of device memory.

On SM80, when there are more than $2^{20}$ true edges and Triton's CUDA
backend supports a register limit, certified scan widths 512 through 2048
use at most 64 registers per thread. At width 2048 this allows two 512-thread
blocks to fit in the SM register file. The limit applies only to the scan.
Both passes retain their original neighbour order and root choices.

The root gives both witness edges for H1. During pairing, the solver
keeps the packed words and decodes roots a batch at a time. Once the
witnesses have been released, only a solve with both H2 births and chords
needs parent lookups. It extracts the counts into the cache state and
reuses the packed words for roots. This avoids a separate root array and
two state fields during H1, or $12E$ live bytes. A different stage may
determine the peak of the whole solve.

The first scan and replay use
the same ordered neighbours, edge orientation, program width, insertion
order and parent selection. The traversal of attachment components emits
chords without changing these choices. Omitting that traversal during
reconstruction therefore gives the same forest by induction on insertions.
Each extra root is looked up by edge rank and opposite vertex to recover its
original triangle number. Only after this step does a positive count
publish the reconstructed range to subsequent kernels on the same stream.

**A cone before the search.** For an edge $pq$ of rank $e$ orient the
shorter earlier list at $p$. If $q$ is at position $d$, the link vertices
are exactly positions $j<d$ whose vertex $v_j$ also has $qv_j$ of rank
below $e$. Consider the first two neighbours $c_a=v_a$ as possible
centres. Reuse one table over all edges oriented at $p$. At position $j$
it stores a monotone label of the rank of $c_av_j$ for each anchor.
With $u=\max(1,\lceil E/32767\rceil)$ use the rank divided by $u$ rounded
down and capped at 32767. A diagonal entry has label zero. Rejected
pairs and missing edges never compare strictly earlier than a true edge.

Keep an anchor only if $a<d$ and its label at $d$ is strictly below
$\lfloor e/u\rfloor$. Thus both edges to that centre are earlier than
$pq$. Inspect the prefix in blocks. At $j$, form the set of remaining
anchors whose label there could fail the test, including equal labels.
One exact test of $qv_j$ suffices for all of them. If it is earlier, drop
those anchors. An unresolved tie can reject a valid choice.

If neither anchor survives and $d>0$, try the same test from $q$ using
its own first two neighbours. The rank $e$ occurs exactly once in the
incident list of $q$. By the orientation rule its position is at least
$d$. Binary search the suffix starting there and check the rank and
opposite vertex before using that slot. The two tests share the same
table. Keep the earliest surviving anchor on the first successful side.
An empty shorter prefix gives an empty link. All unresolved rows proceed
to the ordinary scan.

Any surviving centre $c$ cones the link. Match each simplex with longest
edge $pq$ that omits $c$ to its coface obtained by adding $c$. Within this
edge group every other downward step keeps $c$ or enters a strictly
earlier group. Hence the matching is acyclic and respects every prefix.
For an omitted tetrahedron $pqxy$, the identity $\partial^2(pqxyc)=0$
over $\mathbb{F}_2$ gives

$$
\partial(pqxy) = \partial(pqxc) + \partial(pqyc)
                + \partial(pxyc) + \partial(qxyc).
$$

The matching pairs $pqxc$ with $pqx$ and $pqyc$ with $pqy$.
Both $pxyc$ and $qxyc$ are earlier. A decision word with root $c$
and count zero suffices for later queries. The edge remains in the
graph. The ordinary scan also emits no chord or additional root on such
a link. Whichever root it chooses, the initial closed star contains the
apex, which belongs to every subsequent attachment and connects it.
The shortcut can change roots, parent choices and intermediate columns
while preserving all persistence intervals through H2.

For $M$ marked pairs, building both labels at each directed position
needs at most $4M$ rank lookups. If the earlier prefix at $q$ has length
$d_q$, locating the reverse position uses $O(\log \deg(q))$ rank reads.
Beyond the two endpoint checks, the sweeps inspect at most $d+d_q$
packed words, with at most one exact membership lookup per word.
Even for $d=4$, $d_q$ can reach $\deg(q)-1$. For example, if four
common neighbours form a cycle at the start of a 30,000-entry prefix
at $q$, a reverse sweep may visit all 118 blocks before finding the
obstructions. This additional work can cost more than the original search.

The table uses one word per directed candidate, $8M$ bytes. The precheck
runs only above one batch of true edges when that storage is at most a
quarter of driver-free device memory. Masks, compaction and the residual
queue also use space. If PyTorch cannot allocate storage when building
or using the table, the graph is still intact and the scan retries
without the table. The table and the temporary edge order and neighbour
ranks are released before joining the output parts. The index need not
pay off if few large links have cones.

The scan can also reuse tests made while trying the roots. Let $T$ be the
tested centres, including the winner $r$, and let $N[v]$ denote the closed
neighbourhood using ranks below the current edge. Each lane first records
$B(v)=T\cap N[v]$. The tested centres in the initial star are $S=B(r)$.
The common centres $U=\bigcap_{s\in S} B(s)$ belong to $S$ since $r\in S$.
One bitwise intersection computes both sets, using the winning lane for
$S$ and all lanes in $S$ for $U$.

Initially seen vertices keep the mask $M(v)=S\cap B(v)$. For a vertex $x$
outside the star, start with $D=S\cap B(x)$. If $D$ meets $U$, keep
$M(x)=D$. A centre in $D\cap U$ connects every vertex of $D$ inside the
attachment of $x$. Otherwise keep just the lowest set bit of $D$, or an
empty mask if $D$ is empty. Thus each nonempty $M(x)$ is a connected
subset of the neighbours of $x$ already in the forest. Each lane keeps
its mask even after insertion, so $M(v)\subseteq N[v]$ throughout.

Let $A$ be the neighbours of $x$ already in the forest. Every $v\in A$
sharing a mask bit with $x$ belongs to the component of $M(x)$, since it
equals or touches the centre named by that bit. Each centre of $M(x)$
retains its own bit. Test the remaining seen vertices first, along with
failed insertions that may become eligible. If $M(x)$ is nonempty and
no remaining seen vertex is adjacent to $x$, then $A$ is nonempty and
connected. The scan can insert $x$ without a chord and defer the first
parent lookup to reconstruction. Otherwise recover the full attachment.
If the first parent belongs to the certified subset, the search can
start with that whole subset. Otherwise it starts from the first parent
alone. Either choice reaches the same component, leaving the same first
representative of every other component. An empty $M(x)$ gives the
ordinary search. The mask uses up to eight bits per lane during one search
and adds no persistent array. Rows with more than four positions per
thread use the ordinary search to limit register pressure. A failed
certificate can cost extra work.

For a certified search of power-of-two width $W$, let $i<W$ be the
lane's priority. Store $i$ for a fresh vertex, $W+i$ for a failed one,
$2W$ for a seen one and $2W+1$ for nonmembers and padding, followed by eight low mask
bits. The smallest pending priority is unique, so a single minimum
selects the same vertex and its centre mask. Bit $W$ of the priority
field distinguishes failed vertices. Clearing that bit on a neighbour
of a newly inserted vertex restores its original priority. The component
search likewise gives the frontier priority before the remaining
vertices. These encodings exist only within a program.

At most $2^{24}$ triples and as many index entries are cached. A miss
rebuilds all exceptional parents on the requested edge. If a layer needs
too many links at once, split the unresolved queries and retain answers
by value through eviction. With $M$ marked pairs, ordered neighbours and
orientation codes take another $10M$ bytes through projection, and extra
root keys and labels take $12R$ bytes. Keeping these arrays can exceed the
size of a packed forest on inputs with few exceptional parents.

Project up to $2^{14}$ chord columns together. A pending key contains a
local column, an edge rank and a vertex in 17, 29 and 17 bits. Projecting
a matched triangle is linear over the binary field, so equal pending
triangles in a column may cancel after every layer. Terminal hits cancel
again across depths. Only rows that start H2 are retained. The sorted
keys are mapped back to global column order before reducing each prefix.
A layer over $2^{22}$ entries triggers a smaller batch. For one column the
limit can double subject to available memory and index widths. If it
still cannot fit, the solver raises `MemoryError`. The retained graph,
temporary layers, all emitted cells, output keys and reduction fill are
separate constraints. The cache bound alone gives no guarantee of success.

### CPU Memory

For H2, giotto-ph 0.2.4 can overflow its signed 64-bit simplex index
when $n$ exceeds 121,977, even on a graph without triangles. Above this
limit, after dropping isolated vertices, CPU diagrams use the vertex-biconnected
blocks of the final graph. An iterative depth-first search partitions the
edges. Bridges do not enter any cycle. Each simple cycle and each simplex
of dimension at least two lies in a single block. Thus at every earlier
filtration value the cycle spaces and boundary spaces in positive dimensions
split over those same blocks, compatibly with inclusion. H0 uses the original
global forest.

Blocks are packed whole, copying articulation vertices to keep different
blocks disjoint. Each batch fits the backend limit. A single oversized cycle
contributes one essential H1 bar born at its last edge. For other oversized
blocks, orient the edges by degree and break ties by vertex index. A triangle
exists exactly when a vertex has two forward neighbours joined by an edge.
If there is none, every prefix is a graph. Each edge rejected by Kruskal
starts an essential H1 class and H2 stays empty. Oversized blocks containing
triangles still raise an explicit overflow error.

The giotto-ph handoff stores $O(n+E)$ COO entries, including the diagonal.
Automatic diagrams hold what the GPU leaves of the matrices of births and
needed triangles or chords, and their reduced rows. The streamed Rips H2 path
also stages five bytes per emitted record in pinned host buffers, up to
$2^{32}$ records. These are
record limits. Allocator overhead and the available host and device memory
can impose lower limits. CPU simplex pairs store their residual
columns in a pool and raise `MemoryError` if it exceeds its capacity.

### Limits

1. Graphs use int32 numbers and offsets, so $2E \leq 2^{31}-1$, and there may be at most
   $2^{31}-1$ needed triangles or chords. The number of all triangles and tetrahedra does not
   matter. Every edge needs an end with at most 32,768 earlier neighbours, unless near
   neighbours or bit rows settle it. Otherwise `MemoryError` is raised.
2. CPU simplex-pair queries raise `OverflowError` above $(2^{31}-1)/3$ triangles and
   `MemoryError` if stored columns exceed 100 million entries. CUDA queries for H2 pairs pack vertices
   into 16 bits and need $n < 65{,}536$. Explicit GPU diagrams and simplex queries use parallel
   sparse column operations, whose cost depends on the number of unresolved pivots, the length of
   dependent chains, and the size of intermediate supports.
3. Without a cutoff, H1 is fast if its classes die early or if few pairs beyond the graph stay
   open. Large clouds of high intrinsic dimension have neither property.

## 7. Numerical Considerations

### Precision

flash-ph converts input coordinates to `float32`. Edge enumeration and
the threshold helpers use direct coordinate differences to avoid losing
small distances through cancellation at large offsets. Coordinates that
round to the same float32 value during conversion remain indistinguishable.

- Squared differences are summed in float64. Products and sums are rounded
  separately and follow the order of the coordinates, on the CPU and on CUDA. The
  length is compared with the cutoff in float64, then rounded once to float32. That
  value orders the edges, goes to every reducer and is the reported endpoint.
- Rounding is monotone, so the diagram is that of the float64 lengths with
  rounded endpoints. Bars whose endpoints then agree have zero length.
- Equal lengths stay equal if all partial sums of squares are exact in float64,
  for example integers below $2^{53}$. Other sums carry a relative error of about
  $d \cdot 2^{-53}$ and depend on the order of the coordinates, which can matter
  for exact ties and at the cutoff.
- Edges of equal length are ordered by their colex index. Automatic diagrams use the
  order of the tiles instead, and beyond the graph the numbers of the points. That does not
  change the diagram. Repeated points are merged first, which only adds zero H0 bars.
- For at most 128 distinct sites in at most 256 coordinates, automatic diagrams
  can refine events involving one very distant site near a rounding boundary.
  The host checks Čech radii against the original cutoff with integer arithmetic.
  Rips keeps the float64 cutoff test and refines only the displayed merge length.
- Čech ball values are computed in float64 from the squares of the sides, and radii are rounded
  once to float32. For triangles with squared sides $a, b \le L$ and $t = a + b - L > 0$, the value
  is $q = 4abL / (4ab - t^2)$. The remainder $q t^2 - 4ab\,(q - L)$ of this division, computed with
  fused operations, corrects the last digit. The result is nearly always the exact value for these
  squares, rounded once. So triangles with the same ball agree, and also with tetrahedra around
  its centre. Integers replace the values of tetrahedra near the cutoff or near the middle between
  two float32 radii.
- The squares themselves are rounded. If they are not exact, a triangle whose circumradius equals
  `max_radius` may be included, and a radius may differ in the last digit of float32.
- Rips compares the length of an edge with the cutoff, and Čech its square with $4r^2$. If one of
  them had to be rounded, an edge of length $2r$ can be excluded there and included here.

**Lengths from float32 arithmetic.** On many GPUs float64 is 32 to 64 times slower
than float32. That does not matter for the few pairs of a sparse graph. The matrix of
all lengths uses float32 pairs instead and proves each result.

With $u = 2^{-24}$ and the exact sum $S$ of the squares $W$:

1. A difference $a - b = s + e$ is exact as two numbers. $p = \mathrm{fl}(s^2)$ and
   $q = \mathrm{fl}(2se + \mathrm{fl}(s^2 - p))$, each with a fused operation, give
   $|p + q - W| \le 6u^2 W$ up to underflow.
2. Four such squares are added to a new pair. Each step keeps the error of the
   leading sum exactly. The result is then added to the total, and the two parts are
   normalized. The error is at most $(81 + 5 \lceil d/4 \rceil)\, u^2 S$.
3. One Newton step on the rounded root gives $r + \delta$. Together with the error of
   the float64 reference, at most $(d + 6)\, 2^{-53} \sqrt S$, the reference lies
   within $\tau r$ of it for
   $\tau = (129 + 5 \lceil d/4 \rceil + d/16)\, u^2$. This bound holds for
   $d \le 10{,}000$ and includes the rounding of $\tau r$ and $\delta \pm \tau r$.
4. Rounding is monotone. If $r + (\delta - \tau r)$ and $r + (\delta + \tau r)$ round
   to the same float32 number, so does the reference.

Pairs that fail this test, lie at the cutoff, or have a sum outside
$[2^{-60}, 2^{120}]$ are computed in float64. That is fewer than one in a thousand for
random points in 4,096 dimensions. The proof needs every rounding as written, so these
kernels are compiled without automatic fused operations.

**Links from float32 coordinates.** Let $\ell = |ab|$, scaled so that no edge is
longer than 1, and let $x$ and $y$ be at most $\ell$ away from $a$. Then

$$\tfrac12 \left(\ell^2 - |x - y|^2\right) =
(x - a) \cdot (y - a) - \tfrac12 |x - a|^2 - \tfrac12 |y - a|^2 + \tfrac12 \ell^2 .$$

Every difference of coordinates has a relative error of at most $u$, so nothing is lost
for points far from the origin. The computed right side is off by at most
$(2.5 d + 9)\, u \ell^2$ to first order. A comparison counts as certain if it exceeds
$(4 d + 32)\, u \ell^2$. Then $|x - y|$ and $\ell$ differ by more than
$(1.5 d + 23)\, u \ell$, and their float32 lengths, each off by at most a factor
$1 \pm u$, are ordered in the same way. Ties are never certain. Edges with
$\ell < 2^{-39}$, whose squares might underflow, go to the search in lists. So do
edges whose stored length is below $2^{-125}$, because float32 numbers below $2^{-126}$
have fewer digits.

**Lists of a Čech filtration.** Let $u = 2^{-24}$. The tests in lists use float32 squares,
each rounded once, and divide by $|pq|^2$. This gives $\delta$ and $h^2$ of Section 3.2 within
$9u$, and the rule allows for $10^{-6}$ in both. Comparisons between balls have a relative margin
of $10^{-5}$. What float32 cannot decide is searched again in float64. A point counts as inside
a ball if it is so by a relative margin of $(d + 8)\, 2^{-47}$ in float64, which is 64 times the
rounding error. A simplex within it is kept. Beyond the graph, the search for H2 also decides in
float32 whether a point is inside the ball of a triangle, with a margin of $64 (d + 4)\, u$. We
estimate the error at $25 (2d + 7)\, u$ at most, and measured less than $10 u$ for random triangles
in 2 to 64 dimensions.
Edges whose squares differ by a factor of $2^{90}$ or more are searched with separate scales.

**Pairs beyond the graph.** The scans work from float32 coordinates, scaled by a power of two so
that the cutoff is near 1, or without one the largest coordinate near $2^{25}$. With $d$
coordinates, sums of rounded squares have a relative error
of at most $(d + 3)\,u$ each, and all tests allow for $\eta = (8d + 32)\,u$.

Tests with a near neighbour $s$ of $p$ use the products $(s - p) \cdot (q - p)$. Differences of
coordinates have a relative error of at most $u$, so the part of $s - p$ along $pq$ is known up to
$(2d + 8)\,u\,|ps|$, and the depth of $s$ times $|pq|$ up to $(3.5d + 13)\,u\,|ps|$. Both are less
than $\frac12 \eta |ps|$, however long $pq$ is. The squared distance of $s$ from the line is at most
$(1 + \eta)|ps|^2$ minus the square of the computed part. Every rule must also hold with
$2^{-20} \eta$ to spare, in units of $|pq|^2$. That is far more than the rounding of squares and
balls in float64. So the searches there find a witness as well, and a point that sees a whole link does
so for rounded lengths, too. Points closer than $2^{-48}$ to $p$ are not used, because their squares
may have lost digits. For whole blocks of points $q$, the rule is a condition on the angle $t$
between $s - p$ and $q - p$. A lower bound for its cosine is $\cos t - \eta$, and the sine
follows from that.

Balls around blocks and groups of points include the errors of their centres and radii. If float32
leaves the choice of a witness open, a second scan compares float64 sums, and for Rips the
numbers of the points if they agree. Coordinates above $2^{55}$ after scaling could overflow, and
squares below $2^{-80}$ lose digits. That happens if the limit of the graph is $2^{65}$ times shorter
than the largest coordinate. Such clouds are left to larger graphs. A cutoff beyond all values
counts as none.

### Simplex ordering and matrix export

The native queries order edges by length, then colex. Higher simplices of the same dimension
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

Lockfree multicore C++ implementation of ripser + GUDHI edge collapse. Establishes the CPU state-of-the-art, surpassing Ripser++ with 5-10 CPU cores. flash-ph uses giotto-ph for diagrams on the CPU and with `backend="giotto"`.

- Burella Perez, J., Hauke, S., Lupo, U., Caorsi, M., and Dassatti, A. "giotto-ph: A Python Library for High-Performance Computation of Persistent Homology of Vietoris-Rips Filtrations." *arXiv:2107.05412*, 2021.

### 8.4 Edge Collapse (Boissonnat & Pritam, SoCG 2020)

Shows that "dominated" edges in a flag complex can be removed using only the 1-skeleton, preserving persistent homology. Reduces edge count by 66-86% as a preprocessing step. Implemented in GUDHI and giotto-ph.

flash-ph runs its own exact parallel version on CUDA (Section 3.9). CPU diagrams use giotto-ph's `collapse_edges=True`.

- Boissonnat, J.-D. and Pritam, S. "Edge Collapse and Persistence of Flag Complexes." *SoCG*, 2020.

### 8.5 Reduced Vietoris–Rips Filtration (Koyama et al., 2023)

For each edge, takes the common neighbours joined to both ends by earlier edges (the lune) and keeps one triangle per connected component. Theorem 4.1 shows that degree-1 persistence stays the same, and an appendix treats higher degrees. The authors' CPU implementation is EuclideanPH1.

flash-ph uses this rule in two places. Automatic CUDA diagrams search the components of every link (Section 3.3), and explicit H2 queries prune tetrahedra by components. The gradient flow of Section 3.4 follows the second paper below in replacing edges along a discrete gradient. The forests of Section 3.7 extend the idea to H2, with one tetrahedron per generator of the homology of a link instead of one per component of the link of a triangle.

- Koyama, M. A., Mémoli, F., Robins, V., and Turner, K. "Computation of degree-1 persistent homology on larger point-clouds using the Reduced Vietoris-Rips filtration." [arXiv:2307.16333](https://arxiv.org/abs/2307.16333), 2023, revised 2026.
- Koyama, M. A., Robins, V., and Turner, K. "The distilled Vietoris Rips filtration for persistent homology and a new memory efficient algorithm." [arXiv:2412.07805](https://arxiv.org/abs/2412.07805), 2024.

### 8.6 SpecSeq++ (JPDC 2025)

The first fully GPU-parallelized *explicit* boundary matrix reduction. Uses spectral sequence decomposition to partition the boundary matrix into blocks with dynamic load balancing. Reports **62-88x average speedup** (up to 775x peak) over serial reduction.

It reduces a matrix that is given, whereas most of flash-ph is about finding the few rows and columns that matter. What is left is small, and its first part is paired on the GPU as well.

- Li, Q., Huang, Z., Chen, Y., Hu, D., Dai, Z., Yu, M., and Liu, Z. "SpecSeq++: A high parallel boundary matrix reduction to support real large-scale point clouds." *JPDC*, Vol. 198, 2025.

### 8.7 Sparse Rips Approximations (Sheehy, 2013; Cavanna et al., 2015)

Constructs an $O(n)$-size filtered complex whose persistence diagram $(1+\epsilon)$-approximates the full Rips filtration. Uses greedy permutations and growing/shrinking balls. The constant depends on doubling dimension.

**Relation**: This is an *approximation* with linear complexity, while flash-ph computes *exact* persistence on a thresholded subcomplex. The sparsity structures differ fundamentally — geometric net-based sparsification vs threshold-based pruning.

- Sheehy, D. "Linear-Size Approximations to the Vietoris-Rips Filtration." *DCG*, 2013.
- Cavanna, N., Jahanseir, M., and Sheehy, D. "A Geometric Perspective on Sparse Filtrations." *CCCG*, 2015. arXiv:1506.03797.

### 8.8 Flood Complex (NeurIPS 2025)

Computes PH on millions of points by flooding a Delaunay triangulation of a small landmark subset. GPU-accelerated via PyTorch. Scales to $n > 10^6$ in 3D. flash-tda (the parent project) implements the Flood complex as `flood_persistence`.

- Graf, F., Pellizzoni, P., Uray, M., Huber, S., and Kwitt, R. "The Flood Complex: Large-Scale Persistent Homology on Millions of Points." *NeurIPS*, 2025. arXiv:2509.22432.

### 8.9 Differentiable PH — TopologyLayer, torchph

TopologyLayer and torchph support backpropagation through persistence diagrams. flash-ph accepts tensors with `requires_grad=True` and computes diagrams, simplex pairs, decompositions and threshold estimates with autograd disabled. These outputs provide no gradient path to the input.

- Brüel-Gabrielsson, R. et al. "A Topology Layer for Machine Learning." *AISTATS*, 2020.
- Hofer, C. et al. "torchph: PyTorch extensions for persistent homology."

### 8.10 Summary: Where flash-ph Sits

| Technique | Ripser | Ripser++ | giotto-ph | SpecSeq++ | Sparse Rips | flash-ph |
|-----------|--------|----------|-----------|-----------|-------------|----------|
| Edge enumeration | CPU $O(n^2)$ | CPU $O(n^2)$ | CPU $O(n^2)$ | CPU | CPU $O(n)$ approx | **GPU Triton** |
| H0 (MST) | CPU serial | CPU serial | CPU serial | — | — | **GPU Boruvka** |
| Pairs without reduction | CPU serial | **GPU CUDA** | CPU parallel | — | — | **GPU Triton**, links of edges |
| Boundary reduction | CPU serial | CPU serial | CPU lockfree | **GPU parallel** | CPU serial | GPU, then one CPU thread |
| Edge collapse | No | No | **Yes (C++)** | No | N/A | **Yes (GPU Triton)** |
| Exact? | Yes | Yes | Yes | Yes | No (approx) | **Yes** |
| Sparse input? | COO | COO | Dense/COO | Dense | Geometric net | **Thresholded COO/CSR** |
