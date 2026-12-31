"""Forests of the links of edges, for ``rips_h2.py``."""
from __future__ import annotations

import triton
import triton.language as tl

from triton.language.extra.cuda.libdevice import popc

from flash_ph.kernels.critical import _NONE, _any, _first_bit, _rank
from flash_ph.kernels.late import least


@triton.jit
def _lane_priority(lane, WIDTH: tl.constexpr):
    # Visit every 32nd point first. Consecutive points in spatial order
    # often reach almost the same neighbours.
    return (lane % 32) * (WIDTH // 32) + lane // 32


@triton.jit
def _priority(lane, first, second, WIDTH: tl.constexpr):
    priority = _lane_priority(lane, WIDTH)
    return tl.where(first, priority, tl.where(second, WIDTH + priority, 2 * WIDTH))


@triton.jit
def _selected(i, WIDTH: tl.constexpr):
    return (i % (WIDTH // 32)) * 32 + (i // (WIDTH // 32)) % 32, i < WIDTH


@triton.jit
def _pick(lane, first, second, WIDTH: tl.constexpr):
    """Pick a lane from first if possible, else second. Return it and which set won."""
    return _selected(tl.min(_priority(lane, first, second, WIDTH), 0), WIDTH)


@triton.jit
def _intersection(a, b):
    return a & b


@triton.jit
def _star(row, lane, NEAR, NEAR_RANK, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
          FACES, ROOT, LOOKUP: tl.constexpr, TRIALS: tl.constexpr, CERTIFY: tl.constexpr):
    """Choose the root whose star leaves the fewest vertices to insert."""
    e = tl.load(row)
    q = tl.load(row + 2)
    on = lane < tl.load(row + 3)
    start = tl.load(PTR + tl.load(row + 1))
    v = tl.load(NEAR + start + lane, on, 0)
    pv = tl.load(NEAR_RANK + start + lane, on, 0)
    qv = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, q, v, on, LOOKUP)
    member = on & (qv < e)

    # Near the midpoint is a guess only. All membership tests use ranks.
    a = tl.load(LENGTH + pv, member, 0.)
    b = tl.load(LENGTH + qv, member, 0.)
    score = a * a + b * b
    pick, some, _ = least(score, lane, member, member)
    pick = tl.where(some, pick, 0)
    root = tl.load(NEAR + start + pick, some, -1)
    edge = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
                 tl.maximum(root, 0), v, member, LOOKUP) < e
    todo = member & (lane != pick) & ~edge
    count = tl.sum(todo.to(tl.int32), 0)
    initial = count
    if CERTIFY:
        tl.static_assert(TRIALS > 1 and TRIALS <= 8)
    # Keep one bit per tested centre in each closed neighbourhood.
    hits = (member & ~todo).to(tl.int32)
    tried = 1
    if TRIALS > 1:
        available = member & (lane != pick)
        while (tried < TRIALS) & (count > 0):
            which, found, _ = least(score, lane, available, available)
            which = tl.where(found, which, 0)
            candidate = tl.load(NEAR + start + which, found, 0)
            covered = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
                            candidate, v, member & found, LOOKUP) < e
            rest = member & (lane != which) & ~covered
            if CERTIFY:
                hits = hits | tl.where(member & ~rest & found, 1 << tried, 0)
            missed = tl.sum(rest.to(tl.int32), 0)
            better = found & (missed < count)
            root = tl.where(better, candidate, root)
            pick = tl.where(better, which, pick)
            todo = tl.where(better, rest, todo)
            count = tl.where(better, missed, count)
            available = available & (lane != which)
            tried = tl.where(found, tried + 1, TRIALS)
        if CERTIFY:
            if count > 0:
                # Keep the tested vertices of the winning star in the high
                # byte and their common closed neighbourhood in the low byte.
                tested = member & ~available & ~todo
                both = tl.where(tested, hits, 255) | (tl.where(lane == pick, hits, 255) << 8)
                centres = tl.reduce(both, 0, combine_fn=_intersection)
                hits = hits & (centres >> 8)
                # All tested neighbours of x in the star are connected through
                # a common neighbour of x. Otherwise use one of them, if any.
                hits = tl.where(todo & ((hits & centres) == 0), hits & -hits, hits)
    if FACES is not None:
        tl.store(ROOT + e, root)
        if TRIALS > 1:
            # Fetch two scalar ranks instead of keeping both vectors live
            # across the loop. The H1 witness must match the winning root.
            first = tl.load(NEAR_RANK + start + pick, some, -1)
            other = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
                          q, tl.maximum(root, 0), some, LOOKUP)
            second = tl.where(some, other, -1)
        else:
            first = tl.max(tl.where(member & (lane == pick), pv, -1), 0)
            second = tl.max(tl.where(member & (lane == pick), qv, -1), 0)
        tl.store(FACES + 2 * e, first)
        tl.store(FACES + 2 * e + 1, second)
    return e, start, v, member, todo, initial, count, tried, root, hits


@triton.jit
def sample_roots(ROWS, NEAR, NEAR_RANK, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
                 COUNTS, WIDTH: tl.constexpr, TRIALS: tl.constexpr):
    """Only count vertices outside the first and best stars. No forests or chords."""
    i = tl.program_id(0)
    _, _, _, _, _, initial, best, tried, _, _ = _star(
        ROWS + 4 * i, tl.arange(0, WIDTH), NEAR, NEAR_RANK, LENGTH,
        TABLE, SIDES, PTR, NBR, RANK, blocks, steps, None, None, True, TRIALS, False)
    tl.store(COUNTS + 3 * i, initial)
    tl.store(COUNTS + 3 * i + 1, best)
    # Charge the full budget if a small link runs out of candidates.
    tl.store(COUNTS + 3 * i + 2, tried - 1)


@triton.jit
def _insert(lane, start, v, member, seen, todo, tried, NEAR, TABLE, SIDES, PTR, NBR, RANK,
            blocks, steps, e, WIDTH: tl.constexpr, LOOKUP: tl.constexpr):
    """Identical vertex and parent choice for the first scan and every replay."""
    # Tried vertices have no neighbour in the forest. Inserting one
    # of their neighbours makes them eligible again.
    i, fresh = _pick(lane, todo & ~tried, todo, WIDTH)
    x = tl.load(NEAR + start + i)
    joined = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, x, v, member, LOOKUP) < e
    rest = seen & joined
    at = tl.min(tl.where(rest, lane, WIDTH), 0)
    add = (at < WIDTH) | ~fresh
    tried = tl.where(add, tried & ~joined, tried | (lane == i))
    parent = tl.load(NEAR + start + at, at < WIDTH, x)
    return i, x, tried, rest, at, add, parent


@triton.jit
def _certified_insert(lane, start, v, state, NEAR, TABLE, SIDES,
                      PTR, NBR, RANK, blocks, steps, e, WIDTH: tl.constexpr,
                      LOOKUP: tl.constexpr, STORE: tl.constexpr):
    """Test a connected attachment before resolving all its incident edges."""
    # Each pending priority is unique. Its centre mask occupies the low
    # eight bits and cannot affect which vertex wins the reduction.
    choice = tl.min(state, 0)
    seen = (state >> 8) == 2 * WIDTH
    tried = (state & (WIDTH << 8)) != 0
    i, fresh = _selected(choice >> 8, WIDTH)
    x = tl.load(NEAR + start + i)
    centres = choice & 255
    covered = (centres & state) != 0

    # Each centre of x is already seen and adjacent to x. All covered
    # neighbours of x lie in that one component of the attachment.
    # Failed insertions still need the exact test for reactivation.
    test = tried | (seen & ~covered)
    joined = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, x, v, test, LOOKUP) < e
    rest = seen & ~covered & joined
    first = tl.min(tl.where(rest, lane, WIDTH), 0)
    attached = (first < WIDTH) | (centres != 0)
    add = attached | ~fresh
    # Adding x reactivates failed neighbours. Only a fresh lane can
    # fail, so marking it tried preserves its original priority.
    reset = tl.where(add & joined, state & ~(WIDTH << 8), state)
    replacement = tl.where(add, (2 * WIDTH << 8) | centres, choice | (WIDTH << 8))
    state = tl.where(lane == i, replacement, reset)

    # Resolve covered neighbours only to store a parent or if the
    # attachment might have another component. Otherwise ordinary
    # replay can find the exact parent later in the same lane order.
    front = lane == first
    if STORE:
        resolve = centres != 0
    else:
        resolve = (centres != 0) & (first < WIDTH)
    if resolve:
        mask = seen & covered
        near = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, x, v, mask, LOOKUP) < e
        known = mask & near
        low = tl.min(tl.where(known, lane, WIDTH), 0)
        # Start with a connected subset of the parent's component.
        front = tl.where(low < first, known, front)
        first = tl.minimum(low, first)
        rest = rest | known
    return x, state, rest, front, first, attached, add


@triton.jit
def link_forest(
    ORDER, ROWS, NEAR, NEAR_RANK, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    FACES, ROOT, START, OUT, COUNT, capacity, WIDTH: tl.constexpr, LOOKUP: tl.constexpr,
    TRIALS: tl.constexpr = 1, CERTIFY: tl.constexpr = False,
):
    """One edge pq per program. Grow a forest of its link from the first root.

    FACES gets the two edges to that root, or -1 for an empty link. Neighbours of
    the root have it as parent. START gives the first row and count of exceptions
    in OUT, (edge, vertex, parent), with further roots their own parents. A row
    (~edge, x, y) is a chord. The fundamental cycles of the chords span link H1.

    For replay, FACES and START are None. Store one decision word per edge
    in ROOT and emit only extra roots and chords. H1 witnesses are decoded later.
    """
    lane = tl.arange(0, WIDTH)
    row = ROWS + 4 * tl.load(ORDER + tl.program_id(0))
    e, start, v, member, todo, _, count, _, root, hits = _star(
        row, lane, NEAR, NEAR_RANK, LENGTH, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
        FACES, ROOT, LOOKUP, TRIALS, CERTIFY)
    if START is None:
        word = (count.to(tl.uint32) << 17) | (root + 1).to(tl.uint32)
        tl.store(ROOT + e, word.to(tl.int32, bitcast=True))
    if count > 0:
        if START is not None:
            slot = tl.atomic_add(COUNT, count.to(tl.int64))
            tl.store(START + 2 * e, slot)
            tl.store(START + 2 * e + 1, count)
        if CERTIFY:
            # Fresh lanes have priority below WIDTH. A failed lane sets
            # the WIDTH bit. Both sentinels sort after all pending lanes
            # and keep that bit clear.
            priority = _lane_priority(lane, WIDTH)
            code = tl.where(todo, priority, tl.where(member, 2 * WIDTH, 2 * WIDTH + 1))
            state = (code << 8) | hits
        else:
            seen = member & ~todo
            tried = tl.zeros([WIDTH], tl.int1)
        left = count
        while left > 0:
            if CERTIFY:
                x, state, rest, front, at, attached, add = _certified_insert(
                    lane, start, v, state, NEAR, TABLE, SIDES, PTR,
                    NBR, RANK, blocks, steps, e, WIDTH, LOOKUP, START is not None)
                if START is not None:
                    parent = tl.load(NEAR + start + at, at < WIDTH, x)
            else:
                i, x, tried, rest, at, add, parent = _insert(
                    lane, start, v, member, seen, todo, tried, NEAR, TABLE, SIDES, PTR,
                    NBR, RANK, blocks, steps, e, WIDTH, LOOKUP)
                front = lane == at
                attached = x != parent
            # One edge per component of the attachment. Along a path each
            # omitted edge is a sum of the retained edge and older edges,
            # modulo the boundaries of triangles on x.
            if CERTIFY:
                # Frontier priorities are below WIDTH. Only the unreached
                # part of the attachment has the WIDTH bit set.
                queue = _priority(lane, front, rest, WIDTH)
            else:
                rest = rest & ~front
                live = tl.max(rest.to(tl.int32), 0) > 0
            while (tl.max(queue & WIDTH, 0) != 0 if CERTIFY else live):
                if CERTIFY:
                    j, reached = _selected(tl.min(queue, 0), WIDTH)
                    pending = (queue & WIDTH) != 0
                else:
                    j, reached = _pick(lane, front, rest, WIDTH)
                    pending = rest
                y = tl.load(NEAR + start + j)
                if ~reached:
                    chord = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
                    if chord < capacity:
                        tl.store(OUT + 3 * chord, ~e)
                        tl.store(OUT + 3 * chord + 1, x)
                        tl.store(OUT + 3 * chord + 2, y)
                near = _rank(TABLE, SIDES, PTR, NBR, RANK, blocks, steps, y, v, pending, LOOKUP) < e
                if CERTIFY:
                    queue = tl.where(lane == j, 2 * WIDTH, tl.where(near, queue & ~WIDTH, queue))
                else:
                    front = (front | (rest & near)) & (lane != j)
                    rest = rest & ~front & (lane != j)
                    live = tl.max(rest.to(tl.int32), 0) > 0
            if START is None:
                if add & ~attached:
                    item = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
                    if item < capacity:
                        tl.store(OUT + 3 * item, e)
                        tl.store(OUT + 3 * item + 1, x)
                        tl.store(OUT + 3 * item + 2, x)
            else:
                if add & (slot < capacity):
                    tl.store(OUT + 3 * slot, e)
                    tl.store(OUT + 3 * slot + 1, x)
                    tl.store(OUT + 3 * slot + 2, parent)
                slot += add.to(tl.int64)
            left -= add.to(tl.int32)
            if not CERTIFY:
                seen = seen | ((lane == i) & add)
                todo = todo & ~seen


@triton.jit
def _row(BITS, RANKS, y, n, words, size, lane, on, e):
    """Neighbours of y by edges before e, as bits.

    BITS has the adjacency matrices of a graph with only such edges, and of one with all of
    them. The ranks decide where these differ.
    """
    row = tl.load(BITS + y * words + lane, on, 0)
    more = tl.load(BITS + size + y * words + lane, on, 0) & ~row
    live = _any(more)
    while live:
        last = more & -more
        # The exponent of a power of two is its bit number, also for the sign bit.
        power = last.to(tl.float32).to(tl.int32, bitcast=True)
        x = 32 * lane + ((power >> 23) & 255) - 127
        rank = tl.load(RANKS + y * n + x, more != 0, _NONE)
        row = row | tl.where(rank < e, last, 0)
        more = more & (more - 1)
        live = _any(more)
    return row


@triton.jit
def _far_bit(words, low, lane):
    """The first set bit from word ``low`` on, or else the first of all, and whether there is one.

    Consecutive points in spatial order often reach almost the same neighbours. So each turn of
    a search starts far from the last point, see ``_beyond``.
    """
    far, some = _first_bit(tl.where(lane >= low, words, 0), lane)
    near, found = _first_bit(words, lane)
    return tl.where(some, far, near), found


@triton.jit
def _beyond(z, words):
    """A word far from that of point z."""
    low = (z >> 5) + words * 5 // 8
    return tl.where(low < words, low, low - words)


@triton.jit
def _linked(OLD, x, may, words, lane, on, WORDS: tl.constexpr):
    """Whether x has one component of neighbours, by edges of a matrix without later ones.

    ``may`` has all points that may be its neighbours, and the matrix some that are. If edges
    of the matrix lead from one of these to every other point of ``may``, through such sure
    neighbours only, the exact neighbours are connected as well. Also returns that first one.
    """
    sure = may & tl.load(OLD + x * words + lane, on, 0)
    first, some = _first_bit(sure, lane)
    front = tl.where((lane == (first >> 5)) & some, 1 << (first & 31), 0)
    rest = may & ~front
    low = tl.zeros([], tl.int32)
    live = some
    while live:
        z, more = _far_bit(front, low, lane)
        row = tl.load(OLD + z * words + lane, on & more, 0)
        front = (front | (rest & row & sure)) & ~tl.where(lane == (z >> 5), 1 << (z & 31), 0)
        rest = rest & ~row
        low = _beyond(z, words)
        live = more & _any(rest)
    return some & ~_any(rest), first


@triton.jit
def _missed(BITS, RANKS, x, member, n, words, size, lane, on, e):
    """Which members of the link are neither x nor joined to it, and their number."""
    near = _row(BITS, RANKS, x, n, words, size, lane, on, e)
    near = near | tl.where(lane == (x >> 5), 1 << (x & 31), 0)
    missed = member & ~near
    return missed, tl.sum(popc(missed), 0)


@triton.jit
def _between(BITS, k, p, q, words, size, lane, on):
    """A common neighbour of p and q in matrix k, and whether there is one."""
    row = BITS + k * size + lane
    return _first_bit(tl.load(row + p * words, on, 0) & tl.load(row + q * words, on, 0), lane)


@triton.jit
def dense_forest(
    EDGES, ENDS, GRAPH, BITS, RANKS, PTR, NEAR, FACES, ROOT, START, OUT, COUNT, capacity,
    n, words, WORDS: tl.constexpr,
):
    """``link_forest`` for dense graphs, with rows of bits.

    BITS[k] is the adjacency matrix of a graph without edge pq and the later ones, and
    BITS[k + 1] that of one with all earlier edges.
    """
    index = tl.program_id(0)
    e = tl.load(EDGES + index)
    p = tl.load(ENDS + 2 * e.to(tl.int64))
    q = tl.load(ENDS + 2 * e.to(tl.int64) + 1)
    lane = tl.arange(0, WORDS)
    on = lane < words
    size = n * words
    k = tl.load(GRAPH + index)
    old = BITS + k * size
    new = old + size
    # The first matrix with a common neighbour has one near the middle.
    low, high = tl.zeros([], tl.int32), k
    while low < high:
        middle = (low + high) // 2
        _, some = _between(BITS, middle, p, q, words, size, lane, on)
        high = tl.where(some, middle, high)
        low = tl.where(some, low, middle + 1)
    root, some = _between(BITS, high, p, q, words, size, lane, on)
    # Often it sees the whole link by edges in the older matrix.
    member = tl.load(new + p * words + lane, on, 0) & tl.load(new + q * words + lane, on, 0)
    todo = member & ~tl.load(old + root * words + lane, on, 0)
    todo = todo & ~tl.where(lane == (root >> 5), 1 << (root & 31), 0)
    left = tl.zeros([], tl.int32)
    if ~some | _any(todo):
        member = _row(old, RANKS, p, n, words, size, lane, on, e)
        member = member & _row(old, RANKS, q, n, words, size, lane, on, e)
        other, any_ = _first_bit(member, lane)
        root = tl.where(some, root, other)
        some = any_
        todo, left = _missed(old, RANKS, root, member, n, words, size, lane, on & some, e)
        for end in tl.static_range(2):
            # On spheres the points near either end often see more of the link.
            if left > 0:
                a = p if end == 0 else q
                place = tl.load(PTR + a) + lane
                v = tl.load(NEAR + place, place < tl.load(PTR + a + 1), 0)
                near = (tl.load(RANKS + p * n + v) < e) & (tl.load(RANKS + q * n + v) < e)
                x = tl.max(tl.where(lane == tl.argmax(near.to(tl.int32), 0), v, 0), 0)
                rest, count = _missed(old, RANKS, x, member, n, words, size, lane, on, e)
                better = (count < left) & (tl.max(near.to(tl.int32), 0) > 0)
                root = tl.where(better, x, root)
                todo = tl.where(better, rest, todo)
                left = tl.where(better, count, left)
    tl.store(ROOT + e, tl.where(some, root, -1))
    tl.store(FACES + 2 * e, tl.where(some, tl.load(RANKS + p * n + root), -1))
    tl.store(FACES + 2 * e + 1, tl.where(some, tl.load(RANKS + q * n + root), -1))
    seen = member & ~todo
    if left > 0:
        slot = tl.atomic_add(COUNT, left.to(tl.int64))
        tl.store(START + 2 * e, slot)
        tl.store(START + 2 * e + 1, left)
        tried = tl.zeros([WORDS], tl.int32)
        # The last parent and its neighbours.
        hub = root
        reach = tl.zeros([WORDS], tl.int32)
        while left > 0:
            # As in ``link_forest``. Tried points have no neighbour in the forest yet.
            x, fresh = _first_bit(todo & ~tried, lane)
            other, _ = _first_bit(todo, lane)
            x = tl.where(fresh, x, other)
            own = tl.where(lane == (x >> 5), 1 << (x & 31), 0)
            # Often a point joins the last parent and all its other neighbours do as well.
            near = tl.load(new + x * words + lane, on, 0)
            rest = seen & near & ~reach & ~tl.where(lane == (hub >> 5), 1 << (hub & 31), 0)
            same = _any(own & reach) & ~_any(rest)
            # Or a few rows of the older matrix link all that may be its neighbours.
            linked, y = _linked(old, x, seen & near, words, lane, on & ~same, WORDS)
            hub = tl.where(linked, y, hub)
            reach = tl.where(linked, tl.load(old + y * words + lane, on & linked, 0), reach)
            same = same | linked
            # Otherwise its exact row decides, which stays empty here if not needed.
            rest = seen & _row(old, RANKS, x, n, words, size, lane, on & ~same, e)
            y, joined = _first_bit(rest, lane)
            add = same | joined | ~fresh
            tried = tl.where(add, tried & ~near, tried | own)
            front = tl.where((lane == (y >> 5)) & joined, 1 << (y & 31), 0)
            rest = rest & ~front
            hub = tl.where(joined, y, hub)
            y = tl.where(same | joined, hub, x)
            # A single neighbour needs no row.
            reach = tl.where(joined, 0, reach)
            turn = 0
            low = tl.zeros([], tl.int32)
            chords = tl.zeros([WORDS], tl.int32)
            live = _any(rest)
            while live:
                z, reached = _far_bit(front, low, lane)
                other, _ = _first_bit(rest, lane)
                z = tl.where(reached, z, other)
                near = _row(old, RANKS, z, n, words, size, lane, on, e)
                reach = tl.where(turn == 0, near, reach)
                gone = tl.where(lane == (z >> 5), 1 << (z & 31), 0)
                chords = tl.where(reached, chords, chords | gone)
                front = (front | (rest & near)) & ~gone
                rest = rest & ~near & ~gone
                live = _any(rest)
                low = _beyond(z, words)
                turn += 1
            live = _any(chords)
            while live:
                z, _ = _first_bit(chords, lane)
                chord = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
                fits = chord < capacity
                tl.store(OUT + 3 * chord, ~e, fits)
                tl.store(OUT + 3 * chord + 1, x, fits)
                tl.store(OUT + 3 * chord + 2, z, fits)
                chords = chords & ~tl.where(lane == (z >> 5), 1 << (z & 31), 0)
                live = _any(chords)
            if add:
                if slot < capacity:
                    tl.store(OUT + 3 * slot, e)
                    tl.store(OUT + 3 * slot + 1, x)
                    tl.store(OUT + 3 * slot + 2, y)
            slot += add.to(tl.int64)
            left -= add.to(tl.int32)
            seen = tl.where(add, seen | own, seen)
            todo = todo & ~seen
