"""Pairing of births and triangles, shared by Rips and Čech H1."""
import numpy as np
import pytest
import torch

from flash_ph import _h1_pairs
from flash_ph._h1_pairs import cancel_pairs, killing_triangles

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def _reference(births, boundary):
    """Plain cohomology reduction with sets: the last birth first, pivot = first triangle."""
    columns = {int(b): set() for b in births}
    for key in boundary:
        row, edge = divmod(int(key), 1 << 32)
        if edge in columns:
            columns[edge] ^= {row}
    owner, pivots = {}, []
    for column in reversed(columns.values()):
        while column and min(column) in owner:
            column ^= owner[min(column)]
        if column:
            owner[min(column)] = column
        pivots.append(min(column) if column else -1)
    return pivots[::-1]


def _check(births, boundary, E, T, device, expected=None):
    if expected is None:
        expected = _reference(births, boundary)
    births, boundary = (torch.as_tensor(np.asarray(v, np.int64), device=device)
                        for v in (births, boundary))
    found = killing_triangles(births, boundary, E, T)
    assert found.dtype == torch.int64 and found.device == births.device
    np.testing.assert_array_equal(found.cpu().numpy(), expected)


def _check_matrix(cells, rng, device, others=0):
    """Rows are triangles and columns births, among edges that are no births."""
    T, B = cells.shape
    E = B + others
    births = np.sort(rng.choice(E, B, replace=False))
    values = rng.random((T, E)) < .1
    values[:, births] = cells
    row, edge = np.nonzero(values)
    # The order of the keys must not matter.
    _check(births, rng.permutation(row << 32 | edge), E, T, device)


def test_examples(device):
    for births, boundary, E, T, expected in [
        ([], [], 0, 0, []), ([], [0, 1], 3, 1, []), ([0, 4], [], 5, 0, [-1, -1]),
        ([0, 4], [1, 2, 3], 5, 2, [-1, -1]),
        # Triangle 0 ends the younger class 3. Triangle 1 has the same boundary.
        ([2, 3, 5], [1, 2, 3, 1 << 32 | 2, 1 << 32 | 3], 6, 2, [-1, 0, -1]),
        # Repeated keys cancel.
        ([0, 1], [0, 0, 1, 1, 1, 1 << 32], 2, 2, [1, 0]),
    ]:
        _check(births, boundary, E, T, device, expected)


@pytest.mark.parametrize("density", [.006, .05, .5, 1])
def test_random_matrices(device, density):
    rng = np.random.default_rng(42)
    for shape in [(1, 900), (900, 1), (4000, 17), (17, 4000), (64, 65), (220, 335), (347, 1024)]:
        _check_matrix(rng.random(shape) < density, rng, device, 5)
    for trial in range(30):
        cells = rng.random(rng.integers(6, 130, 2)) < rng.random() ** 3
        cells[:, 0] = cells[:, -1] ^ cells[:, -2]
        cells[:, 1:4] = cells[:, -3:]
        _check_matrix(cells, rng, device, trial % 4)


@pytest.mark.parametrize("n", [2, 63, 65, 511, 2049])
def test_chains(device, n):
    rng = np.random.default_rng(7)
    cells = np.eye(n, dtype=bool)
    cells[np.arange(n - 1), np.arange(1, n)] = True
    _check_matrix(cells, rng, device)
    _check_matrix(cells.T, rng, device)
    cells[-1, 0] = True
    _check_matrix(cells, rng, device)


def test_all_small_matrices(device):
    """Every binary 3 x 4 matrix as a block of a large one, and transposed."""
    n = 1 << 12
    block, bit = np.nonzero(np.arange(n)[:, None] >> np.arange(12) & 1)
    row, column = 3 * block + bit // 4, 4 * block + bit % 4
    _check(np.arange(4 * n), row << 32 | column, 4 * n, 3 * n, device)
    _check(np.arange(3 * n), column << 32 | row, 3 * n, 4 * n, device)


@pytest.mark.parametrize("height, width", [(9, 42), (51, 13), (32, 32), (4, 3)])
def test_scattered_blocks(device, height, width):
    """Large enough for all passes on the graphics card, also with repeated keys."""
    rng = np.random.default_rng(314)
    count = 1 + (90_000 if width == 3 else 9000) // width
    T, B = count * height, count * width
    births = 2 * np.arange(B)
    rows, columns = rng.permutation(T), rng.permutation(B)
    cells = rng.random((count, height, width)) < rng.uniform(.05, .32, (count, 1, 1))
    cells[:, :, 0] = cells[:, :, 1]
    block, i, j = np.nonzero(cells)
    keys = rows[block * height + i] << 32 | births[columns[block * width + j]]
    others = np.arange(T) << 32 | 1
    for extra in (keys[:0], np.r_[keys[::5], keys[::7], keys[::7]]):
        _check(births, rng.permutation(np.r_[keys, others, extra]), 2 * B, T, device)


def test_long_dependencies(device):
    # One birth depends on more relations than the graphics card follows at once.
    n = 9000
    b = np.arange(n)
    row = np.arange(n - 1) << 32
    _check(b, np.r_[row | b[-1:0:-1], row | b[-2::-1], (n - 1) << 32 | (n - 1)], n, n, device)
    # Relations of three terms, nested deeper than the stack of the sparse reduction.
    for n in (5000, 9000, 17_001):
        x = np.arange(n - 700, n)
        row = np.arange(len(x)) << 32
        _check(np.arange(n), np.r_[row, row | (x - 1), row | x, len(x) << 32 | x[-1]],
               n, len(x) + 1, device)


def test_everything_is_paired_at_once(device):
    b = np.arange(80_001)
    _check(b, b << 32 | b, len(b), len(b), device, b)


def test_few_used_numbers(device):
    b = np.array([7, 77, 10 ** 8])
    _check(b, [7, 77, 10 ** 8, 10 ** 8 << 32 | 77], 10 ** 8 + 1, 10 ** 8 + 1, device)


@pytest.mark.parametrize("name", ["_packed", "_words", "_sparse"])
def test_each_reduction(name):
    rng = np.random.default_rng(3)
    found_any = 0
    for T, B, density in [(300, 400, .01), (900, 1000, .003), (2000, 3000, .001),
                          (400, 300, .3), (50, 3000, .05)]:
        for near in (B, 40):
            # Close columns give long chains of additions.
            column = (rng.integers(0, B - near + 1, (T, 1))
                      + np.tile(np.arange(near), (T, 1)))
            keep = rng.random((T, near)) < min(1, density * B / near)
            row, j = np.nonzero(keep)
            keys = np.sort(row << 32 | (column[row, j] + 1))
            found = getattr(_h1_pairs, name)(keys, B)
            if found is None and name == "_sparse":
                continue  # its sums got too long
            assert found.tolist() == _reference(np.arange(1, B + 1), keys)
            found_any += 1
    assert found_any >= 3


@pytest.mark.parametrize("n", [8192, 16385])
def test_bounded_substitution(n, monkeypatch):
    # The first column stores 1+1+1+2 as the value of birth 3. The last
    # pivot comes from following 5 -> 4 -> 3 after 2 has already died.
    first = np.array([1, 1, 1, 2, 3, (1 << 32) + 3, (1 << 32) + 4,
                      (2 << 32) + 4, (2 << 32) + 5, (3 << 32) + 2])
    middle = (np.arange(4, n - 1, dtype=np.int64) << 32) | np.arange(6, n + 1)
    last = ((n - 1) << 32) | 5
    rng = np.random.default_rng(382)
    tail = ((n + np.arange(n, dtype=np.int64)) << 32)[:, None]
    keys = np.r_[first, middle, last, (tail | np.sort(rng.integers(1, n + 1, (n, 80)), axis=1)).ravel()]
    assert len(keys) > 32 * (2 * n)
    expected = _h1_pairs._words(keys, n)
    assert expected[:5].tolist() == [n - 1, 3, 0, 1, 2]
    if n == 8192:
        np.testing.assert_array_equal(_h1_pairs._packed(keys, n), expected)
    np.testing.assert_array_equal(_h1_pairs._sparse(keys, n, True), expected)

    def unexpected(*args):
        pytest.fail("sparse trial should finish")

    monkeypatch.setattr(_h1_pairs, "_packed", unexpected)
    monkeypatch.setattr(_h1_pairs, "_words", unexpected)
    for compact in (False, True):
        found = killing_triangles(torch.arange(n), torch.from_numpy(keys - 1), n, 2 * n,
                                  compact=compact)
        np.testing.assert_array_equal(found.numpy(), expected)


@pytest.mark.parametrize("n", [8192, 16385])
def test_expansion_fallback(n):
    # Only the first column saves a sum. Expanding it repeatedly exhausts
    # the work budget with plenty of room left in the pool.
    keys = ((np.arange(n, dtype=np.int64) << 32)[:, None] | np.arange(1, 65)).ravel()
    original = keys.copy()
    expected = np.full(n, -1, dtype=np.int64)
    expected[63] = 0
    assert _h1_pairs._sparse(keys, n, True) is None
    np.testing.assert_array_equal(_h1_pairs._sparse(keys, n), expected)
    np.testing.assert_array_equal(_h1_pairs._reduce(keys, n, dense=True), expected)
    np.testing.assert_array_equal(keys, original)


def test_prefix_expansion_limit():
    # Each of four two-key columns expands the same 4,000 terms. The
    # padding raises the total allowance above 16,000, well past the prefix.
    n = 8192
    terms = np.arange(1, 2001, dtype=np.int64)
    first = np.r_[terms, 2001, (1 << 32) | terms, (1 << 32) | 2002]
    repeat = (np.arange(2, 6)[:, None] << 32) | np.array([2001, 2002])
    padding = (np.arange(6, n)[:, None] << 32) | np.ones((1, 64), dtype=np.int64)
    keys = np.r_[first, repeat.ravel(), padding.ravel()]
    assert _h1_pairs._sparse(keys, n, True) is None
    expected = _h1_pairs._words(keys, n)
    np.testing.assert_array_equal(_h1_pairs._sparse(keys, n), expected)
    np.testing.assert_array_equal(_h1_pairs._reduce(keys, n, dense=True), expected)


def test_singleton_trial_limit():
    # Many distinct births enter the same long chain. Path compression
    # of the first birth does not shorten the walks from the others.
    n = 257
    x = np.arange(2, n + 1, dtype=np.int64)
    columns = np.column_stack((np.minimum(x - 1, 129), x))
    keys = np.r_[(((x - 2) << 32)[:, None] | columns).ravel(), ((n - 1) << 32) | x[x > 129]]
    assert _h1_pairs._sparse(keys, n, True) is None
    np.testing.assert_array_equal(_h1_pairs._sparse(keys, n), _h1_pairs._packed(keys, n))


def test_trial_pool_limit():
    # Every column has its own pivot. There are no substitutions.
    n = 16384
    col = np.arange(80, dtype=np.int64)
    keys = ((col << 32)[:, None] | (128 * col[:, None] + np.arange(1, 129))).ravel()
    expected = np.full(n, -1, dtype=np.int64)
    expected[128 * col + 127] = col
    assert _h1_pairs._sparse(keys, n, True) is None
    np.testing.assert_array_equal(_h1_pairs._reduce(keys, n, dense=True), expected)


def test_cancel_pairs():
    entries = torch.tensor([5, 3, 5, 5, 1, 3, 9])
    assert cancel_pairs(entries).tolist() == [1, 5, 9]
    assert cancel_pairs(entries[:0]).tolist() == []
