"""Persistence diagram comparisons shared by the benchmarks and tests."""
import numpy as np
import torch


def _split(diagram):
    if isinstance(diagram, torch.Tensor):
        diagram = diagram.detach().cpu().numpy()
    bars = np.asarray(diagram, dtype=np.float64)
    if bars.ndim != 2 or bars.shape[1] != 2:
        raise ValueError("Expected a diagram of shape (n, 2)")
    birth, death = bars.T
    if not np.isfinite(birth).all() or not (birth <= death).all():
        raise ValueError("Diagram requires finite births and deaths >= births")
    # Ripser omits exact diagonal bars, including zero-length H0 pairs.
    essential = np.isposinf(death)
    finite = bars[~essential & (birth < death)]
    return finite[np.lexsort((finite[:, 1], finite[:, 0]))], np.sort(birth[essential])


def compare_diagrams(actual, reference, atol=1e-4):
    """Return (matched, count or count pair, maximum absolute error).

    Ignore only exact diagonal bars. Match finite endpoints and the births
    of essential bars separately, retaining multiplicity in both groups.
    """
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    a, a_inf = _split(actual)
    b, b_inf = _split(reference)
    count = len(a) + len(a_inf)
    if len(a) != len(b) or len(a_inf) != len(b_inf):
        return False, (count, len(b) + len(b_inf)), float("inf")

    essential_err = np.abs(a_inf - b_inf).max(initial=0.)
    finite_err = np.abs(a - b).max(initial=0.)
    if finite_err > atol and len(a) > 1 and (np.ptp(a[:, 0]) or np.ptp(b[:, 0])):
        # Near-tied births may swap order between float32 implementations.
        # A one-to-one match prevents reusing a close bar for two candidates.
        from scipy.sparse.csgraph import maximum_bipartite_matching
        from scipy.spatial import cKDTree

        graph = cKDTree(a).sparse_distance_matrix(
            cKDTree(b), atol, p=np.inf, output_type="coo_matrix",
        )
        match = maximum_bipartite_matching(graph.tocsr(), perm_type="column")
        if (match >= 0).all():
            finite_err = np.abs(a - b[match]).max()

    error = float(max(essential_err, finite_err))
    return error <= atol, count, error


def check_parity(diagrams, reference, case):
    """Reject a timed run with incorrect results before publishing timings."""
    if len(diagrams) != len(reference):
        raise ValueError(f"{case} returned the wrong number of dimensions")
    for dim, (actual, expected) in enumerate(zip(diagrams, reference)):
        ok, count, error = compare_diagrams(actual, expected)
        if not ok:
            raise ValueError(
                f"Parity failed for {case} H{dim}, count={count}, maxerr={error}"
            )
