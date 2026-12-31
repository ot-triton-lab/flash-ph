"""Numba column reduction for CPU H1 simplex pairs.

The caller provides the cofacet CSR, apparent pivots and descending order.
The same state can also be used for successive chunks of a column stream.
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit, objmode

from flash_ph._numba_utils import MAX_COL, _hm_get, _hm_set, _sorted_merge_xor_single


@njit(cache=True)
def reduce_columns(
    col_ranks,              # (K,) int32
    cofacet_offsets,        # (K+1,) int32
    cofacet_ranks,          # (total_cofacets,) int32
    skip_mask,              # (K,) bool — extended: apparent pairs already True
    rank_to_filt,           # (total,) float32 or None for all pairs
    cofacet_max_face_rank,  # (total,) int32 — precomputed by caller
    # Pre-populated hash map + pool from apparent pairs:
    pre_hm_keys, pre_hm_vals, pre_hm_cap,
    pre_pool_data, pre_piv_start, pre_piv_length,
    pre_pool_ptr, pre_num_piv,
    order,                  # Column indices in descending filtration rank
    budget_s=0.0,           # time budget in seconds (0 = unlimited)
    return_all_pairs=False,
):
    """Reduce residual columns using precomputed apparent pivots.

    Apparent pairs are already in skip_mask (True) and their columns are
    pre-loaded into the hash map + pool. This kernel only processes residual
    (non-apparent, non-skipped) columns.

    ``order`` is the full descending rank order or a chunk of its residual
    columns. Chunks share the pivot state and each return their own results.

    If ``budget_s > 0``, the function checks ``time.perf_counter()`` every
    100 XOR iterations.  When the budget is exceeded, it returns early with
    ``pool_ptr = -1`` as a timeout sentinel.

    With ``return_all_pairs`` the caller may omit the filtration table by
    passing None. This mode keeps zero-length pairs. Both modes raise on
    capacity loss to prevent silently returning incorrect intervals.
    """
    if rank_to_filt is None and not return_all_pairs:
        raise ValueError("Filtering zero-length pairs requires filtration values")
    K = col_ranks.shape[0]

    # Returned slices retain their backing arrays until chunks are joined.
    # Each visited column can contribute at most one entry per output.
    n_order = order.shape[0]
    pair_births = np.empty(n_order, dtype=np.int32)
    pair_deaths = np.empty(n_order, dtype=np.int32)
    ess_births = np.empty(n_order, dtype=np.int32)
    all_pivots = np.empty(n_order, dtype=np.int32)
    n_pairs = 0
    n_ess = 0
    n_all_piv = 0

    # Use pre-populated state
    hm_keys = pre_hm_keys
    hm_vals = pre_hm_vals
    hm_cap = pre_hm_cap
    pool_data = pre_pool_data
    piv_start = pre_piv_start
    piv_length = pre_piv_length
    pool_ptr = pre_pool_ptr
    num_piv = pre_num_piv
    pool_cap = pool_data.shape[0]

    # One extra slot detects a truncated XOR.
    capacity = MAX_COL + 1
    cur = np.empty(capacity, dtype=np.int32)
    tmp = np.empty(capacity, dtype=np.int32)

    # Time budget tracking via objmode (Numba doesn't support time.* natively)
    has_budget = budget_s > 0.0
    t_start = 0.0
    if has_budget:
        with objmode(t_start='float64'):
            t_start = time.perf_counter()

    for ki in range(n_order):
        idx = order[ki]
        if skip_mask[idx]:
            continue

        r_e = col_ranks[idx]

        # Load cofacets from pre-computed CSR
        c_start = cofacet_offsets[idx]
        c_end = cofacet_offsets[idx + 1]
        cn = c_end - c_start

        if cn == 0:
            ess_births[n_ess] = r_e
            n_ess += 1
            continue

        # Safety-net apparent pair check (catches GPU false negatives)
        youngest_cof = cofacet_ranks[c_start]
        if cofacet_max_face_rank[youngest_cof] == r_e:
            all_pivots[n_all_piv] = youngest_cof
            n_all_piv += 1

            if pool_ptr + cn <= pool_cap and num_piv < K:
                _hm_set(hm_keys, hm_vals, hm_cap,
                         np.int64(youngest_cof), np.int64(num_piv))
                piv_start[num_piv] = pool_ptr
                piv_length[num_piv] = cn
                for i in range(cn):
                    pool_data[pool_ptr + i] = cofacet_ranks[c_start + i]
                pool_ptr += cn
                num_piv += 1
            else:
                raise MemoryError("Native reduction pivot pool exhausted")

            if (rank_to_filt is None or return_all_pairs
                    or rank_to_filt[youngest_cof] > rank_to_filt[r_e]):
                pair_births[n_pairs] = r_e
                pair_deaths[n_pairs] = youngest_cof
                n_pairs += 1
            continue

        # Copy cofacet ranks into working buffer
        if cn > MAX_COL:
            raise MemoryError("Native reduction column capacity exceeded")
        for i in range(cn):
            cur[i] = cofacet_ranks[c_start + i]

        # Reduction loop
        xor_iters = 0
        timed_out = False
        while cn > 0:
            piv = cur[0]
            piv_idx = _hm_get(hm_keys, hm_vals, hm_cap, np.int64(piv))
            if piv_idx == -1:
                break

            ps = piv_start[piv_idx]
            plen = piv_length[piv_idx]
            cn = _sorted_merge_xor_single(
                cur, cn,
                pool_data[ps:ps + plen], plen,
                tmp,
            )
            if cn > MAX_COL:
                raise MemoryError("Native reduction column capacity exceeded")
            for i in range(cn):
                cur[i] = tmp[i]

            # Intra-column budget check (every 100 XOR iterations)
            xor_iters += 1
            if has_budget and xor_iters % 100 == 0:
                over = False
                with objmode(over='boolean'):
                    over = (time.perf_counter() - t_start) > budget_s
                if over:
                    timed_out = True
                    break

        if timed_out:
            return (pair_births[:n_pairs], pair_deaths[:n_pairs],
                    ess_births[:n_ess], all_pivots[:n_all_piv],
                    np.int64(-1), num_piv)

        if cn > 0:
            piv = cur[0]
            piv_rank = np.int32(piv)

            all_pivots[n_all_piv] = piv_rank
            n_all_piv += 1

            if pool_ptr + cn <= pool_cap and num_piv < K:
                _hm_set(hm_keys, hm_vals, hm_cap, np.int64(piv), np.int64(num_piv))
                piv_start[num_piv] = pool_ptr
                piv_length[num_piv] = cn
                for i in range(cn):
                    pool_data[pool_ptr + i] = cur[i]
                pool_ptr += cn
                num_piv += 1
            else:
                raise MemoryError("Native reduction pivot pool exhausted")

            if (rank_to_filt is None or return_all_pairs
                    or rank_to_filt[piv_rank] > rank_to_filt[r_e]):
                pair_births[n_pairs] = r_e
                pair_deaths[n_pairs] = piv_rank
                n_pairs += 1
        else:
            # Column reduced to zero via XOR: essential birth (infinite bar).
            ess_births[n_ess] = r_e
            n_ess += 1

    return (pair_births[:n_pairs], pair_deaths[:n_pairs],
            ess_births[:n_ess], all_pivots[:n_all_piv],
            pool_ptr, num_piv)
