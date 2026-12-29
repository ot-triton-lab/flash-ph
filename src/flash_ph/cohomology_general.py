"""Compatibility imports for standalone filtered complexes.

The general reducer accepts precomputed cofacets. Current Rips pair
queries use the specialized CPU column reducer directly.
"""
from flash_ph._legacy.cohomology_general import (
    compute_global_ranks,
    general_cohomology_reduce,
)
from flash_ph import cpu_cohomology as _columns

# Preserve the private name used by older callers.
_general_cohomology_reduce_v2 = _columns.reduce_columns

__all__ = ["compute_global_ranks", "general_cohomology_reduce"]
