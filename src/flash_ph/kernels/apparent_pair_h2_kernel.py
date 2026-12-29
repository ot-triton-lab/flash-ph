"""Compatibility import for the standalone triangle intersection scan.

Current H2 queries use ordered links or the streaming CPU reduction.
"""
from flash_ph._legacy.apparent_pair_h2_kernel import h2_apparent_pair_scan

__all__ = ["h2_apparent_pair_scan"]
