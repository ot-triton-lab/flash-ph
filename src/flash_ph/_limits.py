"""Shared limits for the materialized H1 cohomology path."""

MAX_TRIANGLES = 10_000_000


class TriangleLimitExceeded(ValueError):
    """The count pass exceeded the triangle budget before emission."""
