"""Shared limits for triangle enumeration."""

MAX_TRIANGLES = 10_000_000
# Explicit H2 diagrams align each cut to a complete edge link.
H2_TILE_ROWS = 131_072


class TriangleLimitExceeded(ValueError):
    """The count pass exceeded the triangle budget before emission."""
