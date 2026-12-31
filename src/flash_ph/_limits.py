"""Shared limits for explicit Rips queries."""

# Each streamed H2 key ends in two packed vertex fields.
H2_VERTEX_BITS = 16
H2_VERTEX_MASK = (1 << H2_VERTEX_BITS) - 1

MAX_TRIANGLES = 10_000_000
# Explicit H2 diagrams align each cut to a complete edge link.
H2_TILE_ROWS = 131_072


class TriangleLimitExceeded(ValueError):
    """The count pass exceeded the triangle budget before emission."""
