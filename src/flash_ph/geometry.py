"""Rules shared by automatic Rips and Čech searches.

Graph limits are float64 squared diameters. Rips uses float32 lengths
as filtration values. Čech keeps squared ball diameters until output,
then returns radii.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol, TypeVar, runtime_checkable

from torch import Tensor

from flash_ph.graph import Graph

if TYPE_CHECKING:
    from flash_ph.rips_stream import HostForest, PackedTree


class EdgeSearch(NamedTuple):
    """Result for the edges of a graph.

    Row e of ``faces`` has the edges from the ends of e to a witness, or -1 for a critical
    edge. The needed triangles are rows of edges, the longest one first, with ascending
    values.
    """
    faces: Tensor
    triangles: Tensor
    value: Tensor


class CellSearch(NamedTuple):
    """Result for the edges of a graph, with ``EdgeSearch`` as ``edges``.

    ``root`` is the parent of the triangles on an edge that have no row in ``tree``, or
    -1. ``start`` has the first row of each edge and their number. A row is an edge, the
    third point of a triangle and its parent, or the complement of its number in
    ``edges.triangles``. ``cells`` are tetrahedra, as an edge and two points, with
    ascending values. Large Rips graphs can stage the same parent records on
    the host and then read them from a packed tree.
    """
    edges: EdgeSearch
    root: Tensor
    start: Tensor
    tree: Tensor | HostForest | PackedTree
    cells: Tensor
    value: Tensor


# Late supplies the context. The rules take it as input so these definitions
# stay independent of the solver.
_Context = TypeVar("_Context", contravariant=True)


@runtime_checkable
class Geometry(Protocol[_Context]):
    """Operations supplied by the Rips and Cech classes to a search."""
    lune: bool        # Witness region is a lune or a diameter ball.
    capped: bool      # Whether the cutoff bounds the scaled search.
    most: float       # Maximum width used to rule out witnesses.
    further: float    # Graph size multiplier near the last critical edge.
    shortest: float   # Lower bound on longest edge squared / ball diameter squared.

    @staticmethod
    def value(square: Tensor) -> Tensor:
        """Convert squared diameters to internal filtration values."""
        ...

    @staticmethod
    def square(value: float) -> float:
        """Map an internal value back to a squared diameter."""
        ...

    @staticmethod
    def unit(value: Tensor, /) -> Tensor:
        """Return public float32 lengths or radii."""
        ...

    @staticmethod
    def lengths(points: Tensor, i: Tensor, j: Tensor, limit: float, /) -> Tensor:
        """Internal values of edges, infinite at or above the squared limit."""
        ...

    @staticmethod
    def search(graph: Graph, limit: float, rows: int) -> EdgeSearch: ...

    @staticmethod
    def tetrahedra(graph: Graph, ends: Tensor, limit: float, size: int) -> CellSearch: ...

    @staticmethod
    def is_witness(late: _Context, i: Tensor, j: Tensor, m: Tensor) -> Tensor: ...

    @staticmethod
    def settle(late: _Context, pairs: Tensor) -> Tensor: ...

    @staticmethod
    def late_triangles(late: _Context, pairs: Tensor) -> tuple[Tensor, Tensor]: ...

    @staticmethod
    def critical_triangles(late: _Context, pairs: Tensor) -> tuple[Tensor, Tensor]: ...
