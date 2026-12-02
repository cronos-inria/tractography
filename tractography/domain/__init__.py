"""Domain types, operations, and persistence helpers."""

from . import boundary
from .boundary import BoundaryMesh
from .core import (
    BaseDomain,
    ContainsResult,
    Image,
    LocateResult,
    Points,
    Tetrahedral,
    contains,
    locate,
)
from .io import export_boundary, load, save
