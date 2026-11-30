"""Spatial acceleration structures used by tractography domains."""

from typing import Any

import numpy as np
import pyopencl.cltypes as clt

from .opencl import BufferAccess, OpenCLRuntime


class BVH:
    """Binary hierarchy over axis-aligned primitive bounds.

    This class builds and stores the tree topology independently of primitive
    geometry. Specializations can derive bounds for triangles, tetrahedra, or
    other primitives and provide matching OpenCL source and geometry data.
    Node records use ``(left, right, first, count)``. A positive ``count``
    marks a leaf whose primitive IDs occupy
    ``ordered_primitives[first:first + count]``. Internal nodes store their
    left and right child indices and have a zero count.
    """

    def __init__(
        self,
        bounds_min: np.ndarray,
        bounds_max: np.ndarray,
        leaf_size: int = 4,
    ) -> None:
        """Build a binary hierarchy from per-primitive axis-aligned bounds.

        Bounds are supplied as matching arrays of three-dimensional minima
        and maxima. The tree recursively splits primitives at the median of
        their centers along the longest axis of the current node bounds.

        Args:
            bounds_min: Primitive lower bounds with shape
                ``(n_primitives, 3)``.
            bounds_max: Primitive upper bounds with shape
                ``(n_primitives, 3)``.
            leaf_size: Maximum number of primitives stored in a leaf. Defaults
                to 4.

        Raises:
            ValueError: If bounds are empty, malformed, non-finite, inverted,
                or if ``leaf_size`` is not a positive integer.
        """
        minimum = np.asarray(bounds_min, dtype=np.float64)
        maximum = np.asarray(bounds_max, dtype=np.float64)
        if minimum.ndim != 2 or minimum.shape[1:] != (3,):
            raise ValueError("bounds_min must have shape (n_primitives, 3).")
        if maximum.shape != minimum.shape:
            raise ValueError("bounds_max must have the same shape as bounds_min.")
        if len(minimum) == 0:
            raise ValueError("There must be at least one primitive bound.")
        if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
            raise ValueError("Primitive bounds must contain only finite values.")
        if np.any(minimum > maximum):
            raise ValueError("Each primitive minimum must be <= its maximum.")
        if not isinstance(leaf_size, (int, np.integer)) or leaf_size < 1:
            raise ValueError("leaf_size must be a positive integer.")

        n_primitives = len(minimum)
        if n_primitives > np.iinfo(np.uint32).max:
            raise ValueError("The BVH exceeds the supported primitive count.")

        centers = (minimum + maximum) * 0.5
        node_min: list[np.ndarray | None] = []
        node_max: list[np.ndarray | None] = []
        node_data: list[tuple[int, int, int, int] | None] = []
        ordered_primitives: list[int] = []

        def build(primitive_ids: np.ndarray) -> int:
            node_id = len(node_data)
            node_min.append(None)
            node_max.append(None)
            node_data.append(None)
            bounds_lower = minimum[primitive_ids].min(axis=0)
            bounds_upper = maximum[primitive_ids].max(axis=0)

            if len(primitive_ids) <= leaf_size:
                first = len(ordered_primitives)
                ordered_primitives.extend(int(i) for i in primitive_ids)
                node_data[node_id] = (-1, -1, first, len(primitive_ids))
            else:
                axis = int(np.argmax(bounds_upper - bounds_lower))
                sorted_ids = primitive_ids[np.argsort(centers[primitive_ids, axis])]
                middle = len(sorted_ids) // 2
                left = build(sorted_ids[:middle])
                right = build(sorted_ids[middle:])
                node_data[node_id] = (left, right, 0, 0)

            node_min[node_id] = bounds_lower
            node_max[node_id] = bounds_upper
            return node_id

        build(np.arange(n_primitives, dtype=np.int32))
        self.bounds_min = np.zeros((len(node_data), 4), dtype=clt.float)
        self.bounds_max = np.zeros((len(node_data), 4), dtype=clt.float)
        self.bounds_min[:, :3] = np.asarray(node_min)
        self.bounds_max[:, :3] = np.asarray(node_max)
        self.nodes = np.ascontiguousarray(node_data, dtype=clt.int)
        self.ordered_primitives = np.ascontiguousarray(
            ordered_primitives, dtype=clt.uint
        )
        self.n_nodes = len(node_data)

    def get_source(self) -> str:
        """Return OpenCL source required by this acceleration structure.

        The generic tree topology has no primitive-specific traversal code, so
        this implementation returns an empty string. A specialization can
        return an include or inline definitions for its primitive traversal.

        Returns:
            OpenCL source text, empty for the generic hierarchy.
        """
        return ""

    def get_args(self, runtime: OpenCLRuntime) -> list[Any]:
        """Upload tree arrays and return OpenCL arguments in kernel order.

        Args:
            runtime: Runtime whose context will own the created buffers.

        Returns:
            Buffers for node lower bounds, upper bounds, node records, ordered
            primitive IDs, followed by the number of nodes.
        """
        return [
            runtime.buffer_from_array(self.bounds_min, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(self.bounds_max, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(self.nodes, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(
                self.ordered_primitives, BufferAccess.READ_ONLY
            ),
            clt.uint(self.n_nodes),
        ]


class TriangleBVH(BVH):
    """BVH specialization for triangle bounds and segment-hit traversal.

    The inherited tree arrays contain the hierarchy and triangle ordering.
    Triangle vertex/index buffers remain the responsibility of the owner that
    combines this structure with the triangle geometry.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        leaf_size: int = 4,
    ) -> None:
        """Construct the hierarchy from mesh vertices and triangle indices.

        Args:
            vertices: Finite vertex coordinates with shape ``(n_vertices, 3)``.
            triangles: Integer vertex indices with shape ``(n_triangles, 3)``.
            leaf_size: Maximum number of triangles stored in each leaf.

        Raises:
            TypeError: If ``triangles`` does not have an integer dtype.
            ValueError: If the arrays have invalid shapes or coordinates,
                triangles are empty, or an index is out of range.
        """
        points = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(triangles)
        if points.ndim != 2 or points.shape[1:] != (3,):
            raise ValueError("vertices must have shape (n_vertices, 3).")
        if faces.ndim != 2 or faces.shape[1:] != (3,):
            raise ValueError("triangles must have shape (n_triangles, 3).")
        if faces.dtype.kind not in "iu":
            raise TypeError("triangles must contain integer vertex indices.")
        if not np.all(np.isfinite(points)):
            raise ValueError("vertices must contain only finite coordinates.")
        if faces.size and (np.any(faces < 0) or np.any(faces >= len(points))):
            raise ValueError("triangles contains an out-of-range vertex index.")
        if len(faces) == 0:
            raise ValueError("There must be at least one triangle.")

        triangle_vertices = points[faces]
        super().__init__(
            triangle_vertices.min(axis=1),
            triangle_vertices.max(axis=1),
            leaf_size=leaf_size,
        )

    def get_source(self) -> str:
        """Return the include for triangle-specific OpenCL traversal code.

        Returns:
            Include directive for the packaged triangle BVH kernel resource.
        """
        return '#include "acceleration/triangle_bvh.cl"\n'


class TetrahedronBVH(BVH):
    """BVH specialization for point queries against tetrahedron bounds.

    Tetrahedron membership is evaluated by the owning domain after traversal
    emits candidate primitive IDs. The inherited arrays contain only the
    hierarchy and tetrahedron ordering.
    """

    def get_source(self) -> str:
        """Return the OpenCL type and argument macros for tetrahedron trees."""
        return '#include "acceleration/tetrahedron_bvh.cl"\n'
