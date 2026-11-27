from abc import ABC, abstractmethod
from importlib.resources import files
from typing import Any

from nibabel.affines import apply_affine
from nibabel.spatialimages import SpatialImage
import numpy as np
import pyopencl.cltypes as clt
import trimesh
from trimesh import Trimesh

from .opencl import BufferAccess, OpenCLRuntime

type Points = np.ndarray[tuple[int, int], Any]
type LocateResult = np.ndarray[tuple[int], np.dtype[np.int32]]
type ContainsResult = np.ndarray[tuple[int], np.dtype[np.bool_]]

_OPENCL_DIR = files("tractography.resources") / "kernels"


class BaseDomain(ABC):
    """Abstract interface for domains used to constrain tractography.

    ``domain_locate()`` is the authoritative definition of domain membership.
    It returns a non-negative domain-specific ID for points inside the domain
    and ``-1`` for points outside. ``contains()`` derives its result from this
    locator.
    ``boundary`` supplies the surface used for boundary sampling and endpoint
    intersections; subclasses need not assume it encloses every point in the
    domain.

    Subclasses provide their domain-specific OpenCL definitions through
    ``get_source()`` and should append ``super().get_source()`` to include the
    shared boundary sampler. Their ``get_args()`` implementations should also
    append ``super().get_args(runtime)`` to include the boundary buffers.
    """

    def __init__(self, boundary: Trimesh) -> None:
        """Initialize the base domain.

        Boundary triangles must be non-degenerate and wound so their normals
        point out of the domain.
        """
        super().__init__()
        self.boundary = boundary
        self._set_boundary_data(boundary)

    def _set_boundary_data(self, boundary: Trimesh) -> None:
        if len(boundary.faces) == 0:
            raise ValueError("The boundary mesh must contain at least one triangle.")

        vertices = np.asarray(boundary.vertices, dtype=np.float64)
        faces = np.asarray(boundary.faces, dtype=np.uint32)
        triangle_areas = np.asarray(boundary.area_faces, dtype=np.float64)
        valid = np.isfinite(triangle_areas) & (triangle_areas > 0)
        faces = faces[valid]
        triangle_areas = triangle_areas[valid]
        if len(faces) == 0:
            raise ValueError("The boundary mesh must contain a non-degenerate triangle.")

        vertices4 = np.ones((len(vertices), 4), dtype=clt.float)
        vertices4[:, :3] = vertices
        indices4 = np.zeros((len(faces), 4), dtype=clt.uint)
        indices4[:, :3] = faces
        total_area = float(np.sum(triangle_areas, dtype=np.float64))
        if not np.isfinite(total_area) or total_area <= 0:
            raise ValueError("The boundary mesh must have a finite, positive area.")
        cumulative = np.cumsum(triangle_areas / total_area).astype(clt.float)
        cumulative[-1] = 1.0

        self.boundary_vertices = np.ascontiguousarray(vertices4)
        self.boundary_indices = np.ascontiguousarray(indices4)
        self.boundary_cumulative_areas = np.ascontiguousarray(cumulative)
        self.n_boundary_triangles = len(faces)

        # Build a compact binary BVH over the same non-degenerate triangles
        # used by the boundary sampler. Leaves reference slots in
        # boundary_indices, not the original mesh face array.
        triangle_vertices = vertices[faces]
        triangle_min = triangle_vertices.min(axis=1)
        triangle_max = triangle_vertices.max(axis=1)
        centroids = (triangle_min + triangle_max) * 0.5
        node_min: list[np.ndarray | None] = []
        node_max: list[np.ndarray | None] = []
        node_data: list[tuple[int, int, int, int] | None] = []
        ordered_triangles: list[int] = []
        leaf_size = 4

        def build_bvh(triangle_ids: np.ndarray) -> int:
            node_id = len(node_data)
            node_min.append(None)
            node_max.append(None)
            node_data.append(None)
            bounds_min = triangle_min[triangle_ids].min(axis=0)
            bounds_max = triangle_max[triangle_ids].max(axis=0)

            if len(triangle_ids) <= leaf_size:
                start = len(ordered_triangles)
                ordered_triangles.extend(int(i) for i in triangle_ids)
                node_data[node_id] = (-1, -1, start, len(triangle_ids))
            else:
                axis = int(np.argmax(bounds_max - bounds_min))
                sorted_ids = triangle_ids[np.argsort(centroids[triangle_ids, axis])]
                middle = len(sorted_ids) // 2
                left = build_bvh(sorted_ids[:middle])
                right = build_bvh(sorted_ids[middle:])
                node_data[node_id] = (left, right, 0, 0)

            node_min[node_id] = bounds_min
            node_max[node_id] = bounds_max
            return node_id

        build_bvh(np.arange(len(faces), dtype=np.int32))
        self.boundary_bvh_bounds_min = np.zeros((len(node_min), 4), dtype=clt.float)
        self.boundary_bvh_bounds_max = np.zeros((len(node_max), 4), dtype=clt.float)
        self.boundary_bvh_bounds_min[:, :3] = np.asarray(node_min)
        self.boundary_bvh_bounds_max[:, :3] = np.asarray(node_max)
        self.boundary_bvh_nodes = np.ascontiguousarray(node_data, dtype=clt.int)
        self.boundary_bvh_triangles = np.ascontiguousarray(ordered_triangles, dtype=clt.uint)
        self.n_boundary_bvh_nodes = len(node_data)

    def get_source(self) -> str:
        """Return OpenCL definitions for boundary sampling and the BVH type."""
        return r"""
        #include "utils/core.cl"
        #include "utils/bvh.cl"

        typedef struct {
            __global const float4* vertices;
            __global const uint4* indices;
            __global const float* cumulative_areas;
            uint n_triangles;
        } Boundary;

        inline void domain_sample_boundary(
            Boundary boundary,
            uint2* rng_state,
            float3* point,
            float3* orientation,
            uint* sampled_triangle,
            float3* barycentric)
        {
            const float target = randu(rng_state);
            uint lower = 0;
            uint upper = boundary.n_triangles;
            while (lower < upper) {
                const uint middle = lower + (upper - lower) / 2;
                if (boundary.cumulative_areas[middle] <= target) {
                    lower = middle + 1;
                } else {
                    upper = middle;
                }
            }
            const uint triangle_id = min(lower, boundary.n_triangles - 1);
            *sampled_triangle = triangle_id;
            const uint4 indices = boundary.indices[triangle_id];
            const float3 a = boundary.vertices[indices.x].xyz;
            const float3 b = boundary.vertices[indices.y].xyz;
            const float3 c = boundary.vertices[indices.z].xyz;

            const float root_u = sqrt(randu(rng_state));
            const float v = randu(rng_state);
            *barycentric = (float3)(1.0f - root_u, root_u * (1.0f - v), root_u * v);
            const float3 sampled = (1.0f - root_u) * a
                + root_u * (1.0f - v) * b
                + root_u * v * c;
            const float3 outward = normalize(cross(b - a, c - a));
            *orientation = -outward;
            *point = sampled + 1e-4f * (*orientation);
        }

        """

    def get_args(self, runtime: OpenCLRuntime) -> list[Any]:
        """Upload boundary data and return its OpenCL arguments.

        Args:
            runtime: Runtime for creating domain buffers.

        Returns:
            Boundary vertices, triangle indices, normalized cumulative areas,
            triangle count, BVH bounds/nodes/triangle order, and BVH node count
            in ``DOMAIN_ARGS`` order.
        """
        return [
            runtime.buffer_from_array(self.boundary_vertices, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(self.boundary_indices, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(
                self.boundary_cumulative_areas, BufferAccess.READ_ONLY
            ),
            clt.uint(self.n_boundary_triangles),
            runtime.buffer_from_array(
                self.boundary_bvh_bounds_min, BufferAccess.READ_ONLY
            ),
            runtime.buffer_from_array(
                self.boundary_bvh_bounds_max, BufferAccess.READ_ONLY
            ),
            runtime.buffer_from_array(self.boundary_bvh_nodes, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(
                self.boundary_bvh_triangles, BufferAccess.READ_ONLY
            ),
            clt.uint(self.n_boundary_bvh_nodes),
        ]

    @abstractmethod
    def domain_locate(
        self, points: Points, hints: np.ndarray | None = None
    ) -> LocateResult:
        """Return a domain-specific integer ID for each world-space point.

        Args:
            points: Array of points with shape ``(n_points, 3)``.
            hints: Optional integer IDs from previous queries, one per point.

        Returns:
            Integer array with one ID per point, using ``-1`` outside.

        Note:
            Boundary geometry is for sampling and intersections. It does not
            replace this locator, since a domain's supplied boundary
            may be open or may represent only part of its extent.
        """
        pass

    def contains(self, points: Points) -> ContainsResult:
        """Return whether each world-space point is in the domain."""
        return self.domain_locate(points) >= 0


def _voxel_boundary_mesh(mask: np.ndarray, affine: np.ndarray) -> Trimesh:
    """Build the exact surface of the union of occupied voxel cells.

    Voxel centers have integer coordinates and each voxel occupies a unit
    half-open cell. A face is emitted only where an occupied voxel neighbors
    an empty voxel or the outside of the array.
    """
    face_definitions = (
        ((-1, 0, 0), ((-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1))),
        ((1, 0, 0), ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1))),
        ((0, -1, 0), ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1))),
        ((0, 1, 0), ((-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1))),
        ((0, 0, -1), ((-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1))),
        ((0, 0, 1), ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))),
    )

    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    quads: list[np.ndarray] = []
    for direction, corner_offsets in face_definitions:
        neighbor_slices = tuple(
            slice(1 + offset, 1 + offset + size)
            for offset, size in zip(direction, mask.shape)
        )
        exposed_voxels = np.argwhere(mask & ~padded[neighbor_slices])
        if len(exposed_voxels) == 0:
            continue
        offsets = np.asarray(corner_offsets, dtype=np.int64)
        quads.append(2 * exposed_voxels[:, np.newaxis, :] + offsets)

    doubled_corners = np.concatenate(quads, axis=0).reshape(-1, 3)
    unique_corners, inverse_indices = np.unique(
        doubled_corners, axis=0, return_inverse=True
    )
    quad_faces = inverse_indices.reshape(-1, 4)
    triangles = np.concatenate(
        (quad_faces[:, (0, 1, 2)], quad_faces[:, (0, 2, 3)]), axis=0
    )
    voxel_vertices = unique_corners.astype(np.float64) * 0.5
    world_vertices = apply_affine(affine, voxel_vertices)

    # Reverse the winding of the triangles if the affine includes a
    # reflection (negative determinant).
    if np.linalg.det(affine[:3, :3]) < 0:
        triangles = triangles[:, [0, 2, 1]]

    return Trimesh(vertices=world_vertices, faces=triangles, process=False)


class Image(BaseDomain):
    """Tracking domain defined by the nonzero voxels of a 3D image.

    Each voxel occupies the half-open cell ``[i - 0.5, i + 0.5)`` on each
    index axis. The boundary mesh is the exposed-face surface of the union of
    those cells. ``domain_locate()`` remains the authoritative locator.
    """

    def __init__(self, image_data: SpatialImage):
        """Initialize the domain from a 3D spatial image.

        The image is converted to a binary mask. Its inverse affine is retained
        to map world-space points to voxel coordinates.

        Args:
            image_data: 3D image defining the domain.

        Raises:
            ValueError: If the image is not 3D.
        """

        if image_data.ndim != 3:
            raise ValueError("Only 3D images are supported for image domains.")

        self.values = np.ascontiguousarray(
            image_data.get_fdata() != 0, 
            dtype=clt.int
        )
        self.dims = np.ascontiguousarray((*image_data.shape, 0), dtype=clt.uint)
        affine = image_data.affine
        self.inverse_affine = np.ascontiguousarray(
            np.linalg.inv(affine if affine is not None else np.eye(4)), 
            dtype=clt.float,
        )
        if not np.any(self.values):
            raise ValueError("Image domain must contain at least one nonzero voxel.")
        boundary = _voxel_boundary_mesh(
            self.values.astype(bool), affine if affine is not None else np.eye(4)
        )
        
        # Do not call fix_normals here. The voxel-face construction already
        # determines the correct orientation relative to occupied voxels.
        # Generic multibody repair can incorrectly reverse cavity surfaces.
  
        super().__init__(boundary)

    def get_source(self) -> str:
        """Return OpenCL source for image location and boundary sampling."""
        return super().get_source() + """
        #define DOMAIN_ARGS \\
            __global const float4* domain_boundary_vertices, \\
            __global const uint4* domain_boundary_indices, \\
            __global const float* domain_boundary_cumulative_areas, \\
            uint domain_n_boundary_triangles, \\
            __global const float4* domain_boundary_bvh_bounds_min, \\
            __global const float4* domain_boundary_bvh_bounds_max, \\
            __global const int4* domain_boundary_bvh_nodes, \\
            __global const uint* domain_boundary_bvh_triangles, \\
            uint domain_n_boundary_bvh_nodes, \\
            __global const int* domain_mask, \\
            const uint3 domain_dims, \\
            __global const float4* domain_inverse_affine

        #define DOMAIN_BUILD(d) \\
            Boundary boundary = { \\
                domain_boundary_vertices, \\
                domain_boundary_indices, \\
                domain_boundary_cumulative_areas, \\
                domain_n_boundary_triangles \\
            }; \\
            BVH boundary_bvh = { \\
                domain_boundary_vertices, \\
                domain_boundary_indices, \\
                domain_boundary_bvh_bounds_min, \\
                domain_boundary_bvh_bounds_max, \\
                domain_boundary_bvh_nodes, \\
                domain_boundary_bvh_triangles, \\
                domain_n_boundary_bvh_nodes \\
            }; \\
            Domain d = { \\
                boundary, boundary_bvh, domain_mask, domain_dims, domain_inverse_affine \\
            };

        typedef struct {
            Boundary boundary;
            BVH boundary_bvh;
            __global const int* mask;
            uint3 dims;
            __global const float4* domain_inverse_affine;
        } Domain;

        int domain_locate(Domain d, float3 pos, int hint) {

            // Transform the point from world coordinates to voxel coordinates.
            float4 pos_h = (float4)(pos.x, pos.y, pos.z, 1.0f);
            float4 voxel_h = (float4)(
                dot(d.domain_inverse_affine[0], pos_h),
                dot(d.domain_inverse_affine[1], pos_h),
                dot(d.domain_inverse_affine[2], pos_h),
                1.0f);
            // Voxels occupy half-open cells [i - 0.5, i + 0.5), matching
            // the exposed-face boundary generated by Image.
            int3 voxel = convert_int3(floor(voxel_h.xyz + 0.5f));

            // Check if the voxel coordinates are within the image bounds.
            if (voxel.x < 0 || voxel.x >= d.dims.x ||
                voxel.y < 0 || voxel.y >= d.dims.y ||
                voxel.z < 0 || voxel.z >= d.dims.z) {
                return -1;
            }

            // Any non-zero value in the mask indicates the voxel is within the
            // domain.
            int idx = voxel.x * (d.dims.y * d.dims.z) + voxel.y * d.dims.z + voxel.z;
            return d.mask[idx] != 0 ? idx : -1;
        }
        """

    def get_args(self, runtime: OpenCLRuntime) -> list[Any]:
        """Create OpenCL buffers and return arguments for the image domain.

        Args:
            runtime: Runtime for creating the buffers.

        Returns:
            The mask, dimensions, and inverse-affine kernel arguments.
        """
        values_buffer = runtime.buffer_from_array(self.values, BufferAccess.READ_ONLY)
        affine_buffer = runtime.buffer_from_array(
            self.inverse_affine, BufferAccess.READ_ONLY
        )
        return super().get_args(runtime) + [values_buffer, self.dims, affine_buffer]

    def domain_locate(
        self, points: Points, hints: np.ndarray | None = None
    ) -> LocateResult:
        """Return flat C-order voxel IDs for occupied in-bounds points.

        Points are mapped to the nearest voxel using the image's inverse affine.
        Points outside the image or in zero-valued voxels return ``-1``.
        Hints are ignored. This method is an implementation reference; use
        ``tg.domain.locate`` for OpenCL execution.

        Args:
            points: Array of points with shape ``(n_points, 3)``.

        Returns:
            Integer array with one C-order flattened voxel ID per point.
        """

        # Convert all points to homogeneous coordinates.
        voxel = np.floor(apply_affine(self.inverse_affine, points) + 0.5).astype(int)

        # Check if the voxel coordinates are within the image bounds.
        x, y, z = voxel[:, :3].T
        width, height, depth = self.values.shape
        in_bounds = (
            (0 <= x) & (x < width)
            & (0 <= y) & (y < height)
            & (0 <= z) & (z < depth)
        )

        result = np.full(x.shape, -1, dtype=np.int32)
        occupied = np.zeros(x.shape, dtype=np.bool_)
        occupied[in_bounds] = self.values[*voxel[in_bounds].T] != 0
        result[occupied] = (
            x[occupied] * (height * depth)
            + y[occupied] * depth
            + z[occupied]
        )
        return result


class Tetrahedral(BaseDomain):
    """Tracking domain defined by a conforming tetrahedral volume mesh.

    Membership is tested with barycentric coordinates. The absolute tolerance
    is ``1e-4`` in world-space distance from each tetrahedron face.
    """

    tolerance = 1e-4

    def __init__(self, vertices: np.ndarray, tetrahedra: np.ndarray) -> None:
        """Create a domain from world-space vertices and tetrahedron indices.

        Args:
            vertices: Finite numeric array with shape ``(n_vertices, 3)``.
            tetrahedra: Integer array with shape ``(n_tetrahedra, 4)``.

        Raises:
            TypeError: If either input is not a NumPy array or has an invalid
                data type.
            ValueError: If the mesh is malformed, degenerate, duplicated, or
                has a non-manifold face.
        """
        if not isinstance(vertices, np.ndarray):
            raise TypeError("vertices must be a NumPy array.")
        if not isinstance(tetrahedra, np.ndarray):
            raise TypeError("tetrahedra must be a NumPy array.")
        if vertices.ndim != 2 or vertices.shape[1:] != (3,):
            raise ValueError("vertices must have shape (n_vertices, 3).")
        if tetrahedra.ndim != 2 or tetrahedra.shape[1:] != (4,):
            raise ValueError("tetrahedra must have shape (n_tetrahedra, 4).")
        if vertices.dtype.kind not in "fiu":
            raise TypeError("vertices must have a real numeric data type.")
        if tetrahedra.dtype.kind not in "iu":
            raise TypeError("tetrahedra must have an integer data type.")
        if len(vertices) == 0:
            raise ValueError("vertices must contain at least one vertex.")
        if len(vertices) > np.iinfo(np.int32).max:
            raise ValueError("The mesh exceeds the supported vertex count.")
        if len(tetrahedra) == 0:
            raise ValueError("tetrahedra must contain at least one tetrahedron.")
        if len(tetrahedra) > np.iinfo(np.int32).max:
            raise ValueError("The mesh exceeds the supported tetrahedron count.")

        world_vertices = np.asarray(vertices, dtype=np.float64)
        if not np.all(np.isfinite(world_vertices)):
            raise ValueError("vertices must contain only finite coordinates.")
        if tetrahedra.dtype.kind == "u" and np.any(tetrahedra > np.iinfo(np.int64).max):
            raise ValueError("tetrahedra contains an index outside the supported range.")
        cells = np.asarray(tetrahedra, dtype=np.int64)
        if np.any(cells < 0) or np.any(cells >= len(world_vertices)):
            raise ValueError("tetrahedra contains an out-of-range vertex index.")
        if np.any(np.sort(cells, axis=1)[:, 1:] == np.sort(cells, axis=1)[:, :-1]):
            raise ValueError("Each tetrahedron must contain four distinct indices.")
        if len(np.unique(np.sort(cells, axis=1), axis=0)) != len(cells):
            raise ValueError("Duplicate tetrahedra are not allowed.")

        cell_vertices = world_vertices[cells]
        edges = cell_vertices[:, 1:] - cell_vertices[:, :1]
        determinants = np.linalg.det(edges)
        edge_scales = np.max(np.linalg.norm(edges, axis=2), axis=1)
        if np.any(
            ~np.isfinite(determinants)
            | (edge_scales == 0)
            | (np.abs(determinants) <= 1e-12 * edge_scales**3)
        ):
            raise ValueError("Every tetrahedron must be non-degenerate.")

        face_owners: dict[
            tuple[int, int, int], tuple[int, int, tuple[int, int, int]]
        ] = {}
        self.tetrahedron_neighbors = np.full((len(cells), 4), -1, dtype=np.int32)
        for cell_id, cell in enumerate(cells):
            for omitted in range(4):
                face_indices = np.delete(cell, omitted)
                face = (int(face_indices[0]), int(face_indices[1]), int(face_indices[2]))
                sorted_face = sorted(face)
                key = (sorted_face[0], sorted_face[1], sorted_face[2])
                owner = face_owners.get(key)
                if owner is None:
                    face_owners[key] = (cell_id, omitted, face)
                else:
                    neighbor_id, neighbor_face, _ = owner
                    if self.tetrahedron_neighbors[neighbor_id, neighbor_face] != -1:
                        raise ValueError(
                            "A tetrahedral face cannot belong to more than two cells."
                        )
                    self.tetrahedron_neighbors[cell_id, omitted] = neighbor_id
                    self.tetrahedron_neighbors[neighbor_id, neighbor_face] = cell_id

        boundary_faces: list[tuple[int, int, int]] = []
        for cell_id, omitted, face in face_owners.values():
            if self.tetrahedron_neighbors[cell_id, omitted] != -1:
                continue
            face_array = np.asarray(face, dtype=np.int64)
            triangle = world_vertices[face_array]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            face_center = np.mean(triangle, axis=0)
            cell_center = np.mean(cell_vertices[cell_id], axis=0)
            if np.dot(normal, face_center - cell_center) < 0:
                face_array[[1, 2]] = face_array[[2, 1]]
            boundary_faces.append(
                (int(face_array[0]), int(face_array[1]), int(face_array[2]))
            )
        if not boundary_faces:
            raise ValueError("The tetrahedral mesh must have an exterior boundary.")

        self.vertices = np.ascontiguousarray(world_vertices)
        self.tetrahedra = np.ascontiguousarray(cells, dtype=np.int32)
        self.n_tetrahedra = len(cells)
        self._barycentric_coefficients = np.empty((len(cells), 4, 4), dtype=np.float64)
        for cell_id, points in enumerate(cell_vertices):
            inverse_edges = np.linalg.inv((points[1:] - points[0]).T)
            gradients = np.empty((4, 3), dtype=np.float64)
            gradients[1:] = inverse_edges
            gradients[0] = -np.sum(inverse_edges, axis=0)
            offsets = np.empty(4, dtype=np.float64)
            offsets[1:] = -gradients[1:] @ points[0]
            offsets[0] = 1.0 - gradients[0] @ points[0]
            self._barycentric_coefficients[cell_id, :, :3] = gradients
            self._barycentric_coefficients[cell_id, :, 3] = offsets
        self._barycentric_coefficients = np.ascontiguousarray(
            self._barycentric_coefficients, dtype=np.float64
        )
        self._bounds_min = np.ascontiguousarray(cell_vertices.min(axis=1), dtype=np.float64)
        self._bounds_max = np.ascontiguousarray(cell_vertices.max(axis=1), dtype=np.float64)

        boundary = Trimesh(
            vertices=self.vertices,
            faces=np.asarray(boundary_faces, dtype=np.int64),
            process=False,
        )
        super().__init__(boundary)

    def get_source(self) -> str:
        """Return OpenCL source for tetrahedron location and boundary sampling."""
        return super().get_source() + r"""
        #define DOMAIN_ARGS \
            __global const float4* domain_boundary_vertices, \
            __global const uint4* domain_boundary_indices, \
            __global const float* domain_boundary_cumulative_areas, \
            uint domain_n_boundary_triangles, \
            __global const float4* domain_boundary_bvh_bounds_min, \
            __global const float4* domain_boundary_bvh_bounds_max, \
            __global const int4* domain_boundary_bvh_nodes, \
            __global const uint* domain_boundary_bvh_triangles, \
            uint domain_n_boundary_bvh_nodes, \
            __global const float4* domain_barycentric_coefficients, \
            __global const float4* domain_bounds_min, \
            __global const float4* domain_bounds_max, \
            __global const int4* domain_tetrahedron_neighbors, \
            uint domain_n_tetrahedra

        #define DOMAIN_BUILD(d) \
            Boundary boundary = { \
                domain_boundary_vertices, domain_boundary_indices, \
                domain_boundary_cumulative_areas, domain_n_boundary_triangles \
            }; \
            BVH boundary_bvh = { \
                domain_boundary_vertices, domain_boundary_indices, \
                domain_boundary_bvh_bounds_min, domain_boundary_bvh_bounds_max, \
                domain_boundary_bvh_nodes, domain_boundary_bvh_triangles, \
                domain_n_boundary_bvh_nodes \
            }; \
            Domain d = { \
                boundary, boundary_bvh, domain_barycentric_coefficients, \
                domain_bounds_min, domain_bounds_max, \
                domain_tetrahedron_neighbors, domain_n_tetrahedra \
            };

        typedef struct {
            Boundary boundary;
            BVH boundary_bvh;
            __global const float4* coefficients;
            __global const float4* bounds_min;
            __global const float4* bounds_max;
            __global const int4* neighbors;
            uint n_tetrahedra;
        } Domain;

        bool domain_contains_tetrahedron(Domain d, uint tetrahedron, float3 pos) {
            const float4 minimum = d.bounds_min[tetrahedron];
            const float4 maximum = d.bounds_max[tetrahedron];
            const float tolerance = 1e-4f;
            if (any(pos < minimum.xyz - tolerance) || any(pos > maximum.xyz + tolerance)) {
                return false;
            }
            for (uint i = 0; i < 4; ++i) {
                const float4 coefficient = d.coefficients[tetrahedron * 4 + i];
                const float weight = dot(coefficient.xyz, pos) + coefficient.w;
                if (weight < -tolerance * length(coefficient.xyz)) return false;
            }
            return true;
        }

        int domain_locate(Domain d, float3 pos, int hint) {
            if (!all(isfinite(pos))) return -1;
            if (hint >= 0 && (uint)hint < d.n_tetrahedra &&
                domain_contains_tetrahedron(d, (uint)hint, pos)) {
                return hint;
            }
            if (hint >= 0 && (uint)hint < d.n_tetrahedra) {
                const int4 adjacent = d.neighbors[hint];
                for (uint face = 0; face < 4; ++face) {
                    const int candidate = adjacent[face];
                    if (candidate >= 0 &&
                        domain_contains_tetrahedron(d, (uint)candidate, pos)) {
                        return candidate;
                    }
                }
            }
            for (uint i = 0; i < d.n_tetrahedra; ++i) {
                if ((int)i != hint && domain_contains_tetrahedron(d, i, pos)) {
                    return (int)i;
                }
            }
            return -1;
        }
        """

    def get_args(self, runtime: OpenCLRuntime) -> list[Any]:
        """Upload tetrahedron geometry and return arguments in kernel order."""
        bounds_min = np.zeros((self.n_tetrahedra, 4), dtype=clt.float)
        bounds_max = np.zeros((self.n_tetrahedra, 4), dtype=clt.float)
        bounds_min[:, :3] = self._bounds_min
        bounds_max[:, :3] = self._bounds_max
        return super().get_args(runtime) + [
            runtime.buffer_from_array(
                np.asarray(self._barycentric_coefficients, dtype=clt.float),
                BufferAccess.READ_ONLY,
            ),
            runtime.buffer_from_array(bounds_min, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(bounds_max, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(
                np.ascontiguousarray(self.tetrahedron_neighbors, dtype=np.int32),
                BufferAccess.READ_ONLY,
            ),
            clt.uint(self.n_tetrahedra),
        ]

    def domain_locate(
        self, points: Points, hints: np.ndarray | None = None
    ) -> LocateResult:
        """Return tetrahedron indices for points, checking hints before fallback."""
        coordinates = np.asarray(points, dtype=np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1:] != (3,):
            raise ValueError("points must have shape (n_points, 3).")
        if hints is None:
            hint_array = np.full(len(coordinates), -1, dtype=np.int64)
        else:
            hint_array = np.asarray(hints)
            if hint_array.shape != (len(coordinates),):
                raise ValueError("hints must have shape (n_points,).")
            if hint_array.dtype.kind not in "iu":
                raise TypeError("hints must contain integer IDs.")
            if hint_array.dtype.kind == "u":
                representable = hint_array <= np.iinfo(np.int64).max
                normalized = np.full(len(coordinates), -1, dtype=np.int64)
                normalized[representable] = hint_array[representable].astype(np.int64)
                hint_array = normalized
            else:
                hint_array = hint_array.astype(np.int64, copy=False)

        result = np.full(len(coordinates), -1, dtype=np.int32)
        finite = np.all(np.isfinite(coordinates), axis=1)
        for point_id in np.flatnonzero(finite):
            point = coordinates[point_id]
            hint = int(hint_array[point_id])
            if 0 <= hint < self.n_tetrahedra and self._contains_tetrahedron(hint, point):
                result[point_id] = hint
                continue
            if 0 <= hint < self.n_tetrahedra:
                for candidate in self.tetrahedron_neighbors[hint]:
                    candidate_id = int(candidate)
                    if candidate_id >= 0 and self._contains_tetrahedron(
                        candidate_id, point
                    ):
                        result[point_id] = candidate_id
                        break
                if result[point_id] >= 0:
                    continue
            for tetrahedron in range(self.n_tetrahedra):
                if tetrahedron != hint and self._contains_tetrahedron(tetrahedron, point):
                    result[point_id] = tetrahedron
                    break
        return result

    def _contains_tetrahedron(self, tetrahedron: int, point: np.ndarray) -> bool:
        minimum = self._bounds_min[tetrahedron]
        maximum = self._bounds_max[tetrahedron]
        tolerance = self.tolerance
        if np.any(point < minimum - tolerance) or np.any(point > maximum + tolerance):
            return False
        coefficients = self._barycentric_coefficients[tetrahedron]
        weights = coefficients[:, :3] @ point + coefficients[:, 3]
        limits = -tolerance * np.linalg.norm(coefficients[:, :3], axis=1)
        return bool(np.all(weights >= limits))


def locate(
    domain: BaseDomain,
    points: Points,
    hints: np.ndarray | None = None,
    runtime: OpenCLRuntime | None = None,
) -> LocateResult:
    """Locate points with OpenCL and return domain-specific integer IDs.

    Args:
        domain: Domain implementation that supplies OpenCL source and arguments.
        points: Array of world-space points with shape ``(n_points, 3)``.
        hints: Optional integer IDs, one per point, used as locator hints.
        runtime: Optional runtime to reuse.

    Returns:
        Integer IDs with ``-1`` for points outside the domain.
    """

    points_array = np.asarray(points)
    if points_array.ndim != 2 or points_array.shape[1:] != (3,):
        raise ValueError("points must have shape (n_points, 3).")

    # Stop early on empty points array.
    n_points = points_array.shape[0]
    if n_points == 0:
        return np.array([], dtype=np.int32)
    if hints is None:
        hint_data = np.full(n_points, -1, dtype=np.int32)
    else:
        hint_array = np.asarray(hints)
        if hint_array.shape != (n_points,):
            raise ValueError("hints must have shape (n_points,).")
        if hint_array.dtype.kind not in "iu":
            raise TypeError("hints must contain integer IDs.")
        if hint_array.dtype.kind == "u":
            representable = hint_array <= np.iinfo(np.int32).max
        else:
            representable = (
                (hint_array >= np.iinfo(np.int32).min)
                & (hint_array <= np.iinfo(np.int32).max)
            )
        hint_data = np.full(n_points, -1, dtype=np.int32)
        hint_data[representable] = hint_array[representable].astype(np.int32)
    if runtime is None:
        runtime = OpenCLRuntime()

    # Create the OpenCL program from the domain source.
    source = domain.get_source() + """
    __kernel void locate(
        DOMAIN_ARGS,
        __global const float4* points,
        __global const int* hints,
        uint n_points,
        __global int* results)
    {
        uint gid = get_global_id(0);
	    if (gid >= n_points) return;

        DOMAIN_BUILD(d)
        results[gid] = domain_locate(d, points[gid].xyz, hints[gid]);
    }
    """
    
    # Points are stored in a (n_points, 4) array with the last component set
    # to 0 to match the OpenCL float4 format.
    points_data = np.zeros((n_points, 4), dtype=clt.float)
    points_data[:, :3] = points_array
    points_buffer = runtime.buffer_from_array(points_data, BufferAccess.READ_ONLY)
    hints_buffer = runtime.buffer_from_array(hint_data, BufferAccess.READ_ONLY)

    # Prepare the results buffer.
    result = np.empty(n_points, dtype=np.int32)
    results_buffer = runtime.allocate_buffer(result.nbytes)
    args = domain.get_args(runtime) + [
        points_buffer,
        hints_buffer,
        clt.uint(n_points),
        results_buffer,
    ]

    # Run and transfer the results back to the host.
    program = runtime.build_program(source, options=("-I", str(_OPENCL_DIR)))
    program.locate(runtime.queue, (n_points,), None, *args)
    runtime.copy_from_buffer(results_buffer, result, is_blocking=True)

    return result


def contains(
    domain: BaseDomain,
    points: Points,
    runtime: OpenCLRuntime | None = None,
) -> ContainsResult:
    """Check domain membership using the OpenCL integer locator."""
    return locate(domain, points, runtime=runtime) >= 0


def seed(
    domain: BaseDomain,
    n_seeds: int,
    rng_seed: int | None = None,
    runtime: OpenCLRuntime | None = None,
) -> np.ndarray:
    """Generate seeds by sampling the domain boundary with OpenCL.

    Each seed is sampled uniformly over the boundary surface area. Its
    orientation points inward, and its location is offset slightly from the
    boundary by the domain sampler.

    Args:
        domain: Domain providing boundary-sampling OpenCL code and arguments.
        n_seeds: Number of seeds to generate.
        rng_seed: Optional seed for reproducible sampling.

    Returns:
        An ``(n_seeds, 8)`` float32 array of homogeneous world-space
        locations and inward orientations.

    Raises:
        ValueError: If ``n_seeds`` is not a non-negative integer.
    """
    if not isinstance(n_seeds, (int, np.integer)) or n_seeds < 0:
        raise ValueError("n_seeds must be a non-negative integer.")
    if n_seeds == 0:
        return np.empty((0, 8), dtype=clt.float)
    if runtime is None:
        runtime = OpenCLRuntime()

    if rng_seed is None:
        rng_seed = int(np.random.default_rng().integers(0, 2**32, dtype=np.uint32))
    rng_seed = int(rng_seed) % 2**32

    source = domain.get_source() + """
    __kernel void sample_domain_boundary(
        DOMAIN_ARGS,
        uint rng_seed,
        uint n_seeds,
        __global float4* locations,
        __global float4* orientations)
    {
        const uint gid = get_global_id(0);
        if (gid >= n_seeds) return;

        DOMAIN_BUILD(domain)
        uint2 rng_state = rng_init(rng_seed, gid);
        float3 point;
        float3 orientation;
            uint triangle_id;
        float3 barycentric;
        domain_sample_boundary(
            domain.boundary,
            &rng_state,
            &point,
            &orientation,
            &triangle_id,
            &barycentric
        );
        locations[gid] = (float4)(point, 1.0f);
        orientations[gid] = (float4)(orientation, 0.0f);
    }
    """

    locations = np.empty((n_seeds, 4), dtype=clt.float)
    orientations = np.empty((n_seeds, 4), dtype=clt.float)
    locations_buffer = runtime.allocate_buffer(locations.nbytes)
    orientations_buffer = runtime.allocate_buffer(orientations.nbytes)
    args = domain.get_args(runtime) + [
        clt.uint(rng_seed),
        clt.uint(n_seeds),
        locations_buffer,
        orientations_buffer,
    ]

    program = runtime.build_program(source, options=("-I", str(_OPENCL_DIR)))
    program.sample_domain_boundary(runtime.queue, (n_seeds,), None, *args)
    runtime.copy_from_buffer(locations_buffer, locations, is_blocking=True)
    runtime.copy_from_buffer(orientations_buffer, orientations, is_blocking=True)

    return np.hstack((locations, orientations))