from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pyopencl.cltypes as clt
from nibabel.affines import apply_affine
from nibabel.spatialimages import SpatialImage
from trimesh import Trimesh

from ..acceleration import TetrahedronBVH
from ..opencl import BufferAccess, OpenCLRuntime
from .boundary import BoundaryMesh

type Points = np.ndarray[tuple[int, int], Any]
type LocateResult = np.ndarray[tuple[int], np.dtype[np.int32]]
type ContainsResult = np.ndarray[tuple[int], np.dtype[np.bool_]]


class BaseDomain(ABC):
    """Abstract interface for domains used to constrain tractography.

    ``locate()`` is the authoritative definition of domain membership.
    It returns a non-negative domain-specific ID for points inside the domain
    and ``-1`` for points outside. ``contains()`` derives its result from this
    locator.
    ``boundary`` supplies the surface used for boundary sampling and endpoint
    intersections; its vertex-wise ``density`` controls automatic starts and
    defaults to one. Subclasses need not assume it encloses every point in the
    domain.

    Subclasses provide their domain-specific OpenCL definitions through
    ``get_source()`` and should append ``super().get_source()`` to include the
    shared boundary sampler. Their ``get_args()`` implementations should also
    append ``super().get_args(runtime)`` to include the boundary buffers.
    """

    def __init__(self, boundary: Trimesh, *, labels: np.ndarray | None = None) -> None:
        """Initialize the base domain.

        Boundary triangles must be non-degenerate and wound so their normals
        point out of the domain.
        """
        super().__init__()
        density = boundary.density if isinstance(boundary, BoundaryMesh) else None
        if labels is None and isinstance(boundary, BoundaryMesh):
            labels = boundary.labels
        visual = boundary.visual.copy() if boundary.visual is not None else None
        self.boundary = BoundaryMesh(
            vertices=boundary.vertices,
            faces=boundary.faces,
            density=density,
            labels=labels,
            metadata=dict(boundary.metadata),
            visual=visual,
        )

    def get_source(self) -> str:
        """Return OpenCL definitions for boundary sampling and traversal."""
        return self.boundary.get_source()

    def get_args(self, runtime: OpenCLRuntime) -> list[Any]:
        """Upload boundary data and return its OpenCL arguments.

        Args:
            runtime: Runtime for creating domain buffers.

        Returns:
            Boundary vertices, triangle indices, the 64-bit cumulative mass,
            vertex density, triangle count, total mass, last-positive triangle
            ID, and BVH data in ``DOMAIN_ARGS`` order.
        """
        return self.boundary.get_args(runtime)

    @abstractmethod
    def locate(self, points: Points, hints: np.ndarray | None = None) -> LocateResult:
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
        return self.locate(points) >= 0


def _voxel_boundary_mesh(
    mask: np.ndarray,
    affine: np.ndarray,
    outside_labels: np.ndarray | None = None,
) -> tuple[Trimesh, np.ndarray | None]:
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
    quad_labels: list[np.ndarray] = []
    padded_labels = (
        None
        if outside_labels is None
        else np.pad(outside_labels, 1, mode="constant", constant_values=0)
    )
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
        if padded_labels is not None:
            neighbor_labels = padded_labels[neighbor_slices]
            quad_labels.append(neighbor_labels[tuple(exposed_voxels.T)])

    doubled_corners = np.concatenate(quads, axis=0).reshape(-1, 3)
    unique_corners, inverse_indices = np.unique(
        doubled_corners, axis=0, return_inverse=True
    )
    quad_faces = inverse_indices.reshape(-1, 4)
    triangles = np.concatenate(
        (quad_faces[:, (0, 1, 2)], quad_faces[:, (0, 2, 3)]), axis=0
    )
    face_labels = None
    if padded_labels is not None:
        labels_per_quad = np.concatenate(quad_labels)
        face_labels = np.concatenate((labels_per_quad, labels_per_quad))
    voxel_vertices = unique_corners.astype(np.float64) * 0.5
    world_vertices = apply_affine(affine, voxel_vertices)

    # Reverse the winding of the triangles if the affine includes a
    # reflection (negative determinant).
    if np.linalg.det(affine[:3, :3]) < 0:
        triangles = triangles[:, [0, 2, 1]]

    return Trimesh(vertices=world_vertices, faces=triangles, process=False), face_labels


def _normalize_labels(values: Any, name: str) -> np.ndarray:
    """Return a non-empty, contiguous int64 label vector."""
    labels = np.asarray(values)
    if labels.ndim == 0:
        labels = labels.reshape(1)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional label sequence.")
    if labels.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integer labels.")
    if labels.dtype.kind == "u" and np.any(labels > np.iinfo(np.int64).max):
        raise ValueError(f"{name} labels must fit in signed 64-bit integers.")
    return np.ascontiguousarray(labels, dtype=np.int64)


class Image(BaseDomain):
    """Tracking domain defined by nonzero voxels or selected image labels.

    Each voxel occupies the half-open cell ``[i - 0.5, i + 0.5)`` on each
    index axis. The boundary mesh is the exposed-face surface of the union of
    those cells. Without a label selection, all nonzero voxels form one binary
    domain and the boundary has no region labels. ``locate()`` remains the
    authoritative locator.
    """

    def __init__(
        self,
        image_data: SpatialImage,
        include_labels: int | np.ndarray | tuple[int, ...] | list[int] | None = None,
    ):
        """Initialize the domain from a 3D spatial image.

        By default, every nonzero voxel is included as in a binary mask. When
        ``include_labels`` is supplied, voxels with matching integer values
        are included and exposed boundary faces are labeled with the value on
        the excluded side.

        Args:
            image_data: 3D image defining the domain.
            include_labels: Optional integer label or labels to include.

        Raises:
            ValueError: If the image is not 3D.
        """

        if image_data.ndim != 3:
            raise ValueError("Only 3D images are supported for image domains.")

        image_values = np.asanyarray(image_data.dataobj)
        selected_labels = None
        boundary_source_labels = None
        if include_labels is None:
            mask = image_values != 0
        else:
            selected_labels = _normalize_labels(include_labels, "include_labels")
            if image_values.dtype.kind not in "iuf" or not np.all(
                np.isfinite(image_values)
            ):
                raise ValueError(
                    "Label-based image domains require finite integer values."
                )
            if image_values.dtype.kind == "f" and np.any(
                image_values != np.floor(image_values)
            ):
                raise ValueError("Label-based image domains require integer values.")
            if image_values.dtype.kind == "u" and np.any(
                image_values > np.iinfo(np.int64).max
            ):
                raise ValueError("Image labels must fit in signed 64-bit integers.")
            boundary_source_labels = np.asarray(image_values, dtype=np.int64)
            mask = np.isin(boundary_source_labels, selected_labels)
            if not np.any(mask):
                raise ValueError("include_labels selects no image voxels.")
        self.values = np.ascontiguousarray(mask, dtype=clt.int)
        self.dims = np.ascontiguousarray((*image_data.shape, 0), dtype=clt.uint)
        affine = image_data.affine
        self.inverse_affine = np.ascontiguousarray(
            np.linalg.inv(affine if affine is not None else np.eye(4)),
            dtype=clt.float,
        )
        if not np.any(self.values):
            raise ValueError("Image domain must contain at least one nonzero voxel.")
        boundary, face_labels = _voxel_boundary_mesh(
            self.values.astype(bool),
            affine if affine is not None else np.eye(4),
            boundary_source_labels,
        )

        # Do not call fix_normals here. The voxel-face construction already
        # determines the correct orientation relative to occupied voxels.
        # Generic multibody repair can incorrectly reverse cavity surfaces.

        super().__init__(boundary, labels=face_labels)

    def get_source(self) -> str:
        """Return OpenCL source for image location and boundary sampling."""
        return (
            super().get_source()
            + """
        #define DOMAIN_ARGS \\
            BOUNDARY_ARGS, \\
            __global const int* domain_mask, \\
            const uint3 domain_dims, \\
            __global const float4* domain_inverse_affine

        #define DOMAIN_BUILD(d) \\
            BOUNDARY_BUILD \\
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
        )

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

    def locate(self, points: Points, hints: np.ndarray | None = None) -> LocateResult:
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
            (0 <= x) & (x < width) & (0 <= y) & (y < height) & (0 <= z) & (z < depth)
        )

        result = np.full(x.shape, -1, dtype=np.int32)
        occupied = np.zeros(x.shape, dtype=np.bool_)
        occupied[in_bounds] = self.values[*voxel[in_bounds].T] != 0
        result[occupied] = (
            x[occupied] * (height * depth) + y[occupied] * depth + z[occupied]
        )
        return result


class Tetrahedral(BaseDomain):
    """Tracking domain defined by a conforming tetrahedral volume mesh.

    Membership is tested with barycentric coordinates. The absolute tolerance
    is ``1e-4`` in world-space distance from each tetrahedron face.
    """

    tolerance = 1e-4

    def __init__(
        self,
        vertices: np.ndarray,
        tetrahedra: np.ndarray,
        *,
        labels: np.ndarray | None = None,
        include_labels: int | np.ndarray | tuple[int, ...] | list[int] | None = None,
    ) -> None:
        """Create a domain from world-space vertices and tetrahedron indices.

        Args:
            vertices: Finite numeric array with shape ``(n_vertices, 3)``.
            tetrahedra: Integer array with shape ``(n_tetrahedra, 4)``.
            labels: Optional integer label for each tetrahedron.
            include_labels: Optional labels selecting tetrahedra for the
                domain. Exposed faces adjacent to excluded cells are labeled
                with the excluded cell's label.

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
            raise ValueError(
                "tetrahedra contains an index outside the supported range."
            )
        source_cells = np.asarray(tetrahedra, dtype=np.int64)
        if np.any(source_cells < 0) or np.any(source_cells >= len(world_vertices)):
            raise ValueError("tetrahedra contains an out-of-range vertex index.")
        if np.any(
            np.sort(source_cells, axis=1)[:, 1:]
            == np.sort(source_cells, axis=1)[:, :-1]
        ):
            raise ValueError("Each tetrahedron must contain four distinct indices.")
        if len(np.unique(np.sort(source_cells, axis=1), axis=0)) != len(source_cells):
            raise ValueError("Duplicate tetrahedra are not allowed.")

        source_labels = None
        if labels is not None:
            source_labels = _normalize_labels(labels, "labels")
            if source_labels.shape != (len(source_cells),):
                raise ValueError("labels must have one value per tetrahedron.")
        if include_labels is None:
            selected_source_cells = np.arange(len(source_cells), dtype=np.int64)
        else:
            if source_labels is None:
                raise ValueError("labels are required when include_labels is provided.")
            if np.any(source_labels == 0):
                raise ValueError("label 0 is reserved for the original mesh exterior.")
            selected_labels = _normalize_labels(include_labels, "include_labels")
            selected_source_cells = np.flatnonzero(
                np.isin(source_labels, selected_labels)
            )
            if len(selected_source_cells) == 0:
                raise ValueError("include_labels selects no tetrahedra.")
        cells = source_cells[selected_source_cells]
        selected_source_mask = np.zeros(len(source_cells), dtype=np.bool_)
        selected_source_mask[selected_source_cells] = True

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
            tuple[int, int, int], list[tuple[int, int, tuple[int, int, int]]]
        ] = {}
        for cell_id, cell in enumerate(source_cells):
            for omitted in range(4):
                face_indices = np.delete(cell, omitted)
                face = (
                    int(face_indices[0]),
                    int(face_indices[1]),
                    int(face_indices[2]),
                )
                sorted_face = sorted(face)
                key = (sorted_face[0], sorted_face[1], sorted_face[2])
                owners = face_owners.setdefault(key, [])
                owners.append((cell_id, omitted, face))
                if len(owners) > 2:
                    raise ValueError(
                        "A tetrahedral face cannot belong to more than two cells."
                    )

        boundary_faces: list[tuple[int, int, int]] = []
        boundary_labels: list[int] = []
        self.tetrahedron_neighbors = np.full((len(cells), 4), -1, dtype=np.int32)
        source_to_selected = np.full(len(source_cells), -1, dtype=np.int32)
        source_to_selected[selected_source_cells] = np.arange(
            len(selected_source_cells), dtype=np.int32
        )
        for owners in face_owners.values():
            selected_owners = [
                owner for owner in owners if selected_source_mask[owner[0]]
            ]
            if len(selected_owners) == 0:
                continue
            if len(selected_owners) == 2:
                first, second = selected_owners
                self.tetrahedron_neighbors[source_to_selected[first[0]], first[1]] = (
                    source_to_selected[second[0]]
                )
                self.tetrahedron_neighbors[source_to_selected[second[0]], second[1]] = (
                    source_to_selected[first[0]]
                )
                continue

            cell_id, _, face = selected_owners[0]
            excluded_owners = [
                owner for owner in owners if not selected_source_mask[owner[0]]
            ]
            if source_labels is not None:
                boundary_labels.append(
                    int(source_labels[excluded_owners[0][0]]) if excluded_owners else 0
                )
            face_array = np.asarray(face, dtype=np.int64)
            triangle = world_vertices[face_array]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            face_center = np.mean(triangle, axis=0)
            cell_center = np.mean(world_vertices[source_cells[cell_id]], axis=0)
            if np.dot(normal, face_center - cell_center) < 0:
                face_array[[1, 2]] = face_array[[2, 1]]
            boundary_faces.append(
                (int(face_array[0]), int(face_array[1]), int(face_array[2]))
            )
        if not boundary_faces:
            raise ValueError("The tetrahedral mesh must have an exterior boundary.")

        self.vertices = np.ascontiguousarray(world_vertices)
        self.tetrahedra = np.ascontiguousarray(cells, dtype=np.int32)
        self.source_cell_indices = np.ascontiguousarray(selected_source_cells)
        self.labels = (
            None
            if source_labels is None
            else np.ascontiguousarray(source_labels[selected_source_cells])
        )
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
        self._bounds_min = np.ascontiguousarray(
            cell_vertices.min(axis=1), dtype=np.float64
        )
        self._bounds_max = np.ascontiguousarray(
            cell_vertices.max(axis=1), dtype=np.float64
        )
        self._tetrahedron_bvh = TetrahedronBVH(self._bounds_min, self._bounds_max)

        boundary = Trimesh(
            vertices=self.vertices,
            faces=np.asarray(boundary_faces, dtype=np.int64),
            process=False,
        )
        super().__init__(
            boundary,
            labels=(
                None
                if source_labels is None
                else np.asarray(boundary_labels, dtype=np.int64)
            ),
        )

    def get_source(self) -> str:
        """Return OpenCL source for tetrahedron location and boundary sampling."""
        return (
            super().get_source()
            + self._tetrahedron_bvh.get_source()
            + r"""
        #define DOMAIN_ARGS \
            BOUNDARY_ARGS, \
            __global const float4* domain_barycentric_coefficients, \
            __global const float4* domain_bounds_min, \
            __global const float4* domain_bounds_max, \
            __global const int4* domain_tetrahedron_neighbors, \
            uint domain_n_tetrahedra, \
            TETRAHEDRON_BVH_ARGS

        #define DOMAIN_BUILD(d) \
            BOUNDARY_BUILD \
            TETRAHEDRON_BVH_BUILD(tetrahedron_bvh) \
            Domain d = { \
                boundary, boundary_bvh, domain_barycentric_coefficients, \
                domain_bounds_min, domain_bounds_max, \
                domain_tetrahedron_neighbors, domain_n_tetrahedra, \
                tetrahedron_bvh \
            };

        typedef struct {
            Boundary boundary;
            BVH boundary_bvh;
            __global const float4* coefficients;
            __global const float4* bounds_min;
            __global const float4* bounds_max;
            __global const int4* neighbors;
            uint n_tetrahedra;
            TetrahedronBVH tetrahedron_bvh;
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
            int best = -1;
            int stack[64];
            uint stack_size = 1;
            stack[0] = 0;
            const float tolerance = 1e-4f;
            while (stack_size > 0) {
                const uint node_id = (uint)stack[--stack_size];
                if (!tetrahedron_bvh_contains_point(
                        d.tetrahedron_bvh, node_id, pos, tolerance)) {
                    continue;
                }
                const int4 node = d.tetrahedron_bvh.nodes[node_id];
                if (node.w > 0) {
                    for (int i = 0; i < node.w; ++i) {
                        const uint candidate =
                            d.tetrahedron_bvh.ordered_tetrahedra[node.z + i];
                        if ((int)candidate != hint &&
                            (best < 0 || candidate < (uint)best) &&
                            domain_contains_tetrahedron(d, candidate, pos)) {
                            best = (int)candidate;
                        }
                    }
                } else {
                    if (stack_size + 2 > 64) return best;
                    stack[stack_size++] = node.y;
                    stack[stack_size++] = node.x;
                }
            }
            return best;
        }
        """
        )

    def get_args(self, runtime: OpenCLRuntime) -> list[Any]:
        """Upload tetrahedron geometry and return arguments in kernel order."""
        bounds_min = np.zeros((self.n_tetrahedra, 4), dtype=clt.float)
        bounds_max = np.zeros((self.n_tetrahedra, 4), dtype=clt.float)
        bounds_min[:, :3] = self._bounds_min
        bounds_max[:, :3] = self._bounds_max
        return (
            super().get_args(runtime)
            + [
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
            + self._tetrahedron_bvh.get_args(runtime)
        )

    def locate(self, points: Points, hints: np.ndarray | None = None) -> LocateResult:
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
            if 0 <= hint < self.n_tetrahedra and self._contains_tetrahedron(
                hint, point
            ):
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
                if tetrahedron != hint and self._contains_tetrahedron(
                    tetrahedron, point
                ):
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
            representable = (hint_array >= np.iinfo(np.int32).min) & (
                hint_array <= np.iinfo(np.int32).max
            )
        hint_data = np.full(n_points, -1, dtype=np.int32)
        hint_data[representable] = hint_array[representable].astype(np.int32)
    if runtime is None:
        runtime = OpenCLRuntime()

    # Create the OpenCL program from the domain source.
    source = (
        domain.get_source()
        + """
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
    )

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
    program = runtime.build_program(source)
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
