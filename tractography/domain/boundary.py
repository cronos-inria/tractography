"""Boundary meshes, boundary sampling, and boundary-seed generation."""

from typing import Any

import numpy as np
import pyopencl.cltypes as clt
from trimesh import Trimesh

from .. import utils
from ..acceleration import TriangleBVH
from ..opencl import BufferAccess, OpenCLRuntime
from . import boundary_density as density

__all__ = ["BoundaryMesh", "density", "seed"]

_UINT64_MAX = np.iinfo(np.uint64).max


def _fixed_point_cumulative_mass(masses: np.ndarray) -> tuple[np.ndarray, int]:
    """Quantize non-negative triangle masses to an inclusive uint64 CDF.

    Each positive-mass triangle receives at least one of the ``2**64 - 1``
    available integer buckets. Remaining buckets are allocated in proportion
    to cumulative mass. The returned CDF is inclusive, so callers select the
    first entry strictly greater than a target in ``[0, total_mass)``.
    """
    values = np.asarray(masses, dtype=np.longdouble)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Triangle masses must be a non-empty one-dimensional array.")
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Triangle masses must be finite and non-negative.")
    positive = values > 0
    n_positive = int(np.count_nonzero(positive))
    if n_positive == 0:
        raise ValueError("Boundary density must have positive integrated mass.")

    total = np.sum(values, dtype=np.longdouble)
    bucket_budget = int(_UINT64_MAX) - n_positive
    cumulative = np.cumsum(values, dtype=np.longdouble)
    thresholds = np.floor(cumulative / total * np.longdouble(bucket_budget))
    thresholds = np.minimum(thresholds, bucket_budget).astype(np.uint64)
    thresholds[-1] = np.uint64(bucket_budget)
    previous = np.concatenate((np.zeros(1, dtype=np.uint64), thresholds[:-1]))
    weights = thresholds - previous
    weights[positive] += np.uint64(1)
    cumulative_mass = np.cumsum(weights, dtype=np.uint64)
    cumulative_mass[-1] = _UINT64_MAX
    return np.ascontiguousarray(cumulative_mass), int(np.flatnonzero(positive)[-1])


class BoundaryMesh(Trimesh):
    """A Trimesh boundary owning density, sampling caches, and OpenCL data."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        density: np.ndarray | None = None,
        labels: np.ndarray | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("process", False)
        super().__init__(vertices=vertices, faces=faces, **kwargs)
        if len(self.faces) == 0:
            raise ValueError("The boundary mesh must contain at least one triangle.")
        self._labels: np.ndarray | None = None
        if labels is not None:
            self.labels = labels
        self._density = np.ones(len(self.vertices), dtype=np.float32)
        self._rebuild_sampling_data(self._density)
        if density is not None:
            self.density = density

    @property
    def labels(self) -> np.ndarray | None:
        """Return a defensive copy of labels aligned with boundary faces."""
        return None if self._labels is None else self._labels.copy()

    @labels.setter
    def labels(self, values: np.ndarray) -> None:
        raw = np.asarray(values)
        if raw.ndim != 1 or raw.shape != (len(self.faces),):
            raise ValueError("labels must have one value per boundary face.")
        if raw.dtype.kind not in "iu":
            raise TypeError("labels must contain integer values.")
        if raw.dtype.kind == "u" and np.any(raw > np.iinfo(np.int64).max):
            raise ValueError("labels must fit in signed 64-bit integers.")
        self._labels = np.array(raw, dtype=np.int64, order="C", copy=True)

    @property
    def density(self) -> np.ndarray:
        """Return a defensive copy of the piecewise-linear vertex density."""
        return self._density.copy()

    @density.setter
    def density(self, values: np.ndarray) -> None:
        raw = np.asarray(values)
        if raw.ndim != 1 or raw.shape != (len(self.vertices),):
            raise ValueError("density must have one value per boundary vertex.")
        if raw.dtype.kind not in "fiu":
            raise TypeError("density must contain real numeric values.")
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = np.array(raw, dtype=np.float32, order="C", copy=True)
        if not np.all(np.isfinite(candidate)):
            raise ValueError("density values must be finite float32 values.")
        if np.any(candidate < 0):
            raise ValueError("density values must be non-negative.")
        if not np.any(candidate > 0):
            raise ValueError("density must have positive integrated surface mass.")

        data = self._prepare_sampling_data(candidate)
        self._density = candidate
        self._commit_sampling_data(data)

    def _prepare_sampling_data(self, density_values: np.ndarray) -> tuple[Any, ...]:
        vertices = np.asarray(self.vertices, dtype=np.float64)
        faces = np.asarray(self.faces, dtype=np.uint32)
        triangle_areas = np.asarray(self.area_faces, dtype=np.float64)
        valid = np.isfinite(triangle_areas) & (triangle_areas > 0)
        faces = faces[valid]
        triangle_areas = triangle_areas[valid]
        if len(faces) == 0:
            raise ValueError(
                "The boundary mesh must contain a non-degenerate triangle."
            )

        density_scale = np.max(density_values)
        face_density = np.asarray(
            density_values[faces], dtype=np.longdouble
        ) / np.longdouble(density_scale)
        triangle_means = np.mean(face_density, axis=1)
        area_scale = np.max(triangle_areas)
        triangle_masses = (
            triangle_areas.astype(np.longdouble)
            / np.longdouble(area_scale)
            * triangle_means
        )
        cumulative_mass, last_positive_triangle = _fixed_point_cumulative_mass(
            triangle_masses
        )

        vertices4 = np.ones((len(vertices), 4), dtype=clt.float)
        vertices4[:, :3] = vertices
        indices4 = np.zeros((len(faces), 4), dtype=clt.uint)
        indices4[:, :3] = faces
        boundary_bvh = TriangleBVH(vertices, faces)
        return (
            np.ascontiguousarray(vertices4),
            np.ascontiguousarray(indices4),
            np.ascontiguousarray(density_values, dtype=clt.float),
            cumulative_mass,
            clt.ulong(int(cumulative_mass[-1])),
            last_positive_triangle,
            len(faces),
            boundary_bvh,
        )

    def _rebuild_sampling_data(self, density_values: np.ndarray) -> None:
        self._commit_sampling_data(self._prepare_sampling_data(density_values))

    def _commit_sampling_data(self, data: tuple[Any, ...]) -> None:
        (
            self.boundary_vertices,
            self.boundary_indices,
            self.boundary_density,
            self.boundary_cumulative_mass,
            self.boundary_total_mass,
            self.last_positive_boundary_triangle,
            self.n_boundary_triangles,
            self._boundary_bvh,
        ) = data

    def get_source(self) -> str:
        """Return OpenCL definitions for boundary sampling and traversal."""
        return (
            r"""
        #include "utils/core.cl"
        """
            + self._boundary_bvh.get_source()
            + r"""

        typedef struct {
            __global const float4* vertices;
            __global const uint4* indices;
            __global const ulong* cumulative_mass;
            __global const float* density;
            uint n_triangles;
            ulong total_mass;
            uint last_positive_triangle;
        } Boundary;

        inline void domain_sample_boundary(
            Boundary boundary,
            uint2* rng_state,
            float3* point,
            float3* orientation,
            uint* sampled_triangle,
            float3* barycentric)
        {
            const ulong random_value = randu64(rng_state);
            const ulong target = mul_hi(random_value, boundary.total_mass);
            uint lower = 0;
            uint upper = boundary.n_triangles;
            while (lower < upper) {
                const uint middle = lower + (upper - lower) / 2;
                if (boundary.cumulative_mass[middle] <= target) lower = middle + 1;
                else upper = middle;
            }
            const uint triangle_id = lower < boundary.n_triangles
                ? lower : boundary.last_positive_triangle;
            *sampled_triangle = triangle_id;
            const uint4 indices = boundary.indices[triangle_id];
            const float3 a = boundary.vertices[indices.x].xyz;
            const float3 b = boundary.vertices[indices.y].xyz;
            const float3 c = boundary.vertices[indices.z].xyz;
            const float3 vertex_density = (float3)(
                boundary.density[indices.x],
                boundary.density[indices.y],
                boundary.density[indices.z]);
            const float density_scale = max(
                vertex_density.x, max(vertex_density.y, vertex_density.z));
            const float3 scaled_density = vertex_density / density_scale;
            const float density_sum = scaled_density.x
                + scaled_density.y + scaled_density.z;
            const float vertex_target = randu(rng_state) * density_sum;
            uint selected_vertex = 0;
            float cumulative_density = 0.0f;
            for (uint vertex = 0; vertex < 3; ++vertex) {
                if (scaled_density[vertex] > 0.0f) {
                    selected_vertex = vertex;
                    cumulative_density += scaled_density[vertex];
                    if (vertex_target < cumulative_density) break;
                }
            }
            float3 exponentials = (float3)(
                randexp(rng_state), randexp(rng_state), randexp(rng_state));
            exponentials[selected_vertex] += randexp(rng_state);
            *barycentric = exponentials / (exponentials.x
                + exponentials.y + exponentials.z);
            const float3 sampled = (*barycentric).x * a
                + (*barycentric).y * b + (*barycentric).z * c;
            const float3 outward = normalize(cross(b - a, c - a));
            *orientation = -outward;
            *point = sampled + 1e-4f * (*orientation);
        }

        #define BOUNDARY_ARGS \
            __global const float4* domain_boundary_vertices, \
            __global const uint4* domain_boundary_indices, \
            __global const ulong* domain_boundary_cumulative_mass, \
            __global const float* domain_boundary_density, \
            uint domain_n_boundary_triangles, \
            ulong domain_boundary_total_mass, \
            uint domain_last_positive_boundary_triangle, \
            TRIANGLE_BVH_ARGS

        #define BOUNDARY_BUILD \
            Boundary boundary = { \
                domain_boundary_vertices, domain_boundary_indices, \
                domain_boundary_cumulative_mass, domain_boundary_density, \
                domain_n_boundary_triangles, domain_boundary_total_mass, \
                domain_last_positive_boundary_triangle \
            }; \
            TRIANGLE_BVH_BUILD(boundary_bvh)
        """
        )

    def get_args(self, runtime: OpenCLRuntime) -> list[Any]:
        """Upload boundary buffers in the stable shared kernel order.

        The order is vertices, filtered triangle indices, cumulative mass,
        vertex density, triangle count, total mass, last positive triangle,
        then the triangle-BVH buffers and node count. It matches
        ``BOUNDARY_ARGS`` and is the prefix of each domain's ``DOMAIN_ARGS``.
        """
        return [
            runtime.buffer_from_array(self.boundary_vertices, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(self.boundary_indices, BufferAccess.READ_ONLY),
            runtime.buffer_from_array(
                self.boundary_cumulative_mass, BufferAccess.READ_ONLY
            ),
            runtime.buffer_from_array(self.boundary_density, BufferAccess.READ_ONLY),
            clt.uint(self.n_boundary_triangles),
            self.boundary_total_mass,
            clt.uint(self.last_positive_boundary_triangle),
        ] + self._boundary_bvh.get_args(runtime)


def seed(
    boundary: BoundaryMesh,
    n_seeds: int,
    rng: utils.RNGInput = None,
    runtime: OpenCLRuntime | None = None,
) -> np.ndarray:
    """Generate inward-oriented samples from a boundary mesh using OpenCL.

    Triangles are selected by integrated piecewise-linear vertex density.
    Returned positions are offset slightly inward from the boundary.

    Args:
        boundary: Boundary mesh to sample.
        n_seeds: Number of samples to generate.
        rng: Integer seed, NumPy generator, or ``None`` for random sampling.
        runtime: Optional OpenCL runtime to reuse.

    Returns:
        An ``(n_seeds, 8)`` float32 array containing homogeneous positions
        followed by inward-pointing homogeneous orientations.

    Raises:
        ValueError: If ``n_seeds`` is not a non-negative integer.

    Note:
        A zero-count request returns an empty array without creating or
        using an OpenCL runtime.
    """
    if not isinstance(boundary, BoundaryMesh):
        raise TypeError("boundary must be a BoundaryMesh instance.")
    if (
        not isinstance(n_seeds, (int, np.integer))
        or isinstance(n_seeds, (bool, np.bool_))
        or n_seeds < 0
    ):
        raise ValueError("n_seeds must be a non-negative integer.")
    if n_seeds == 0:
        return np.empty((0, 8), dtype=clt.float)
    if runtime is None:
        runtime = OpenCLRuntime()

    rng_seed = utils.rng_uint32(rng)
    source = (
        boundary.get_source()
        + r"""
    __kernel void sample_boundary(
        BOUNDARY_ARGS,
        uint rng_seed,
        uint n_seeds,
        __global float4* locations,
        __global float4* orientations)
    {
        const uint gid = get_global_id(0);
        if (gid >= n_seeds) return;
        BOUNDARY_BUILD;
        uint2 rng_state = rng_init(rng_seed, gid);
        float3 point;
        float3 orientation;
        uint triangle_id;
        float3 barycentric;
        domain_sample_boundary(
            boundary, &rng_state, &point, &orientation,
            &triangle_id, &barycentric);
        locations[gid] = (float4)(point, 1.0f);
        orientations[gid] = (float4)(orientation, 0.0f);
    }
    """
    )
    locations = np.empty((n_seeds, 4), dtype=clt.float)
    orientations = np.empty((n_seeds, 4), dtype=clt.float)
    locations_buffer = runtime.allocate_buffer(locations.nbytes)
    orientations_buffer = runtime.allocate_buffer(orientations.nbytes)
    args = boundary.get_args(runtime) + [
        clt.uint(rng_seed),
        clt.uint(n_seeds),
        locations_buffer,
        orientations_buffer,
    ]
    program = runtime.build_program(source)
    program.sample_boundary(runtime.queue, (n_seeds,), None, *args)
    runtime.copy_from_buffer(locations_buffer, locations, is_blocking=True)
    runtime.copy_from_buffer(orientations_buffer, orientations, is_blocking=True)
    return np.hstack((locations, orientations))
