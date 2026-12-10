from importlib.resources import files

import numpy as np
import pyopencl as cl
import pytest
from nibabel.nifti1 import Nifti1Image
from trimesh import Trimesh

import tractography as tg
from test.test_src.domain_reference import contains as reference_contains
from test.test_src.domain_reference import locate_image
from tractography.domain.boundary import _fixed_point_cumulative_mass
from tractography.opencl import OpenCLRuntime


def _sample_boundary_details(domain, n_samples, seed):
    runtime = OpenCLRuntime()
    source = (
        domain.get_source()
        + """
    __kernel void probe_boundary_sampler(
        DOMAIN_ARGS,
        uint rng_seed,
        uint n_samples,
        __global uint* triangle_ids,
        __global float4* barycentric_values)
    {
        const uint gid = get_global_id(0);
        if (gid >= n_samples) return;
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
        triangle_ids[gid] = triangle_id;
        barycentric_values[gid] = (float4)(barycentric, 0.0f);
    }
    """
    )
    triangle_ids = np.empty(n_samples, dtype=np.uint32)
    barycentric_values = np.empty((n_samples, 4), dtype=np.float32)
    triangle_buffer = runtime.allocate_buffer(triangle_ids.nbytes)
    barycentric_buffer = runtime.allocate_buffer(barycentric_values.nbytes)
    program = runtime.build_program(source)
    program.probe_boundary_sampler(
        runtime.queue,
        (n_samples,),
        None,
        *domain.get_args(runtime),
        np.uint32(seed),
        np.uint32(n_samples),
        triangle_buffer,
        barycentric_buffer,
    )
    runtime.copy_from_buffer(triangle_buffer, triangle_ids, is_blocking=True)
    runtime.copy_from_buffer(barycentric_buffer, barycentric_values, is_blocking=True)
    return triangle_ids, barycentric_values[:, :3]


def test_domain_contains():
    """Test the basic domain contains functionality."""

    # Some very basic image domain.
    image_data = np.zeros((3, 3, 3))
    image_data[1, 1, 1] = 1
    affine = np.eye(4)
    nii = Nifti1Image(image_data, affine=affine)

    domain = tg.domain.Image(nii)
    assert nii._fdata_cache is None
    points = np.random.rand(5, 3).astype(np.float32) + 0.5
    assert np.all(tg.domain.contains(domain, points))
    assert not tg.domain.contains(domain, np.array([[0, 0, 0]], dtype=np.float32))

    # Test bad image domain (not 3D).
    pytest.raises(
        ValueError,
        tg.domain.Image,
        Nifti1Image(np.zeros((3, 3, 3, 3)), affine=np.eye(4)),
    )


def test_image_domain_contains_world_coordinates():
    """Test with a translated image domain in world coordinates."""

    # Some very basic image domain with a translation in world coordinates.
    image_data = np.zeros((3, 3, 3))
    image_data[1, 1, 1] = 1
    affine = np.eye(4)
    affine[:3, 3] = (10, 20, 30)
    domain = tg.domain.Image(Nifti1Image(image_data, affine=affine))

    points = np.array([[11, 21, 31], [10, 20, 30]], dtype=np.float32)
    expected = np.array([True, False])

    assert np.array_equal(
        reference_contains(domain, points, locator=locate_image), expected
    )
    assert np.array_equal(tg.domain.contains(domain, points), expected)


def test_domain_image_contains_reference_implementation():
    """Test that the OpenCL and reference implementation agree."""

    image_data = np.zeros((3, 3, 3))
    image_data[1, 1, 1] = 1
    affine = np.eye(4)
    nii = Nifti1Image(image_data, affine=affine)

    domain = tg.domain.Image(nii)
    points = np.random.rand(50, 3) * 5 - 1  # Some points outside the domain.

    assert np.array_equal(
        reference_contains(domain, points, locator=locate_image),
        tg.domain.contains(domain, points),
    )


def test_image_domain_builds_oriented_world_space_boundary():
    """Voxel-cell faces are transformed and outward oriented."""
    image = np.ones((1, 1, 1), dtype=np.uint8)
    affine = np.eye(4)
    affine[:3, :3] = np.diag([2.0, 3.0, 4.0])
    affine[:3, 3] = [10.0, 20.0, 30.0]
    domain = tg.domain.Image(Nifti1Image(image, affine))

    assert domain.boundary.is_watertight
    assert domain.boundary.n_boundary_triangles > 0
    assert len(domain.boundary.vertices) == 8
    assert domain.boundary.n_boundary_triangles == 12
    assert domain.boundary.boundary_cumulative_mass.dtype == np.uint64
    assert domain.boundary.boundary_cumulative_mass[-1] == np.iinfo(np.uint64).max
    assert np.all(np.diff(domain.boundary.boundary_cumulative_mass) >= 0)
    np.testing.assert_allclose(
        domain.boundary.bounds,
        [[9.0, 18.5, 28.0], [11.0, 21.5, 32.0]],
    )
    face_centers = domain.boundary.triangles_center - np.array([10.0, 20.0, 30.0])
    outward = domain.boundary.face_normals
    assert np.all(np.einsum("ij,ij->i", face_centers, outward) > 0)


def test_image_domain_boundary_is_outward_with_reflected_affine():
    """A reflection in the image affine preserves outward face normals."""
    image = np.ones((1, 1, 1), dtype=np.uint8)
    affine = np.eye(4)
    affine[:3, :3] = np.diag([-2.0, 3.0, 4.0])
    affine[:3, 3] = [10.0, 20.0, 30.0]
    domain = tg.domain.Image(Nifti1Image(image, affine))

    face_centers = domain.boundary.triangles_center - affine[:3, 3]
    outward = domain.boundary.face_normals
    assert np.all(np.einsum("ij,ij->i", face_centers, outward) > 0)


def test_image_domain_boundary_preserves_cavity_orientation():
    """Cavity faces point from occupied voxels into the cavity."""
    image = np.ones((3, 3, 3), dtype=np.uint8)
    image[1, 1, 1] = 0
    domain = tg.domain.Image(Nifti1Image(image, np.eye(4)))

    face_centers = domain.boundary.triangles_center
    in_cavity = np.all((face_centers >= 0.5) & (face_centers <= 1.5), axis=1)
    cavity_normals = domain.boundary.face_normals[in_cavity]
    cavity_face_centers = face_centers[in_cavity]

    assert len(cavity_normals) == 12
    toward_cavity = np.array([1.0, 1.0, 1.0]) - cavity_face_centers
    assert np.all(np.einsum("ij,ij->i", cavity_normals, toward_cavity) > 0)


def test_image_domain_boundary_omits_faces_between_occupied_voxels():
    domain = tg.domain.Image(Nifti1Image(np.ones((2, 1, 1), dtype=np.uint8), np.eye(4)))

    assert domain.boundary.is_watertight
    assert len(domain.boundary.vertices) == 12
    assert domain.boundary.n_boundary_triangles == 20
    assert domain.boundary.area == pytest.approx(10.0)


def test_image_domain_can_select_labels_and_labels_boundary_from_other_side():
    image = np.array([[[1]], [[2]]], dtype=np.int16)
    domain = tg.domain.Image(Nifti1Image(image, np.eye(4)), include_labels=[1])

    np.testing.assert_array_equal(domain.values[:, 0, 0], [1, 0])
    np.testing.assert_array_equal(locate_image(domain, [[0, 0, 0], [1, 0, 0]]), [0, -1])
    face_centers = domain.boundary.triangles_center
    interface = np.isclose(face_centers[:, 0], 0.5)
    assert np.count_nonzero(interface) == 2
    np.testing.assert_array_equal(domain.boundary.labels[interface], [2, 2])
    np.testing.assert_array_equal(domain.boundary.labels[~interface], 0)
    returned_labels = domain.boundary.labels
    returned_labels[interface] = 99
    np.testing.assert_array_equal(domain.boundary.labels[interface], [2, 2])

    with pytest.raises(ValueError, match="selects no image voxels"):
        tg.domain.Image(Nifti1Image(image, np.eye(4)), include_labels=[99])

    fractional = Nifti1Image(np.array([[[1.5]]]), np.eye(4))
    with pytest.raises(ValueError, match="require integer values"):
        tg.domain.Image(fractional, include_labels=[1])


def test_image_domain_without_include_labels_remains_binary_and_unlabelled():
    image = np.array([[[3]], [[9]]], dtype=np.int16)
    domain = tg.domain.Image(Nifti1Image(image, np.eye(4)))

    np.testing.assert_array_equal(domain.values[:, 0, 0], [1, 1])
    assert domain.boundary.labels is None


def test_image_domain_contains_uses_half_open_voxel_cells():
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    points = np.array(
        [[-0.5, 0, 0], [0.49, 0.49, 0.49], [0.5, 0, 0]],
        dtype=np.float32,
    )

    expected = np.array([True, True, False])
    np.testing.assert_array_equal(
        reference_contains(domain, points, locator=locate_image), expected
    )
    np.testing.assert_array_equal(tg.domain.contains(domain, points), expected)


def test_empty_image_domain_is_rejected():
    """An empty mask cannot provide a boundary for sampling."""
    with pytest.raises(ValueError, match="at least one nonzero voxel"):
        tg.domain.Image(Nifti1Image(np.zeros((2, 2, 2)), np.eye(4)))


def test_boundary_density_defaults_to_ones_and_preserves_trimesh_api():
    """The boundary remains a Trimesh and density reads cannot mutate state."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))

    assert isinstance(domain.boundary, Trimesh)
    assert len(domain.boundary.vertices) == 8
    assert len(domain.boundary.faces) == 12
    np.testing.assert_array_equal(
        domain.boundary.density, np.ones(len(domain.boundary.vertices), np.float32)
    )
    assert domain.boundary.density.dtype == np.float32
    assert domain.boundary.density.flags.c_contiguous

    returned = domain.boundary.density
    returned[0] = 17.0
    assert domain.boundary.density[0] == 1.0

    assigned = np.arange(1, 9, dtype=np.float32)
    domain.boundary.density = assigned
    assigned[0] = 99.0
    assert domain.boundary.density[0] == 1.0
    assert domain.boundary.density.dtype == np.float32


@pytest.mark.parametrize(
    "values, error, message",
    [
        (np.ones((8, 1)), ValueError, "one value per boundary vertex"),
        (np.ones(7), ValueError, "one value per boundary vertex"),
        (np.full(8, np.nan), ValueError, "finite"),
        (np.full(8, np.inf), ValueError, "finite"),
        (np.full(8, -1.0), ValueError, "non-negative"),
        (np.zeros(8), ValueError, "positive integrated surface mass"),
        (np.full(8, "1"), TypeError, "real numeric"),
    ],
)
def test_boundary_density_setter_validates_values(values, error, message):
    """Invalid density assignments leave the current density unchanged."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    original = domain.boundary.density

    with pytest.raises(error, match=message):
        domain.boundary.density = values

    np.testing.assert_array_equal(domain.boundary.density, original)


def test_boundary_density_roi_helper_exposes_compatible_namespace():
    """ROI construction returns coefficients in the boundary vertex order."""
    import tractography.domain as domain

    image_domain = tg.domain.Image(
        Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4))
    )
    assert tg.domain is domain
    helper = tg.domain.boundary.density.from_roi
    weights = helper(
        image_domain.boundary,
        roi=np.array([[-0.5, -0.5, -0.5], [0.0, 0.5, 0.5]]),
        falloff=1.0,
    )

    expected = np.where(image_domain.boundary.vertices[:, 0] <= 0.0, 1.0, 0.5)
    np.testing.assert_array_equal(weights, expected.astype(np.float32))
    np.testing.assert_array_equal(
        helper(
            image_domain.boundary,
            roi=np.array([[-0.5] * 3, [0.0, 0.5, 0.5]]),
        ),
        (image_domain.boundary.vertices[:, 0] <= 0.0).astype(np.float32),
    )

    def test_boundary_density_from_labels_weights_incident_vertices():
        image = np.array([[[1]], [[2]]], dtype=np.int16)
        domain = tg.domain.Image(Nifti1Image(image, np.eye(4)), include_labels=[1])
        helper = tg.domain.boundary.density.from_labels

        weights = helper(domain.boundary, labels=2)
        expected = np.isclose(domain.boundary.vertices[:, 0], 0.5).astype(np.float32)
        np.testing.assert_array_equal(weights, expected)
        domain.boundary.density = weights
        assert np.any(domain.boundary.boundary_cumulative_mass > 0)

        with pytest.raises(ValueError, match="No boundary faces match"):
            helper(domain.boundary, labels=99)


def test_fixed_point_boundary_cdf_retains_tiny_mass_and_skips_zero_intervals():
    """The 64-bit CDF excludes zeros and preserves positive tiny intervals."""
    cdf, last_positive = _fixed_point_cumulative_mass(
        np.array([0.0, 1e-40, 1.0, 0.0], dtype=np.longdouble)
    )
    maximum = np.iinfo(np.uint64).max

    assert cdf[0] == 0
    assert cdf[1] >= 1
    assert cdf[2] == maximum
    assert cdf[3] == maximum
    assert np.searchsorted(cdf, np.uint64(0), side="right") == 1
    assert np.searchsorted(cdf, maximum, side="right") == len(cdf)
    assert last_positive == 2

    equal_cdf, _ = _fixed_point_cumulative_mass(np.ones(3, dtype=np.float64))
    buckets = np.diff(np.concatenate((np.zeros(1, dtype=np.uint64), equal_cdf)))
    assert np.max(buckets) - np.min(buckets) <= 1


def test_boundary_sampler_uses_area_times_mean_vertex_density():
    """Triangle selection follows integrated density mass across components."""
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    tetrahedra = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
    vertices = np.vstack((vertices, 2.0 * vertices + [3.0, 0.0, 0.0]))
    domain = tg.domain.Tetrahedral(vertices, tetrahedra)
    density = np.ones(len(domain.boundary.vertices), dtype=np.float32)
    density[4:] = 3.0
    domain.boundary.density = density

    triangle_ids, _ = _sample_boundary_details(domain, 50000, 20261202)
    centers = domain.boundary.triangles_center
    sampled_second = centers[triangle_ids, 0] > 2.0
    face_density = density[domain.boundary.faces]
    masses = domain.boundary.area_faces * face_density.mean(axis=1)
    expected_probability = masses[centers[:, 0] > 2.0].sum() / masses.sum()
    observed_probability = np.mean(sampled_second)
    standard_error = np.sqrt(
        expected_probability * (1.0 - expected_probability) / len(triangle_ids)
    )

    assert abs(observed_probability - expected_probability) < 5.0 * standard_error


def test_boundary_sampler_barycentric_coordinates_follow_linear_density():
    """Within-triangle barycentric moments match the vertex-linear density."""
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    domain = tg.domain.Tetrahedral(vertices, np.array([[0, 1, 2, 3]], dtype=np.int32))
    density = np.array([1.0, 2.0, 4.0, 0.0], dtype=np.float32)
    domain.boundary.density = density

    triangle_ids, barycentric = _sample_boundary_details(domain, 80000, 8675309)
    selected_face = np.flatnonzero(
        np.all(density[domain.boundary.faces] > 0.0, axis=1)
    )[0]
    selected = barycentric[triangle_ids == selected_face]
    face_density = density[domain.boundary.faces[selected_face]]
    density_sum = float(face_density.sum())
    expected_mean = (density_sum + face_density) / (4.0 * density_sum)

    assert len(selected) > 20000
    np.testing.assert_allclose(selected.mean(axis=0), expected_mean, atol=0.01)
    np.testing.assert_allclose(selected.sum(axis=1), 1.0, atol=2e-7)


def test_boundary_seed_samples_interior_points_with_inward_orientations():
    """OpenCL boundary samples return points and inward unit directions."""
    domain = tg.domain.Image(Nifti1Image(np.ones((5, 5, 5), dtype=np.uint8), np.eye(4)))

    seeds = tg.domain.boundary.seed(domain.boundary, 64, rng=123)
    repeated = tg.domain.boundary.seed(
        domain.boundary, 64, rng=np.random.default_rng(123)
    )
    np.testing.assert_array_equal(seeds, repeated)

    assert seeds.shape == (64, 8)
    assert seeds.dtype == np.float32
    np.testing.assert_array_equal(seeds[:, 3], 1.0)
    np.testing.assert_array_equal(seeds[:, 7], 0.0)
    locations = seeds[:, :3]
    orientations = seeds[:, 4:7]
    assert np.all(reference_contains(domain, locations, locator=locate_image))
    np.testing.assert_allclose(np.linalg.norm(orientations, axis=1), 1.0, atol=1e-6)
    inward = np.array([2.0, 2.0, 2.0]) - locations
    assert np.all(np.einsum("ij,ij->i", orientations, inward) > 0)


def test_boundary_seed_validates_count_and_handles_zero(monkeypatch):
    """Zero seeds return immediately and invalid integer counts are rejected."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1)), np.eye(4)))
    monkeypatch.setattr(
        tg.domain.boundary,
        "OpenCLRuntime",
        lambda: pytest.fail("A zero-count seed request must not create a runtime."),
    )
    empty_seeds = tg.domain.boundary.seed(domain.boundary, 0)
    assert empty_seeds.shape == (0, 8)
    assert empty_seeds.dtype == np.float32
    with pytest.raises(ValueError, match="non-negative integer"):
        tg.domain.boundary.seed(domain.boundary, -1)
    with pytest.raises(ValueError, match="non-negative integer"):
        tg.domain.boundary.seed(domain.boundary, True)


def test_domain_package_exports_and_removes_domain_level_seed():
    """The package preserves domain types without exporting the old seeder."""
    import importlib

    import tractography.algorithm as algorithm
    import tractography.domain as domain
    import tractography.field as field

    assert tg.algorithm is algorithm
    assert tg.domain is domain
    assert tg.field is field
    assert tg.domain.boundary is importlib.import_module("tractography.domain.boundary")
    assert tg.domain.BaseDomain
    assert tg.domain.Image
    assert tg.domain.Tetrahedral
    assert tg.domain.locate
    assert tg.domain.contains
    assert not hasattr(tg.domain, "seed")
    assert callable(tg.domain.boundary.seed)
    assert callable(tg.domain.boundary.density.from_roi)


def test_domain_boundary_bvh_finds_segment_triangle_hit():
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    context = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(context)
    runtime = OpenCLRuntime(context=context, queue=queue)
    source = (
        domain.get_source()
        + """
    __kernel void probe(DOMAIN_ARGS, __global int* result)
    {
        DOMAIN_BUILD(domain)
        uint triangle;
        float3 barycentric;
        float hit_t;
        result[0] = bvh_segment_hit(
            domain.boundary_bvh,
            (float3)(0.0f, 0.0f, 0.0f),
            (float3)(-1.0f, 0.0f, 0.0f),
            &triangle,
            &barycentric,
            &hit_t
        );
    }
    """
    )
    result = np.zeros(1, dtype=np.int32)
    buffer = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, size=result.nbytes)
    kernel_dir = files("tractography.resources") / "kernels"
    program = cl.Program(context, source).build(f"-I {kernel_dir}")
    program.probe(queue, (1,), None, *domain.get_args(runtime), buffer)
    cl.enqueue_copy(queue, result, buffer)
    assert result[0] == 1


def test_domain_boundary_bvh_finds_sampled_inward_ray_exit():
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    context = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(context)
    runtime = OpenCLRuntime(context=context, queue=queue)
    source = (
        domain.get_source()
        + """
    __kernel void probe(DOMAIN_ARGS, __global int* results)
    {
        const uint gid = get_global_id(0);
        DOMAIN_BUILD(domain)
        uint2 rng_state = rng_init(1234, gid);
        float3 point;
        float3 orientation;
        uint sampled_triangle;
        float3 sampled_barycentric;
        domain_sample_boundary(
            domain.boundary,
            &rng_state,
            &point,
            &orientation,
            &sampled_triangle,
            &sampled_barycentric
        );
        uint hit_triangle;
        float3 hit_barycentric;
        float hit_t;
        results[gid] = bvh_segment_hit(
            domain.boundary_bvh,
            point,
            point + 2.0f * orientation,
            &hit_triangle,
            &hit_barycentric,
            &hit_t
        );
    }
    """
    )
    results = np.zeros(32, dtype=np.int32)
    buffer = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, size=results.nbytes)
    kernel_dir = files("tractography.resources") / "kernels"
    program = cl.Program(context, source).build(f"-I {kernel_dir}")
    program.probe(queue, (len(results),), None, *domain.get_args(runtime), buffer)
    cl.enqueue_copy(queue, results, buffer)
    assert np.all(results == 1)
