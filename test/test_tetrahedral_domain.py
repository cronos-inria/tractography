from itertools import permutations

import numpy as np
import pytest
from nibabel.nifti1 import Nifti1Image

import tractography as tg
from test.test_src.domain_reference import contains as reference_contains
from test.test_src.domain_reference import locate_image, locate_tetrahedral


def _single_tetrahedron():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    return vertices, np.array([[0, 1, 2, 3]], dtype=np.int32)


def _grid_shell():
    vertex_indices = {}
    vertices = []
    tetrahedra = []
    for cube in np.ndindex((3, 3, 3)):
        if cube == (1, 1, 1):
            continue
        for order in permutations(range(3)):
            corners = [np.zeros(3, dtype=int)]
            for axis in order:
                next_corner = corners[-1].copy()
                next_corner[axis] += 1
                corners.append(next_corner)
            corners = [tuple(np.asarray(cube) + corner) for corner in corners]
            cell = []
            for corner in corners:
                if corner not in vertex_indices:
                    vertex_indices[corner] = len(vertices)
                    vertices.append(corner)
                cell.append(vertex_indices[corner])
            tetrahedra.append(cell)
    return np.asarray(vertices, dtype=np.float64), np.asarray(
        tetrahedra, dtype=np.int32
    )


def test_tetrahedral_domain_validates_array_inputs_and_mesh():
    vertices, cells = _single_tetrahedron()
    with pytest.raises(TypeError, match="NumPy array"):
        tg.domain.Tetrahedral(vertices.tolist(), cells)
    with pytest.raises(TypeError, match="integer data type"):
        tg.domain.Tetrahedral(vertices, cells.astype(float))
    with pytest.raises(ValueError, match="shape"):
        tg.domain.Tetrahedral(vertices[:, :2], cells)
    with pytest.raises(ValueError, match="finite"):
        tg.domain.Tetrahedral(vertices * np.nan, cells)
    with pytest.raises(ValueError, match="out-of-range"):
        tg.domain.Tetrahedral(vertices, np.array([[0, 1, 2, 4]]))
    with pytest.raises(ValueError, match="distinct"):
        tg.domain.Tetrahedral(vertices, np.array([[0, 1, 1, 3]]))
    with pytest.raises(ValueError, match="non-degenerate"):
        tg.domain.Tetrahedral(
            np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float),
            np.array([[0, 1, 2, 3]]),
        )
    with pytest.raises(ValueError, match="Duplicate"):
        tg.domain.Tetrahedral(vertices, np.array([[0, 1, 2, 3], [3, 2, 1, 0]]))


def test_tetrahedral_domain_extracts_oriented_boundary_and_locates_points():
    vertices, cells = _single_tetrahedron()
    domain = tg.domain.Tetrahedral(vertices, cells)

    assert domain.n_tetrahedra == 1
    assert domain.boundary.is_watertight
    assert domain.boundary.is_winding_consistent
    assert len(domain.boundary.faces) == 4
    centers = domain.boundary.triangles_center
    normals = domain.boundary.face_normals
    assert np.all(np.einsum("ij,ij->i", normals, centers - vertices.mean(axis=0)) > 0)

    points = np.array([[0.1, 0.1, 0.1], [1.0, 1.0, 1.0], [np.nan, 0.0, 0.0]])
    np.testing.assert_array_equal(locate_tetrahedral(domain, points), [0, -1, -1])
    np.testing.assert_array_equal(
        reference_contains(domain, points, locator=locate_tetrahedral),
        [True, False, False],
    )


def test_tetrahedral_domain_omits_shared_faces_and_supports_disconnected_cells():
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, -1],
            [3, 0, 0],
            [4, 0, 0],
            [3, 1, 0],
            [3, 0, 1],
        ],
        dtype=float,
    )
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [5, 6, 7, 8]])
    domain = tg.domain.Tetrahedral(vertices, cells)

    assert len(domain.boundary.faces) == 10
    assert domain.boundary.is_watertight
    np.testing.assert_array_equal(
        locate_tetrahedral(
            domain, [[0.1, 0.1, 0.1], [3.1, 0.1, 0.1], [2, 2, 2]], [0, 0, 0]
        ),
        [0, 2, -1],
    )


def test_tetrahedral_domain_records_face_neighbors():
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ],
        dtype=float,
    )
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    domain = tg.domain.Tetrahedral(vertices, cells)

    # Face slot k is opposite local tetrahedron vertex k.
    assert domain.tetrahedron_neighbors[0, 3] == 1
    assert domain.tetrahedron_neighbors[1, 3] == 0
    assert np.count_nonzero(domain.tetrahedron_neighbors[0] == -1) == 3
    assert np.count_nonzero(domain.tetrahedron_neighbors[1] == -1) == 3
    np.testing.assert_array_equal(
        locate_tetrahedral(domain, [[0.2, 0.2, -0.1]], hints=[0]), [1]
    )


def test_tetrahedral_domain_selects_labels_and_labels_new_boundary_faces():
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ],
        dtype=float,
    )
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.int32)
    domain = tg.domain.Tetrahedral(
        vertices, cells, labels=np.array([1, 2]), include_labels=[1]
    )

    assert domain.n_tetrahedra == 1
    assert len(domain.boundary.faces) == 4
    interface = np.isclose(domain.boundary.triangles_center[:, 2], 0.0)
    assert np.count_nonzero(interface) == 1
    np.testing.assert_array_equal(domain.boundary.labels[interface], [2])
    np.testing.assert_array_equal(domain.boundary.labels[~interface], 0)
    assert np.all(
        np.einsum(
            "ij,ij->i",
            domain.boundary.face_normals,
            domain.boundary.triangles_center - vertices[cells[0]].mean(axis=0),
        )
        > 0
    )

    points = np.array([[0.1, 0.1, 0.1], [0.1, 0.1, -0.1]])
    np.testing.assert_array_equal(locate_tetrahedral(domain, points), [0, -1])
    np.testing.assert_array_equal(tg.domain.locate(domain, points), [0, -1])


def test_tetrahedral_domain_validates_label_selection():
    vertices, cells = _single_tetrahedron()

    with pytest.raises(ValueError, match="labels are required"):
        tg.domain.Tetrahedral(vertices, cells, include_labels=[1])
    with pytest.raises(ValueError, match="one value per tetrahedron"):
        tg.domain.Tetrahedral(vertices, cells, labels=np.array([1, 2]))
    with pytest.raises(ValueError, match="selects no tetrahedra"):
        tg.domain.Tetrahedral(vertices, cells, labels=np.array([1]), include_labels=[2])
    with pytest.raises(ValueError, match="label 0 is reserved"):
        tg.domain.Tetrahedral(vertices, cells, labels=np.array([0]), include_labels=[0])


def test_tetrahedral_domain_orients_hollow_grid_boundary_into_cavity():
    vertices, cells = _grid_shell()
    domain = tg.domain.Tetrahedral(vertices, cells)

    assert domain.boundary.is_watertight
    centers = domain.boundary.triangles_center
    normals = domain.boundary.face_normals
    cavity_faces = np.any(np.isclose(centers, 1.0) | np.isclose(centers, 2.0), axis=1)
    cavity_faces &= np.all((centers >= 1.0) & (centers <= 2.0), axis=1)
    toward_cavity = np.array([1.5, 1.5, 1.5]) - centers[cavity_faces]
    assert np.count_nonzero(cavity_faces) == 12
    assert np.all(np.einsum("ij,ij->i", normals[cavity_faces], toward_cavity) > 0)

    outer_faces = np.isclose(centers, 0.0).any(axis=1) | np.isclose(centers, 3.0).any(
        axis=1
    )
    away_from_center = centers[outer_faces] - np.array([1.5, 1.5, 1.5])
    assert np.all(np.einsum("ij,ij->i", normals[outer_faces], away_from_center) > 0)
    assert locate_tetrahedral(domain, [[1.5, 1.5, 1.5]])[0] == -1
    assert locate_tetrahedral(domain, [[0.5, 0.5, 0.5]])[0] >= 0


def test_tetrahedral_domain_rejects_nonmanifold_faces():
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, -1],
            [0.2, 0.2, 2],
        ],
        dtype=float,
    )
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [0, 1, 2, 5]])
    with pytest.raises(ValueError, match="more than two"):
        tg.domain.Tetrahedral(vertices, cells)


def test_tetrahedral_domain_cpu_tolerance_and_hint_fallback():
    vertices, cells = _single_tetrahedron()
    domain = tg.domain.Tetrahedral(vertices, cells)
    normal = np.ones(3) / np.sqrt(3.0)
    face_center = np.array([1.0 / 3.0] * 3)
    points = np.array([face_center + normal * 0.99e-4, face_center + normal * 1.01e-4])

    np.testing.assert_array_equal(locate_tetrahedral(domain, points), [0, -1])
    np.testing.assert_array_equal(
        locate_tetrahedral(domain, [[0.1, 0.1, 0.1]], [99]), [0]
    )
    np.testing.assert_array_equal(
        locate_tetrahedral(domain, [[0.1, 0.1, 0.1]], [0]), [0]
    )
    np.testing.assert_array_equal(locate_tetrahedral(domain, [[2, 2, 2]], [0]), [-1])


def test_image_domain_locator_returns_flat_c_order_ids_and_ignores_hints():
    data = np.zeros((2, 3, 4), dtype=np.uint8)
    data[1, 2, 3] = 1
    domain = tg.domain.Image(Nifti1Image(data, np.eye(4)))

    points = np.array([[1, 2, 3], [0, 0, 0], [8, 8, 8]], dtype=float)
    np.testing.assert_array_equal(locate_image(domain, points, [0, 1, 1]), [23, -1, -1])


def test_tetrahedral_opencl_locator_matches_cpu_and_samples_boundary():
    vertices, cells = _single_tetrahedron()
    second_vertices = vertices + np.array([3.0, 0.0, 0.0])
    domain = tg.domain.Tetrahedral(
        np.vstack((vertices, second_vertices)),
        np.vstack((cells, cells + len(vertices))),
    )
    normal = np.ones(3) / np.sqrt(3.0)
    face_center = np.array([1.0 / 3.0] * 3)
    points = np.array(
        [
            [0.1, 0.1, 0.1],
            [1, 1, 1],
            [3.1, 0.1, 0.1],
            face_center + normal * 0.99e-4,
            face_center + normal * 1.01e-4,
            [-0.99e-4, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    hints = np.array([-1, 0, 0, -1, -1, -1], dtype=np.int32)

    expected = locate_tetrahedral(domain, points, hints)
    np.testing.assert_array_equal(expected, [0, -1, 1, 0, -1, 0])
    np.testing.assert_array_equal(tg.domain.locate(domain, points, hints), expected)
    np.testing.assert_array_equal(tg.domain.contains(domain, points), expected >= 0)

    bipyramid_vertices = np.vstack((vertices, [0.0, 0.0, -1.0]))
    bipyramid_cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.int32)
    bipyramid = tg.domain.Tetrahedral(bipyramid_vertices, bipyramid_cells)
    across_shared_face = np.array([[0.2, 0.2, -0.1]], dtype=np.float32)
    expected_neighbor = locate_tetrahedral(bipyramid, across_shared_face, hints=[0])
    np.testing.assert_array_equal(expected_neighbor, [1])
    np.testing.assert_array_equal(
        tg.domain.locate(bipyramid, across_shared_face, hints=[0]), expected_neighbor
    )

    seeds = tg.domain.boundary.seed(domain.boundary, 32, rng=123)
    assert seeds.shape == (32, 8)
    assert np.all(locate_tetrahedral(domain, seeds[:, :3]) >= 0)
    np.testing.assert_allclose(np.linalg.norm(seeds[:, 4:7], axis=1), 1.0, atol=1e-6)


def test_tetrahedral_opencl_bvh_fallback_returns_lowest_matching_id():
    base_vertices, base_cell = _single_tetrahedron()
    vertices = []
    cells = []
    for cell_id, offset in enumerate([0.0, 1.5e-4, 3.0, 6.0, 9.0, 12.0]):
        start = len(vertices)
        vertices.extend(base_vertices + np.array([offset, 0.0, 0.0]))
        cells.append(base_cell[0] + start)
    domain = tg.domain.Tetrahedral(
        np.asarray(vertices, dtype=np.float64), np.asarray(cells, dtype=np.int32)
    )
    point = np.array([[0.25, 0.25, 0.25]], dtype=np.float32)

    expected = locate_tetrahedral(domain, point, hints=[-1])
    np.testing.assert_array_equal(expected, [0])
    np.testing.assert_array_equal(tg.domain.locate(domain, point, hints=[-1]), expected)


def test_tetrahedral_domain_is_accepted_by_tracking():
    vertices = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4]], dtype=float)
    domain = tg.domain.Tetrahedral(vertices, np.array([[0, 1, 2, 3]]))
    field_data = np.zeros((5, 5, 5, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, np.eye(4)))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15), step_size=0.1, gamma=0.0
    )
    seeds = np.array([[0.5, 0.5, 0.5, 1, 1, 0, 0, 0]], dtype=np.float32)

    result = tg.tracking.tractogram(
        field, seeds, domain, algorithm, save_at=0.1, maximum_streamline_length=0.5
    )
    assert len(result.streamlines) == 1
    assert len(result.streamlines[0]) >= 2
