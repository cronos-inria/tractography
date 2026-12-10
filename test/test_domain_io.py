import h5py
import meshio
import numpy as np
import pytest
from nibabel.nifti1 import Nifti1Image

import tractography as tg
from test.test_src.domain_reference import locate_image, locate_tetrahedral


def _two_tetrahedra():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    tetrahedra = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.int32)
    return vertices, tetrahedra


def test_image_domain_hdf5_round_trip_preserves_locator_and_boundary(tmp_path):
    values = np.zeros((3, 3, 3), dtype=np.int16)
    values[1, 1, 1] = 4
    values[2, 1, 1] = 9
    affine = np.array(
        [
            [-2.0, 0.0, 0.0, 10.0],
            [0.0, 3.0, 0.0, -4.0],
            [0.0, 0.0, 1.5, 6.0],
            [0, 0, 0, 1],
        ]
    )
    domain = tg.domain.Image(Nifti1Image(values, affine), include_labels=[4])
    domain.boundary.density = np.linspace(0.1, 1.0, len(domain.boundary.vertices))
    path = tmp_path / "saved-domain.h5"

    tg.domain.save(domain, path)
    loaded = tg.domain.load(path)

    assert isinstance(loaded, tg.domain.Image)
    np.testing.assert_array_equal(loaded.values, domain.values)
    np.testing.assert_array_equal(loaded.inverse_affine, domain.inverse_affine)
    np.testing.assert_array_equal(loaded.boundary.vertices, domain.boundary.vertices)
    np.testing.assert_array_equal(loaded.boundary.faces, domain.boundary.faces)
    np.testing.assert_array_equal(loaded.boundary.labels, domain.boundary.labels)
    np.testing.assert_array_equal(loaded.boundary.density, domain.boundary.density)
    points = np.array([[8.0, -1.0, 7.5], [6.0, -1.0, 7.5], [0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(
        locate_image(loaded, points), locate_image(domain, points)
    )


def test_tetrahedral_domain_hdf5_round_trip_preserves_selection_and_boundary(tmp_path):
    vertices, tetrahedra = _two_tetrahedra()
    domain = tg.domain.Tetrahedral(
        vertices,
        tetrahedra,
        labels=np.array([2, 1022]),
        include_labels=[2],
    )
    domain.boundary.density = np.linspace(0.25, 1.0, len(domain.boundary.vertices))
    path = tmp_path / "selected-domain.hdf5"

    tg.domain.save(domain, path)
    loaded = tg.domain.load(path)

    assert isinstance(loaded, tg.domain.Tetrahedral)
    np.testing.assert_array_equal(loaded.vertices, domain.vertices)
    np.testing.assert_array_equal(loaded.tetrahedra, domain.tetrahedra)
    np.testing.assert_array_equal(loaded.labels, domain.labels)
    np.testing.assert_array_equal(
        loaded.source_cell_indices, domain.source_cell_indices
    )
    np.testing.assert_array_equal(
        loaded.tetrahedron_neighbors, domain.tetrahedron_neighbors
    )
    np.testing.assert_array_equal(loaded.boundary.vertices, domain.boundary.vertices)
    np.testing.assert_array_equal(loaded.boundary.faces, domain.boundary.faces)
    np.testing.assert_array_equal(loaded.boundary.labels, domain.boundary.labels)
    np.testing.assert_array_equal(loaded.boundary.density, domain.boundary.density)
    probes = np.array([[0.1, 0.1, 0.1], [0.1, 0.1, -0.1], [2.0, 2.0, 2.0]])
    np.testing.assert_array_equal(
        locate_tetrahedral(loaded, probes), locate_tetrahedral(domain, probes)
    )
    np.testing.assert_array_equal(
        locate_tetrahedral(loaded, probes, [0, 0, 0]),
        locate_tetrahedral(domain, probes, [0, 0, 0]),
    )


def test_domain_hdf5_round_trip_preserves_boundary_sampling(tmp_path):
    domain = tg.domain.Image(Nifti1Image(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4)))
    domain.boundary.density = np.linspace(0.1, 1.0, len(domain.boundary.vertices))
    path = tmp_path / "sample-domain.h5"
    tg.domain.save(domain, path)
    loaded = tg.domain.load(path)

    first = tg.domain.boundary.seed(domain.boundary, 16, rng=17)
    second = tg.domain.boundary.seed(loaded.boundary, 16, rng=17)
    np.testing.assert_array_equal(second, first)


def test_domain_hdf5_rejects_bad_format_and_schema(tmp_path):
    wrong_format = tmp_path / "wrong-format.h5"
    with h5py.File(wrong_format, "w") as file:
        file.attrs["format"] = "other"
    with pytest.raises(ValueError, match="not a tractography domain"):
        tg.domain.load(wrong_format)

    unsupported_version = tmp_path / "new-version.h5"
    with h5py.File(unsupported_version, "w") as file:
        file.attrs["format"] = "tractography-domain"
        file.attrs["schema_version"] = 999
    with pytest.raises(ValueError, match="schema version"):
        tg.domain.load(unsupported_version)


def test_domain_hdf5_save_rejects_custom_domains(tmp_path):
    class CustomDomain(tg.domain.BaseDomain):
        pass

    custom = CustomDomain(
        tg.domain.Image(Nifti1Image(np.ones((1, 1, 1)), np.eye(4))).boundary
    )
    with pytest.raises(TypeError, match="built-in Image and Tetrahedral"):
        tg.domain.save(custom, tmp_path / "custom.h5")


def test_domain_hdf5_export_boundary_writes_vtu(tmp_path):
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    path = tg.domain.export_boundary(domain, tmp_path / "boundary.vtu")

    assert path.is_file()
    mesh = meshio.read(path)
    assert "density" in mesh.point_data
    assert len(mesh.point_data["density"]) == len(domain.boundary.vertices)
    with pytest.raises(ValueError, match="requires a .vtu"):
        tg.domain.export_boundary(domain, tmp_path / "boundary.stl")
