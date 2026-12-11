import argparse

import meshio
import numpy as np
import pytest
from nibabel.freesurfer.mghformat import MGHImage
from nibabel.nifti1 import Nifti1Image

import tractography as tg
from tractography.cli.utils import (
    DEFAULT_ALGORITHM,
    DEFAULT_MODEL,
    add_algorithm_argument,
    add_model_argument,
    load_domain,
)


def test_add_algorithm_argument_uses_shared_default_and_choices():
    parser = argparse.ArgumentParser()
    add_algorithm_argument(parser)

    defaults = parser.parse_args([])
    selected = parser.parse_args(["--algorithm", "diffusion"])

    assert defaults.algorithm == DEFAULT_ALGORITHM
    assert selected.algorithm == tg.algorithm.Algorithm.DIFFUSION


def test_add_model_argument_uses_shared_default_and_choices():
    parser = argparse.ArgumentParser()
    add_model_argument(parser)

    defaults = parser.parse_args([])
    selected = parser.parse_args(["--model", "sh"])

    assert defaults.model == DEFAULT_MODEL == "auto"
    assert selected.model == "sh"


@pytest.mark.parametrize(
    ("algorithm", "algorithm_type"),
    [
        (tg.algorithm.Algorithm.TRANSPORT, tg.algorithm.Transport),
        (tg.algorithm.Algorithm.DETERMINISTIC, tg.algorithm.Deterministic),
        (tg.algorithm.Algorithm.DIFFUSION, tg.algorithm.Diffusion),
        (tg.algorithm.Algorithm.PROBABILISTIC, tg.algorithm.Probabilistic),
    ],
)
def test_algorithm_from_image_infers_model_and_constructs_type(algorithm, algorithm_type):
    field = MGHImage(np.zeros((1, 1, 1, 6), dtype=np.float32), np.eye(4))

    result = tg.algorithm.from_image(field, algorithm)

    assert isinstance(result, algorithm_type)
    assert isinstance(result.local_model, tg.local.DiffusionTensorImaging)


def test_algorithm_from_image_defaults_six_coefficients_to_dti():
    field = MGHImage(np.zeros((1, 1, 1, 6), dtype=np.float32), np.eye(4))

    result = tg.algorithm.from_image(field)

    sh_algorithm = tg.algorithm.from_image(field, model="sh")
    assert isinstance(result.local_model, tg.local.DiffusionTensorImaging)
    assert isinstance(sh_algorithm.local_model, tg.local.RealSymmetricSphericalHarmonics)


@pytest.mark.parametrize("n_parameters", [15, 28, 45])
def test_algorithm_from_image_selects_supported_sh_prefixes(n_parameters):
    field = MGHImage(
        np.zeros((1, 1, 1, n_parameters), dtype=np.float32), np.eye(4)
    )

    result = tg.algorithm.from_image(field)

    assert isinstance(result.local_model, tg.local.RealSymmetricSphericalHarmonics)
    assert result.local_model.n_parameters == n_parameters


def test_load_domain_reads_vtu_tetrahedral_mesh(tmp_path):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    path = tmp_path / "domain.vtu"
    meshio.write(
        path,
        meshio.Mesh(
            vertices,
            [
                ("tetra", np.array([[0, 1, 2, 3]])),
                ("triangle", np.array([[0, 1, 2]])),
            ],
        ),
    )

    domain = load_domain(path)

    assert isinstance(domain, tg.domain.Tetrahedral)
    assert domain.n_tetrahedra == 1
    np.testing.assert_array_equal(domain.vertices, vertices)


def test_load_domain_rejects_non_tetrahedral_vtu(tmp_path):
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    path = tmp_path / "surface.vtu"
    meshio.write(path, meshio.Mesh(vertices, [("triangle", np.array([[0, 1, 2]]))]))

    with pytest.raises(ValueError, match="does not contain any tetrahedra"):
        load_domain(path)


def test_load_domain_rejects_other_volume_cell_types(tmp_path):
    vertices = np.zeros((8, 3))
    path = tmp_path / "mixed-volume.vtu"
    meshio.write(
        path,
        meshio.Mesh(vertices, [("hexahedron", np.array([[0, 1, 2, 3, 4, 5, 6, 7]]))]),
    )

    with pytest.raises(ValueError, match="non-tetrahedral volume cells"):
        load_domain(path)


def test_load_domain_reads_mgz_image(tmp_path):
    data = np.zeros((2, 3, 4), dtype=np.uint8)
    data[1, 2, 3] = 1
    affine = np.array(
        [
            [2.0, 0.0, 0.0, 10.0],
            [0.0, 2.0, 0.0, -4.0],
            [0.0, 0.0, 2.0, 6.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    path = tmp_path / "domain.mgz"
    MGHImage(data, affine).to_filename(path)

    domain = load_domain(path)

    assert isinstance(domain, tg.domain.Image)
    np.testing.assert_array_equal(domain.values, data)
    np.testing.assert_allclose(np.linalg.inv(domain.inverse_affine), affine, atol=1e-5)


def test_load_domain_reads_saved_hdf5_domain(tmp_path):
    image = Nifti1Image(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4))
    expected = tg.domain.Image(image)
    path = tmp_path / "saved-domain.h5"
    tg.domain.save(expected, path)

    actual = load_domain(path)

    assert isinstance(actual, tg.domain.Image)
    np.testing.assert_array_equal(actual.values, expected.values)
    np.testing.assert_array_equal(actual.boundary.faces, expected.boundary.faces)
