from collections import namedtuple
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest

import tractography as tg
from tractography.opencl import OpenCLRuntime
import test
import test.data.tensor

def test_validate_seed_array_returns_contiguous_float32():
    """The public validator normalizes dtype and memory layout."""
    seeds = np.zeros((3, 16), dtype=np.float64)[:, ::2]
    seeds[:, 3] = 1.0

    validated = tg.seeds.validate_seed_array(seeds)

    assert validated.shape == (3, 8)
    assert validated.dtype == np.float32
    assert validated.flags.c_contiguous


class TestFromSurface:
    def test_simple(self, tmp_path):
        """Test the simplest use-case"""

        Surface = namedtuple("Surface", ["vertices", "triangles"])
        vertices = np.array([[0, 0, 0], [0, 0.5, 0], [1, 0, 0]])
        triangles = np.array([[0, 1, 2]])
        surface = Surface(vertices, triangles)

        seeds = tg.seeds.from_surface(surface, 10, rng=7)
        repeated = tg.seeds.from_surface(surface, 10, rng=7)
        np.testing.assert_array_equal(seeds, repeated)

        # Seeds use one homogeneous eight-column representation.
        assert seeds.shape == (10, 8)
        assert seeds.dtype == np.float32
        np.testing.assert_array_equal(seeds[:, 3], 1.0)
        np.testing.assert_array_equal(seeds[:, 7], 0.0)

        # The normal is unit length.
        lengths = np.linalg.norm(seeds[:, 4:7], axis=1)
        np.testing.assert_almost_equal(lengths, np.ones((10,)))

        # Test simple saving and loading to .tck.
        seeds_path = tmp_path / "cross-seeds-from-surface.txt"
        tg.seeds.save(seeds_path, seeds)
        loaded = tg.seeds.load(seeds_path)

        np.testing.assert_array_almost_equal(loaded[:, :3], seeds[:, :3])
        np.testing.assert_array_almost_equal(loaded[:, 4:7], seeds[:, 4:7])

        seeds = tg.seeds.from_surface(surface, 10, cone_angle=25)

        # The correct number of seeds.
        assert seeds.shape == (10, 8)

        # The normal is unit length.
        lengths = np.linalg.norm(seeds[:, 4:7], axis=1)
        np.testing.assert_almost_equal(lengths, np.ones((10,)))

        # The angle is respected.
        for orientation in seeds[1:, 4:7]:
            angle = np.rad2deg(np.arccos(np.dot(seeds[0, 4:7], orientation)))
            assert angle <= 50


class TestFromODF:
    def test_simple(self, tmp_path):
        """Test the simplest use-case"""

        fod, wm, _ = test.data.cross()
        seeds = tg.seeds.from_mask(wm, 1000, rng=123)
        assert wm._fdata_cache is None
        repeated = tg.seeds.from_mask(wm, 1000, rng=np.random.default_rng(123))
        np.testing.assert_array_equal(seeds, repeated)

        seeds = tg.seeds.from_fod(fod, 10000, use_opencl=False, rng=456)
        assert fod._fdata_cache is None
        assert seeds.shape == (10000, 8)
        repeated = tg.seeds.from_fod(fod, 10000, use_opencl=False, rng=456)
        np.testing.assert_array_equal(seeds, repeated)

        # Test simple saving and loading to .tck.
        seeds_path = tmp_path / "cross-seeds-from-fod.tck"
        tg.seeds.save(seeds_path, seeds)
        loaded = tg.seeds.load(seeds_path)

        np.testing.assert_array_almost_equal(loaded[:, :3], seeds[:, :3])
        np.testing.assert_array_almost_equal(loaded[:, 4:7], seeds[:, 4:7])

        # Every backend returns the canonical array layout.
        seeds = tg.seeds.from_fod(fod, 10000, use_opencl=False)
        assert seeds.shape == (10000, 8)

        # Saving and loading in an unknow filetype raises and error.
        with pytest.raises(ValueError):
            tg.seeds.save(tmp_path / "oups.tyk", seeds)
        with pytest.raises(ValueError):
            tg.seeds.load(tmp_path / "oups.tyk")

    def test_empty_opencl_request_does_not_create_runtime(self):
        fod, _, _ = test.data.cross()

        with patch("tractography.seeds.OpenCLRuntime") as runtime_factory:
            result = tg.seeds.from_fod(fod, 0)

        assert result.shape == (0, 8)
        assert result.dtype == np.float32
        runtime_factory.assert_not_called()


class TestOpenCLFromFOD:
    """Test generating seeds on using the OpenCL implementation"""

    def test_simple(self):
        """Test the simple case of generating seeds using OpenCL"""

        # Generate fake data.
        n_seeds = 100000
        fod, mask, _ = test.data.cross()
        fod = tg.nifti.multiply(fod, mask)
        seeds = tg.seeds.from_fod(
            fod,
            n_seeds,
            use_opencl=True,
        )
        assert fod._fdata_cache is None

        # All points must be in the grid.
        assert np.all(seeds[:, :3] >= -0.5)
        assert np.all(seeds[:, :3] <= 9.5)
        assert np.allclose(np.linalg.norm(seeds[:, 4:7], axis=1), 1)

    @staticmethod
    def _orientation_second_moment(orientations, weights=None):
        if weights is None:
            weights = np.full(len(orientations), 1.0 / len(orientations))
        return np.einsum("n,ni,nj->ij", weights, orientations, orientations)

    @staticmethod
    def _sh_probabilities(coefficients, directions):
        azimuths, colatitudes, _ = tg.utils.cart2sph(*directions.T)
        ishtmtx, _ = tg.utils.ishtmtx(azimuths, colatitudes, 45)
        values = np.dot(ishtmtx, coefficients)

        scaled = 100.0 * values
        weights = np.where(
            scaled < 30.0,
            np.log1p(np.exp(np.clip(scaled, -700.0, 30.0))) / 100.0,
            values,
        )
        probabilities = np.maximum(weights, 0.0)
        return probabilities / np.sum(probabilities)

    @staticmethod
    def _dti_probabilities(coefficients, directions):
        tensor = np.array(
            [
                [coefficients[0], coefficients[3], coefficients[4]],
                [coefficients[3], coefficients[1], coefficients[5]],
                [coefficients[4], coefficients[5], coefficients[2]],
            ]
        )
        values = np.einsum("ni,ij,nj->n", directions, tensor, directions)
        probabilities = np.maximum(values, 0.0)
        return probabilities / np.sum(probabilities)

    def test_orientation_distribution_matches_sh_fod(self):
        n_seeds = 60000
        runtime = OpenCLRuntime()
        directions = tg.utils.fibonacci_sphere(1000)

        sh_fod, _, _ = test.data.cross()
        coefficients = sh_fod.get_fdata()[5, 1, 0]
        fod = np.zeros((1, 1, 1, 45), dtype=np.float32)
        fod[0, 0, 0] = coefficients
        nii = nib.nifti1.Nifti1Image(fod, sh_fod.affine)

        seeds = tg.seeds.from_fod(
            nii,
            n_seeds,
            use_opencl=True,
            runtime=runtime,
        )
        orientations = seeds[:, 4:7]

        expected = self._orientation_second_moment(
            directions, self._sh_probabilities(coefficients, directions)
        )
        empirical = self._orientation_second_moment(orientations)

        np.testing.assert_allclose(empirical, expected, atol=2e-2)

    def test_orientation_distribution_matches_dti_fod(self):
        n_seeds = 60000
        runtime = OpenCLRuntime()
        directions = tg.utils.fibonacci_sphere(1000)

        dti_fod, _, _ = test.data.tensor.cross()
        coefficients = dti_fod.get_fdata()[10, 1, 0]
        fod = np.zeros((1, 1, 1, 6), dtype=np.float32)
        fod[0, 0, 0] = coefficients
        nii = nib.nifti1.Nifti1Image(fod, dti_fod.affine)

        seeds = tg.seeds.from_fod(
            nii,
            n_seeds,
            use_opencl=True,
            runtime=runtime,
        )
        orientations = seeds[:, 4:7]

        expected = self._orientation_second_moment(
            directions, self._dti_probabilities(coefficients, directions)
        )
        empirical = self._orientation_second_moment(orientations)

        np.testing.assert_allclose(empirical, expected, atol=2e-2)
