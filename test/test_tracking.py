import numpy as np
from nibabel.nifti1 import Nifti1Image
from scipy.sparse import csr_matrix

import tractography as tg
from test import data
from tractography.tracking import tractogram


def test_tractogram_empty_seeds_returns_empty_tractogram():
    """Empty input returns an empty tractogram without running OpenCL."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1)), np.eye(4)))
    field = tg.field.Image(Nifti1Image(np.ones((1, 1, 1, 1)), np.eye(4)))
    algorithm = tg.algorithm.Transport(tg.local.RealSymmetricSphericalHarmonics(1))
    result = tractogram(
        field,
        np.empty((0, 8), dtype=np.float32),
        domain,
        algorithm,
    )

    assert len(result.streamlines) == 0
    np.testing.assert_array_equal(result.affine_to_rasmm, np.eye(4))


def test_tractogram_tracks_seed_until_leaving_domain():
    """Track one straight streamline and preserve its RAS+ coordinates."""
    domain_image = Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4))
    domain = tg.domain.Image(domain_image)

    field_data = np.zeros((1, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field_image = Nifti1Image(field_data, np.eye(4))
    field = tg.field.Image(field_image)
    local_model = tg.local.RealSymmetricSphericalHarmonics(15)
    algorithm = tg.algorithm.Transport(local_model, step_size=1.0, gamma=0.0)
    seeds = np.array([[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    result = tractogram(field, seeds, domain, algorithm)

    assert len(result.streamlines) == 1
    np.testing.assert_allclose(
        np.asarray(result.streamlines[0]),
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        atol=1e-6,
    )
    np.testing.assert_array_equal(result.affine_to_rasmm, np.eye(4))


def test_custom_algorithm_exposes_step_size_in_kernel_contract():
    """Tracking uses the custom algorithm's struct step size for movement."""

    class FixedOrientation(tg.algorithm.BaseAlgorithm):
        def get_source(self):
            return self.local_model.get_source() + """
#define ALGORITHM_ARGS float algorithm_step_size
#define ALGORITHM_BUILD(a) Algorithm a = {algorithm_step_size};
typedef struct { float step_size; } Algorithm;
float4 algorithm_update_orientation(
    Algorithm algorithm, float* local_model, float4 orientation, uint2* rng_state)
{
    return orientation;
}
"""

        def get_args(self):
            return [np.float32(self.step_size)]

        def update_orientation(self, local_models, orientations):
            return orientations

    affine = np.diag([0.1, 0.1, 0.1, 1.0])
    domain = tg.domain.Image(
        Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), affine)
    )
    field_data = np.zeros((1, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, affine))
    algorithm = FixedOrientation(
        tg.local.RealSymmetricSphericalHarmonics(15), step_size=0.25
    )
    seeds = np.array([[0, 0, 0, 1, 1, 0, 0, 0]], dtype=np.float32)

    result = tg.tracking.tractogram(
        field,
        seeds,
        domain,
        algorithm,
        save_at=0.25,
        maximum_streamline_length=0.25,
        minimum_streamline_length=0.25,
    )

    assert len(result.streamlines) == 1
    np.testing.assert_allclose(
        result.streamlines[0], [[0, 0, 0], [0.25, 0, 0]], atol=1e-6
    )


def test_tractogram_rejects_incompatible_local_model_and_field():
    """Reject fields whose parameter count differs from the local model."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1)), np.eye(4)))
    field = tg.field.Image(Nifti1Image(np.ones((1, 1, 1, 1)), np.eye(4)))
    algorithm = tg.algorithm.Transport(tg.local.RealSymmetricSphericalHarmonics(15))

    with np.testing.assert_raises_regex(ValueError, "15 != 1"):
        tractogram(
            field,
            np.empty((0, 8), dtype=np.float32),
            domain,
            algorithm,
        )


def test_tractogram_rejects_save_interval_smaller_than_step_size():
    """Reject intervals the kernel cannot sample without skipping points."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1)), np.eye(4)))
    field = tg.field.Image(Nifti1Image(np.ones((1, 1, 1, 15)), np.eye(4)))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15), step_size=0.5
    )

    with np.testing.assert_raises_regex(
        ValueError, "save_at must be greater than or equal to algorithm.step_size"
    ):
        tractogram(
            field,
            np.empty((0, 8), dtype=np.float32),
            domain,
            algorithm,
            save_at=0.1,
        )

    with np.testing.assert_raises_regex(
        ValueError, "save_at must be greater than or equal to algorithm.step_size"
    ):
        tg.tractogram(
            field,
            np.empty((0, 8), dtype=np.float32),
            domain,
            algorithm,
            save_at=0.1,
        )


def test_tractogram_rejects_maximum_length_smaller_than_save_interval():
    """Reject storage caps that cannot hold even the initial seed point."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1)), np.eye(4)))
    field = tg.field.Image(Nifti1Image(np.ones((1, 1, 1, 15)), np.eye(4)))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15), step_size=0.1
    )
    seeds = np.array([[0, 0, 0, 1, 1, 0, 0, 0]], dtype=np.float32)
    error_message = "maximum_streamline_length must be greater than or equal to save_at"

    with np.testing.assert_raises_regex(ValueError, error_message):
        tractogram(
            field,
            seeds,
            domain,
            algorithm,
            save_at=1.0,
            maximum_streamline_length=0.5,
        )

    with np.testing.assert_raises_regex(ValueError, error_message):
        tg.tractogram(
            field,
            seeds,
            domain,
            algorithm,
            save_at=1.0,
            maximum_streamline_length=0.5,
        )


def test_tractogram_respects_save_interval_and_step_limit():
    """Save points at intervals while using the shared integration-step cap."""
    domain = tg.domain.Image(
        Nifti1Image(np.ones((20, 1, 1), dtype=np.uint8), np.eye(4))
    )
    field_data = np.zeros((20, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, np.eye(4)))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15),
        step_size=0.25,
        gamma=0.0,
    )
    seeds = np.array([[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    result = tractogram(
        field,
        seeds,
        domain,
        algorithm,
        save_at=0.5,
        maximum_streamline_length=3.0,
    )

    streamline = np.asarray(result.streamlines[0])
    assert len(streamline) == 7
    np.testing.assert_allclose(
        streamline[:, 0], np.arange(7, dtype=np.float32) * 0.5, atol=1e-6
    )
    np.testing.assert_allclose(streamline[:, 1:], 0.0, atol=1e-6)


def test_tractogram_saves_decimal_interval_at_step_limit():
    """Float32 step rounding must not drop a save at the maximum length."""
    domain = tg.domain.Image(Nifti1Image(np.ones((3, 1, 1), dtype=np.uint8), np.eye(4)))
    field_data = np.zeros((3, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, np.eye(4)))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15),
        step_size=0.01,
        gamma=0.0,
    )
    seeds = np.array([[0, 0, 0, 1, 1, 0, 0, 0]], dtype=np.float32)

    result = tg.tractogram(
        field,
        seeds,
        domain,
        algorithm,
        save_at=1.0,
        maximum_streamline_length=1.0,
        minimum_streamline_length=1.0,
    )

    assert len(result.streamlines) == 1
    streamline = np.asarray(result.streamlines[0])
    assert len(streamline) == 2
    assert streamline[-1, 0] <= 1.0
    assert np.isclose(streamline[-1, 0], 1.0, atol=1e-6)


def test_tractogram_minimum_length_uses_propagated_distance():
    """Retain a short propagated track even when it has no saved interval."""
    affine = np.diag([0.1, 0.1, 0.1, 1.0])
    domain = tg.domain.Image(
        Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), affine)
    )
    field_data = np.zeros((1, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, affine))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15),
        step_size=0.25,
        gamma=0.0,
    )
    seeds = np.array([[0, 0, 0, 1, 1, 0, 0, 0]], dtype=np.float32)

    result = tg.tracking.tractogram(
        field,
        seeds,
        domain,
        algorithm,
        save_at=1.0,
        maximum_streamline_length=1.0,
        minimum_streamline_length=0.1,
    )

    assert len(result.streamlines) == 1
    assert len(result.streamlines[0]) == 1

    rejected = tg.tracking.tractogram(
        field,
        seeds,
        domain,
        algorithm,
        save_at=1.0,
        maximum_streamline_length=1.0,
        minimum_streamline_length=0.3,
    )
    assert len(rejected.streamlines) == 0


def test_tractogram_accepts_diffusion_algorithm():
    """Run the stochastic algorithm through the shared tracking kernel."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    field_data = np.zeros((1, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, np.eye(4)))
    algorithm = tg.algorithm.Diffusion(
        tg.local.RealSymmetricSphericalHarmonics(15),
        step_size=1.0,
        gamma=0.0,
        noise_variance=0.0,
        rng=1234,
    )
    seeds = np.array([[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    result = tractogram(field, seeds, domain, algorithm)

    assert len(result.streamlines) == 1
    np.testing.assert_allclose(
        np.asarray(result.streamlines[0]),
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        atol=1e-6,
    )


def test_tod_accumulates_boundary_seeded_track_orientations():
    """TOD returns normalized SH coefficients on the requested image grid."""
    description = Nifti1Image(np.zeros((1, 1, 1), dtype=np.float32), np.eye(4))
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    field_data = np.zeros((1, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, np.eye(4)))
    algorithm = tg.algorithm.Diffusion(
        tg.local.RealSymmetricSphericalHarmonics(15),
        step_size=0.1,
        gamma=0.0,
        noise_variance=0.0,
        rng=1234,
    )

    result = tg.tracking.tod(
        field,
        n_seeds=16,
        domain=domain,
        algorithm=algorithm,
        image=description,
        maximum_streamline_length=0.3,
        rng=1234,
    )

    assert result.shape == (1, 1, 1, 45)
    assert result.get_data_dtype() == np.dtype(np.float32)
    assert np.isfinite(result.get_fdata()).all()
    np.testing.assert_allclose(
        result.get_fdata()[0, 0, 0, 0], 1.0 / np.sqrt(4.0 * np.pi), atol=1e-6
    )

    raw_result = tg.tracking.tod(
        field,
        n_seeds=16,
        domain=domain,
        algorithm=algorithm,
        image=description,
        maximum_streamline_length=0.3,
        rng=1234,
        normalize=False,
    )

    assert raw_result.shape == result.shape
    assert raw_result.get_data_dtype() == result.get_data_dtype()
    np.testing.assert_array_equal(raw_result.affine, result.affine)
    raw_coefficients = raw_result.get_fdata()[..., 0]
    populated = raw_coefficients != 0
    assert np.any(populated)
    assert np.all(raw_coefficients[populated] > 1.0 / np.sqrt(4.0 * np.pi))


def test_tod_zero_seeds_returns_empty_image_without_opencl():
    """Zero seeds produce a correctly shaped all-zero TOD image."""
    description = Nifti1Image(np.zeros((2, 1, 1), dtype=np.float32), np.eye(4))
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    field = tg.field.Image(
        Nifti1Image(np.ones((1, 1, 1, 1), dtype=np.float32), np.eye(4))
    )
    algorithm = tg.algorithm.Transport(tg.local.RealSymmetricSphericalHarmonics(1))

    for normalize in (True, False):
        result = tg.tracking.tod(
            field,
            n_seeds=0,
            domain=domain,
            algorithm=algorithm,
            image=description,
            normalize=normalize,
        )

        assert result.shape == (2, 1, 1, 45)
        np.testing.assert_array_equal(result.get_fdata(), 0.0)


def test_tod_asymmetric_shape_normalization_and_empty_paths():
    """Asymmetric output has 81 coefficients in populated and empty cases."""
    description = Nifti1Image(np.zeros((1, 1, 1), dtype=np.float32), np.eye(4))
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    field_data = np.zeros((1, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, np.eye(4)))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15), step_size=0.1, gamma=0.0
    )

    normalized = tg.tracking.tod(
        field,
        n_seeds=16,
        domain=domain,
        algorithm=algorithm,
        image=description,
        maximum_streamline_length=0.3,
        rng=1234,
        symmetric=False,
    )
    assert normalized.shape == (1, 1, 1, 81)
    assert normalized.get_data_dtype() == np.dtype(np.float32)
    np.testing.assert_allclose(
        normalized.get_fdata()[0, 0, 0, 0], 1.0 / np.sqrt(4.0 * np.pi), atol=1e-6
    )

    raw = tg.tracking.tod(
        field,
        n_seeds=16,
        domain=domain,
        algorithm=algorithm,
        image=description,
        maximum_streamline_length=0.3,
        rng=1234,
        normalize=False,
        symmetric=False,
    )
    assert raw.shape == normalized.shape
    assert np.any(raw.get_fdata()[..., 1:] != 0.0)

    for n_seeds, maximum_length in ((0, 0.3), (2, 0.0)):
        empty = tg.tracking.tod(
            field,
            n_seeds=n_seeds,
            domain=domain,
            algorithm=algorithm,
            image=description,
            maximum_streamline_length=maximum_length,
            symmetric=False,
        )
        assert empty.shape == (1, 1, 1, 81)
        np.testing.assert_array_equal(empty.get_fdata(), 0.0)


def test_tod_minimum_length_filters_tracks_by_propagated_distance():
    """Tracks shorter than the minimum contribute no TOD coefficients."""
    affine = np.diag([0.1, 0.1, 0.1, 1.0])
    description = Nifti1Image(np.zeros((1, 1, 1), dtype=np.float32), affine)
    domain = tg.domain.Image(
        Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), affine)
    )
    field_data = np.zeros((1, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, affine))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15),
        step_size=0.25,
        gamma=0.0,
    )

    result = tg.tracking.tod(
        field,
        n_seeds=8,
        domain=domain,
        algorithm=algorithm,
        image=description,
        maximum_streamline_length=2.0,
        minimum_streamline_length=2.0,
        rng=1234,
        normalize=False,
    )

    np.testing.assert_array_equal(result.get_fdata(), 0.0)


def test_connectome_returns_piecewise_linear_boundary_matrix():
    """The kernel deposits barycentric endpoint weights into a directed CSR."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    field_data = np.zeros((1, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, np.eye(4)))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15),
        step_size=0.1,
        gamma=0.0,
    )

    matrix = tg.tracking.connectome(
        field,
        n_seeds=16,
        domain=domain,
        algorithm=algorithm,
        maximum_streamline_length=2.0,
    )

    assert isinstance(matrix, csr_matrix)
    assert matrix.shape == (len(domain.boundary.vertices),) * 2
    assert matrix.nnz > 0
    assert matrix.dtype == np.float32
    assert 0.0 < matrix.sum() <= 16.0 + 1e-5


def test_tod_and_connectome_respect_boundary_density():
    """Shared automatic starts use density without reweighting connectome deposits."""
    mask = np.zeros((5, 1, 1), dtype=np.uint8)
    mask[0, 0, 0] = 1
    mask[4, 0, 0] = 1
    domain = tg.domain.Image(Nifti1Image(mask, np.eye(4)))
    first_component = domain.boundary.vertices[:, 0] < 2.0
    density = np.zeros(len(domain.boundary.vertices), dtype=np.float32)
    density[first_component] = 1.0
    domain.boundary.density = density

    field_data = np.zeros((5, 1, 1, 15), dtype=np.float32)
    field_data[..., 0] = 1.0
    field = tg.field.Image(Nifti1Image(field_data, np.eye(4)))
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(15), step_size=0.1, gamma=0.0
    )

    tod_image = tg.tracking.tod(
        field,
        n_seeds=64,
        domain=domain,
        algorithm=algorithm,
        image=Nifti1Image(np.zeros((5, 1, 1), dtype=np.float32), np.eye(4)),
        maximum_streamline_length=0.3,
        rng=90210,
    )
    tod_values = tod_image.get_fdata()
    assert np.any(tod_values[0] != 0.0)
    assert np.all(tod_values[4] == 0.0)

    matrix = tg.tracking.connectome(
        field,
        n_seeds=64,
        domain=domain,
        algorithm=algorithm,
        maximum_streamline_length=2.0,
        rng=90210,
    )
    row_mass = np.asarray(matrix.sum(axis=1)).reshape(-1)
    assert np.any(row_mass[first_component] > 0.0)
    assert np.all(row_mass[~first_component] == 0.0)
    assert 0.0 < matrix.sum() <= 64.0 + 1e-5


def test_connectome_zero_seeds_returns_empty_csr_without_opencl():
    """An empty seed request returns an empty sparse matrix immediately."""
    domain = tg.domain.Image(Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)))
    field = tg.field.Image(Nifti1Image(np.zeros((1, 1, 1, 15)), np.eye(4)))
    algorithm = tg.algorithm.Transport(tg.local.RealSymmetricSphericalHarmonics(15))

    matrix = tg.tracking.connectome(
        field, n_seeds=0, domain=domain, algorithm=algorithm
    )

    assert isinstance(matrix, csr_matrix)
    assert matrix.shape == (len(domain.boundary.vertices),) * 2
    assert matrix.nnz == 0


def test_connectome_cross_dataset_connects_expected_regions():
    """The cross connectome should link opposite ends of each fiber bundle."""
    fod_image, mask_image, segmentation = data.cross()
    algorithm = tg.algorithm.Transport(
        tg.local.RealSymmetricSphericalHarmonics(fod_image.shape[-1]),
        step_size=0.25,
        gamma=0.0,
    )

    matrix, labels = tg.connectome(
        fod_image,
        n_seeds=10000,
        domain=mask_image,
        algorithm=algorithm,
        segmentation=segmentation,
        distance_upper_bound=2.0,
        maximum_streamline_length=12.0,
    )

    np.testing.assert_array_equal(labels, [1, 2, 3, 4])
    undirected = (matrix + matrix.T).toarray()
    expected_partners = [1, 0, 3, 2]
    for region, partner in enumerate(expected_partners):
        competing_weights = np.delete(undirected[region], [region, partner])
        assert undirected[region, partner] > competing_weights.max()
