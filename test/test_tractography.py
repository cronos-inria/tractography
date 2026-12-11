from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest
from nibabel.freesurfer.mghformat import MGHImage
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

import test
import test.data
import tractography as tg
from test.test_algorithms import make_algorithm


class TestTOD:
    """Test the tg.tod function"""

    def test_tod_with_explicit_domain_and_algorithm(self):
        """Test the simplest use case"""

        fod, seed_mask, _ = test.data.cross()
        n_seeds = 32
        tracking_algorithm = make_algorithm(fod, tg.algorithm.Diffusion)
        tod = tg.tod(
            fod,
            n_seeds,
            seed_mask,
            tracking_algorithm,
            maximum_streamline_length=20.0,
        )
        tod_data = tod.get_fdata()
        assert tod.shape == fod.shape[:3] + (45,)
        assert np.isfinite(tod_data).all()
        populated = tod_data[..., 0] != 0
        assert np.any(populated)
        np.testing.assert_allclose(
            tod_data[..., 0][populated], 1.0 / np.sqrt(4.0 * np.pi)
        )

    def test_tod_from_image_field_uses_defaults(self):
        fod, _, _ = test.data.cross()
        result = tg.tod(
            tg.field.Image(fod),
            n_seeds=16,
            maximum_streamline_length=2.0,
            rng=19,
        )
        assert result.shape == fod.shape[:3] + (45,)
        repeated = tg.tod(
            tg.field.Image(fod),
            n_seeds=16,
            maximum_streamline_length=2.0,
            rng=19,
        )
        np.testing.assert_allclose(result.get_fdata(), repeated.get_fdata())

    def test_tod_accepts_spatialimage_domain_with_custom_field(self):
        class CustomField(tg.field.BaseField):
            def __init__(self):
                super().__init__(15)

            def get_source(self):
                return ""

            def get_args(self, runtime):
                return []

            def evaluate(self, points):
                return None

        spatial_domain = MGHImage(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4))
        result_image = nib.Nifti1Image(
            np.zeros((2, 2, 2, 45), dtype=np.float32), np.eye(4)
        )
        algorithm = tg.algorithm.Transport(tg.local.RealSymmetricSphericalHarmonics(15))

        with patch.object(tg.tracking, "tod", return_value=result_image) as run_tod:
            result = tg.tod(
                CustomField(),
                domain=spatial_domain,
                algorithm=algorithm,
                n_seeds=1,
                minimum_streamline_length=1.25,
                normalize=False,
            )

        assert result is result_image
        assert isinstance(run_tod.call_args.args[2], tg.domain.Image)
        np.testing.assert_array_equal(run_tod.call_args.args[2].values, 1)
        assert run_tod.call_args.kwargs["normalize"] is False
        assert run_tod.call_args.kwargs["symmetric"] is True
        assert run_tod.call_args.kwargs["minimum_streamline_length"] == 1.25

    def test_tod_rejects_minimum_length_above_maximum(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 45), dtype=np.float32), np.eye(4))
        with pytest.raises(ValueError, match="must not exceed maximum_streamline_length"):
            tg.tod(
                field,
                n_seeds=0,
                maximum_streamline_length=0.5,
                minimum_streamline_length=1.0,
            )

    def test_tod_accepts_spatialimage_field(self):
        field = MGHImage(np.ones((1, 1, 1, 6), dtype=np.float32), np.eye(4))
        domain = MGHImage(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4))
        result_image = nib.Nifti1Image(
            np.zeros((1, 1, 1, 45), dtype=np.float32), np.eye(4)
        )
        algorithm = tg.algorithm.Transport(tg.local.DiffusionTensorImaging())

        with patch.object(tg.tracking, "tod", return_value=result_image) as run_tod:
            result = tg.tod(field, domain=domain, algorithm=algorithm, n_seeds=1)

        assert result is result_image
        assert isinstance(run_tod.call_args.args[0], tg.field.Image)
        assert run_tod.call_args.args[4].shape == (1, 1, 1)

    def test_six_coefficient_field_defaults_to_dti(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 6), dtype=np.float32), np.eye(4))
        result_image = nib.Nifti1Image(
            np.zeros((1, 1, 1, 45), dtype=np.float32), np.eye(4)
        )

        with patch.object(tg.tracking, "tod", return_value=result_image) as run_tod:
            result = tg.tod(field, n_seeds=0)

        assert result is result_image
        assert isinstance(
            run_tod.call_args.args[3].local_model,
            tg.local.DiffusionTensorImaging,
        )

    def test_tod_asymmetric_empty_domain_has_81_coefficients(self):
        """The public empty-domain shortcut preserves the requested layout."""
        field_data = np.ones((2, 2, 2, 45), dtype=np.float32)
        field = nib.Nifti1Image(field_data, np.eye(4))
        empty_domain = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), np.eye(4))

        result = tg.tod(field, domain=empty_domain, n_seeds=10, symmetric=False)

        assert result.shape == (2, 2, 2, 81)
        np.testing.assert_array_equal(result.get_fdata(), 0.0)


class TestTractography:
    """Test the tg.tractogram function"""

    def test_six_coefficient_field_defaults_to_dti(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 6), dtype=np.float32), np.eye(4))

        result = tg.tractogram(field, seeds=0)

        assert isinstance(result, nib.streamlines.Tractogram)

    def test_explicit_sh_model_resolves_ambiguous_field(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 6), dtype=np.float32), np.eye(4))

        result = tg.tractogram(field, seeds=0, model="sh")

        assert isinstance(result, nib.streamlines.Tractogram)

    def test_explicit_algorithm_uses_its_local_model_for_other_sh_counts(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 15), dtype=np.float32), np.eye(4))
        algorithm = tg.algorithm.Transport(
            tg.local.RealSymmetricSphericalHarmonics(15)
        )

        result = tg.tractogram(field, seeds=0, algorithm=algorithm)

        assert isinstance(result, nib.streamlines.Tractogram)

    def test_model_cannot_be_combined_with_explicit_algorithm(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 15), dtype=np.float32), np.eye(4))
        algorithm = tg.algorithm.Transport(
            tg.local.RealSymmetricSphericalHarmonics(15)
        )

        with pytest.raises(ValueError, match="model cannot be combined"):
            tg.tractogram(field, seeds=0, algorithm=algorithm, model="sh")

    def test_low_level_tracker_rejects_invalid_seed_arrays(self):
        """Seed arrays require valid homogeneous values and nonzero directions."""
        domain = tg.domain.Image(nib.Nifti1Image(np.ones((1, 1, 1)), np.eye(4)))
        field = tg.field.Image(nib.Nifti1Image(np.ones((1, 1, 1, 1)), np.eye(4)))
        algorithm = tg.algorithm.Transport(tg.local.RealSymmetricSphericalHarmonics(1))
        bad_homogeneous = np.zeros((1, 8), dtype=np.float32)
        with pytest.raises(ValueError, match="homogeneous values"):
            tg.tracking.tractogram(field, bad_homogeneous, domain, algorithm)

        zero_direction = np.array([[0, 0, 0, 1, 0, 0, 0, 0]], dtype=np.float32)
        with pytest.raises(ValueError, match="non-zero"):
            tg.tracking.tractogram(field, zero_direction, domain, algorithm)

    def test_image_default_algorithm_and_boundary_seeds(self):
        fod, _, _ = test.data.cross()
        result = tg.tractogram(
            fod,
            8,
            maximum_streamline_length=2.0,
            rng=123,
        )
        assert len(result) == 8

        repeated = tg.tractogram(
            fod,
            8,
            maximum_streamline_length=2.0,
            rng=np.random.default_rng(123),
        )
        for first, second in zip(result.streamlines, repeated.streamlines):
            np.testing.assert_array_equal(first, second)

    def test_field_and_explicit_domain(self):
        fod, seed_mask, _ = test.data.cross()
        result = tg.tractogram(
            tg.field.Image(fod),
            8,
            tg.domain.Image(seed_mask),
            maximum_streamline_length=2.0,
        )
        assert len(result) == 8

    def test_tractogram_accepts_spatialimage_domain(self):
        field = MGHImage(np.ones((1, 1, 1, 45), dtype=np.float32), np.eye(4))
        spatial_domain = MGHImage(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4))
        seeds = np.array([[0, 0, 0, 1, 1, 0, 0, 0]], dtype=np.float32)
        algorithm = tg.algorithm.Transport(tg.local.RealSymmetricSphericalHarmonics(45))

        empty_tractogram = nib.streamlines.Tractogram([])
        with patch.object(
            tg.tracking, "tractogram", return_value=empty_tractogram
        ) as run_tracking:
            tg.tractogram(
                field,
                seeds,
                spatial_domain,
                algorithm,
                minimum_streamline_length=0.25,
            )

        assert isinstance(run_tracking.call_args.args[2], tg.domain.Image)
        np.testing.assert_array_equal(run_tracking.call_args.args[2].values, 1)
        assert run_tracking.call_args.kwargs["minimum_streamline_length"] == 0.25

    def test_public_tractogram_rejects_six_column_seed_arrays(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 45), dtype=np.float32), np.eye(4))
        seeds = np.array([[0, 0, 0, 0, 3, 4]], dtype=np.float32)
        algorithm = tg.algorithm.Transport(tg.local.RealSymmetricSphericalHarmonics(45))

        with pytest.raises(ValueError, match=r"\(n_seeds, 8\)"):
            tg.tractogram(field, seeds, algorithm=algorithm)

    def test_simple(self):
        """Test the simplest use case"""

        fod, _, _ = test.data.cross()
        n_seeds = 100  # The number of seeds can be smaller than the batch size.
        tracking_algorithm = make_algorithm(fod, tg.algorithm.Transport)
        streamlines = tg.tractogram(
            fod,
            n_seeds,
            None,
            tracking_algorithm,
            save_at=0.25,
            maximum_streamline_length=300.0,
            minimum_streamline_length=10.0,
            batch_size=50000,
        )
        assert len(streamlines) <= n_seeds


class TestConnectome:
    """Test the tg.connectome function"""

    def test_without_segmentation_preserves_directionality(self):
        fod, _, _ = test.data.cross()
        n_vertices = len(
            tg.domain.Image(
                nib.Nifti1Image(
                    np.any(np.asanyarray(fod.dataobj) != 0, axis=-1).astype(np.uint8),
                    fod.affine,
                )
            ).boundary.vertices
        )
        directed = csr_matrix(([1.0], ([0], [1])), shape=(n_vertices, n_vertices))

        with patch.object(tg.tracking, "connectome", return_value=directed):
            matrix, labels = tg.connectome(fod, n_seeds=1)

        assert matrix is directed
        assert isinstance(matrix, csr_matrix)
        assert matrix[0, 1] == 1.0
        assert matrix[1, 0] == 0.0
        np.testing.assert_array_equal(labels, np.arange(n_vertices))

    def test_connectome_accepts_spatialimage_domain(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 6), dtype=np.float32), np.eye(4))
        spatial_domain = MGHImage(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4))
        algorithm = tg.algorithm.Transport(tg.local.DiffusionTensorImaging())

        def fake_connectome(_field, _n_seeds, domain, _algorithm, **_kwargs):
            n_vertices = len(domain.boundary.vertices)
            return csr_matrix((n_vertices, n_vertices), dtype=np.float32)

        with patch.object(
            tg.tracking, "connectome", side_effect=fake_connectome
        ) as run_connectome:
            tg.connectome(field, n_seeds=1, domain=spatial_domain, algorithm=algorithm)

        assert isinstance(run_connectome.call_args.args[2], tg.domain.Image)

    def test_six_coefficient_field_defaults_to_dti(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 6), dtype=np.float32), np.eye(4))

        with patch.object(tg.tracking, "connectome", return_value=csr_matrix((0, 0))) as run:
            tg.connectome(field, n_seeds=0)

        assert isinstance(run.call_args.args[3].local_model, tg.local.DiffusionTensorImaging)

    def test_segmentation_aggregation_preserves_directionality(self):
        fod = MGHImage(np.ones((2, 1, 1, 6), dtype=np.float32), np.eye(4))
        segmentation_data = np.array([[[1]], [[2]]], dtype=np.int16)
        segmentation = MGHImage(segmentation_data, np.eye(4))
        domain = tg.domain.Image(
            nib.Nifti1Image(np.ones((2, 1, 1), dtype=np.uint8), np.eye(4))
        )
        voxel_indices = np.argwhere(segmentation_data > 0)
        voxel_centers = nib.affines.apply_affine(segmentation.affine, voxel_indices)
        nearest = cKDTree(voxel_centers).query(domain.boundary.vertices)[1]
        vertex_labels = segmentation_data[tuple(voxel_indices[nearest].T)]
        first = np.flatnonzero(vertex_labels == 1)[0]
        second = np.flatnonzero(vertex_labels == 2)[0]
        directed = csr_matrix(
            ([1.0], ([first], [second])),
            shape=(len(vertex_labels), len(vertex_labels)),
        )

        with patch.object(tg.tracking, "connectome", return_value=directed):
            matrix, labels = tg.connectome(
                fod, n_seeds=1, segmentation=segmentation, model="dti"
            )

        assert isinstance(matrix, csr_matrix)
        np.testing.assert_array_equal(labels, [1, 2])
        assert matrix[0, 1] == 1.0
        assert matrix[1, 0] == 0.0

    def test_empty_segmentation_returns_empty_csr(self):
        field = nib.Nifti1Image(np.ones((1, 1, 1, 6), dtype=np.float32), np.eye(4))
        segmentation = nib.Nifti1Image(np.zeros((1, 1, 1), dtype=np.int16), np.eye(4))

        matrix, labels = tg.connectome(field, segmentation=segmentation, model="dti")

        assert isinstance(matrix, csr_matrix)
        assert matrix.shape == (0, 0)
        assert matrix.nnz == 0
        assert labels.size == 0

    def test_empty_field_with_segmentation_returns_labeled_csr(self):
        field = nib.Nifti1Image(np.zeros((1, 1, 1, 6), dtype=np.float32), np.eye(4))
        segmentation = nib.Nifti1Image(np.array([[[4]]], dtype=np.int16), np.eye(4))

        matrix, labels = tg.connectome(
            field, segmentation=segmentation, model="dti"
        )

        assert isinstance(matrix, csr_matrix)
        assert matrix.shape == (1, 1)
        assert matrix.nnz == 0
        np.testing.assert_array_equal(labels, [4])

    def test_without_segmentation_returns_boundary_connectome(self):
        fod, _, _ = test.data.cross()
        matrix, labels = tg.connectome(
            fod,
            n_seeds=32,
            maximum_streamline_length=2.0,
        )

        assert isinstance(matrix, csr_matrix)
        assert matrix.shape == (len(labels), len(labels))
        np.testing.assert_array_equal(labels, np.arange(len(labels)))

    def test_boundary_rng_reproduces_connectome_with_stateless_algorithm(self):
        fod, _, _ = test.data.cross()
        options = dict(
            n_seeds=32,
            maximum_streamline_length=2.0,
            rng=17,
        )
        first, _ = tg.connectome(fod, **options)
        repeated, _ = tg.connectome(fod, **options)

        np.testing.assert_array_equal(first.toarray(), repeated.toarray())

    def test_cross_deterministic(self):
        """Test that the connectivity matrix from the deterministic algorithm has the expected shape and labels"""

        fod, wm, segmentation = test.data.cross()
        fod = test.data.mask_fod(fod, wm)
        n_seeds = 10000
        tracking_algorithm = make_algorithm(fod, tg.algorithm.Deterministic)
        matrix, labels = tg.connectome(
            fod,
            n_seeds=n_seeds,
            algorithm=tracking_algorithm,
            segmentation=segmentation,
            maximum_streamline_length=300.0,
            minimum_streamline_length=5.0,
        )

        # The crossing dataset has labels 1, 2, 3, 4.
        np.testing.assert_array_equal(labels, [1, 2, 3, 4])

        # The matrix should be square with one row/column per label.
        assert matrix.shape == (4, 4)

        # The diagonal should be zero or very small (streamlines connecting a
        # region to itself are uncommon in a crossing geometry).
        assert np.all(matrix.diagonal() < 0.1 * matrix.sum())

        # The total number of connections should be positive, meaning some
        # streamlines did reach labeled regions.
        assert matrix.sum() > 0

        # Region 1 should be connected mostly to 2. Region 3 should be connected mostly to 4.
        assert np.argmax(matrix.getrow(0).toarray()) == 1
        assert np.argmax(matrix.getrow(2).toarray()) == 3

    def test_cross_probabilistic(self):
        """Test that the connectivity matrix from the probabilistic algorithm has the expected shape and labels"""

        fod, wm, segmentation = test.data.cross()
        fod = test.data.mask_fod(fod, wm)
        n_seeds = 10000
        tracking_algorithm = make_algorithm(fod, tg.algorithm.Probabilistic)
        matrix, labels = tg.connectome(
            fod,
            n_seeds=n_seeds,
            algorithm=tracking_algorithm,
            segmentation=segmentation,
            maximum_streamline_length=300.0,
            minimum_streamline_length=5.0,
        )

        # The crossing dataset has labels 1, 2, 3, 4.
        np.testing.assert_array_equal(labels, [1, 2, 3, 4])

        # The matrix should be square with one row/column per label.
        assert matrix.shape == (4, 4)

        # The diagonal should be zero or very small (streamlines connecting a
        # region to itself are uncommon in a crossing geometry).
        assert np.all(matrix.diagonal() < 0.1 * matrix.sum())

        # The total number of connections should be positive, meaning some
        # streamlines did reach labeled regions.
        assert matrix.sum() > 0

        # Region 1 should be connected mostly to 2. Region 3 should be connected mostly to 4.
        assert np.argmax(matrix.getrow(0).toarray()) == 1
        assert np.argmax(matrix.getrow(2).toarray()) == 3

    def test_cross_diffusion(self):
        """Test that the connectivity matrix from the diffusion algorithm has the expected shape and labels"""

        fod, wm, segmentation = test.data.cross()
        fod = test.data.mask_fod(fod, wm)
        n_seeds = 10000
        tracking_algorithm = make_algorithm(
            fod, tg.algorithm.Diffusion, noise_variance=0.01
        )
        matrix, labels = tg.connectome(
            fod,
            n_seeds=n_seeds,
            algorithm=tracking_algorithm,
            segmentation=segmentation,
            maximum_streamline_length=300.0,
            minimum_streamline_length=5.0,
        )

        np.testing.assert_array_equal(labels, [1, 2, 3, 4])
        assert matrix.shape == (4, 4)
        assert np.all(matrix.diagonal() < 0.1 * matrix.sum())
        assert matrix.sum() > 0
        assert np.argmax(matrix.getrow(0).toarray()) == 1
        assert np.argmax(matrix.getrow(2).toarray()) == 3

    def test_cross_transport(self):
        """Test that the connectivity matrix from the transport algorithm has the expected shape and labels"""

        fod, wm, segmentation = test.data.cross()
        fod = test.data.mask_fod(fod, wm)
        n_seeds = 10000
        tracking_algorithm = make_algorithm(fod, tg.algorithm.Transport)
        matrix, labels = tg.connectome(
            fod,
            n_seeds=n_seeds,
            algorithm=tracking_algorithm,
            segmentation=segmentation,
            maximum_streamline_length=300.0,
            minimum_streamline_length=5.0,
        )

        np.testing.assert_array_equal(labels, [1, 2, 3, 4])
        assert matrix.shape == (4, 4)
        assert np.all(matrix.diagonal() < 0.1 * matrix.sum())
        assert matrix.sum() > 0
        assert np.argmax(matrix.getrow(0).toarray()) == 1
        assert np.argmax(matrix.getrow(2).toarray()) == 3
