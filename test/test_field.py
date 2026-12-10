import numpy as np
from nibabel.nifti1 import Nifti1Image

import tractography as tg
from test.test_src.domain_reference import locate_image
from test.test_src.field_reference import evaluate_image
from tractography.opencl import OpenCLRuntime


def test_field_evaluate():
    """OpenCL and NumPy should agree on non-cubic image indexing."""
    data = np.arange(2 * 3 * 4 * 2, dtype=np.float32).reshape(2, 3, 4, 2)
    image = Nifti1Image(data, np.eye(4))
    field = tg.field.Image(image)
    assert image._fdata_cache is None
    assert field.values.dtype == np.float32
    points = np.array([[0, 0, 0], [1, 2, 3], [1, 0, 2]], dtype=np.float32)

    indices = points.astype(int)
    expected = data[indices[:, 0], indices[:, 1], indices[:, 2]]
    np.testing.assert_array_equal(evaluate_image(field, points), expected)
    np.testing.assert_array_equal(tg.field.evaluate(field, points), expected)


def test_image_domain_and_field_use_same_half_voxel_rounding():
    """Domain and field map half-voxel faces to the higher-index cell."""
    data = np.arange(4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4, 1)
    field = tg.field.Image(Nifti1Image(data, np.eye(4)))
    domain = tg.domain.Image(Nifti1Image(np.ones((4, 4, 4), dtype=np.uint8), np.eye(4)))
    points = np.array(
        [[0.5, 1.5, 2.5], [1.5, 0.5, 0.5], [-0.5, 2.5, 2.5]],
        dtype=np.float32,
    )
    indices = np.array([[1, 2, 3], [2, 1, 1], [0, 3, 3]])
    expected = data[indices[:, 0], indices[:, 1], indices[:, 2]]
    expected_domain_ids = indices[:, 0] * 16 + indices[:, 1] * 4 + indices[:, 2]

    np.testing.assert_array_equal(locate_image(domain, points), expected_domain_ids)
    np.testing.assert_array_equal(evaluate_image(field, points), expected)
    np.testing.assert_array_equal(
        tg.field.evaluate(field, points, OpenCLRuntime()), expected
    )


def test_field_evaluate_returns_zero_outside_image():
    """Coordinates rounding beyond any image edge should produce zeros."""
    data = np.ones((2, 3, 4, 2), dtype=np.float32)
    field = tg.field.Image(Nifti1Image(data, np.eye(4)))
    points = np.array([[-0.51, 0, 0], [0, 3, 0], [0, 0, 4]], dtype=np.float32)

    expected = np.zeros((3, 2), dtype=np.float32)
    np.testing.assert_array_equal(evaluate_image(field, points), expected)
    np.testing.assert_array_equal(
        tg.field.evaluate(field, points, OpenCLRuntime()), expected
    )


def test_field_evaluate_empty_points():
    """Empty input should return a correctly shaped result without OpenCL setup."""
    field = tg.field.Image(Nifti1Image(np.zeros((2, 3, 4, 2)), np.eye(4)))

    result = tg.field.evaluate(field, np.empty((0, 3)))

    assert result.shape == (0, 2)
    assert result.dtype == np.float32
