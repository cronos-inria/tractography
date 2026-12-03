"""Small synthetic fixtures used by the test suite."""

import nibabel as nib
import numpy as np

import tractography as tg


# Some commons tensor shapes.
_BALL = [
    [5.0, 0, 0],
    [0, 5.0, 0],
    [0, 0, 5.0],
]
_X_TENSOR = [
    [5.0, 0, 0],
    [0, 1.0, 0],
    [0, 0, 5.0],
]
_Y_TENSOR = [
    [1.0, 0, 0],
    [0, 5.0, 0],
    [0, 0, 5.0],
]


def uniform_isotropic(shape=(10, 10, 10), n_coefficients=45):
    """Generate an uniform isotropic fODF field"""
    bvectors = tg.utils.fibonacci_sphere(n_coefficients * 3)
    fod_values = _uniform_tensor_field(_BALL, shape, bvectors)
    return _fit_spherical_harmonics(fod_values, bvectors, n_coefficients)


def circle(shape=(10, 10, 1), n_coefficients=45, radius=2, width=1):
    """Generate a circle fibre orientation distributions"""
    bvectors = tg.utils.fibonacci_sphere(n_coefficients * 3)
    fod_values = np.zeros(shape + (len(bvectors),))
    center = np.array(shape, dtype=float) / 2 - 0.5

    for i, j, k in np.ndindex(*shape):
        x, y, z = np.r_[i, j, k] - center
        r = np.sqrt(x * x + y * y)
        if radius - width < r < radius + width:
            eigvec = np.array(
                [
                    [y / r, x / r, 0],
                    [-x / r, y / r, 0],
                    [0, 0, 1.0],
                ]
            )
            tensor = eigvec.dot(np.diag([1.0, 5.0, 5.0])).dot(eigvec.T)

            fod_values[i, j, k] = np.exp(
                -np.diag(np.dot(np.dot(bvectors, tensor), bvectors.T))
            )
    return _fit_spherical_harmonics(fod_values, bvectors, n_coefficients)


def cross(shape=(10, 10, 1), n_coefficients=45):
    """Generate a crossing fibre dataset"""

    bvectors = tg.utils.fibonacci_sphere(n_coefficients * 3)
    fod_values = _uniform_tensor_field(_BALL, shape, bvectors)

    x_offset = shape[0] // 3
    x_size = shape[0] - 2 * x_offset
    fod_values[x_offset:-x_offset] = _uniform_tensor_field(
        _X_TENSOR, (x_size, shape[1], shape[2]), bvectors
    )

    y_offset = shape[1] // 3
    y_size = shape[1] - 2 * y_offset
    fod_values[:, y_offset:-y_offset] += _uniform_tensor_field(
        _Y_TENSOR, (shape[0], y_size, shape[2]), bvectors
    )

    fod_data = _fit_spherical_harmonics(fod_values, bvectors, n_coefficients)
    fod = nib.Nifti1Image(fod_data, np.eye(4))

    # The segmentation mask is cross shaped.
    mask_data = np.zeros(shape, dtype=np.uint8)
    mask_data[x_offset:-x_offset] = 1
    mask_data[:, y_offset:-y_offset] = 1
    mask = nib.Nifti1Image(mask_data, np.eye(4))

    # Add ROIs at each end of the cross.
    segmentation_data = np.zeros(shape, dtype=np.uint8)
    segmentation_data[x_offset:-x_offset, 0] = 1
    segmentation_data[x_offset:-x_offset, -1] = 2
    segmentation_data[0, y_offset:-y_offset] = 3
    segmentation_data[-1, y_offset:-y_offset] = 4
    segmentation = nib.Nifti1Image(segmentation_data, np.eye(4))

    return fod, mask, segmentation


def mask_fod(fod, mask):
    """Apply an aligned binary mask to every coefficient of an FOD image."""
    fod_data = np.asanyarray(fod.dataobj, dtype=np.float32)
    mask_data = np.asanyarray(mask.dataobj, dtype=np.float32)
    data = fod_data * mask_data[..., np.newaxis]
    header = fod.header.copy()
    header.set_data_dtype(data.dtype)
    return nib.Nifti1Image(data, fod.affine, header=header)


def _uniform_tensor_field(tensor, shape, bvectors):
    """Generate a uniform tensor field (the tensor is the same in all voxels)"""
    field = np.zeros(shape + (len(bvectors),))
    field[..., :] = np.exp(-np.diag(np.dot(np.dot(bvectors, tensor), bvectors.T)))
    return field


def _fit_spherical_harmonics(fod_values, bvectors, n_coefficients):
    """Compute the spherical harmonics coefficients from fOD values"""
    azimuth, colatitude, _ = tg.utils.cart2sph(*bvectors.T)
    ishtmtx, _ = tg.utils.ishtmtx(azimuth, colatitude, n_coefficients)
    shtmtx = np.linalg.pinv(ishtmtx)
    fod = np.tensordot(fod_values, shtmtx, axes=(3, 1))
    return tg.utils.normalize_odf(fod)


