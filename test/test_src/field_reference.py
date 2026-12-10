"""CPU reference implementation for image-field tests."""

import numpy as np
import pyopencl.cltypes as clt
from nibabel.affines import apply_affine


def evaluate_image(field, points):
    """Evaluate an image field at world-space points using NumPy."""
    voxel = np.floor(apply_affine(field.inverse_affine, points) + 0.5).astype(int)
    x, y, z = voxel[:, :3].T
    width, height, depth, n_parameters = field.values.shape
    in_bounds = (
        (0 <= x) & (x < width) & (0 <= y) & (y < height) & (0 <= z) & (z < depth)
    )

    result = np.zeros((points.shape[0], n_parameters), dtype=clt.float)
    result[in_bounds, :] = field.values[*voxel[in_bounds].T]
    return result
