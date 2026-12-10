"""CPU reference implementations for domain locator tests."""

import numpy as np
from nibabel.affines import apply_affine


def locate_image(domain, points, hints=None):
    """Return C-order voxel IDs using the CPU image-domain reference."""
    voxel = np.floor(apply_affine(domain.inverse_affine, points) + 0.5).astype(int)
    x, y, z = voxel[:, :3].T
    width, height, depth = domain.values.shape
    in_bounds = (
        (0 <= x) & (x < width) & (0 <= y) & (y < height) & (0 <= z) & (z < depth)
    )

    result = np.full(x.shape, -1, dtype=np.int32)
    occupied = np.zeros(x.shape, dtype=np.bool_)
    occupied[in_bounds] = domain.values[*voxel[in_bounds].T] != 0
    result[occupied] = (
        x[occupied] * (height * depth) + y[occupied] * depth + z[occupied]
    )
    return result


def locate_tetrahedral(domain, points, hints=None):
    """Return tetrahedron IDs using the CPU tetrahedral-domain reference."""
    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1:] != (3,):
        raise ValueError("points must have shape (n_points, 3).")
    if hints is None:
        hint_array = np.full(len(coordinates), -1, dtype=np.int64)
    else:
        hint_array = np.asarray(hints)
        if hint_array.shape != (len(coordinates),):
            raise ValueError("hints must have shape (n_points,).")
        if hint_array.dtype.kind not in "iu":
            raise TypeError("hints must contain integer IDs.")
        if hint_array.dtype.kind == "u":
            representable = hint_array <= np.iinfo(np.int64).max
            normalized = np.full(len(coordinates), -1, dtype=np.int64)
            normalized[representable] = hint_array[representable].astype(np.int64)
            hint_array = normalized
        else:
            hint_array = hint_array.astype(np.int64, copy=False)

    result = np.full(len(coordinates), -1, dtype=np.int32)
    finite = np.all(np.isfinite(coordinates), axis=1)
    for point_id in np.flatnonzero(finite):
        point = coordinates[point_id]
        hint = int(hint_array[point_id])
        if 0 <= hint < domain.n_tetrahedra and _contains_tetrahedron(
            domain, hint, point
        ):
            result[point_id] = hint
            continue
        if 0 <= hint < domain.n_tetrahedra:
            for candidate in domain.tetrahedron_neighbors[hint]:
                candidate_id = int(candidate)
                if candidate_id >= 0 and _contains_tetrahedron(
                    domain, candidate_id, point
                ):
                    result[point_id] = candidate_id
                    break
            if result[point_id] >= 0:
                continue
        for tetrahedron in range(domain.n_tetrahedra):
            if tetrahedron != hint and _contains_tetrahedron(
                domain, tetrahedron, point
            ):
                result[point_id] = tetrahedron
                break
    return result


def _contains_tetrahedron(domain, tetrahedron, point):
    minimum = domain._bounds_min[tetrahedron]
    maximum = domain._bounds_max[tetrahedron]
    tolerance = domain.tolerance
    if np.any(point < minimum - tolerance) or np.any(point > maximum + tolerance):
        return False
    coefficients = domain._barycentric_coefficients[tetrahedron]
    weights = coefficients[:, :3] @ point + coefficients[:, 3]
    limits = -tolerance * np.linalg.norm(coefficients[:, :3], axis=1)
    return bool(np.all(weights >= limits))


def contains(domain, points, *, locator, hints=None):
    """Return the CPU reference membership result for a supplied locator."""
    return locator(domain, points, hints) >= 0
