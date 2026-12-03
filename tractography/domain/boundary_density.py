"""Helpers for constructing vertex-wise boundary sampling densities."""

import numpy as np
from trimesh import Trimesh


def from_roi(
    boundary: Trimesh,
    roi: np.ndarray,
    *,
    falloff: float = 0.0,
) -> np.ndarray:
    """Return vertex weights for an axis-aligned world-space region of interest.

    The region is specified by its minimum and maximum corners. Vertices
    inside the box receive weight one. With a positive ``falloff``, vertices
    outside the box receive weights that decrease linearly with Euclidean
    distance to the box, reaching zero at the falloff distance. The returned
    coefficients define a piecewise-linear field on boundary triangles, so
    triangles are not clipped at the box boundary.

    Args:
        boundary: Boundary mesh whose vertex ordering defines the output.
        roi: Finite ``(2, 3)`` array containing the lower and upper world-space
            corners of the axis-aligned box.
        falloff: Non-negative distance in world-space units over which weights
            taper outside the box. A value of zero gives binary vertex weights.

    Returns:
        A float32 array with one non-negative coefficient per boundary vertex.

    Raises:
        TypeError: If ``boundary`` is not a Trimesh or inputs are not numeric.
        ValueError: If the ROI bounds or falloff are invalid.
    """
    if not isinstance(boundary, Trimesh):
        raise TypeError("boundary must be a Trimesh instance.")
    bounds = np.asarray(roi)
    if bounds.dtype.kind not in "fiu":
        raise TypeError("roi must contain real numeric values.")
    if bounds.shape != (2, 3):
        raise ValueError("roi must have shape (2, 3).")
    bounds = np.asarray(bounds, dtype=np.float64)
    if not np.all(np.isfinite(bounds)):
        raise ValueError("roi must contain only finite coordinates.")
    if np.any(bounds[0] > bounds[1]):
        raise ValueError("roi lower bounds must not exceed upper bounds.")
    if not np.isfinite(falloff) or falloff < 0:
        raise ValueError("falloff must be finite and non-negative.")

    vertices = np.asarray(boundary.vertices, dtype=np.float64)
    inside = np.all((vertices >= bounds[0]) & (vertices <= bounds[1]), axis=1)
    if falloff == 0:
        return inside.astype(np.float32)

    closest = np.clip(vertices, bounds[0], bounds[1])
    distance = np.linalg.norm(vertices - closest, axis=1)
    weights = np.maximum(0.0, 1.0 - distance / falloff)
    weights[inside] = 1.0
    return np.asarray(weights, dtype=np.float32)


def from_labels(
    boundary: Trimesh, labels: int | np.ndarray | list[int] | tuple[int, ...]
) -> np.ndarray:
    """Return vertex weights for faces carrying any of the selected labels.

    A vertex receives weight one when it belongs to at least one selected
    face. Because the boundary sampler interpolates density between vertices,
    adjacent faces that share those vertices can also receive some sampling
    mass.

    Args:
        boundary: Boundary mesh with one integer label per face.
        labels: One label or a non-empty sequence of integer labels to weight.

    Returns:
        A float32 array with one coefficient per boundary vertex.

    Raises:
        TypeError: If the boundary or labels have unsupported data types.
        ValueError: If labels are missing, malformed, or match no faces.
    """
    if not isinstance(boundary, Trimesh):
        raise TypeError("boundary must be a Trimesh instance.")
    face_labels = getattr(boundary, "labels", None)
    if face_labels is None:
        raise ValueError("boundary has no face labels.")
    face_labels = np.asarray(face_labels)

    selected = np.asarray(labels)
    if selected.ndim == 0:
        selected = selected.reshape(1)
    if selected.ndim != 1 or selected.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional sequence.")
    if selected.dtype.kind not in "iu":
        raise TypeError("labels must contain integer values.")
    if selected.dtype.kind == "u" and np.any(selected > np.iinfo(np.int64).max):
        raise ValueError("labels must fit in signed 64-bit integers.")

    matching_faces = np.isin(face_labels, selected)
    if not np.any(matching_faces):
        raise ValueError("No boundary faces match the requested labels.")
    weights = np.zeros(len(boundary.vertices), dtype=np.float32)
    weights[np.unique(boundary.faces[matching_faces])] = 1.0
    return weights
