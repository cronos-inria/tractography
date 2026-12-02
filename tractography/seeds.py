"""Validate and serialize seed arrays for tractography."""

from pathlib import Path

import nibabel as nib
from nibabel.streamlines.tck import TckFile
from nibabel.streamlines.tractogram import Tractogram
import numpy as np
import numpy.typing as npt


def validate_seed_array(seeds: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """Validate and normalize seed positions and directions.

    Args:
        seeds: Array with canonical shape ``(n_seeds, 8)`` containing
            homogeneous positions ``(x, y, z, 1)`` and directions
            ``(dx, dy, dz, 0)``.

    Returns:
        A C-contiguous ``float32`` array with shape ``(n_seeds, 8)`` and unit
        direction vectors.

    Raises:
        ValueError: If the shape, values, homogeneous coordinates, or
            direction vectors are invalid.
    """
    result = np.asarray(seeds, dtype=np.float32)
    if result.ndim != 2 or result.shape[1] != 8:
        raise ValueError("seeds must have shape (n_seeds, 8).")
    if not np.all(np.isfinite(result)):
        raise ValueError("seeds must contain only finite values.")

    if not np.all(result[:, 3] == 1) or not np.all(result[:, 7] == 0):
        raise ValueError("seed position and orientation homogeneous values must be 1 and 0.")

    directions = result[:, 4:7]
    lengths = np.linalg.norm(directions.astype(np.float64), axis=1)
    if np.any(~np.isfinite(lengths)) or np.any(lengths == 0):
        raise ValueError("seed directions must have finite, non-zero lengths.")
    result = np.array(result, dtype=np.float32, order="C", copy=True)
    result[:, 4:7] = (directions.astype(np.float64) / lengths[:, None]).astype(
        np.float32
    )
    return result


def save(filename: str | Path, seeds: npt.ArrayLike) -> None:
    """Save seed positions and directions as a text file or TCK tractogram.

    Args:
        filename: Destination path ending in ``.txt`` or ``.tck``.
        seeds: Seed array with canonical shape ``(n_seeds, 8)``.

    Raises:
        ValueError: If the seed array is invalid or the file extension is
            unsupported.
    """
    path = Path(filename)
    validated = validate_seed_array(seeds)

    match path.suffix.lower():
        case ".txt":
            data = np.hstack((validated[:, :3], validated[:, 4:7]))
            np.savetxt(path, data)
        case ".tck":
            data = np.stack(
                (
                    validated[:, :3],
                    validated[:, :3] + validated[:, 4:7],
                ),
                axis=1,
            )
            tractogram = Tractogram(
                list(data), affine_to_rasmm=np.eye(4)
            )
            TckFile(tractogram).save(path)
        case _:
            raise ValueError(f"Unknown file type {path.suffix}")


def load(filename: str | Path) -> npt.NDArray[np.float32]:
    """Load a text or TCK seed file into the canonical eight-column format.

    Text files store six non-homogeneous position and direction columns; they
    are converted to the eight-column array layout on load.

    Args:
        filename: Source path ending in ``.txt`` or ``.tck``.

    Returns:
        A C-contiguous ``float32`` array with shape ``(n_seeds, 8)`` and unit
        directions.

    Raises:
        ValueError: If the file contents are invalid or the extension is
            unsupported.
    """
    path = Path(filename)

    match path.suffix.lower():
        case ".txt":
            data = np.loadtxt(path, dtype=np.float32, ndmin=2)
            if data.size == 0:
                return np.empty((0, 8), dtype=np.float32)
            if data.shape[1] != 6:
                raise ValueError("Text seed files must contain six columns.")
            seeds = np.zeros((len(data), 8), dtype=np.float32)
            seeds[:, :3] = data[:, :3]
            seeds[:, 3] = 1.0
            seeds[:, 4:7] = data[:, 3:6]
            return validate_seed_array(seeds)
        case ".tck":
            streamlines = nib.streamlines.load(path).streamlines
            locations = np.asarray(
                [streamline[0] for streamline in streamlines], dtype=np.float32
            ).reshape(-1, 3)
            orientations = np.asarray(
                [streamline[1] - streamline[0] for streamline in streamlines],
                dtype=np.float32,
            ).reshape(-1, 3)
            seeds = np.zeros((len(locations), 8), dtype=np.float32)
            seeds[:, :3] = locations
            seeds[:, 3] = 1.0
            seeds[:, 4:7] = orientations
            return validate_seed_array(seeds)
        case _:
            raise ValueError(f"Unknown file type {path.suffix}")
