"""Persistence and visualization export for tracking domains."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import meshio
import numpy as np

from .boundary import BoundaryMesh

if TYPE_CHECKING:
    from .core import BaseDomain


_FORMAT_NAME = "tractography-domain"
_SCHEMA_VERSION = 1


def save(domain: BaseDomain, path: str | os.PathLike[str]) -> None:
    """Save a resolved image or tetrahedral domain to one HDF5 file.

    The saved state includes the locator inputs and configured boundary mesh.
    OpenCL buffers and acceleration structures are rebuilt when loading.

    Args:
        domain: Built-in image or tetrahedral domain to save.
        path: Destination HDF5 path. Existing files are replaced atomically.

    Raises:
        TypeError: If ``domain`` is not a supported built-in domain.
        ValueError: If its canonical arrays are invalid.
        OSError: If the destination cannot be written.
    """
    from .core import Image, Tetrahedral

    if type(domain) is Image:
        domain_type = "image"
    elif type(domain) is Tetrahedral:
        domain_type = "tetrahedral"
    else:
        raise TypeError("Only built-in Image and Tetrahedral domains can be saved.")

    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        with h5py.File(temporary_path, "w") as file:
            file.attrs["format"] = _FORMAT_NAME
            file.attrs["schema_version"] = _SCHEMA_VERSION
            file.attrs["domain_type"] = domain_type
            file.attrs["coordinate_units"] = "mm"

            if domain_type == "image":
                image = domain
                _write_dataset(
                    file, "image/mask", np.asarray(image.values, dtype=np.uint8)
                )
                _write_dataset(file, "image/inverse_affine", image.inverse_affine)
            else:
                tetrahedral = domain
                group = file.create_group("tetrahedral")
                _write_dataset(group, "vertices", tetrahedral.vertices)
                _write_dataset(group, "tetrahedra", tetrahedral.tetrahedra)
                _write_dataset(
                    group, "source_cell_indices", tetrahedral.source_cell_indices
                )
                if tetrahedral.labels is not None:
                    _write_dataset(group, "labels", tetrahedral.labels)

            boundary = file.create_group("boundary")
            _write_dataset(boundary, "vertices", np.asarray(domain.boundary.vertices))
            _write_dataset(boundary, "faces", np.asarray(domain.boundary.faces))
            _write_dataset(boundary, "density", domain.boundary.density)
            if domain.boundary.labels is not None:
                _write_dataset(boundary, "labels", domain.boundary.labels)
            file.flush()

        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load(path: str | os.PathLike[str]) -> BaseDomain:
    """Load a resolved tracking domain from a versioned HDF5 file.

    Args:
        path: HDF5 file written by :func:`save`.

    Returns:
        A newly constructed image or tetrahedral domain with its saved boundary
        geometry, labels, and density restored.

    Raises:
        ValueError: If the file format, schema, datasets, or stored arrays are
            invalid or unsupported.
        OSError: If the file cannot be read.
    """
    from nibabel.nifti1 import Nifti1Image

    from .core import Image, Tetrahedral

    with h5py.File(path, "r") as file:
        if _text_attribute(file.attrs.get("format")) != _FORMAT_NAME:
            raise ValueError("File is not a tractography domain HDF5 file.")
        version = file.attrs.get("schema_version")
        if (
            not isinstance(version, (int, np.integer))
            or int(version) != _SCHEMA_VERSION
        ):
            raise ValueError(f"Unsupported domain schema version: {version!r}.")
        domain_type = _text_attribute(file.attrs.get("domain_type"))
        if _text_attribute(file.attrs.get("coordinate_units")) != "mm":
            raise ValueError("Domain coordinates must use millimeters (mm).")

        if domain_type == "image":
            mask = _read_dataset(file, "image/mask", ndim=3)
            if mask.dtype.kind not in "biu" or not np.all((mask == 0) | (mask == 1)):
                raise ValueError("Image mask must contain only binary values.")
            inverse_affine = _read_dataset(file, "image/inverse_affine", shape=(4, 4))
            inverse_affine = _validated_affine(inverse_affine)
            affine = np.linalg.inv(inverse_affine)
            domain = Image(Nifti1Image(mask.astype(np.uint8), affine))
            # Preserve the exact float32 world-to-voxel transform used by the
            # original domain instead of introducing another inversion roundoff.
            domain.inverse_affine = np.ascontiguousarray(
                inverse_affine, dtype=domain.inverse_affine.dtype
            )
        elif domain_type == "tetrahedral":
            vertices = _read_dataset(file, "tetrahedral/vertices", ndim=2)
            tetrahedra = _read_dataset(file, "tetrahedral/tetrahedra", ndim=2)
            source_cell_indices = _read_dataset(
                file, "tetrahedral/source_cell_indices", ndim=1
            )
            labels = (
                _read_dataset(file, "tetrahedral/labels", ndim=1)
                if "tetrahedral/labels" in file
                else None
            )
            if tetrahedra.dtype.kind not in "iu":
                raise ValueError("Tetrahedron indices must be integers.")
            if source_cell_indices.dtype.kind not in "iu":
                raise ValueError("Source cell indices must be integers.")
            if labels is not None and labels.dtype.kind not in "iu":
                raise ValueError("Tetrahedron labels must be integers.")
            if tetrahedra.dtype.kind == "u" and np.any(
                tetrahedra > np.iinfo(np.int64).max
            ):
                raise ValueError("Tetrahedron index exceeds the supported range.")
            if source_cell_indices.dtype.kind == "u" and np.any(
                source_cell_indices > np.iinfo(np.int64).max
            ):
                raise ValueError("Source cell index exceeds the supported range.")
            if (
                labels is not None
                and labels.dtype.kind == "u"
                and np.any(labels > np.iinfo(np.int64).max)
            ):
                raise ValueError("Tetrahedron label exceeds the supported range.")
            if vertices.shape[1:] != (3,) or tetrahedra.shape[1:] != (4,):
                raise ValueError("Tetrahedral vertices/cells have invalid shapes.")
            if len(source_cell_indices) != len(tetrahedra):
                raise ValueError("Source cell indices must align with tetrahedra.")
            if labels is not None and len(labels) != len(tetrahedra):
                raise ValueError("Tetrahedron labels must align with tetrahedra.")
            if np.any(source_cell_indices < 0):
                raise ValueError("Source cell indices must be non-negative.")
            domain = Tetrahedral(
                np.asarray(vertices, dtype=np.float64),
                np.asarray(tetrahedra, dtype=np.int64),
                labels=None if labels is None else np.asarray(labels, dtype=np.int64),
            )
            domain.source_cell_indices = np.asarray(source_cell_indices, dtype=np.int64)
        else:
            raise ValueError(f"Unsupported domain type: {domain_type!r}.")

        boundary_vertices = _read_dataset(file, "boundary/vertices", ndim=2)
        boundary_faces = _read_dataset(file, "boundary/faces", ndim=2)
        density = _read_dataset(file, "boundary/density", ndim=1)
        boundary_labels = (
            _read_dataset(file, "boundary/labels", ndim=1)
            if "boundary/labels" in file
            else None
        )
        if boundary_vertices.shape[1:] != (3,) or boundary_faces.shape[1:] != (3,):
            raise ValueError("Boundary vertices/faces have invalid shapes.")
        if boundary_faces.dtype.kind not in "iu":
            raise ValueError("Boundary face indices must be integers.")
        if boundary_labels is not None and boundary_labels.dtype.kind not in "iu":
            raise ValueError("Boundary labels must be integers.")
        if boundary_faces.dtype.kind == "u" and np.any(
            boundary_faces > np.iinfo(np.int64).max
        ):
            raise ValueError("Boundary face index exceeds the supported range.")
        if (
            boundary_labels is not None
            and boundary_labels.dtype.kind == "u"
            and np.any(boundary_labels > np.iinfo(np.int64).max)
        ):
            raise ValueError("Boundary label exceeds the supported range.")
        if np.any(boundary_faces < 0) or np.any(
            boundary_faces >= len(boundary_vertices)
        ):
            raise ValueError("Boundary face index is out of range.")
        if len(density) != len(boundary_vertices):
            raise ValueError("Boundary density must align with boundary vertices.")
        if boundary_labels is not None and len(boundary_labels) != len(boundary_faces):
            raise ValueError("Boundary labels must align with boundary faces.")

        domain.boundary = BoundaryMesh(
            vertices=np.asarray(boundary_vertices, dtype=np.float64),
            faces=np.asarray(boundary_faces, dtype=np.int64),
            density=np.asarray(density, dtype=np.float32),
            labels=(
                None
                if boundary_labels is None
                else np.asarray(boundary_labels, dtype=np.int64)
            ),
        )
        return domain


def export_boundary(domain: BaseDomain, path: str | os.PathLike[str]) -> Path:
    """Export only a domain boundary as a ParaView-readable VTU mesh.

    The complete locator state is not represented by this visualization export.

    Args:
        domain: Domain whose current boundary should be exported.
        path: Destination ``.vtu`` path.

    Returns:
        The output path.

    Raises:
        ValueError: If ``path`` does not have a ``.vtu`` suffix.
    """
    destination = Path(path).expanduser()
    if destination.suffix.lower() != ".vtu":
        raise ValueError("Boundary visualization export requires a .vtu path.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    cell_data = {}
    if domain.boundary.labels is not None:
        cell_data["label"] = [domain.boundary.labels]
    meshio.Mesh(
        points=np.asarray(domain.boundary.vertices, dtype=np.float64),
        cells=[("triangle", np.asarray(domain.boundary.faces, dtype=np.int64))],
        point_data={"density": domain.boundary.density},
        cell_data=cell_data,
    ).write(destination)
    return destination


def _write_dataset(group: h5py.Group, name: str, values: Any) -> None:
    array = np.asarray(values)
    options = {"compression": "gzip", "shuffle": True} if array.size >= 4096 else {}
    parent_name, separator, dataset_name = name.rpartition("/")
    parent = group.require_group(parent_name) if separator else group
    parent.create_dataset(dataset_name if separator else name, data=array, **options)


def _read_dataset(
    file: h5py.File,
    name: str,
    *,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    if name not in file or not isinstance(file[name], h5py.Dataset):
        raise ValueError(f"Required domain dataset {name!r} is missing.")
    values = np.asarray(file[name][...])
    if ndim is not None and values.ndim != ndim:
        raise ValueError(f"Dataset {name!r} must have {ndim} dimensions.")
    if shape is not None and values.shape != shape:
        raise ValueError(f"Dataset {name!r} must have shape {shape}.")
    if values.dtype.kind not in "biuf":
        raise ValueError(f"Dataset {name!r} must contain real numeric values.")
    if values.dtype.kind == "f" and not np.all(np.isfinite(values)):
        raise ValueError(f"Dataset {name!r} must contain only finite values.")
    return values


def _validated_affine(inverse_affine: np.ndarray) -> np.ndarray:
    affine = np.asarray(inverse_affine, dtype=np.float64)
    if not np.all(np.isfinite(affine)) or not np.allclose(
        affine[3], (0.0, 0.0, 0.0, 1.0)
    ):
        raise ValueError("Image inverse affine must be finite and homogeneous.")
    if abs(np.linalg.det(affine[:3, :3])) <= np.finfo(np.float64).eps:
        raise ValueError("Image inverse affine must be invertible.")
    return affine


def _text_attribute(value: Any) -> str | None:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value if isinstance(value, str) else None
