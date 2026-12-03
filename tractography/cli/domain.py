"""Create and save a configured tracking domain from an image or VTU mesh."""

import argparse
from pathlib import Path
from typing import Any

import meshio
import nibabel as nib
import numpy as np
from nibabel.spatialimages import SpatialImage

import tractography as tg

_DESCRIPTION = """
Create a tracking domain from a 3D NIfTI/MGZ image or a VTU tetrahedral mesh.
The complete domain is saved in the canonical HDF5 format.
"""
_HELP = "create and save a tracking domain"
_HDF5_SUFFIXES = {".h5", ".hdf5"}
_IMAGE_SUFFIXES = {".nii", ".mgz"}


def main(
    input_path: Path,
    output_path: Path,
    include_labels: list[int] | None = None,
    seed_boundary: list[int] | None = None,
    cell_labels: str | None = None,
    export_boundary: Path | None = None,
) -> None:
    """Construct, configure, and save a tracking domain.

    Args:
        input_path: NIfTI/MGZ image or VTU tetrahedral mesh.
        output_path: Destination ``.h5`` or ``.hdf5`` domain file.
        include_labels: Optional labels that define the included volume.
        seed_boundary: Optional face-side labels to weight for boundary seeding.
        cell_labels: Optional VTU cell-data array name for tetrahedron labels.
        export_boundary: Optional boundary-only ``.vtu`` visualization path.

    Raises:
        ValueError: If a path, source, label array, or density selection is invalid.
    """
    _validate_paths(input_path, output_path, cell_labels, export_boundary)
    suffix = input_path.suffix.lower()
    if suffix == ".vtu":
        domain = _load_vtu_domain(
            input_path, include_labels, seed_boundary, cell_labels
        )
    else:
        if seed_boundary is not None and include_labels is None:
            raise ValueError(
                "Image --seed-boundary requires --include-labels so boundary faces "
                "have meaningful outside-side labels."
            )
        image = nib.loadsave.load(input_path)
        if not isinstance(image, SpatialImage):
            raise TypeError("Input must be a NIfTI or MGZ spatial image.")
        if image.ndim != 3:
            raise ValueError("Input image must be three-dimensional.")
        domain = tg.domain.Image(image, include_labels=include_labels)

    if seed_boundary is not None:
        try:
            domain.boundary.density = tg.domain.boundary.density.from_labels(
                domain.boundary, seed_boundary
            )
        except ValueError as exc:
            raise ValueError(f"Cannot configure --seed-boundary: {exc}") from exc

    tg.domain.save(domain, output_path)
    if export_boundary is not None:
        tg.domain.export_boundary(domain, export_boundary)


def _validate_paths(
    input_path: Path,
    output_path: Path,
    cell_labels: str | None,
    export_boundary: Path | None,
) -> None:
    """Validate file suffixes and source-specific options before loading data."""
    output_suffix = output_path.suffix.lower()
    if output_suffix not in _HDF5_SUFFIXES:
        raise ValueError("Domain output path must use the .h5 or .hdf5 suffix.")
    input_suffix = input_path.suffix.lower()
    is_nifti_gz = input_path.name.lower().endswith(".nii.gz")
    if input_suffix not in _IMAGE_SUFFIXES | {".vtu"} and not is_nifti_gz:
        raise ValueError("Input must be a .nii, .nii.gz, .mgz, or .vtu file.")
    if cell_labels is not None and input_suffix != ".vtu":
        raise ValueError("--cell-labels is only valid for VTU inputs.")
    if export_boundary is not None and export_boundary.suffix.lower() != ".vtu":
        raise ValueError("--export-boundary requires a .vtu output path.")


def _load_vtu_domain(
    input_path: Path,
    include_labels: list[int] | None,
    seed_boundary: list[int] | None,
    cell_labels: str | None,
) -> tg.domain.Tetrahedral:
    """Load a VTU tetrahedral mesh and its optional cell-label array."""
    mesh = meshio.read(input_path)
    tetra_blocks = [
        (index, block.data)
        for index, block in enumerate(mesh.cells)
        if block.type == "tetra" and len(block.data) > 0
    ]
    nonempty_volume_types = {
        block.type
        for block in mesh.cells
        if len(block.data) > 0 and block.dim == 3 and block.type != "tetra"
    }
    if nonempty_volume_types:
        names = ", ".join(sorted(nonempty_volume_types))
        raise ValueError(
            "VTU domain cannot contain non-tetrahedral volume cells; "
            f"unsupported cell types: {names}."
        )
    if not tetra_blocks:
        raise ValueError("VTU domain does not contain any tetrahedra.")

    cells = np.concatenate([block for _, block in tetra_blocks], axis=0)
    labels = None
    labels_required = include_labels is not None or seed_boundary is not None
    if labels_required:
        labels = _extract_tetrahedron_labels(mesh, tetra_blocks, cell_labels)
    elif cell_labels is not None:
        raise ValueError("--cell-labels requires --include-labels or --seed-boundary.")

    return tg.domain.Tetrahedral(
        np.asarray(mesh.points[:, :3]),
        np.asarray(cells),
        labels=labels,
        include_labels=include_labels,
    )


def _extract_tetrahedron_labels(
    mesh: meshio.Mesh,
    tetra_blocks: list[tuple[int, np.ndarray]],
    selected_name: str | None,
) -> np.ndarray:
    """Extract one integer cell-data array aligned with the tetrahedron blocks."""
    cell_data: dict[str, Any] = mesh.cell_data
    if selected_name is not None:
        if selected_name not in cell_data:
            raise ValueError(f"VTU cell-data array {selected_name!r} was not found.")
        labels = _labels_from_cell_data(cell_data[selected_name], mesh, tetra_blocks)
        if labels is None:
            raise ValueError(
                f"VTU cell-data array {selected_name!r} must contain one integer "
                "label per tetrahedron."
            )
        return labels

    candidates = [
        (name, labels)
        for name, values in cell_data.items()
        if (labels := _labels_from_cell_data(values, mesh, tetra_blocks)) is not None
    ]
    if not candidates:
        raise ValueError(
            "VTU label selection requires an integer cell-data array aligned with "
            "the tetrahedra; specify a valid array with --cell-labels NAME."
        )
    if len(candidates) > 1:
        names = ", ".join(sorted(name for name, _ in candidates))
        raise ValueError(
            "VTU has multiple integer cell-data arrays aligned with tetrahedra "
            f"({names}); select one with --cell-labels NAME."
        )
    return candidates[0][1]


def _labels_from_cell_data(
    values: Any,
    mesh: meshio.Mesh,
    tetra_blocks: list[tuple[int, np.ndarray]],
) -> np.ndarray | None:
    """Return concatenated integer labels if values align with tetra blocks."""
    if not isinstance(values, (list, tuple)) or len(values) != len(mesh.cells):
        return None
    arrays: list[np.ndarray] = []
    for block_index, tetrahedra in tetra_blocks:
        block_values = np.asarray(values[block_index])
        if (
            block_values.shape != (len(tetrahedra),)
            or block_values.dtype.kind not in "iu"
        ):
            return None
        if block_values.dtype.kind == "u" and np.any(
            block_values > np.iinfo(np.int64).max
        ):
            return None
        arrays.append(np.asarray(block_values, dtype=np.int64))
    return np.concatenate(arrays)


def add_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the domain-creation command and its source/configuration options."""
    parser = subparsers.add_parser("domain", description=_DESCRIPTION, help=_HELP)
    parser.add_argument(
        "input_path",
        type=Path,
        help="3D NIfTI/MGZ image or VTU tetrahedral mesh",
    )
    parser.add_argument(
        "output_path",
        type=Path,
        help="output tracking domain (.h5 or .hdf5)",
    )
    parser.add_argument(
        "--include-labels",
        type=int,
        nargs="+",
        help="include only image voxels or mesh tetrahedra with these labels",
    )
    parser.add_argument(
        "--seed-boundary",
        type=int,
        nargs="+",
        help=(
            "weight boundary faces adjacent to these outside-side labels for "
            "automatic seeding; does not change domain membership"
        ),
    )
    parser.add_argument(
        "--cell-labels",
        metavar="NAME",
        help="VTU cell-data array containing tetrahedron labels (resolve ambiguity)",
    )
    parser.add_argument(
        "--export-boundary",
        type=Path,
        metavar="PATH",
        help="also export the boundary visualization only as .vtu",
    )
    parser.set_defaults(func=main)
    return parser
