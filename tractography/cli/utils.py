import argparse
from pathlib import Path
from typing import TypeAlias

import nibabel as nib
from nibabel.nifti1 import Nifti1Image
from nibabel.spatialimages import SpatialImage
import numpy as np

import tractography as tg

DomainInput: TypeAlias = Nifti1Image | tg.domain.BaseDomain

DEFAULT_N_SEEDS = 1_000_000
DEFAULT_ALGORITHM = tg.algorithm.Algorithm.TRANSPORT


_N_SEEDS_HELP = f"""
the number of boundary seeds to generate (default is {DEFAULT_N_SEEDS})
"""


def add_algorithm_argument(parser: argparse.ArgumentParser):
    """Add the shared tracking-algorithm argument to a parser."""
    parser.add_argument(
        "--algorithm",
        type=tg.algorithm.Algorithm,
        default=DEFAULT_ALGORITHM,
        choices=list(tg.algorithm.Algorithm),
        help=f"tracking algorithm (default: {DEFAULT_ALGORITHM})",
    )


def add_n_seeds_argument(parser: argparse._ActionsContainer) -> None:
    """Add the API-aligned seed-count argument to a parser."""
    parser.add_argument(
        "--number-of-seeds",
        dest="n_seeds",
        type=_non_negative_int,
        default=DEFAULT_N_SEEDS,
        help=_N_SEEDS_HELP,
    )


def add_domain_argument(parser: argparse.ArgumentParser):
    """Add an optional image, VTU mesh, or saved-domain argument."""
    parser.add_argument(
        "--domain",
        dest="domain_path",
        type=Path,
        help=(
            "optional 3D NIfTI/MGZ image, .vtu tetrahedral mesh, or "
            "tractography HDF5 domain (.h5/.hdf5); defaults to nonzero field voxels"
        ),
    )


def load_domain(domain_path: Path | None) -> DomainInput | None:
    """Load a domain image or a tetrahedral mesh from a CLI path."""
    if domain_path is None:
        return None
    if domain_path.suffix.lower() in {".h5", ".hdf5"}:
        return tg.domain.load(domain_path)
    if domain_path.suffix.lower() == ".mgz":
        domain_image = nib.loadsave.load(domain_path)
        if not isinstance(domain_image, SpatialImage):
            raise TypeError("MGZ domain must be a spatial image.")
        if domain_image.ndim != 3:
            raise ValueError("MGZ domain image must be three-dimensional.")
        return tg.domain.Image(domain_image)
    if domain_path.suffix.lower() != ".vtu":
        domain = nib.loadsave.load(domain_path)
        if not isinstance(domain, Nifti1Image):
            raise TypeError("Domain image must be a NIfTI image or an MGZ image.")
        return domain

    import meshio

    mesh = meshio.read(domain_path)
    tetrahedra = mesh.cells_dict.get("tetra")
    nonempty_cell_blocks = [
        cell_block
        for cell_block in mesh.cells
        if len(cell_block.data) > 0
    ]
    unsupported_types = {
        cell_block.type
        for cell_block in nonempty_cell_blocks
        if cell_block.dim == 3 and cell_block.type != "tetra"
    }
    if unsupported_types:
        names = ", ".join(sorted(unsupported_types))
        raise ValueError(
            "VTU domain cannot contain non-tetrahedral volume cells; "
            f"unsupported cell types: {names}."
        )
    if tetrahedra is None or len(tetrahedra) == 0:
        raise ValueError("VTU domain does not contain any tetrahedra.")

    return tg.domain.Tetrahedral(mesh.points[:, :3], tetrahedra)


def make_tracking_algorithm(
    field: Nifti1Image,
    algorithm: tg.algorithm.Algorithm,
    rng: tg.utils.RNGInput = None,
) -> tg.BaseAlgorithm:
    """Construct the selected algorithm using the public constructor defaults."""
    local_model = tg.local.from_shape(field.shape)
    rng_options = {} if rng is None else {"rng": rng}

    if algorithm == tg.algorithm.Algorithm.TRANSPORT:
        return tg.algorithm.Transport(local_model)
    if algorithm == tg.algorithm.Algorithm.DETERMINISTIC:
        return tg.algorithm.Deterministic(local_model)
    if algorithm == tg.algorithm.Algorithm.DIFFUSION:
        return tg.algorithm.Diffusion(local_model, **rng_options)
    if algorithm == tg.algorithm.Algorithm.PROBABILISTIC:
        return tg.algorithm.Probabilistic(local_model, **rng_options)
    raise ValueError(f"Unsupported tracking algorithm: {algorithm}")


def add_rng_argument(parser: argparse.ArgumentParser) -> None:
    """Add the common integer RNG seed option to a command parser."""
    parser.add_argument(
        "--rng",
        type=int,
        default=argparse.SUPPRESS,
        help="integer seed for reproducible random sampling and algorithm updates",
    )


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a valid integer, not {value!r}") from exc

    if parsed < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer, not {value!r}")

    return parsed
