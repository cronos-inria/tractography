"""File-based entry point for the track-orientation distribution command."""

from pathlib import Path
from typing import cast

import nibabel as nib
from nibabel.spatialimages import SpatialImage

import tractography as tg

from . import utils as cli_utils

_N_SEEDS = 1_000_000
_MAXIMUM_STREAMLINE_LENGTH = 300.0
_MINIMUM_STREAMLINE_LENGTH = 0.0

_DESCRIPTION = """
Generate a track orientation distribution (TOD) image from a local-model image.
By default, nonzero field voxels define the tracking domain and TOD output grid.
"""
_HELP = "generate a track orientation distribution image"


def main(
    field_path: Path,
    tod_path: Path,
    n_seeds: int = _N_SEEDS,
    domain_path: Path | None = None,
    algorithm: tg.algorithm.Algorithm = cli_utils.DEFAULT_ALGORITHM,
    maximum_streamline_length: float = _MAXIMUM_STREAMLINE_LENGTH,
    rng: int | None = None,
    unnormalized: bool = False,
    symmetric: bool = True,
    minimum_streamline_length: float = _MINIMUM_STREAMLINE_LENGTH,
    model: str = cli_utils.DEFAULT_MODEL,
) -> None:
    """Generate and save TOD with the selected layout and normalization."""
    field = cast(SpatialImage, nib.loadsave.load(field_path))
    domain = cli_utils.load_domain(domain_path)
    tracking_algorithm = (
        tg.algorithm.from_image(field, algorithm, model=model)
        if rng is None
        else tg.algorithm.from_image(field, algorithm, rng, model=model)
    )
    result = tg.tod(
        field,
        n_seeds,
        domain,
        tracking_algorithm,
        maximum_streamline_length=maximum_streamline_length,
        minimum_streamline_length=minimum_streamline_length,
        normalize=not unnormalized,
        symmetric=symmetric,
        **({} if rng is None else {"rng": rng}),
    )
    nib.loadsave.save(result, tod_path)


def add_parser(subparsers):
    """Register the TOD command and its file-based arguments."""
    parser = subparsers.add_parser("tod", description=_DESCRIPTION, help=_HELP)
    parser.add_argument(
        "field_path", type=Path, help="4D local-model NIfTI or MGZ image"
    )
    parser.add_argument("tod_path", type=Path, help="output TOD NIfTI image")
    cli_utils.add_n_seeds_argument(parser)
    cli_utils.add_domain_argument(parser)
    cli_utils.add_algorithm_argument(parser)
    cli_utils.add_model_argument(parser)
    cli_utils.add_rng_argument(parser)
    parser.add_argument(
        "--maximum-streamline-length",
        dest="maximum_streamline_length",
        type=float,
        default=_MAXIMUM_STREAMLINE_LENGTH,
        help="maximum propagation distance per track",
    )
    parser.add_argument(
        "--minimum-streamline-length",
        dest="minimum_streamline_length",
        type=float,
        default=_MINIMUM_STREAMLINE_LENGTH,
        help="minimum propagated distance for a track to contribute",
    )
    parser.add_argument(
        "--unnormalized",
        action="store_true",
        help="write raw accumulated TOD coefficients without per-voxel normalization",
    )
    parser.add_argument(
        "--asymmetric",
        dest="symmetric",
        action="store_false",
        help="write all real spherical-harmonic degrees 0 through 8 (81 coefficients)",
    )
    parser.set_defaults(func=main)
    return parser
