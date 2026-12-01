"""File-based entry point for tractogram generation."""

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any, NamedTuple, cast

import nibabel as nib
from nibabel.nifti1 import Nifti1Image
from nibabel.streamlines.tractogram import Tractogram
import numpy as np

import tractography as tg
from . import utils as cli_utils


_SAVE_AT = 1.0
_MAXIMUM_STREAMLINE_LENGTH = 300.0
_MINIMUM_STREAMLINE_LENGTH = 0.0
_BATCH_SIZE = 50_000
_N_SEEDS = 1_000_000

_DESCRIPTION = """
Generate streamlines from a local-model image and optional seed input. The seed
input can be a seed file or a count of boundary seeds to generate. TRX output is
written incrementally in batches.
"""
_HELP = "perform diffusion MRI tractography"


class _TrackingComponents(NamedTuple):
    algorithm: tg.BaseAlgorithm
    domain: tg.domain_module.BaseDomain
    field: tg.field_module.BaseField


def _tracking_components(
    fod: Nifti1Image,
    tracking_algorithm: tg.BaseAlgorithm,
    domain_image: cli_utils.DomainInput | None = None,
) -> _TrackingComponents:
    """Build the low-level tracking objects used by CLI seed/TRX handling."""
    if not isinstance(tracking_algorithm, tg.BaseAlgorithm):
        raise TypeError("algorithm must be a BaseAlgorithm instance.")
    if tracking_algorithm.local_model.n_parameters != fod.shape[-1]:
        raise ValueError(
            "Algorithm local model parameter count does not match the FOD: "
            f"{tracking_algorithm.local_model.n_parameters} != {fod.shape[-1]}"
        )

    if isinstance(domain_image, tg.domain_module.BaseDomain):
        tracking_domain = domain_image
    elif domain_image is None:

        # Read the proxy directly to avoid get_fdata()'s cached float64 copy.
        fod_values = np.asanyarray(fod.dataobj)
        mask = np.any(fod_values != 0, axis=-1).astype(np.uint8)
        domain_image = Nifti1Image(mask, fod.affine)
        tracking_domain = tg.domain_module.Image(domain_image)
    else:
        tracking_domain = tg.domain_module.Image(domain_image)

    return _TrackingComponents(
        tracking_algorithm, tracking_domain, tg.field_module.Image(fod)
    )


def main(
    field_path: Path,
    tractogram_path: Path,
    seeds_path: Path | int | None = None,
    domain_path: Path | None = None,
    algorithm: tg.algorithm.Algorithm = cli_utils.DEFAULT_ALGORITHM,
    save_at: float = _SAVE_AT,
    maximum_streamline_length: float = _MAXIMUM_STREAMLINE_LENGTH,
    minimum_streamline_length: float = _MINIMUM_STREAMLINE_LENGTH,
    batch_size: int = _BATCH_SIZE,
    rng: int | None = None,
) -> None:
    """Load file inputs and delegate tracking to :func:`tractography.tractogram`.

    TRX files use a streaming implementation to avoid holding all streamlines
    in memory. Other supported outputs are written from the public in-memory
    tractogram result.
    """
    field = cast(Nifti1Image, nib.loadsave.load(field_path))
    domain = cli_utils.load_domain(domain_path)
    tracking_algorithm = (
        cli_utils.make_tracking_algorithm(field, algorithm)
        if rng is None
        else cli_utils.make_tracking_algorithm(field, algorithm, rng)
    )
    if tractogram_path.suffix.lower() == ".trx":
        if seeds_path is None:
            seed_count = _N_SEEDS
        elif isinstance(seeds_path, int):
            seed_count = seeds_path
        else:
            seed_count = None
        if seed_count is not None and seed_count < 0:
            raise ValueError("The number of seeds must be non-negative.")
        components = _tracking_components(field, tracking_algorithm, domain)
        if seed_count is not None:
            seeds = (
                tg.domain_module.seed(components.domain, seed_count)
                if rng is None
                else tg.domain_module.seed(components.domain, seed_count, rng=rng)
            )
        else:
            assert isinstance(seeds_path, Path)
            seeds = tg.seeds.load(seeds_path)
        _write_trx_batches(
            field,
            seeds,
            components,
            tractogram_path,
            save_at=save_at,
            maximum_streamline_length=maximum_streamline_length,
            minimum_streamline_length=minimum_streamline_length,
            batch_size=batch_size,
        )
        return

    if seeds_path is None or isinstance(seeds_path, int):
        seeds = _N_SEEDS if seeds_path is None else seeds_path
        if seeds < 0:
            raise ValueError("The number of seeds must be non-negative.")
    else:
        seeds = tg.seeds.load(seeds_path)

    result = tg.tractogram(
        field,
        seeds,
        domain,
        tracking_algorithm,
        save_at=save_at,
        maximum_streamline_length=maximum_streamline_length,
        minimum_streamline_length=minimum_streamline_length,
        batch_size=batch_size,
        **({} if rng is None else {"rng": rng}),
    )
    nib.streamlines.tck.TckFile(result).save(tractogram_path)


def _write_trx_batches(
    field: Nifti1Image,
    seeds: np.ndarray,
    components: _TrackingComponents,
    output_path: Path,
    *,
    save_at: float,
    maximum_streamline_length: float,
    minimum_streamline_length: float,
    batch_size: int,
) -> None:
    """Track and append seed batches directly to a memory-mapped TRX file."""
    try:
        from trx.trx_file_memmap import TrxFile, save as save_trx
    except ImportError as exc:
        raise ImportError(
            "Writing .trx output requires the trx-python package."
        ) from exc

    if not np.isfinite(save_at) or save_at <= 0:
        raise ValueError("save_at must be finite and positive.")
    if not np.isfinite(maximum_streamline_length) or maximum_streamline_length < 0:
        raise ValueError("maximum_streamline_length must be finite and non-negative.")
    if not np.isfinite(minimum_streamline_length) or minimum_streamline_length < 0:
        raise ValueError("minimum_streamline_length must be finite and non-negative.")
    if minimum_streamline_length > maximum_streamline_length:
        raise ValueError(
            "minimum_streamline_length must not exceed maximum_streamline_length."
        )
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    tracking_algorithm = components.algorithm
    tracking_domain = components.domain
    tracking_field = components.field
    writer = TrxFile(reference=cast(Any, field))
    minimum_points = int(np.ceil(minimum_streamline_length / save_at))
    try:
        for start in range(0, len(seeds), batch_size):
            batch = seeds[start : start + batch_size]
            result = tg.tracking.tractogram(
                tracking_algorithm,
                tracking_domain,
                tracking_field,
                batch,
                save_at=save_at,
                maximum_streamline_length=maximum_streamline_length,
            )
            streamlines = [
                streamline
                for streamline in result.streamlines
                if len(streamline) > minimum_points
            ]
            if streamlines:
                batch_tractogram = Tractogram(
                    streamlines, affine_to_rasmm=np.eye(4)
                )
                # TrxFile.append(Tractogram) converts through a temporary
                # directory that trx-python does not explicitly clean up.
                # Build that small in-memory TrxFile here and append it
                # directly, so each batch's resources have a clear owner.
                batch_trx = TrxFile()
                batch_streamlines = deepcopy(batch_tractogram.streamlines)
                dtype_dict = writer.get_dtype_dict()
                batch_streamlines._data = batch_streamlines._data.astype(
                    dtype_dict["positions"]
                )
                batch_streamlines._offsets = batch_streamlines._offsets.astype(
                    dtype_dict["offsets"]
                )
                batch_trx.header = {
                    "DIMENSIONS": writer.header["DIMENSIONS"],
                    "VOXEL_TO_RASMM": writer.header["VOXEL_TO_RASMM"],
                    "NB_VERTICES": len(batch_streamlines._data),
                    "NB_STREAMLINES": len(batch_streamlines),
                }
                batch_trx.streamlines = batch_streamlines
                try:
                    writer.append(batch_trx)
                finally:
                    batch_trx.close()
        save_trx(writer, str(output_path))
    finally:
        writer.close()


def add_parser(subparsers):
    """Register the tractogram command and its file-based arguments."""
    parser = subparsers.add_parser(
        "tractogram", description=_DESCRIPTION, help=_HELP
    )
    parser.add_argument("field_path", type=Path, help="4D local-model NIfTI image")
    parser.add_argument(
        "--seeds",
        dest="seeds_path",
        type=_parse_seed_input,
        default=None,
        metavar="PATH|COUNT",
        help=(
            "seed file path or integer seed count sampled from the domain "
            f"boundary (default: {_N_SEEDS} when omitted)"
        ),
    )
    parser.add_argument(
        "tractogram_path", type=Path, help="output tractogram (.tck or .trx)"
    )
    cli_utils.add_domain_argument(parser)
    cli_utils.add_algorithm_argument(parser)
    cli_utils.add_rng_argument(parser)
    parser.add_argument(
        "--save-at", type=float, default=_SAVE_AT,
        help="distance interval between saved streamline points",
    )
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
        help="minimum saved-point distance for retaining a streamline",
    )
    parser.add_argument(
        "--batch-size", type=int, default=_BATCH_SIZE,
        help="maximum number of seeds tracked per batch",
    )
    parser.set_defaults(func=main)
    return parser


def _parse_seed_input(value: str) -> Path | int:
    """Interpret an integer seed argument as a count and other values as paths."""
    try:
        n_seeds = int(value)
    except ValueError:
        return Path(value)
    if n_seeds < 0:
        raise argparse.ArgumentTypeError("seed count must be non-negative")
    return n_seeds