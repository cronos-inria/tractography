"""Implements the 'tractography download' CLI command."""

from pathlib import Path

import tractography as tg


_DESCRIPTION = """
Download and extract the public iflow example dataset used by the tutorials in
the documentation. The dataset is cached, so a completed download is reused
unless --force is passed.
"""
_HELP = "download the iflow example dataset"


def main(directory: Path | None = None, force: bool = False) -> None:
    """Download the iflow dataset and print the extracted directory path."""
    dataset_directory = tg.data.download(directory, force=force)
    print(dataset_directory)


def add_parser(subparsers):
    """Register the download command and its arguments."""
    parser = subparsers.add_parser("download", description=_DESCRIPTION, help=_HELP)
    parser.add_argument(
        "--directory",
        type=Path,
        default=None,
        help="extraction directory (default: the user's tractography cache)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download even if a completed download already exists",
    )
    parser.set_defaults(func=main)
    return parser


if __name__ == "__main__":
    main()
