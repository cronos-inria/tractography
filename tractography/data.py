"""Download example datasets used by tractography workflows."""
from pathlib import Path, PurePosixPath, PureWindowsPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile, is_zipfile

from platformdirs import user_cache_path


_PCLOUD_LINK_CODE = "kZQcDV7ZaDfd2biArjL3KDHSoqMcCJsgqmck"
_PCLOUD_DOWNLOAD_API = "https://eapi.pcloud.com/getpubzip"
_ARCHIVE_ROOT_NAME = "iflow"
_DOWNLOAD_MARKER = ".tractography-download-complete"


def download(directory: str | Path | None = None, *, force: bool = False) -> Path:
    """Download and extract the public iflow dataset.

    By default, the archive is extracted into the user's tractography data
    directory at ``<cache>/tractography/data``. Since the archive contains an
    ``iflow`` folder, this function returns ``<cache>/tractography/data/iflow``.
    Pass ``directory`` to choose another extraction directory. An existing
    completed download is reused unless ``force`` is true.
    An existing ``iflow`` directory without the completion marker is left
    untouched and raises ``FileExistsError`` unless ``force`` is true. Forced
    replacement occurs only after the new archive has been fully extracted
    and validated in a temporary directory.

    Returns:
        The path to the directory containing the extracted dataset.

    Raises:
        FileExistsError: If an unmarked ``iflow`` path exists and ``force`` is
            false.
        RuntimeError: If the download length, ZIP archive, or archive layout is
            invalid, or if ZIP extraction detects corrupt member data.

    Note:
        The advertised response length and ZIP member CRCs are checked. No
        trusted SHA-256 digest is pinned, so a valid replacement archive cannot
        be authenticated cryptographically.
    """
    extraction_directory = (
        Path(directory).expanduser()
        if directory is not None
        else user_cache_path("tractography") / "data"
    )
    dataset_directory = extraction_directory / _ARCHIVE_ROOT_NAME
    marker = dataset_directory / _DOWNLOAD_MARKER
    if (
        dataset_directory.is_dir()
        and not dataset_directory.is_symlink()
        and marker.is_file()
        and not force
    ):
        return dataset_directory
    if (
        (dataset_directory.exists() or dataset_directory.is_symlink())
        and not force
    ):
        raise FileExistsError(
            f"{dataset_directory} already exists and is not a completed "
            "tractography download; pass force=True to replace it."
        )

    extraction_directory.mkdir(parents=True, exist_ok=True)
    request_url = f"{_PCLOUD_DOWNLOAD_API}?{urlencode({'code': _PCLOUD_LINK_CODE})}"

    with TemporaryDirectory(dir=extraction_directory) as temporary_directory:
        temporary_directory = Path(temporary_directory)
        archive_path = temporary_directory / "iflow.zip"

        with urlopen(request_url, timeout=60) as response:
            expected_length = response.headers.get("Content-Length")
            with archive_path.open("wb") as archive:
                copyfileobj(response, archive)
            if (
                expected_length is not None
                and archive_path.stat().st_size != int(expected_length)
            ):
                raise RuntimeError(
                    "pCloud archive download was incomplete: expected "
                    f"{expected_length} bytes, received {archive_path.stat().st_size}."
                )

        if not is_zipfile(archive_path):
            details = archive_path.read_bytes()[:500].decode("utf-8", errors="replace")
            raise RuntimeError(f"pCloud did not return a ZIP archive: {details}")

        staging_directory = temporary_directory / "extracted"
        staging_directory.mkdir()
        try:
            with ZipFile(archive_path) as archive:
                for member in archive.infolist():
                    posix_path = PurePosixPath(member.filename)
                    windows_path = PureWindowsPath(member.filename)
                    if (
                        posix_path.is_absolute()
                        or windows_path.is_absolute()
                        or windows_path.drive
                        or ".." in posix_path.parts
                        or ".." in windows_path.parts
                    ):
                        raise RuntimeError(
                            f"Unsafe path in pCloud archive: {member.filename}"
                        )
                    if (
                        not posix_path.parts
                        or posix_path.parts[0] != _ARCHIVE_ROOT_NAME
                    ):
                        raise RuntimeError(
                            f"Archive entry is outside the {_ARCHIVE_ROOT_NAME} "
                            f"folder: {member.filename}"
                        )
                archive.extractall(staging_directory)
        except BadZipFile as error:
            raise RuntimeError(f"pCloud ZIP archive is corrupt: {error}") from error

        staged_dataset = staging_directory / _ARCHIVE_ROOT_NAME
        if not staged_dataset.is_dir() or not any(staged_dataset.iterdir()):
            raise RuntimeError("The pCloud archive did not contain an iflow dataset.")
        (staged_dataset / _DOWNLOAD_MARKER).touch()

        # Keep the existing directory in the temporary area until the staged
        # dataset is ready. If installation fails, restore the original path.
        backup_directory = temporary_directory / "previous-iflow"
        has_backup = False
        if dataset_directory.exists() or dataset_directory.is_symlink():
            if not force:
                raise FileExistsError(
                    f"{dataset_directory} appeared during download; pass "
                    "force=True to replace it."
                )
            dataset_directory.rename(backup_directory)
            has_backup = True
        try:
            staged_dataset.rename(dataset_directory)
        except BaseException:
            if has_backup:
                backup_directory.rename(dataset_directory)
            raise

    return dataset_directory

