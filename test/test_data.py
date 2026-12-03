from io import BytesIO
from zipfile import ZIP_STORED, ZipFile

import pytest

from tractography import data


class _DownloadResponse(BytesIO):
    def __init__(self, content: bytes):
        super().__init__(content)
        self.headers = {"Content-Length": str(len(content))}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _archive_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
        for name, contents in entries.items():
            archive.writestr(name, contents)
    return buffer.getvalue()


def _mock_download(
    monkeypatch, content: bytes, *, expected_length: int | None = None
):
    response = _DownloadResponse(content)
    if expected_length is not None:
        response.headers["Content-Length"] = str(expected_length)
    monkeypatch.setattr(
        data,
        "urlopen",
        lambda *_args, **_kwargs: response,
    )


def test_download_preserves_unmarked_user_directory_without_force(
    tmp_path, monkeypatch
):
    """Refuse to replace an existing iflow directory without explicit force."""
    existing = tmp_path / "iflow"
    existing.mkdir()
    user_file = existing / "notes.txt"
    user_file.write_text("keep this file")
    monkeypatch.setattr(
        data, "urlopen", lambda *_a, **_k: pytest.fail("downloaded")
    )

    with pytest.raises(FileExistsError, match="force=True"):
        data.download(tmp_path)

    assert user_file.read_text() == "keep this file"


def test_download_force_replaces_directory_after_successful_extraction(
    tmp_path, monkeypatch
):
    """Install a fully extracted dataset when force is explicitly enabled."""
    existing = tmp_path / "iflow"
    existing.mkdir()
    (existing / "notes.txt").write_text("replace me")
    _mock_download(
        monkeypatch,
        _archive_bytes({"iflow/sub-01/data.txt": b"dataset"}),
    )

    result = data.download(tmp_path, force=True)

    assert result == existing
    assert (existing / "sub-01/data.txt").read_bytes() == b"dataset"
    assert (existing / data._DOWNLOAD_MARKER).is_file()
    assert not (existing / "notes.txt").exists()


def test_download_corrupt_archive_preserves_existing_directory(tmp_path, monkeypatch):
    """Do not destroy existing files if staged extraction fails CRC validation."""
    existing = tmp_path / "iflow"
    existing.mkdir()
    user_file = existing / "notes.txt"
    user_file.write_text("keep this file")
    corrupted = bytearray(_archive_bytes({"iflow/data.txt": b"valid payload"}))
    payload_index = corrupted.index(b"valid payload")
    corrupted[payload_index] ^= 0x01
    _mock_download(monkeypatch, bytes(corrupted))

    with pytest.raises(RuntimeError, match="corrupt|CRC"):
        data.download(tmp_path, force=True)

    assert user_file.read_text() == "keep this file"


def test_download_length_mismatch_preserves_existing_directory(tmp_path, monkeypatch):
    """Reject truncated responses before replacing a forced destination."""
    existing = tmp_path / "iflow"
    existing.mkdir()
    user_file = existing / "notes.txt"
    user_file.write_text("keep this file")
    content = _archive_bytes({"iflow/data.txt": b"dataset"})
    _mock_download(monkeypatch, content, expected_length=len(content) + 1)

    with pytest.raises(RuntimeError, match="download was incomplete"):
        data.download(tmp_path, force=True)

    assert user_file.read_text() == "keep this file"


def test_download_rejects_archive_entries_outside_iflow(tmp_path, monkeypatch):
    """Restrict extraction to the archive's expected top-level dataset folder."""
    _mock_download(
        monkeypatch,
        _archive_bytes(
            {"iflow/data.txt": b"dataset", "unrelated.txt": b"overwrite risk"}
        ),
    )

    with pytest.raises(RuntimeError, match="outside the iflow folder"):
        data.download(tmp_path)

    assert not (tmp_path / "unrelated.txt").exists()
    assert not (tmp_path / "iflow").exists()
