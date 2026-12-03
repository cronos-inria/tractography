from pathlib import Path
from unittest.mock import MagicMock

import tractography.cli
from tractography.cli import download as cli_download


def test_main_delegates_to_data_download_and_prints_result(
    monkeypatch, tmp_path, capsys
):
    directory = tmp_path / "cache"
    dataset_directory = directory / "iflow"
    download = MagicMock(return_value=dataset_directory)
    monkeypatch.setattr(cli_download.tg.data, "download", download)

    cli_download.main(directory=directory, force=True)

    download.assert_called_once_with(directory, force=True)
    assert capsys.readouterr().out == f"{dataset_directory}\n"


def test_main_defaults_to_no_directory_and_no_force(monkeypatch, capsys):
    dataset_directory = Path("/cache/tractography/data/iflow")
    download = MagicMock(return_value=dataset_directory)
    monkeypatch.setattr(cli_download.tg.data, "download", download)

    cli_download.main()

    download.assert_called_once_with(None, force=False)
    assert capsys.readouterr().out == f"{dataset_directory}\n"


def test_cli_parse_dispatch_and_defaults(tmp_path, monkeypatch):
    directory = tmp_path / "cache"
    mock_main = MagicMock()
    monkeypatch.setattr(cli_download, "main", mock_main)
    args = tractography.cli.parse_arguments(
        ["download", "--directory", str(directory), "--force"]
    )
    tractography.cli.main(args)
    mock_main.assert_called_once_with(directory=directory, force=True)


def test_cli_parse_defaults(monkeypatch):
    mock_main = MagicMock()
    monkeypatch.setattr(cli_download, "main", mock_main)
    args = tractography.cli.parse_arguments(["download"])
    tractography.cli.main(args)
    mock_main.assert_called_once_with(directory=None, force=False)
