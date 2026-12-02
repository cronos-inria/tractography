from pathlib import Path
from unittest.mock import MagicMock

import meshio
from nibabel.nifti1 import Nifti1Image
from nibabel.freesurfer.mghformat import MGHImage
import numpy as np
import pytest

from tractography.cli import domain as cli_domain
import tractography as tg
import tractography.cli


def _image(path: Path) -> Path:
    values = np.array([[[1, 2]]], dtype=np.int16)
    Nifti1Image(values, np.eye(4)).to_filename(path)
    return path


def _mesh(path: Path, cell_data: dict | None = None) -> Path:
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    tetrahedra = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.int32)
    meshio.write(
        path,
        meshio.Mesh(
            vertices,
            [("tetra", tetrahedra)],
            cell_data=cell_data or {},
        ),
    )
    return path


def test_domain_command_is_discovered_and_dispatches_arguments(tmp_path, monkeypatch):
    source = tmp_path / "source.nii.gz"
    destination = tmp_path / "domain.h5"
    export = tmp_path / "boundary.vtu"
    mock_main = MagicMock()
    monkeypatch.setattr(cli_domain, "main", mock_main)

    arguments = tractography.cli.parse_arguments(
        [
            "domain",
            str(source),
            str(destination),
            "--include-labels",
            "2",
            "41",
            "--seed-boundary",
            "3",
            "42",
            "--export-boundary",
            str(export),
        ]
    )
    tractography.cli.main(arguments)

    mock_main.assert_called_once_with(
        input_path=source,
        output_path=destination,
        include_labels=[2, 41],
        seed_boundary=[3, 42],
        cell_labels=None,
        export_boundary=export,
    )


def test_image_command_selects_labels_weights_boundary_and_saves(tmp_path):
    source = _image(tmp_path / "labels.nii.gz")
    output = tmp_path / "domain.hdf5"
    export = tmp_path / "boundary.vtu"

    cli_domain.main(
        source,
        output,
        include_labels=[1],
        seed_boundary=[2],
        export_boundary=export,
    )

    saved = tg.domain.load(output)
    assert isinstance(saved, tg.domain.Image)
    assert int(np.sum(saved.values)) == 1
    assert saved.boundary.labels is not None
    assert np.any(saved.boundary.labels == 2)
    assert np.any(saved.boundary.density == 1)
    exported = meshio.read(export)
    assert len(exported.cells_dict["triangle"]) == len(saved.boundary.faces)
    assert "density" in exported.point_data
    assert "label" in exported.cell_data_dict


def test_image_command_keeps_nonzero_default_when_labels_are_omitted(tmp_path):
    source = _image(tmp_path / "labels.nii")
    output = tmp_path / "domain.h5"

    cli_domain.main(source, output)

    saved = tg.domain.load(output)
    assert isinstance(saved, tg.domain.Image)
    assert int(np.sum(saved.values)) == 2


def test_image_command_loads_mgz_sources(tmp_path):
    source = tmp_path / "labels.mgz"
    values = np.array([[[1, 0]], [[0, 0]]], dtype=np.uint8)
    MGHImage(values, np.eye(4)).to_filename(source)

    cli_domain.main(source, tmp_path / "domain.h5")

    saved = tg.domain.load(tmp_path / "domain.h5")
    assert isinstance(saved, tg.domain.Image)
    assert int(np.sum(saved.values)) == 1


def test_vtu_command_selects_cells_and_uses_labels_for_boundary_density(tmp_path):
    source = _mesh(
        tmp_path / "labeled.vtu",
        cell_data={"region": [np.array([1, 2], dtype=np.int32)]},
    )
    output = tmp_path / "domain.h5"

    cli_domain.main(
        source,
        output,
        include_labels=[1],
        seed_boundary=[2],
    )

    saved = tg.domain.load(output)
    assert isinstance(saved, tg.domain.Tetrahedral)
    assert saved.n_tetrahedra == 1
    np.testing.assert_array_equal(saved.labels, [1])
    assert np.any(saved.boundary.labels == 2)
    assert np.any(saved.boundary.density == 1)


def test_vtu_command_requires_explicit_array_when_cell_labels_are_ambiguous(tmp_path):
    source = _mesh(
        tmp_path / "ambiguous.vtu",
        cell_data={
            "region": [np.array([1, 2], dtype=np.int32)],
            "parcel": [np.array([10, 20], dtype=np.int32)],
        },
    )
    output = tmp_path / "domain.h5"

    with pytest.raises(ValueError, match="multiple integer cell-data arrays"):
        cli_domain.main(source, output, include_labels=[1])

    cli_domain.main(
        source,
        output,
        include_labels=[1],
        cell_labels="region",
    )
    saved = tg.domain.load(output)
    np.testing.assert_array_equal(saved.labels, [1])


def test_vtu_command_rejects_missing_or_malformed_cell_labels(tmp_path):
    no_labels = _mesh(tmp_path / "unlabeled.vtu")
    with pytest.raises(ValueError, match="requires an integer cell-data array"):
        cli_domain.main(no_labels, tmp_path / "no-labels.h5", include_labels=[1])

    malformed = _mesh(
        tmp_path / "malformed.vtu",
        cell_data={"region": [np.array([1.0, 2.0], dtype=np.float64)]},
    )
    with pytest.raises(ValueError, match="must contain one integer label"):
        cli_domain.main(
            malformed,
            tmp_path / "malformed.h5",
            include_labels=[1],
            cell_labels="region",
        )

    with pytest.raises(ValueError, match="integer cell-data array"):
        cli_domain.main(
            malformed,
            tmp_path / "misaligned.h5",
            include_labels=[1],
        )
    with pytest.raises(ValueError, match="was not found"):
        cli_domain.main(
            malformed,
            tmp_path / "missing-name.h5",
            include_labels=[1],
            cell_labels="missing",
        )


def test_cli_rejects_invalid_paths_and_unusable_label_options(tmp_path, monkeypatch):
    source = _image(tmp_path / "labels.nii.gz")
    load = MagicMock(side_effect=AssertionError("source should not be loaded"))
    monkeypatch.setattr(cli_domain.nib.loadsave, "load", load)

    with pytest.raises(ValueError, match=".h5 or .hdf5"):
        cli_domain.main(source, tmp_path / "domain.vtu")
    load.assert_not_called()

    with pytest.raises(ValueError, match="requires a .vtu output path"):
        cli_domain.main(
            source,
            tmp_path / "domain.h5",
            export_boundary=tmp_path / "boundary.ply",
        )
    with pytest.raises(ValueError, match="only valid for VTU inputs"):
        cli_domain.main(source, tmp_path / "domain.h5", cell_labels="region")


def test_image_boundary_selection_requires_label_aware_domain(tmp_path):
    source = _image(tmp_path / "labels.nii.gz")

    with pytest.raises(ValueError, match="requires --include-labels"):
        cli_domain.main(
            source,
            tmp_path / "domain.h5",
            seed_boundary=[2],
        )


def test_cli_rejects_boundary_label_selection_without_matching_faces(tmp_path):
    source = _image(tmp_path / "labels.nii.gz")

    with pytest.raises(ValueError, match="No boundary faces match"):
        cli_domain.main(
            source,
            tmp_path / "domain.h5",
            include_labels=[1],
            seed_boundary=[99],
        )
    assert not (tmp_path / "domain.h5").exists()
