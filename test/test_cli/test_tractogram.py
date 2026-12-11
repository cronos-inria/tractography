from unittest.mock import MagicMock

import nibabel as nib
import numpy as np
from nibabel.streamlines.tractogram import Tractogram
from trx.trx_file_memmap import load as load_trx

import test.data
import tractography as tg
import tractography.cli
import tractography.cli.tractogram


class TestTractogram:
    """Test the generation of tractograms from the CLI"""

    def test_cross_tractography(self, tmp_path):
        """Test tractography on the cross dataset"""

        # Prepare the data.
        fod, wm, _ = test.data.cross()
        fod_path = tmp_path / "cross-fod.nii.gz"
        nib.save(fod, fod_path)

        wm_path = tmp_path / "cross-wm.nii.gz"
        nib.save(wm, wm_path)

        domain = tg.domain.Image(wm)
        seeds = tg.domain.boundary.seed(domain.boundary, 1000)
        seeds_path = tmp_path / "cross-seeds.txt"
        tg.seeds.save(seeds_path, seeds)

        tractogram_path = tmp_path / "cross-streamlines.tck"
        tg.cli.tractogram.main(
            fod_path,
            tractogram_path,
            seeds_path=seeds_path,
            batch_size=1000,
        )


def test_main_delegates_to_public_tractogram(monkeypatch, tmp_path):
    field_path = tmp_path / "field.nii.gz"
    seeds_path = tmp_path / "seeds.txt"
    domain_path = tmp_path / "domain.nii.gz"
    output_path = tmp_path / "tracks.tck"
    field = nib.Nifti1Image(np.ones((2, 2, 2, 45), dtype=np.float32), np.eye(4))
    domain = nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4))
    seeds = np.array([[0, 0, 0, 1, 1, 1, 1, 0]], dtype=np.float32)
    algorithm = object()
    result = Tractogram([], affine_to_rasmm=np.eye(4))
    monkeypatch.setattr(
        tg.cli.tractogram.nib.loadsave,
        "load",
        MagicMock(side_effect=[field, domain]),
    )
    monkeypatch.setattr(tg.seeds, "load", MagicMock(return_value=seeds))
    monkeypatch.setattr(
        tg.cli.tractogram.tg.algorithm,
        "from_image",
        MagicMock(return_value=algorithm),
    )
    run_tractogram = MagicMock(return_value=result)
    monkeypatch.setattr(tg, "tractogram", run_tractogram)
    save = MagicMock()
    monkeypatch.setattr(tg.cli.tractogram.nib.streamlines.tck.TckFile, "save", save)

    tg.cli.tractogram.main(
        field_path,
        output_path,
        seeds_path=seeds_path,
        domain_path=domain_path,
        save_at=0.5,
        maximum_streamline_length=12.0,
        minimum_streamline_length=2.0,
        batch_size=7,
    )

    run_tractogram.assert_called_once_with(
        field,
        seeds,
        domain,
        algorithm,
        save_at=0.5,
        maximum_streamline_length=12.0,
        minimum_streamline_length=2.0,
        batch_size=7,
        rng=None,
    )
    save.assert_called_once_with(output_path)


def test_cli_parse_dispatch_and_defaults(monkeypatch, tmp_path):
    field_path = tmp_path / "field.nii.gz"
    seeds_path = tmp_path / "seeds.txt"
    output_path = tmp_path / "tracks.tck"
    domain_path = tmp_path / "domain.nii.gz"
    mock_main = MagicMock()
    monkeypatch.setattr(tg.cli.tractogram, "main", mock_main)

    args = tractography.cli.parse_arguments(
        [
            "tractogram",
            str(field_path),
            str(output_path),
            "--seeds",
            str(seeds_path),
            "--domain",
            str(domain_path),
            "--save-at",
            "0.5",
            "--maximum-streamline-length",
            "25",
            "--minimum-streamline-length",
            "1.5",
            "--model",
            "sh",
            "--batch-size",
            "17",
        ]
    )
    tractography.cli.main(args)
    mock_main.assert_called_once_with(
        field_path=field_path,
        seeds_path=seeds_path,
        tractogram_path=output_path,
        domain_path=domain_path,
        algorithm=tg.algorithm.Algorithm.TRANSPORT,
        save_at=0.5,
        maximum_streamline_length=25.0,
        minimum_streamline_length=1.5,
        batch_size=17,
        n_seeds=tg.cli.tractogram.cli_utils.DEFAULT_N_SEEDS,
        model="sh",
    )

    defaults = tractography.cli.parse_arguments(
        ["tractogram", str(field_path), str(output_path)]
    )
    assert defaults.domain_path is None
    assert defaults.seeds_path is None
    assert defaults.n_seeds == tg.cli.tractogram.cli_utils.DEFAULT_N_SEEDS
    assert defaults.batch_size == 50_000
    assert defaults.save_at == 1.0
    assert defaults.model == "auto"

    omitted_seeds = tractography.cli.parse_arguments(
        ["tractogram", str(field_path), str(output_path)]
    )
    assert omitted_seeds.seeds_path is None
    assert omitted_seeds.tractogram_path == output_path

    seed_count = tractography.cli.parse_arguments(
        [
            "tractogram",
            str(field_path),
            str(output_path),
            "--number-of-seeds",
            "250",
        ]
    )
    assert seed_count.n_seeds == 250
    assert seed_count.tractogram_path == output_path

    seed_file = tractography.cli.parse_arguments(
        ["tractogram", str(field_path), str(output_path), "--seeds", str(seeds_path)]
    )
    assert seed_file.seeds_path == seeds_path


def test_main_passes_requested_seed_count_to_public_tractogram(monkeypatch, tmp_path):
    field_path = tmp_path / "field.nii.gz"
    output_path = tmp_path / "tracks.tck"
    field = nib.Nifti1Image(np.ones((2, 2, 2, 45), dtype=np.float32), np.eye(4))
    algorithm = object()
    monkeypatch.setattr(tg.cli.tractogram.nib.loadsave, "load", lambda _path: field)
    monkeypatch.setattr(tg.cli.tractogram.cli_utils, "load_domain", lambda _path: None)
    monkeypatch.setattr(
        tg.cli.tractogram.tg.algorithm,
        "from_image",
        lambda *_args, **_kwargs: algorithm,
    )
    run_tractogram = MagicMock()
    monkeypatch.setattr(tg, "tractogram", run_tractogram)
    monkeypatch.setattr(
        tg.cli.tractogram.nib.streamlines.tck.TckFile, "save", MagicMock()
    )

    tg.cli.tractogram.main(field_path, output_path, n_seeds=3)

    run_tractogram.assert_called_once_with(
        field,
        3,
        None,
        algorithm,
        save_at=1.0,
        maximum_streamline_length=300.0,
        minimum_streamline_length=0.0,
        batch_size=50_000,
        rng=None,
    )


def test_main_uses_default_boundary_seed_count(monkeypatch, tmp_path):
    field_path = tmp_path / "field.nii.gz"
    output_path = tmp_path / "tracks.tck"
    field = nib.Nifti1Image(np.ones((2, 2, 2, 45), dtype=np.float32), np.eye(4))
    algorithm = object()
    monkeypatch.setattr(tg.cli.tractogram.nib.loadsave, "load", lambda _path: field)
    monkeypatch.setattr(tg.cli.tractogram.cli_utils, "load_domain", lambda _path: None)
    monkeypatch.setattr(
        tg.cli.tractogram.tg.algorithm,
        "from_image",
        lambda *_args, **_kwargs: algorithm,
    )
    run_tractogram = MagicMock()
    monkeypatch.setattr(tg, "tractogram", run_tractogram)
    monkeypatch.setattr(
        tg.cli.tractogram.nib.streamlines.tck.TckFile, "save", MagicMock()
    )

    tg.cli.tractogram.main(field_path, output_path)

    run_tractogram.assert_called_once_with(
        field,
        1_000_000,
        None,
        algorithm,
        save_at=1.0,
        maximum_streamline_length=300.0,
        minimum_streamline_length=0.0,
        batch_size=50_000,
        rng=None,
    )


def test_main_reuses_trx_components_for_boundary_seeds_and_tracking(
    monkeypatch, tmp_path
):
    field_path = tmp_path / "field.nii.gz"
    output_path = tmp_path / "tracks.trx"
    field = nib.Nifti1Image(np.ones((2, 2, 2, 45), dtype=np.float32), np.eye(4))
    domain = MagicMock()
    algorithm = object()
    components = tg.cli.tractogram._TrackingComponents(algorithm, domain, object())
    seeds = np.zeros((3, 8), dtype=np.float32)
    monkeypatch.setattr(tg.cli.tractogram.nib.loadsave, "load", lambda _path: field)
    monkeypatch.setattr(
        tg.cli.tractogram.cli_utils, "load_domain", lambda _path: domain
    )
    monkeypatch.setattr(
        tg.cli.tractogram.tg.algorithm,
        "from_image",
        lambda *_args, **_kwargs: algorithm,
    )
    build_components = MagicMock(return_value=components)
    monkeypatch.setattr(tg.cli.tractogram, "_tracking_components", build_components)
    generate_seeds = MagicMock(return_value=seeds)
    monkeypatch.setattr(tg.domain.boundary, "seed", generate_seeds)
    write_batches = MagicMock()
    monkeypatch.setattr(tg.cli.tractogram, "_write_trx_batches", write_batches)

    tg.cli.tractogram.main(field_path, output_path, n_seeds=3)

    build_components.assert_called_once_with(field, algorithm, domain)
    generate_seeds.assert_called_once_with(domain.boundary, 3)
    assert write_batches.call_args.args[:4] == (field, seeds, components, output_path)


def test_trx_output_is_written_incrementally(monkeypatch, tmp_path):
    fod = nib.Nifti1Image(np.zeros((2, 2, 2, 1), dtype=np.float32), np.eye(4))
    seeds = np.array([[i, 0, 0, 1, 1, 0, 0, 0] for i in range(3)], dtype=np.float32)
    components = tg.cli.tractogram._TrackingComponents(object(), object(), object())
    batch_sizes = []
    minimum_lengths = []

    def fake_track(_field, batch, _domain, _algorithm, **kwargs):
        batch_sizes.append(len(batch))
        minimum_lengths.append(kwargs["minimum_streamline_length"])
        return Tractogram(
            [
                np.asarray([[i, 0, 0], [i + 1, 0, 0]], dtype=np.float32)
                for i in range(len(batch))
            ],
            affine_to_rasmm=np.eye(4),
        )

    monkeypatch.setattr(tg.tracking, "tractogram", fake_track)
    output_path = tmp_path / "streamlines.trx"

    tg.cli.tractogram._write_trx_batches(
        fod,
        seeds,
        components,
        output_path,
        save_at=1.0,
        maximum_streamline_length=5.0,
        minimum_streamline_length=0.5,
        batch_size=2,
    )

    tractogram = load_trx(str(output_path))
    try:
        assert batch_sizes == [2, 1]
        assert minimum_lengths == [0.5, 0.5]
        assert tractogram.header["NB_STREAMLINES"] == 3
        assert tractogram.header["NB_VERTICES"] == 6
    finally:
        tractogram.close()
