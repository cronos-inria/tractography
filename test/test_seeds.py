from nibabel.streamlines.tck import TckFile
from nibabel.streamlines.tractogram import Tractogram
import numpy as np
import pytest

import tractography as tg
import tractography.cli


def test_volume_and_surface_seeders_are_removed_from_public_module():
    assert not hasattr(tg.seeds, "from_mask")
    assert not hasattr(tg.seeds, "from_fod")
    assert not hasattr(tg.seeds, "from_surface")


def test_seed_generation_cli_commands_are_removed():
    with pytest.raises(SystemExit):
        tractography.cli.parse_arguments(["seeds", "from-fod"])


def test_validate_seed_array_returns_contiguous_float32_and_normalizes():
    seeds = np.zeros((2, 16), dtype=np.float64)[:, ::2]
    seeds[:] = [[1, 2, 3, 1, 2, 0, 0, 0], [4, 5, 6, 1, 0, 3, 4, 0]]

    validated = tg.seeds.validate_seed_array(seeds)

    assert validated.shape == (2, 8)
    assert validated.dtype == np.float32
    assert validated.flags.c_contiguous
    np.testing.assert_allclose(np.linalg.norm(validated[:, 4:7], axis=1), 1.0)
    np.testing.assert_allclose(validated[:, 4:7], [[1, 0, 0], [0, 0.6, 0.8]])


def test_validate_seed_array_rejects_six_columns():
    with pytest.raises(ValueError, match=r"\(n_seeds, 8\)"):
        tg.seeds.validate_seed_array([[1, 2, 3, 0, 3, 4]])


@pytest.mark.parametrize(
    "seeds, message",
    [
        (np.ones((2, 6)), "shape"),
        (np.ones((2, 7)), "shape"),
        (np.array([[0, 0, 0, 1, np.nan, 0, 0, 0]]), "finite"),
        (np.array([[0, 0, 0, 1, 0, 0, 0, 0]]), "non-zero"),
        (np.array([[0, 0, 0, 0, 1, 0, 0, 0]]), "homogeneous"),
    ],
)
def test_validate_seed_array_rejects_invalid_values(seeds, message):
    with pytest.raises(ValueError, match=message):
        tg.seeds.validate_seed_array(seeds)


def test_save_and_load_text_accept_string_paths_and_normalize(tmp_path):
    seed_path = str(tmp_path / "seeds.txt")
    seeds = np.array([[1, 2, 3, 1, 0, 3, 4, 0]], dtype=np.float64)

    tg.seeds.save(seed_path, seeds)
    loaded = tg.seeds.load(seed_path)

    assert np.loadtxt(seed_path).shape == (6,)
    np.testing.assert_allclose(loaded, [[1, 2, 3, 1, 0, 0.6, 0.8, 0]])


def test_save_and_load_tck_vectorized_round_trip(tmp_path):
    seed_path = tmp_path / "seeds.tck"
    seeds = np.array(
        [[0, 1, 2, 1, 2, 0, 0, 0], [3, 4, 5, 1, 0, 3, 4, 0]],
        dtype=np.float32,
    )

    tg.seeds.save(seed_path, seeds)
    loaded = tg.seeds.load(str(seed_path))

    np.testing.assert_allclose(
        loaded, tg.seeds.validate_seed_array(seeds), atol=2e-6
    )


def test_load_tck_rejects_zero_tangent(tmp_path):
    seed_path = tmp_path / "zero-tangent.tck"
    streamlines = Tractogram(
        [np.array([[1, 2, 3], [1, 2, 3]], dtype=np.float32)],
        affine_to_rasmm=np.eye(4),
    )
    TckFile(streamlines).save(seed_path)

    with pytest.raises(ValueError, match="non-zero"):
        tg.seeds.load(seed_path)


def test_unknown_seed_file_extension_raises(tmp_path):
    seed_path = tmp_path / "seeds.unknown"
    seeds = np.array([[0, 0, 0, 1, 1, 0, 0, 0]], dtype=np.float32)

    with pytest.raises(ValueError, match="Unknown file type"):
        tg.seeds.save(seed_path, seeds)
    with pytest.raises(ValueError, match="Unknown file type"):
        tg.seeds.load(seed_path)
