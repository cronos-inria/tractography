"""Opt-in end-to-end tests for examples included in the documentation."""

import subprocess
import sys
import unittest
from pathlib import Path

import nibabel as nib
import meshio
import numpy as np


_REPOSITORY_ROOT = Path(__file__).parents[2]
_EXAMPLE = _REPOSITORY_ROOT / "examples" / "iflow_tractogram.py"
_BOUNDARY_DENSITY_EXAMPLE = (
    _REPOSITORY_ROOT / "examples" / "iflow_boundary_density.py"
)
_POSTCENTRAL_SEEDING_EXAMPLE = (
    _REPOSITORY_ROOT / "examples" / "iflow_postcentral_seeding.py"
)


class TestDocumentedExamples(unittest.TestCase):
    def test_iflow_postcentral_tetrahedral_seeding_example(self):
        output_directory = _REPOSITORY_ROOT / "test-integration"
        output_directory.mkdir(parents=True, exist_ok=True)
        vtu_path = output_directory / "iflow-postcentral-wm-density.vtu"
        seeds_path = output_directory / "iflow-postcentral-wm-seeds.txt"
        subprocess.run(
            [
                sys.executable,
                str(_POSTCENTRAL_SEEDING_EXAMPLE),
                "--output-directory",
                str(output_directory),
                "--n-seeds",
                "64",
            ],
            cwd=_REPOSITORY_ROOT,
            check=True,
            timeout=1800,
        )

        self.assertTrue(vtu_path.is_file())
        self.assertTrue(seeds_path.is_file())
        boundary = meshio.read(vtu_path)
        self.assertIn("density", boundary.point_data)
        self.assertTrue(np.any(boundary.point_data["density"] > 0))
        boundary_labels = np.concatenate(boundary.cell_data["label"])
        self.assertTrue(np.isin(boundary_labels, [1022, 2022]).any())
        seeds = np.loadtxt(seeds_path, ndmin=2)
        self.assertEqual(seeds.shape, (64, 6))

    def test_iflow_boundary_density_example(self):
        output_directory = _REPOSITORY_ROOT / "test-integration"
        output_directory.mkdir(parents=True, exist_ok=True)
        vtu_path = output_directory / "iflow-wm-boundary-density.vtu"
        subprocess.run(
            [
                sys.executable,
                str(_BOUNDARY_DENSITY_EXAMPLE),
                "--output-directory",
                str(output_directory),
            ],
            cwd=_REPOSITORY_ROOT,
            check=True,
            timeout=1800,
        )

        self.assertTrue(vtu_path.is_file())
        boundary = meshio.read(vtu_path)
        self.assertIn("density", boundary.point_data)
        self.assertEqual(len(boundary.points), len(boundary.point_data["density"]))

    def test_iflow_tractogram_example(self):
        output_directory = _REPOSITORY_ROOT / "test-integration"
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / "iflow-tractogram.tck"
        subprocess.run(
            [sys.executable, str(_EXAMPLE), "--output", str(output_path)],
            cwd=_REPOSITORY_ROOT,
            check=True,
            timeout=1800,
        )

        tractogram = nib.streamlines.load(output_path)
        self.assertGreater(len(tractogram.streamlines), 0)


if __name__ == "__main__":
    unittest.main()
