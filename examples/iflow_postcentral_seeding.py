"""Generate boundary seeds next to the postcentral gyrus in the iflow dataset.

The example selects white-matter tetrahedra from the labeled FreeSurfer mesh,
weights their boundary next to the postcentral gyrus, and saves the density and
generated seed locations for inspection or reuse.
"""

import argparse
from pathlib import Path

import meshio
import numpy as np
import tractography as tg


WHITE_MATTER_LABELS = (2, 41, 251, 252, 253, 254, 255)
POSTCENTRAL_LABELS = (1022, 2022)


def main(
    output_directory: Path = Path("."),
    n_seeds: int = 10_000,
) -> tuple[Path, Path]:
    """Build a white-matter domain and seed its boundary near the postcentral gyrus.

    Args:
        output_directory: Directory for exported boundary and seed files.
        n_seeds: Number of reproducible boundary seeds to generate.

    Returns:
        Paths to the VTU density mesh and text seed file.
    """
    # download() caches iflow between runs and returns its extracted data folder.
    data_directory = tg.data.download()
    mesh_path = (
        data_directory
        / "derivatives"
        / "sub-001"
        / "mri2tet"
        / "aparc+aseg.vtu"
    )
    # This VTU contains tetrahedral cells and a cell-data array named "label".
    # Its point coordinates are already in world millimeters, so do not apply
    # the anatomical image affine to them again.
    labeled_mesh = meshio.read(mesh_path)
    tetrahedra = labeled_mesh.cells_dict["tetra"]
    tetrahedron_labels = labeled_mesh.cell_data_dict["label"]["tetra"]

    # FreeSurfer aparc+aseg label 2 and 41 denote left and right cerebral white
    # matter. The corpus-callosum labels extend the domain through that region.
    domain = tg.domain.Tetrahedral(
        np.asarray(labeled_mesh.points[:, :3]),
        np.asarray(tetrahedra),
        labels=np.asarray(tetrahedron_labels),
        include_labels=WHITE_MATTER_LABELS,
    )

    # Labels 1022 and 2022 denote the left and right postcentral gyrus parcels.
    # Boundary faces next to those excluded cells receive the matching label.
    domain.boundary.density = tg.domain.boundary.density.from_labels(
        domain.boundary, labels=POSTCENTRAL_LABELS
    )
    boundary_labels = domain.boundary.labels
    assert boundary_labels is not None

    # The configured density favors the selected boundary region. The sampler
    # nudges each seed just inside the white-matter boundary and points inward.
    seeds = tg.domain.boundary.seed(domain.boundary, n_seeds=n_seeds, rng=42)

    # Save the boundary as VTU with density and face labels. The text seed file
    # stores positions and directions in six columns.
    output_directory = output_directory.expanduser()
    output_directory.mkdir(parents=True, exist_ok=True)
    vtu_path = output_directory / "iflow-postcentral-wm-density.vtu"
    seeds_path = output_directory / "iflow-postcentral-wm-seeds.txt"

    meshio.Mesh(
        points=np.asarray(domain.boundary.vertices, dtype=np.float32),
        cells=[("triangle", np.asarray(domain.boundary.faces, dtype=np.int32))],
        point_data={"density": domain.boundary.density},
        cell_data={"label": [boundary_labels]},
    ).write(vtu_path)

    # Save seeds so they can be inspected or passed to a tracking call later.
    tg.seeds.save(seeds_path, seeds)
    return vtu_path, seeds_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("."),
        help="directory for the boundary and seed outputs",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=10_000,
        help="number of boundary seeds to generate (default: %(default)s)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    for path in main(**vars(_parse_args())):
        print(path)
