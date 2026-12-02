"""Export an iflow white-matter boundary with an example seeding density.

This example builds a voxel-based white-matter domain, assigns larger boundary
weights toward the superior end, and saves a VTU mesh for inspection.
"""

import argparse
from pathlib import Path
from typing import cast

import nibabel as nib
from nibabel.nifti1 import Nifti1Image
from nibabel.spatialimages import SpatialImage
import meshio
import numpy as np
import tractography as tg


def main(output_directory: Path = Path(".")) -> Path:
    """Build an iflow white-matter domain and save its mesh and density.

    Args:
        output_directory: Directory for the density mesh.

    Returns:
        Path to the VTU mesh containing boundary geometry and density point data.
    """
    
    # download() caches iflow between runs and returns its extracted data folder.
    data_directory = tg.data.download()
    wm_path = (
        data_directory
        / "derivatives"
        / "sub-001"
        / "freesurfer"
        / "mri"
        / "wm.mgz"
    )
    # wm.mgz is a 3D FreeSurfer image in anatomical space. Its affine is kept
    # when constructing the domain so boundary coordinates use world space.
    wm_image = cast(SpatialImage, nib.loadsave.load(wm_path))
    wm_mask = np.asanyarray(wm_image.dataobj, dtype=np.float32) != 0
    domain = tg.domain.Image(
        Nifti1Image(wm_mask.astype(np.uint8), wm_image.affine)
    )

    # Make the superior-inferior world coordinate the sampling weight. The
    # normalization maps the lowest and highest boundary locations to 0 and 1.
    vertices = np.asarray(domain.boundary.vertices, dtype=np.float32)
    superior_coordinate = vertices[:, 2]
    density = (superior_coordinate - superior_coordinate.min()) / np.ptp(
        superior_coordinate
    )
    domain.boundary.density = density

    # VTU stores both the triangle geometry and per-vertex density, allowing
    # visualization software to display the sampling weights with the mesh.
    output_directory = output_directory.expanduser()
    output_directory.mkdir(parents=True, exist_ok=True)
    vtu_path = output_directory / "iflow-wm-boundary-density.vtu"
    meshio.Mesh(
        points=vertices,
        cells=[("triangle", np.asarray(domain.boundary.faces, dtype=np.int32))],
        point_data={"density": domain.boundary.density},
    ).write(vtu_path)
    return vtu_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("."),
        help="directory for the exported boundary and density files",
    )
    return parser.parse_args()


if __name__ == "__main__":
    print(main(_parse_args().output_directory))
