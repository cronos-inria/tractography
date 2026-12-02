# Domains

A domain defines where tractography is allowed to proceed and where it must stop.
Note that it is completely independent of the [local model](local-models.md) and [field](fields.md) that is used to propagate streamlines.
`tg.domain.Image` and `tg.domain.Tetrahedral` are the two built-in implementations, using the nonzero voxels of a 3D image or a tetrahedral mesh respectively.
These classes are numerical representations of the mathematical concept of a domain presented in the [Concepts guide](../concepts/domain.md) (to come).
See the [Developer Guide](../developer/domains.md) for the general domain interface shared by both.

## Image domains

`tg.domain.Image` accepts a 3D NiBabel spatial image, such as a NIfTI or MGZ image.
Without `include_labels`, every nonzero voxel is considered inside as a binary mask.
With `include_labels`, only voxels carrying one of the selected integer labels are inside, and each boundary triangle is annotated with the neighboring voxel label on the excluded side.
The image affine is used to relate voxel coordinates to world coordinates.
Images with any number of dimensions other than three raise `ValueError`.

A common source of such an image is a FreeSurfer anatomical segmentation.
Pass the original segmentation and `include_labels` to build a domain from selected labels while preserving the other-side labels on its boundary triangles.
The example selects the left and right cerebral white-matter labels (2 and 41) along with the five corpus callosum labels (251–255):

```python
import nibabel as nib
import numpy as np
import tractography as tg

aseg = nib.load("aparc+aseg.mgz")
# Left/right cerebral white matter, plus the corpus callosum labels.
wm_labels = (2, 41, 251, 252, 253, 254, 255)
domain = tg.domain.Image(aseg, include_labels=wm_labels)
```

### Test points for membership

Points are mapped to the nearest voxel using the inverse image affine.
Points outside the image bounds or in a zero-valued voxel are outside the domain.

```python
# A voxel known to be inside the white-matter mask, and the image corner,
# which is outside it.
wm_voxel = np.argwhere(np.isin(np.asanyarray(aseg.dataobj), wm_labels))[0]
corner_voxel = (0, 0, 0)
points = nib.affines.apply_affine(
    aseg.affine, np.array([wm_voxel, corner_voxel])
)

result = tg.domain.contains(domain, points)
print(result)  # [ True False]
```

`tg.domain.contains(domain, points)` evaluates the membership test with OpenCL and creates a runtime when one is not supplied.
Pass `runtime=` to reuse an existing `tg.opencl.OpenCLRuntime`.
It takes world-space points with shape `(n_points, 3)` and returns one Boolean result per point.

## Tetrahedral domains

`tg.domain.Tetrahedral(vertices, tetrahedra)` defines a domain from a tetrahedral mesh instead of a voxel grid.
`vertices` is a NumPy array of world-space coordinates with shape `(n_vertices, 3)`, and `tetrahedra` is an integer array of vertex indices with shape `(n_tetrahedra, 4)`.
Optional `labels` contains one integer region label per tetrahedron, and `include_labels` selects which tetrahedra form the domain.
Faces adjacent to excluded tetrahedra receive the excluded tetrahedron's label, while faces on the original mesh exterior receive label `0`.
Vertex coordinates must be finite, and each tetrahedron must reference four distinct, in-range vertex indices that form a non-degenerate cell, with no cell repeated in the array.
Supply a conforming mesh whose tetrahedra do not overlap except at shared faces, edges, or vertices.

```python
import numpy as np
import tractography as tg

# A single tetrahedron with one vertex at the origin.
vertices = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)
tetrahedra = np.array([[0, 1, 2, 3]], dtype=np.int32)

domain = tg.domain.Tetrahedral(vertices, tetrahedra)
```

### Test points for membership

Location uses barycentric coordinates and returns the index of the containing tetrahedron, or `-1` for points outside the mesh or non-finite points.
`tg.domain.contains(domain, points)` derives a Boolean result from the locator, exactly as for `tg.domain.Image`.

```python
points = np.array(
    [
        [0.1, 0.1, 0.1],  # inside the tetrahedron
        [1.0, 1.0, 1.0],  # outside the tetrahedron
        [np.nan, 0.0, 0.0],  # non-finite, also outside
    ]
)

print(tg.domain.locate(domain, points))    # [ 0 -1 -1]
print(tg.domain.contains(domain, points))  # [ True False False]
```

### Loading a mesh from a VTU file

The command-line interface accepts a `.vtu` tetrahedral mesh wherever a domain is expected.
The same file can be loaded in Python with [meshio](https://github.com/nschloe/meshio) and passed to `tg.domain.Tetrahedral`:

```python
import meshio
import tractography as tg

mesh = meshio.read("domain.vtu")
tetrahedra = mesh.cells_dict["tetra"]
domain = tg.domain.Tetrahedral(mesh.points[:, :3], tetrahedra)
```

## Create a domain from the command line

`tractography domain` constructs a domain from a 3D NIfTI/MGZ image or a VTU tetrahedral mesh and saves the complete tracking domain as `.h5` or `.hdf5`.
For example, select white-matter voxels from a labeled FreeSurfer segmentation and weight the boundary next to cortex labels for automatic seeding:

```bash
tractography domain aparc+aseg.mgz white-matter-domain.h5 \
    --include-labels 2 41 251 252 253 254 255 \
    --seed-boundary 3 42 \
    --export-boundary white-matter-boundary.vtu
```

For a labeled VTU mesh, `--include-labels` selects tetrahedra by their cell labels and `--seed-boundary` weights boundary faces adjacent to the specified outside-side labels:

```bash
tractography domain aparc+aseg.vtu white-matter-domain.h5 \
    --include-labels 2 41 \
    --seed-boundary 1022 2022 \
    --export-boundary white-matter-boundary.vtu
```

VTU label options use integer cell-data arrays aligned to tetrahedra.
The command uses the only valid array automatically and requires `--cell-labels NAME` when multiple arrays are valid.
`--cell-labels` is an explicit array selector and is available only for VTU inputs.
`--include-labels` defines the tracking volume, whereas `--seed-boundary` changes only the boundary sampling density.
If `--seed-boundary` is omitted, the boundary retains uniform density.
Image boundary weighting requires `--include-labels` so the image domain can retain outside-side labels for its exposed faces.
The HDF5 output stores the configured tracking domain and can be reused by existing tracking commands with `--domain white-matter-domain.h5`.
The optional `.vtu` export contains the boundary visualization only and cannot replace the HDF5 domain.

## Generate seeds from the boundary

Both `tg.domain.Image` and `tg.domain.Tetrahedral` expose a triangular boundary mesh: the exposed faces of nonzero image voxels, or the mesh faces belonging to only one tetrahedron.
The boundary mesh has one `density` coefficient per vertex, initialized to one.
`tg.domain.boundary.seed(domain.boundary, ...)` samples triangles in proportion to surface area multiplied by the mean of their three vertex densities, then samples within each triangle according to the piecewise-linear density field.
It returns points slightly inside the boundary and assigns each seed an inward-pointing surface-normal orientation.
The boundary and seed coordinates use world-space millimeters.
Seed generation runs on OpenCL and creates a runtime when one is not supplied. Pass `runtime=` to reuse an existing runtime.

### Boundary density

Assign a non-negative coefficient to every boundary vertex to configure automatic seed locations.
Coefficients define a piecewise-linear field across each triangle, so a zero/one vertex mask tapers across adjacent triangles instead of clipping the mesh at a sharp triangle boundary.
Multiplying all coefficients by the same positive constant leaves the sampling distribution unchanged.
The ROI helper assigns weight one to vertices inside an axis-aligned world-space box and optionally applies a linear distance falloff outside it:

```python
import nibabel as nib
import numpy as np
import tractography as tg

aseg = nib.load("aparc+aseg.mgz")
wm_labels = (2, 41, 251, 252, 253, 254, 255)
domain = tg.domain.Image(aseg, include_labels=wm_labels)
domain.boundary.density = tg.domain.boundary.density.from_roi(
    domain.boundary,
    roi=np.array([[-20, -20, -20], [20, 20, 20]]),
    falloff=5.0,
)
seeds = tg.domain.boundary.seed(domain.boundary, n_seeds=1000, rng=42)
```

The helper returns coefficients without mutating the boundary; direct assignment of a custom per-vertex array is also supported.
For label-aware domains, `tg.domain.boundary.density.from_labels(boundary, labels)` returns weights for vertices belonging to faces adjacent to the requested labels.
Shared vertices can give neighboring faces a nonzero interpolated density, so sampling may bleed slightly across label boundaries.
The helper raises `ValueError` when no boundary faces match the requested labels.
For example, after building a white-matter domain from a FreeSurfer segmentation, configure density on the boundary adjacent to the left and right cerebral cortex labels:

```python
domain.boundary.density = tg.domain.boundary.density.from_labels(
    domain.boundary, labels=(3, 42)
)
seeds = tg.domain.boundary.seed(domain.boundary, n_seeds=1000, rng=42)
```

## Save and reuse a configured domain

Save a constructed domain after setting its boundary density or other supported configuration to reuse the resolved tracking domain without repeating construction.
The single-file HDF5 format stores the locator data and current boundary geometry, labels, and density.
It does not retain the original segmentation or mesh, excluded source cells, or the label-selection options used to create the domain.

```python
tg.domain.save(domain, "white-matter-domain.h5")
saved_domain = tg.domain.load("white-matter-domain.h5")
tractogram = tg.tractogram(fod_image, seeds=1000, domain=saved_domain)
```

The saved domain can also be supplied to the tractogram, TOD, or connectome CLI command with `--domain white-matter-domain.h5`.
HDF5 is the canonical persistence format and is not directly visualized by ParaView under this package-specific schema.
To inspect the boundary in ParaView, export its geometry and attached density and labels to VTU:

```python
tg.domain.export_boundary(saved_domain, "white-matter-boundary.vtu")
```

The VTU file is a visualization export of the boundary only; use the HDF5 file to reload the complete tracking domain.

`tg.tractogram`, TOD, and connectome operations that generate boundary starts use this same configured density.
Changing the density changes the starting distribution and therefore the resulting tracking summaries.
Connectome output retains its existing barycentric vertex-weight deposition and is not multiplied by the density a second time.

### Export a boundary and its density

The following example writes a VTU mesh containing the boundary geometry and sampling density as point data.
It uses the iflow white-matter segmentation and assigns a linear density ramp along the superior-inferior world-space axis.

```python
--8<-- "examples/iflow_boundary_density.py"
```

Run the example with `python examples/iflow_boundary_density.py --output-directory output`.
It downloads and caches iflow if needed, then writes `iflow-wm-boundary-density.vtu` to the selected directory.
Use the VTU file in software that supports point-data scalars when you need to inspect or visualize the density values.
The opt-in integration test `pixi run -e cpu test-examples` writes the file under `test-integration/`.

```python
# Generate 1,000 boundary seeds. The optional RNG input makes the sampling
# reproducible on the same OpenCL implementation.
seeds = tg.domain.boundary.seed(domain.boundary, n_seeds=1000, rng=42)

print(seeds[0, :3])
print(seeds[0, 4:7])
```

Pass the returned array directly to `tg.tractogram` or `tg.tracking.tractogram`.
A domain with an empty boundary is rejected because it has no surface to sample.

### Seed next to the postcentral gyrus in a tetrahedral domain

The iflow dataset includes a tetrahedral `aparc+aseg.vtu` mesh with one FreeSurfer `aparc+aseg` label per tetrahedron.
The example below keeps left and right cerebral white matter (labels 2 and 41) as the tracking domain and assigns seeding density to its boundary next to the left and right postcentral gyrus parcels (labels 1022 and 2022).
The postcentral labels identify Desikan–Killiany cortical parcels.

```python
--8<-- "examples/iflow_postcentral_seeding.py"
```

Run the example with `python examples/iflow_postcentral_seeding.py --output-directory output`.
It generates inward-oriented boundary seeds and writes a VTU boundary with density and face labels, plus a six-column text seed file.
The opt-in integration test runs the example with 64 seeds and writes its outputs under `test-integration/`.
