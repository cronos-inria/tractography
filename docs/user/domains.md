# Domains

A domain defines where tractography is allowed to proceed and where it must stop.
Note that it is completely independent of the [local model](local-models.md) and [field](fields.md) that is used to propagate streamlines.
`tg.domain.Image` and `tg.domain.Tetrahedral` are the two built-in implementations, using the nonzero voxels of a 3D image or a tetrahedral mesh respectively.
These classes are numerical representations of the mathematical concept of a domain presented in the [Concepts guide](../concepts/domain.md) (to come).
See the [Developer Guide](../developer/domains.md) for the general domain interface shared by both.

## Image domains

`tg.domain.Image` accepts a 3D NiBabel spatial image, such as a NIfTI or MGZ image.
Every nonzero voxel is considered inside the domain, and the image affine is used to relate voxel coordinates to world coordinates.
Images with any number of dimensions other than three raise `ValueError`.

A common source of such an image is a FreeSurfer anatomical segmentation.
The example below builds a white-matter domain from `aparc+aseg.mgz` by selecting the left and right cerebral white-matter labels (2 and 41) along with the five corpus callosum labels (251–255):

```python
import nibabel as nib
import numpy as np
import tractography as tg

aseg = nib.load("aparc+aseg.mgz")
aseg_data = np.asarray(aseg.dataobj)

# Left/right cerebral white matter, plus the corpus callosum labels.
wm_labels = (2, 41, 251, 252, 253, 254, 255)
wm_mask = np.isin(aseg_data, wm_labels).astype(np.uint8)
wm_image = nib.Nifti1Image(wm_mask, aseg.affine)

domain = tg.domain.Image(wm_image)
```

### Test points for membership

Points are mapped to the nearest voxel using the inverse image affine.
Points outside the image bounds or in a zero-valued voxel are outside the domain.

```python
# A voxel known to be inside the white-matter mask, and the image corner,
# which is outside it.
wm_voxel = np.argwhere(wm_mask)[0]
corner_voxel = (0, 0, 0)
points = nib.affines.apply_affine(
    wm_image.affine, np.array([wm_voxel, corner_voxel])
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
import numpy as np
import tractography as tg

domain = tg.domain.Image(wm_image)
domain.boundary.density = tg.domain.boundary.density.from_roi(
    domain.boundary,
    roi=np.array([[-20, -20, -20], [20, 20, 20]]),
    falloff=5.0,
)
seeds = tg.domain.boundary.seed(domain.boundary, n_seeds=1000, rng=42)
```

The helper returns coefficients without mutating the boundary; direct assignment of a custom per-vertex array is also supported.
`tg.tractogram`, TOD, and connectome operations that generate boundary starts use this same configured density.
Changing the density changes the starting distribution and therefore the resulting tracking summaries.
Connectome output retains its existing barycentric vertex-weight deposition and is not multiplied by the density a second time.

```python
# Generate 1,000 boundary seeds. The optional RNG input makes the sampling
# reproducible on the same OpenCL implementation.
seeds = tg.domain.boundary.seed(domain.boundary, n_seeds=1000, rng=42)

print(seeds[0, :3])
print(seeds[0, 4:7])
```

Pass the returned array directly to `tg.tractogram` or `tg.tracking.tractogram`.
A domain with an empty boundary is rejected because it has no surface to sample.
