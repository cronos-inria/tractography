# Domains

Domains define where tractography is allowed to proceed.
`tg.domain.BaseDomain` describes the interface that domain implementations provide.
`tg.domain.Image` is one built-in implementation, using the nonzero voxels of a 3D image by default, and other implementations can represent different kinds of regions.

## Domain interface

A domain implementation provides `get_source()` and `get_args(runtime)` to make its locator available to an OpenCL kernel.
`tg.domain.locate(domain, points, hints=None)` runs that locator on OpenCL and returns one domain-specific integer ID per point, using `-1` for points outside the domain.
IDs may be passed back as `hints` for a subsequent query.
`tg.domain.contains(domain, points)` is the Boolean OpenCL convenience function.
CPU locator implementations are test references in `test.test_src.domain_reference`, not methods on the public domain classes.

Domains also provide a boundary mesh to `BaseDomain`, represented by a `Trimesh` subclass with validated per-vertex density state.
An optional integer label per boundary face records the region on the opposite side of the domain boundary and is retained as host-side metadata.
The density defaults to one and is interpreted as a piecewise-linear scalar field over the boundary triangles.
The shared OpenCL sampler chooses triangles in proportion to integrated density mass (triangle area times the mean vertex density), samples barycentric coordinates from the linear field, and points seed orientations inward.
Boundary triangle winding must therefore produce outward-facing normals.
Use `tg.domain.boundary.seed(domain.boundary, n_seeds, rng=None)` to generate an `(n_seeds, 8)` float32 array from that boundary.
Sampling runs on OpenCL and creates a runtime when one is not supplied. Pass `runtime=` to `tg.domain.boundary.seed` or `tg.domain.contains` to reuse an existing `tg.opencl.OpenCLRuntime`.
Pass an integer, `numpy.random.Generator`, or `None` as `rng` to control reproducibility. A count of zero returns an empty array with shape `(0, 8)`.

For a user-facing example, see [Domains](../user/domains.md).

## Tetrahedral domains

`tg.domain.Tetrahedral(vertices, tetrahedra)` defines a domain from NumPy arrays of world-space vertices with shape `(n_vertices, 3)` and integer connectivity with shape `(n_tetrahedra, 4)`.
Optional `labels` provides one integer label per input tetrahedron, and `include_labels` selects cells that belong to the domain.
The constructor validates finite coordinates, indices, distinct vertices per cell, non-degenerate tetrahedra, duplicate cells, and faces shared by no more than two tetrahedra.
It does not tetrahedralize input points or resolve overlapping or non-conforming cells. Supply a conforming mesh whose tetrahedra do not overlap except at shared faces, edges, or vertices.

Location uses barycentric coordinates and returns the matching tetrahedron index.
A previously returned ID can be supplied as a hint, which is tested first, followed by tetrahedra sharing one of its faces.
If those checks fail, OpenCL location traverses a bounding-volume hierarchy over tetrahedron bounds.
The face-neighbor checks accelerate local movement through a conforming mesh, and the fallback handles longer steps and points that cross multiple cells.
Outside points are rejected after the hierarchy search.
The OpenCL implementation accepts points within an absolute world-space distance of `1e-4` from a tetrahedron face, including points on its surface.
The CPU test reference uses a linear fallback and the same tolerance to support parity tests.

The domain boundary is extracted from faces belonging to one included tetrahedron and no other included tetrahedron.
Faces shared by two included tetrahedra are omitted, while a face next to an excluded tetrahedron is retained and receives the excluded cell's label.
When input cell labels are supplied, original exterior faces receive label `0`.
Each retained face is oriented away from its included tetrahedron, which points exterior normals outward and cavity normals into the cavity.
The resulting boundary is used for surface sampling and tracking endpoint intersections.

## Domain persistence

`tg.domain.save` and `tg.domain.load` persist the resolved state of built-in image and tetrahedral domains in a versioned HDF5 schema.
The image representation stores its binary locator mask and world-to-voxel transform, while the tetrahedral representation stores selected vertices, compact connectivity, labels, and source-cell indices.
Both store boundary vertices and face order, optional face labels, and mutable vertex density.
BVHs, OpenCL buffers, cumulative sampling masses, and other derived caches are rebuilt when loading.
The file does not preserve constructor provenance or omitted source segmentation and cells.
`tg.domain.export_boundary` writes only a visualization-oriented VTU mesh and is not a substitute for the complete HDF5 domain file.