# Tractograms

Tracking turns seed positions and directions into streamlines by repeatedly evaluating a local model and updating each direction.
For most workflows, use the public `tg.tractogram` function, which adapts image inputs and a `BaseAlgorithm` instance to the shared low-level tracker in `tractography.tracking`.
For algorithm classes and update parameters, see [Base Algorithm](../developer/algorithm-interface.md) and [Transport Orientation Algorithm](../concepts/transport-algorithm.md).
For the tracking region and the field supplying local-model coefficients, see [Domains](domains.md) and [Fields](fields.md).

## Generate a tractogram

The public function accepts a field or FOD image, an optional domain, an optional algorithm, and a seed array or seed count.
Seed arrays must have shape `(n_seeds, 8)` and use the canonical layout `(x, y, z, 1, dx, dy, dz, 0)`.
Directions are normalized before tracking.
Text seed files retain a six-column position-and-direction format, which `tg.seeds.load` converts to the canonical eight-column array.
Pass `rng=` to control generated boundary seeds with an integer, `numpy.random.Generator`, or `None`.
This boundary RNG is independent of the algorithm RNG supplied when constructing `Diffusion` or `Probabilistic`.
If the domain is omitted, nonzero image-field voxels define it; a `tg.domain.Image` or `tg.domain.Tetrahedral` instance can also be passed directly, as described in [Domains](domains.md).
If the algorithm is omitted, transport is used with the local model selected automatically from the field's coefficient count, as described in [Local Models](local-models.md).
OpenCL operations create a runtime automatically.
To reuse a device context across seed generation and tracking calls, create `tg.opencl.OpenCLRuntime()` and pass it with `runtime=`.
The example assumes `fod` and `white_matter` are compatible NIfTI images.
See [Getting Started](getting-started.md) for a complete example that loads these inputs, runs tracking, and saves the result.

```python
import tractography as tg

model = tg.local.RealSymmetricSphericalHarmonics(fod.shape[-1])
algorithm = tg.algorithm.Transport(model, step_size=0.001, gamma=1.0)
domain = tg.domain.Image(white_matter)
tractogram = tg.tractogram(
    fod,
    100,
    domain,
    algorithm,
    save_at=0.25,
    maximum_streamline_length=300.0,
    batch_size=100,
)
```

For example, sample boundary seeds and track them with one reused runtime:

```python
runtime = tg.opencl.OpenCLRuntime()
domain = tg.domain.Image(white_matter)
seeds = tg.domain.boundary.seed(domain.boundary, 100, runtime=runtime)
tractogram = tg.tractogram(fod, seeds, domain, algorithm, runtime=runtime)
```

`minimum_streamline_length` retains a track only when its propagated distance reaches the requested threshold.
This criterion is based on successful integration steps, not on the number of saved points, so it is independent of `save_at`.
The returned NiBabel `Tractogram` contains streamlines in RAS+ millimeter coordinates.
The `BaseAlgorithm` instance controls orientation updates and the integration step.
`save_at`, `maximum_streamline_length`, `minimum_streamline_length`, and `batch_size` are explicit function options.
`batch_size` bounds each low-level tracking call, while the returned tractogram is accumulated in memory.
Use it if the tractogram does not fit in GPU memory.
The optional `domain` argument supplies the tracking domain; otherwise, the nonzero FOD voxels define it.
The Python function returns an in-memory tractogram.
The CLI can write `.trx` output incrementally in configured seed batches, without collecting the entire tractogram in RAM.
The tracking CLI accepts `--rng INTEGER` to make generated boundary seeds and stochastic algorithm updates reproducible.

## Generate a track-orientation distribution

Use `tg.tod` to accumulate track orientations as real spherical-harmonic coefficients on an image grid.
By default, each voxel stores the existing 45-coefficient symmetric basis through degree 8.
Set `symmetric=False` to store all degrees 0 through 8 in 81 coefficients, including odd-degree terms that distinguish opposite directions.
The output order is degree-major, with `m=-l` through `m=l` within each degree and the real-basis signs described in [Conventions](../concepts/conventions.md#array-layouts).
The asymmetric output option changes only TOD output and does not change tracking field interpretation or the supported local models.
Per-voxel normalization remains enabled by default and can be disabled with `normalize=False`.
Set `minimum_streamline_length` to omit tracks that propagate less than the requested distance before contributing to TOD.

```python
tod = tg.tod(fod, n_seeds=100_000, symmetric=False)
```

The CLI supports the same output layout with `--asymmetric` and retains normalized output unless `--unnormalized` is supplied.

## Low-level tracking function

`tractography.tracking.tractogram` is a lower-level OpenCL function for combining a `BaseAlgorithm`, `BaseDomain`, `BaseField`, and seed array directly.
Unlike `tg.tractogram`, it does not adapt image inputs, and it accepts only canonical eight-column seed arrays.
Its positional order follows the public API: `field`, `seeds`, `domain`, then `algorithm`.
The low-level TOD and connectome functions likewise begin with `field`, `n_seeds`, `domain`, and `algorithm`.
Low-level TOD additionally requires the output-grid `image` as its fifth positional argument, while `tg.tod` derives that grid from its field or domain.

The `seeds` argument must have shape `(n_seeds, 8)`.
Rows contain homogeneous positions `(x, y, z, 1)` and directions `(dx, dy, dz, 0)`.
Directions are checked for finite, non-zero length and normalized before tracking.
Positions, directions, the domain, and the field must use compatible coordinates.
The field's parameter count must match the algorithm's local model parameter count.

The tracking kernels for `tg.tractogram`, `tg.tod`, and `tg.connectome` share the same step limit: `floor(maximum_streamline_length / algorithm.step_size)`.
`maximum_streamline_length` (default `300.0`) must be at least `save_at` for tractogram tracking.
`tg.tractogram` includes the initial seed position and saves subsequent points at intervals of `save_at` (default `1.0`).
Its storage capacity is computed separately as `floor(maximum_streamline_length / save_at) + 1` points, including the initial seed.
The step limit can prevent the final saved point from reaching the requested maximum distance when the step and save intervals do not align.
Streamlines can terminate earlier when tracking leaves the domain or field.

For example, after constructing compatible `algorithm`, `domain`, and `field` objects, pass an array from `tg.domain.boundary.seed(domain.boundary, ...)` or a caller-supplied seed array directly:

```python
from tractography.tracking import tractogram as track

result = track(field, seeds, domain, algorithm, save_at=1.0)
```

This lower-level function creates a runtime when omitted. Pass `runtime=` to reuse an existing `tg.opencl.OpenCLRuntime`.
