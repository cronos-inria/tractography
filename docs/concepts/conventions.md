# Conventions

This page collects conventions that apply across the documented tracking workflows. If a convention is specific to one representation or algorithm, see its dedicated page.

## Coordinates and units

The public tractogram workflow returns streamlines in RAS+ world coordinates measured in millimeters. Seed positions, directions, domains, and fields supplied to the lower-level tracking function must use compatible coordinates. See [Tractograms](../user/tractograms.md).

Orientation vectors are Cartesian directions with three components. Tracking algorithms assume unit orientations when interpreting angular updates and step lengths.

## Array layouts

- A seed array has shape `(n_seeds, 8)`. Each row stores a homogeneous position `(x, y, z, 1)` followed by a homogeneous direction `(dx, dy, dz, 0)`.
- Automatic model selection treats six coefficients as a tensor ordered `Dxx`, `Dyy`, `Dzz`, `Dxy`, `Dxz`, `Dyz`.
- The six-coefficient real symmetric SH layout through `lmax=2` is available only through explicit model selection and is not expected for tracking data.
- Complete real symmetric SH bases use 1, 6, 15, 28, or 45 coefficients for even maximum degrees `lmax=0`, 2, 4, 6, or 8.
- TOD output uses that same 45-coefficient symmetric basis by default; `symmetric=False` instead writes 81 real coefficients for every degree from 0 through 8.
- Spherical-harmonic TOD coefficients are degree-major, with orders `m=-l` through `m=l` within each degree; negative orders use `sqrt(2) * imag(Y_l^|m|)`, zero order uses `real(Y_l^0)`, and positive orders use `sqrt(2) * real(Y_l^m)`.
- Asymmetric TOD output does not change the supported tracking input fields or local-model interpretation.
- A local-model evaluation returns value, polar-angle derivative, and azimuth derivative divided by `sin(theta)` in three columns.

See [Local Models](local-models.md), [Diffusion Tensor Imaging](diffusion-tensor-imaging.md), and [Real Symmetric Spherical Harmonics](local-spherical-harmonics.md) for details.

## Reproducibility

Seed-generation and tracking APIs that accept `rng` support an integer seed, a `numpy.random.Generator`, or `None`. When stochastic algorithms are used, the RNG configured on the algorithm is distinct from the `rng` used to generate boundary seeds. Set both sources when a workflow needs reproducibility throughout. See [Tractograms](../user/tractograms.md).
