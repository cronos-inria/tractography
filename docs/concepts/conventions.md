# Conventions

This page collects conventions that apply across the documented tracking workflows. If a convention is specific to one representation or algorithm, see its dedicated page.

## Coordinates and units

The public tractogram workflow returns streamlines in RAS+ world coordinates measured in millimeters. Seed positions, directions, domains, and fields supplied to the lower-level tracking function must use compatible coordinates. See [Tractograms](../user/tractograms.md).

Orientation vectors are Cartesian directions with three components. Tracking algorithms assume unit orientations when interpreting angular updates and step lengths.

## Array layouts

- A seed array has shape `(n_seeds, 8)`. Each row stores a homogeneous position `(x, y, z, 1)` followed by a homogeneous direction `(dx, dy, dz, 0)`.
- A six-coefficient tensor uses the order `Dxx`, `Dyy`, `Dzz`, `Dxy`, `Dxz`, `Dyz`.
- The documented spherical-harmonic tracking model uses 45 coefficients for a real symmetric basis through even degree `lmax=8`.
- A local-model evaluation returns value, polar-angle derivative, and azimuth derivative divided by `sin(theta)` in three columns.

See [Local Models](local-models.md), [Diffusion Tensor Imaging](diffusion-tensor-imaging.md), and [Real Symmetric Spherical Harmonics](local-spherical-harmonics.md) for details.

## Reproducibility

Seed-generation and tracking APIs that accept `rng` support an integer seed, a `numpy.random.Generator`, or `None`. When stochastic algorithms are used, the RNG configured on the algorithm is distinct from the `rng` used to generate boundary seeds. Set both sources when a workflow needs reproducibility throughout. See [Tractograms](../user/tractograms.md).
