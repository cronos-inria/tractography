# Concepts, Theory & Conventions

This section explains the models and orientation-update algorithms used by tractography, along with conventions shared across the package.

## Models

- [Domain](domain.md) — the mathematical concept underlying `tg.domain.Image` and `tg.domain.Tetrahedral`.
- [Diffusion Tensor Imaging](diffusion-tensor-imaging.md) — tensor representation and directional evaluation.
- [Real Symmetric Spherical Harmonics](local-spherical-harmonics.md) — FOD representation, basis evaluation, and positivity transform.
- [Local Models](local-models.md) — how model coefficients are used during tracking.

## Orientation-update algorithms

- [Transport](transport-algorithm.md)
- [Diffusion](diffusion-algorithm.md)
- [Deterministic](deterministic-algorithm.md)
- [Probabilistic](probabilistic-algorithm.md)

Implementation requirements for custom orientation algorithms are documented in the [Developer Guide](../developer/algorithm-interface.md).

## Conventions

See [Conventions](conventions.md) for coordinate, unit, array-layout, and reproducibility conventions used by the documented workflows.
