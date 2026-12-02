# Local Models

A local model maps the coefficients stored at a point, typically in a [field](fields.md), to a value and orientation derivatives for a given fiber direction.
`tg.tractogram` selects a built-in model automatically from the field's coefficient count; the [Concepts guide](../concepts/local-models.md) describes the coefficient layouts and the evaluation interface in detail.
Construct a model explicitly when using an algorithm directly or the lower-level tracking function described in [Tractograms](tractograms.md).

## Real symmetric spherical harmonics

`tg.local.RealSymmetricSphericalHarmonics(n_parameters)` represents a fiber orientation distribution (FOD) with real, symmetric spherical-harmonic coefficients, using the same basis as [DIPY](https://dipy.org/) and [MRtrix3](https://www.mrtrix.org/).
The tracking kernels currently support `n_parameters=45`, corresponding to maximum even degree `lmax=8`.

```python
import tractography as tg

model = tg.local.RealSymmetricSphericalHarmonics(45)
```

See [Real Symmetric Spherical Harmonics](../concepts/local-spherical-harmonics.md) for the basis definition and the positivity transform applied to the evaluated value.

## Diffusion tensor imaging

`tg.local.DiffusionTensorImaging()` represents a symmetric diffusion tensor with six coefficients, ordered `Dxx`, `Dyy`, `Dzz`, `Dxy`, `Dxz`, `Dyz`.
It takes no constructor arguments.

```python
import tractography as tg

model = tg.local.DiffusionTensorImaging()
```

See [Diffusion Tensor Imaging](../concepts/diffusion-tensor-imaging.md) for the directional value computed from the tensor.

## Automatic model selection

`tg.local.from_shape(shape)` returns the built-in model matching the last dimension of a field's coefficient shape: `DiffusionTensorImaging` for six coefficients, `RealSymmetricSphericalHarmonics` for 45 coefficients.
`tg.tractogram` calls this function internally when no algorithm is supplied. Other coefficient counts raise `ValueError`.

```python
model = tg.local.from_shape(fod.shape)
```
