# Local Models

A local model maps the coefficients stored at a point, typically in a [field](fields.md), to a value and orientation derivatives for a given fiber direction.
`tg.tractogram`, `tg.tod`, and `tg.connectome` select a built-in model automatically from the field's coefficient count unless `model=` is supplied; the [Concepts guide](../concepts/local-models.md) describes the layouts and evaluation interface.
Construct a model explicitly when using an algorithm directly or the lower-level tracking function described in [Tractograms](tractograms.md).

## Real symmetric spherical harmonics

`tg.local.RealSymmetricSphericalHarmonics(n_parameters)` represents a fiber orientation distribution (FOD) with real, symmetric spherical-harmonic coefficients, using the same basis as [DIPY](https://dipy.org/) and [MRtrix3](https://www.mrtrix.org/).
Supported complete bases have `n_parameters` equal to 1, 6, 15, 28, or 45, corresponding to maximum even degrees `lmax=0`, 2, 4, 6, or 8.
Automatic model selection treats six coefficients as DTI.
Although the built-in SH implementation can evaluate six coefficients through `lmax=2`, that layout is not expected for tracking data and can be requested explicitly with `model="sh"`.

```python
import tractography as tg

model = tg.local.RealSymmetricSphericalHarmonics(45)
low_order_model = tg.local.RealSymmetricSphericalHarmonics.from_lmax(4)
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

`tg.local.from_shape(shape, model="auto")` infers the model from the last dimension of a field's coefficient shape.
Automatic selection chooses DTI for six coefficients and SH for counts 1, 15, 28, and 45.
Use `model="sh"` only when six coefficients intentionally represent SH through `lmax=2`, or pass `model=` to a public tracking function when it constructs the default transport algorithm.
Supplying an algorithm instance selects its own local model, so do not also pass `model=`.
The CLI tracking commands provide the equivalent `--model {auto,dti,sh}` option.

```python
model = tg.local.from_shape(fod.shape, model="sh")
```
