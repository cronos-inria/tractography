# Local Models

A local model maps the coefficients at a location to a value for a given fiber orientation.
Tracking uses that value and its orientation derivatives to choose and update streamline directions.
The model coefficients are typically stored in a [field](../developer/fields.md), such as the 4D image described in [Fields](../user/fields.md).

## Models used during tracking

The tracking kernels support diffusion tensors and real symmetric spherical harmonics.
Choose a model explicitly when constructing a local model or when the public API constructs its default algorithm with `model=`.
The CLI commands for tractogram, connectome, and TOD accept the same choice through `--model {auto,dti,sh}`.

- Six coefficients are treated as a diffusion tensor by automatic selection, with order `Dxx`, `Dyy`, `Dzz`, `Dxy`, `Dxz`, `Dyz`.
  Select `model="sh"` only when the data intentionally use the six-coefficient SH basis through `lmax=2`.
  The directional value is the quadratic form `uᵀ D u`, where `u` is a unit orientation vector.
- Real symmetric SH counts of 1, 15, 28, and 45 represent complete bases through maximum even degrees `lmax=0`, 4, 6, and 8, respectively, and are selected automatically.
  The coefficients are evaluated against the real spherical-harmonic basis and transformed to a positive value.

Other coefficient counts are unsupported by the built-in models and raise `ValueError` during model selection.
An explicitly supplied algorithm uses its own local model and must have the same coefficient count as the field.

## Evaluation interface

`tg.local.BaseLocalModel` describes a local model that can be evaluated at Cartesian orientations.
The built-in `tg.local.RealSymmetricSphericalHarmonics` implementation is documented in [Real Symmetric Spherical Harmonics](local-spherical-harmonics.md).
The built-in `tg.local.DiffusionTensorImaging` implementation is documented in [Diffusion Tensor Imaging](diffusion-tensor-imaging.md).

The module-level `tg.local.evaluate(model, parameters, orientations)` evaluates a model with OpenCL.
NumPy reference implementations for the built-in models are maintained in `test.test_src.local_reference` and are not part of the production API.
`orientations` is an array of shape `(n_orientations, 3)`, with one Cartesian `(x, y, z)` direction per row.
For spherical-harmonic evaluation, each direction should be a nonzero vector. Its azimuth and polar angle are derived from its Cartesian coordinates.
`parameters` is the model's one-dimensional coefficient array.

The OpenCL evaluation returns a float32 array of shape `(n_orientations, 3)`.
Its columns are the model value, the derivative with respect to the polar angle `theta`, and the derivative with respect to azimuth `phi` divided by `sin(theta)`.
For an empty orientation array, the result has shape `(0, 3)`.
The OpenCL function requires an available OpenCL runtime.

A custom `BaseLocalModel` implementation supplies OpenCL source defining `local_model_evaluate(model, orientation)`, which receives a `float4` Cartesian orientation and returns a `ModelValue` containing the value and angular derivatives.
The `phi` derivative must be pre-divided by `sin(theta)` to match the tracking kernels' orientation-coordinate convention.