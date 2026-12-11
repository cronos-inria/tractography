# Deterministic Orientation Algorithm

`tg.algorithm.Deterministic` is a `tg.algorithm.BaseAlgorithm` implementation that iteratively seeks a nearby maximum of a local model on the unit sphere.
It is an orientation-update component, not the `tg.algorithm.Algorithm.DETERMINISTIC` tracking workflow selector.
For the shared subclass interface, see the [Developer Guide](../developer/algorithm-interface.md).

## Configure and update orientations

Construct a `Deterministic` instance with a local model:

```python
import numpy as np
import tractography as tg

model = tg.local.RealSymmetricSphericalHarmonics(n_parameters=45)
algorithm = tg.algorithm.Deterministic(model)

local_models = np.zeros((1, model.n_parameters), dtype=np.float32)
local_models[0, 0] = 1.0
orientations = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)

# OpenCL implementation. Requires a working OpenCL runtime.
updated_opencl = tg.algorithm.update_orientation(
    algorithm, local_models, orientations
)
```

The default iteration limit is 10 and the tolerance is `1e-5`.
The OpenCL update angle is capped at approximately 28.65 degrees by default, equivalent to the previous 0.5-radian cap.
Angle limits use degrees throughout the public API, and `max_angle` is the shared parameter name for probabilistic and deterministic orientation limits.
Set the iteration and optimizer options with `max_iterations`, `tolerance`, and `max_angle`.
`max_iterations` must be a non-negative integer, `tolerance` must be finite and positive, and `max_angle` must be in `(0, 180]` degrees.
The NumPy implementation uses `max_iterations` and `tolerance`; `max_angle` only affects OpenCL.
The inherited `step_size` attribute is a propagation distance in field-coordinate units and is not used by either orientation update.

## Update rule

The production OpenCL update builds a tangent frame at the current orientation and uses the model-provided gradient directly.
The model's azimuthal derivative is already divided by $\sin(\theta)$, so it multiplies the unit azimuth tangent directly.
OpenCL estimates the Hessian by finite differences of the gradient at nearby directions.
When the Hessian is negative definite, it uses the Newton-ascent direction. Otherwise it uses a fixed small gradient-ascent step.
It limits the angular update using `max_angle`, converts the degree value to radians internally, applies the spherical exponential map, and backtracks to accept only a step that increases the model value.
The test-only CPU reference minimizes the negative model value with SciPy's SLSQP optimizer, constrains directions to unit length, and supplies the analytic gradient from the local model.
The two implementations are algorithmically distinct, but both seek a nearby local maximum for each corresponding model and input orientation.

The OpenCL update is performed independently for each matching row of `local_models` and `orientations`.
The CPU reference implementation is maintained in the test suite and is not part of the production API.