# Base Algorithm

`tg.algorithm.BaseAlgorithm` is the abstract interface for classes that update fiber orientations from local-model data.
`tg.algorithm.Algorithm` is the enum used by the command-line interface to select an orientation algorithm.
For the built-in orientation updaters, see [Transport](../concepts/transport-algorithm.md), [Diffusion](../concepts/diffusion-algorithm.md), and [Deterministic](../concepts/deterministic-algorithm.md).

## Interface

A concrete subclass initializes the base class with a `tg.local.BaseLocalModel` and implements two methods:

- `get_source()` returns OpenCL source for the algorithm-specific orientation update.
- `get_args()` returns the scalar OpenCL arguments, in the order expected by the source.
- `get_rng_seed()` provides a host seed for device-side per-work-item random-state initialization. Stateless algorithms may use the default implementation.

`BaseAlgorithm` validates and stores a finite, positive `step_size` in field-coordinate units, used by tracking to advance positions and enforce distance limits.
This requirement applies even when the orientation update itself does not use the step size.

The `local_models` array contains one row of model parameters per orientation and has shape `(n_orientations, local_model.n_parameters)`.
The `orientations` array has shape `(n_orientations, 3)`, with Cartesian directions in each row.
The OpenCL update returns updated directions with the same shape.
The tracking kernels assume valid finite, unit-length directions and do not check updated directions for finiteness or length.

## Implementing a subclass

The OpenCL source returned by `get_source()` is combined with a generated kernel that expects these definitions:

- `ALGORITHM_ARGS` declares the scalar kernel arguments.
- `ALGORITHM_BUILD(a)` constructs the algorithm state named `a` from those arguments.
- `Algorithm` is the state type used by the update function.
- `algorithm_update_orientation(Algorithm, float*, float4, uint2*)` returns the updated `float4` orientation for one local model. The pointer refers to that work item's private RNG state and may be unused by stateless algorithms.

The `Algorithm` struct must include a `float step_size` member because the generated tracking kernels access `algorithm.step_size` for propagation and distance accounting.
Declare the corresponding scalar as the first entry in `ALGORITHM_ARGS`, initialize the struct member in `ALGORITHM_BUILD(a)`, and return the same value as the first item from `get_args()`.
Keep these declarations aligned even if the orientation-update function does not read `algorithm.step_size`.

The order and types returned by `get_args()` must match `ALGORITHM_ARGS`.
The generated kernels append a `uint` RNG seed and initialize a private state for each work item before calling the update function.
The update function receives a pointer to one row of local-model parameters.
The associated model source must provide the `ModelValue` type and `local_model_evaluate` function, as described in [Local Models](../concepts/local-models.md).

The module-level `tg.algorithm.update_orientation(algorithm, local_models, orientations)` function executes the OpenCL implementation, validates the local-model array shape, and returns an empty `(0, 3)` float32 array without starting OpenCL when no orientations are supplied.
The function creates an OpenCL runtime for non-empty inputs when one is not supplied. Pass `runtime=` to reuse an existing `tg.opencl.OpenCLRuntime`.
CPU reference implementations used to test the built-in algorithms live in `test.test_src.algorithm_reference` and are not part of the production API.