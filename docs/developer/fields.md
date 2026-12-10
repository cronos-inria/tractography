# Fields

Fields provide local model parameters at world-space points.
`tg.field.BaseField` defines the interface that field implementations provide.
The built-in `tg.field.Image` implementation reads parameter vectors from a 4D image.

## Field interface

A field implementation provides `get_source()` and `get_args(runtime)` to make its data available to an OpenCL kernel.
The OpenCL source must define the `FIELD_ARGS` and `FIELD_BUILD` macros, the `Field` struct, and the `field_evaluate` function.
`tg.field.evaluate(field, points)` evaluates world-space coordinates with shape `(n_points, 3)` and returns one row of field values per point.
The NumPy image-field reference is kept in `test.test_src.field_reference` for tests and is not part of the production field API.

For a user-facing example, see [Fields](../user/fields.md).

OpenCL evaluation creates a runtime when one is not supplied. Pass `runtime=` to `tg.field.evaluate` to reuse a `tg.opencl.OpenCLRuntime` across operations.