from abc import ABC, abstractmethod
from collections.abc import Sequence
from string import Template
from typing import Any

import numpy as np
import pyopencl.cltypes as clt

from .opencl import BufferAccess, OpenCLRuntime

type Orientations = np.ndarray[tuple[int, int], Any]
type LocalModelValues = np.ndarray[tuple[int, int], np.dtype[clt.float]]

SOFTPLUS_SCALE = 100.0


class BaseLocalModel(ABC):
    """Abstract interface for a local model evaluated at orientations."""

    opencl_model: str

    def __init__(self, n_parameters: int):
        """Initialize the model with its required coefficient count.

        Args:
            n_parameters: Number of parameters used to evaluate the model.
        """
        self.n_parameters = n_parameters

    @abstractmethod
    def get_source(self) -> str:
        """Return OpenCL source defining the local model implementation.

        The source must implement ``local_model_evaluate`` and return the
        model value and its derivatives with respect to theta and phi.

        IMPORTANT: The derivative with respect to phi must be pre-divided
        by ``sin(theta)``.
        """

        return """
        typedef struct {
            float value;
            float dtheta;
            float dphi;
        } ModelValue;
        """


class RealSymmetricSphericalHarmonics(BaseLocalModel):
    """Real symmetric spherical-harmonic model with a softplus output.

    This is the local model used by MRtrix and Dipy for fiber orientation
    distribution estimation. See https://userdocs.mrtrix.org/en/latest/concepts/spherical_harmonics.html

    """

    opencl_model = "MODEL_SYMMETRIC_REAL_SPHERICAL_HARMONICS"

    _PARAMETERS_BY_LMAX = {0: 1, 2: 6, 4: 15, 6: 28, 8: 45}

    def __init__(self, n_parameters: int):
        """Initialize an SH model with a complete even-degree coefficient set.

        Args:
            n_parameters: Coefficient count for ``lmax`` 0, 2, 4, 6, or 8.

        Raises:
            ValueError: If the count is not a supported complete SH basis size.
        """
        if (
            isinstance(n_parameters, (bool, np.bool_))
            or not isinstance(n_parameters, (int, np.integer))
            or n_parameters not in self._PARAMETERS_BY_LMAX.values()
        ):
            raise ValueError(
                "n_parameters must be one of 1, 6, 15, 28, or 45 for "
                "real symmetric SH through lmax 0, 2, 4, 6, or 8."
            )
        super().__init__(n_parameters)

    @classmethod
    def from_lmax(cls, lmax: int) -> "RealSymmetricSphericalHarmonics":
        """Construct the model for a supported maximum even degree.

        Args:
            lmax: Maximum even SH degree, one of 0, 2, 4, 6, or 8.

        Raises:
            ValueError: If ``lmax`` is not a supported even degree.
        """
        if isinstance(lmax, (bool, np.bool_)) or not isinstance(
            lmax, (int, np.integer)
        ):
            supported = ", ".join(str(value) for value in cls._PARAMETERS_BY_LMAX)
            raise ValueError(f"lmax must be one of {supported}.")
        try:
            n_parameters = cls._PARAMETERS_BY_LMAX[lmax]
        except (KeyError, TypeError) as exc:
            supported = ", ".join(str(value) for value in cls._PARAMETERS_BY_LMAX)
            raise ValueError(f"lmax must be one of {supported}.") from exc
        return cls(n_parameters)

    def get_source(self) -> str:
        """Return OpenCL source for evaluating this spherical-harmonic model."""
        return super().get_source() + Template("""
        #include "utils/core.cl"
        #include "utils/spharm.cl"
        #define SOFTPLUS_SCALE $SOFTPLUS_SCALE

        ModelValue local_model_evaluate(float* model, float4 orientation) {
            
            // The helper fills all 45 supported harmonics, even when this
            // model uses only the first 15 coefficients.
            float ylm[45];
            float ylm_dt[45];
            float ylm_dp[45];

            // Pre-compute the spherical harmonics at the point of interest.
            float2 angles = cart2sph(orientation);
            evaluate_sh_dphi_over_sin_theta(angles.x, angles.y, ylm, ylm_dp, ylm_dt);

            ModelValue result = (ModelValue) {0.0f, 0.0f, 0.0f};
            
            // Evaluate the FOD and its derivatives.
            for (uint i = 0; i < $N_PARAMETERS; i++) {
                const float c = model[i];
                result.value += c * ylm[i];
                result.dtheta += c * ylm_dt[i];
                result.dphi += c * ylm_dp[i];
            }

            // Apply the smooth positive softplus transform to the FOD.
            const float d = dsoftplus(result.value, SOFTPLUS_SCALE);
            result.value = softplus(result.value, SOFTPLUS_SCALE);
            result.dtheta = result.dtheta * d;
            result.dphi = result.dphi * d;

            return result;
        }
        """).safe_substitute(
            {
                "N_PARAMETERS": self.n_parameters,
                "SOFTPLUS_SCALE": SOFTPLUS_SCALE,
            }
        )


class DiffusionTensorImaging(BaseLocalModel):
    """Evaluate a symmetric diffusion tensor along each orientation.

    Each parameter row stores the six independent tensor coefficients in
    ``(Dxx, Dyy, Dzz, Dxy, Dxz, Dyz)`` order. The model value is
    ``u.T @ D @ u``. Its output columns contain the value, the derivative
    with respect to the polar angle, and the azimuthal derivative divided
    by ``sin(theta)``.
    """

    opencl_model = "MODEL_DTI"

    def __init__(self):
        super().__init__(6)

    def get_source(self) -> str:
        """Return OpenCL source for evaluating the tensor encoding."""
        return (
            super().get_source()
            + """
#include "utils/core.cl"

ModelValue local_model_evaluate(float* model, float4 orientation) {
    const float4 tensor_dot_u = (float4)(
        model[0] * orientation.x + model[3] * orientation.y + model[4] * orientation.z,
        model[3] * orientation.x + model[1] * orientation.y + model[5] * orientation.z,
        model[4] * orientation.x + model[5] * orientation.y + model[2] * orientation.z,
        0.0f);
    const float2 angles = cart2sph(orientation);
    float st, ct, sp, cp;
    sp = sincos(angles.x, &cp);
    st = sincos(angles.y, &ct);

    const float4 e_theta = (float4)(ct * cp, ct * sp, -st, 0.0f);
    const float4 e_phi = (float4)(-sp, cp, 0.0f, 0.0f);
    ModelValue result;
    result.value = dot(orientation, tensor_dot_u);
    result.dtheta = 2.0f * dot(tensor_dot_u, e_theta);
    result.dphi = 2.0f * dot(tensor_dot_u, e_phi);
    return result;
}
"""
        )


def from_shape(shape: Sequence[int], *, model: str | None = None) -> BaseLocalModel:
    """Create the built-in local model matching a field's coefficient count.

    ``model`` may be ``"auto"``, ``"dti"``, or ``"sh"``. Automatic
    selection maps six coefficients to DTI and recognizes supported SH counts.
    Use ``model="sh"`` to explicitly select the six-coefficient ``lmax=2``
    SH layout. The returned model provides the OpenCL identifier used by
    kernels that need compile-time dispatch.

    Args:
        shape: Field shape whose final dimension is the coefficient count.
        model: Optional model choice: ``"auto"``, ``"dti"``, or ``"sh"``.

    Raises:
        ValueError: If the shape is empty or the choice is unsupported or
            incompatible with the coefficient count.
    """
    if len(shape) == 0:
        raise ValueError("A local-model shape must include a coefficient dimension.")

    n_parameters = shape[-1]
    if model is None:
        model = "auto"
    if model not in {"auto", "dti", "sh"}:
        raise ValueError("model must be one of 'auto', 'dti', or 'sh'.")

    if model == "dti":
        if n_parameters != 6:
            raise ValueError("DTI model selection requires exactly 6 coefficients.")
        return DiffusionTensorImaging()
    if model == "sh":
        return RealSymmetricSphericalHarmonics(n_parameters)

    if n_parameters == 6:
        return DiffusionTensorImaging()
    if n_parameters in {1, 15, 28, 45}:
        return RealSymmetricSphericalHarmonics(n_parameters)
    raise ValueError(
        "Automatic model selection supports DTI with 6 coefficients and SH "
        "counts 1, 15, 28, and 45."
    )


def evaluate(
    model: BaseLocalModel,
    parameters: np.ndarray,
    orientations: Orientations,
    runtime: OpenCLRuntime | None = None,
) -> LocalModelValues:
    """Evaluate a local model at multiple orientations using OpenCL.

    Args:
        model: Local model providing the OpenCL implementation.
        parameters: Model coefficients with one row per orientation and shape
                (n_orientations, n_parameters).
        orientations: Array of shape (n_orientations, 3) containing the
                      xyz coordinates of the orientations.
        runtime: Optional runtime to reuse. A runtime is created when omitted.

    Returns:
        For non-empty input, an array with one row per orientation and
        columns for the model value, theta derivative, and phi derivative
        divided by ``sin(theta)``. For empty input, this function
        returns an empty array of shape ``(0, 3)``.
    """

    # Stop early on empty orientations.
    n_orientations = orientations.shape[0]
    if n_orientations == 0:
        return np.empty((0, 3), dtype=clt.float)
    if runtime is None:
        runtime = OpenCLRuntime()

    # Create the OpenCL program from the domain source.
    source = model.get_source() + Template("""
    __kernel void evaluate(
        __global const float* model,
        __global const float4* orientations,
        uint n_orientations,
        __global float* results)
    {
        uint gid = get_global_id(0);
        if (gid >= n_orientations) return;

        float tmp[$N_PARAMETERS];
        for (int i = 0; i < $N_PARAMETERS; ++i) {
            tmp[i] = model[gid * $N_PARAMETERS + i];
        }
        ModelValue mv = local_model_evaluate(tmp, orientations[gid]);
        results[gid * 3 + 0] = mv.value;
        results[gid * 3 + 1] = mv.dtheta;
        results[gid * 3 + 2] = mv.dphi;
    }
    """).safe_substitute({"N_PARAMETERS": model.n_parameters})

    # Create the OpenCL buffer for the model parameters.
    parameters_data = np.ascontiguousarray(parameters, dtype=clt.float)
    model_buffer = runtime.buffer_from_array(parameters_data, BufferAccess.READ_ONLY)

    # Orientations are stored as a 2D array of shape (n_orientations, 3).
    orientations_data = np.zeros((n_orientations, 4), dtype=clt.float)
    orientations_data[:, :3] = orientations
    orientations_buffer = runtime.buffer_from_array(
        orientations_data, BufferAccess.READ_ONLY
    )

    # Prepare the results buffer.
    result = np.empty((n_orientations, 3), dtype=clt.float)
    results_buffer = runtime.allocate_buffer(result.nbytes)
    args = [
        model_buffer,
        orientations_buffer,
        clt.uint(n_orientations),
        results_buffer,
    ]

    # Run and transfer the results back to the host.
    program = runtime.build_program(source)
    program.evaluate(runtime.queue, (n_orientations,), None, *args)
    runtime.copy_from_buffer(results_buffer, result, is_blocking=True)

    return result
