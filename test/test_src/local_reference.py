"""NumPy reference implementations for built-in local models."""

import numpy as np
import pyopencl.cltypes as clt
from scipy.special import expit

from tractography.local import (
    SOFTPLUS_SCALE,
    DiffusionTensorImaging,
    RealSymmetricSphericalHarmonics,
)
from tractography.utils import cart2sph, ishtmtx


def evaluate(model, parameters, orientations):
    """Evaluate a built-in model using its NumPy test reference."""
    if isinstance(model, RealSymmetricSphericalHarmonics):
        return evaluate_spherical_harmonics(model, parameters, orientations)
    if isinstance(model, DiffusionTensorImaging):
        return evaluate_diffusion_tensor(parameters, orientations)
    raise TypeError(f"Unsupported local model type: {type(model).__name__}.")


def evaluate_spherical_harmonics(model, parameters, orientations):
    """Evaluate SH values and angular derivatives using NumPy."""
    if orientations.shape[0] == 0:
        return np.empty((0, 3), dtype=clt.float)

    phi, theta, _ = cart2sph(*orientations.T)
    matrix, matrix_derivatives = ishtmtx(phi, theta, model.n_parameters)
    value = np.einsum("ij,ij->i", matrix, parameters)
    derivative = expit(SOFTPLUS_SCALE * value)
    value = np.logaddexp(0.0, SOFTPLUS_SCALE * value) / SOFTPLUS_SCALE

    dphi_numerator = np.einsum("ij,ij->i", matrix_derivatives[1], parameters)
    sin_theta = np.sin(theta)
    at_pole = np.isclose(sin_theta, 0.0, atol=1e-7, rtol=0.0)
    dphi = np.divide(
        dphi_numerator,
        sin_theta,
        out=np.zeros_like(dphi_numerator),
        where=~at_pole,
    )
    dtheta = np.einsum("ij,ij->i", matrix_derivatives[0], parameters)
    if np.any(at_pole):
        pole_theta = np.where(np.cos(theta[at_pole]) >= 0, 1e-6, np.pi - 1e-6)
        _, pole_derivatives = ishtmtx(phi[at_pole], pole_theta, model.n_parameters)
        pole_parameters = parameters[at_pole]
        dtheta[at_pole] = np.einsum("ij,ij->i", pole_derivatives[0], pole_parameters)
        dphi[at_pole] = np.einsum(
            "ij,ij->i", pole_derivatives[1], pole_parameters
        ) / np.sin(pole_theta)
    return np.stack([value, dtheta * derivative, dphi * derivative], axis=-1)


def evaluate_diffusion_tensor(parameters, orientations):
    """Evaluate DTI values and angular derivatives using NumPy."""
    n_orientations = orientations.shape[0]
    if n_orientations == 0:
        return np.empty((0, 3), dtype=clt.float)

    tensor = np.zeros(
        (n_orientations, 3, 3), dtype=np.result_type(parameters, orientations)
    )
    tensor[:, 0, 0] = parameters[:, 0]
    tensor[:, 1, 1] = parameters[:, 1]
    tensor[:, 2, 2] = parameters[:, 2]
    tensor[:, 0, 1] = tensor[:, 1, 0] = parameters[:, 3]
    tensor[:, 0, 2] = tensor[:, 2, 0] = parameters[:, 4]
    tensor[:, 1, 2] = tensor[:, 2, 1] = parameters[:, 5]

    tensor_dot_u = np.einsum("nij,nj->ni", tensor, orientations)
    value = np.einsum("ni,ni->n", orientations, tensor_dot_u)
    phi, theta, _ = cart2sph(*orientations.T)
    sin_theta, cos_theta = np.sin(theta), np.cos(theta)
    sin_phi, cos_phi = np.sin(phi), np.cos(phi)
    e_theta = np.stack([cos_theta * cos_phi, cos_theta * sin_phi, -sin_theta], axis=-1)
    e_phi = np.stack([-sin_phi, cos_phi, np.zeros(n_orientations)], axis=-1)
    dtheta = 2.0 * np.einsum("ni,ni->n", tensor_dot_u, e_theta)
    dphi = 2.0 * np.einsum("ni,ni->n", tensor_dot_u, e_phi)
    return np.stack([value, dtheta, dphi], axis=-1).astype(clt.float)
