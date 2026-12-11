"""CPU reference implementations for orientation-update tests."""

import numpy as np
from scipy.optimize import minimize

from test.test_src.local_reference import evaluate as evaluate_local_model
from tractography.algorithm import (
    Deterministic,
    Diffusion,
    Probabilistic,
    Transport,
)
from tractography.utils import cart2sph


def exps2(points, tangents, step):
    """Apply the spherical exponential map to unit points and tangent vectors."""
    norm = np.linalg.norm(tangents, axis=1)
    cosine = np.cos(step * norm)
    sine = np.sin(step * norm)
    scaled_sine = np.divide(sine, norm, out=np.zeros_like(norm), where=norm != 0)
    return cosine[:, np.newaxis] * points + tangents * scaled_sine[:, np.newaxis]


def update_orientation(algorithm, local_models, orientations):
    """Update orientations using a CPU reference implementation."""
    if isinstance(algorithm, Transport):
        return _transport(algorithm, local_models, orientations)
    if isinstance(algorithm, Diffusion):
        return _diffusion(algorithm, local_models, orientations)
    if isinstance(algorithm, Probabilistic):
        return _probabilistic(algorithm, local_models, orientations)
    if isinstance(algorithm, Deterministic):
        return _deterministic(algorithm, local_models, orientations)
    raise TypeError(f"Unsupported algorithm type: {type(algorithm).__name__}.")


def _transport(algorithm, local_models, orientations):
    n_orientations = orientations.shape[0]
    model_values = evaluate_local_model(
        algorithm.local_model, local_models, orientations
    )
    phi, theta, _ = cart2sph(*orientations.T)
    sp, cp = np.sin(phi), np.cos(phi)
    st, ct = np.sin(theta), np.cos(theta)
    et = np.stack([ct * cp, ct * sp, -st], axis=-1)
    ep = np.stack([-sp, cp, np.zeros(n_orientations)], axis=-1)
    dtheta = model_values[:, 1, np.newaxis]
    dphi = model_values[:, 2, np.newaxis]
    value = model_values[:, 0, np.newaxis]
    drift = (dtheta * et + dphi * ep) / np.maximum(value, 1e-6)
    tangent = algorithm.step_size * algorithm.gamma * drift
    return exps2(orientations, tangent, 1.0)


def _diffusion(algorithm, local_models, orientations):
    n_orientations = orientations.shape[0]
    model_values = evaluate_local_model(
        algorithm.local_model, local_models, orientations
    )
    phi, theta, _ = cart2sph(*orientations.T)
    sp, cp = np.sin(phi), np.cos(phi)
    st, ct = np.sin(theta), np.cos(theta)
    et = np.stack([ct * cp, ct * sp, -st], axis=-1)
    ep = np.stack([-sp, cp, np.zeros(n_orientations)], axis=-1)
    dtheta = model_values[:, 1, np.newaxis]
    dphi = model_values[:, 2, np.newaxis]
    value = model_values[:, 0, np.newaxis]
    drift = (dtheta * et + dphi * ep) / np.maximum(value, 1e-6)

    noise = np.zeros_like(drift)
    if algorithm.noise_variance > 0.0:
        samples = algorithm._rng.standard_normal((n_orientations, 2))
        noise = samples[:, :1] * et + samples[:, 1:] * ep

    scale_drift = algorithm.gamma * algorithm.step_size
    scale_noise = np.sqrt(
        algorithm.noise_variance * algorithm.gamma * algorithm.step_size
    )
    tangent = scale_drift * drift + scale_noise * noise
    return exps2(orientations, tangent, 1.0)


def _probabilistic(algorithm, local_models, orientations):
    n_orientations = orientations.shape[0]
    result_dtype = np.result_type(orientations, np.float32)
    if n_orientations == 0:
        return np.empty((0, 3), dtype=result_dtype)

    unit_orientations = np.asarray(orientations, dtype=result_dtype).copy()
    norms = np.linalg.norm(unit_orientations, axis=1)
    invalid = norms <= 1e-8
    unit_orientations[~invalid] /= norms[~invalid, np.newaxis]
    unit_orientations[invalid] = (0.0, 0.0, 1.0)

    helpers = np.zeros_like(unit_orientations)
    use_z_axis = np.abs(unit_orientations[:, 2]) < 0.9
    helpers[use_z_axis, 2] = 1.0
    helpers[~use_z_axis, 1] = 1.0
    tangent1 = np.cross(helpers, unit_orientations)
    tangent1 /= np.linalg.norm(tangent1, axis=1, keepdims=True)
    tangent2 = np.cross(unit_orientations, tangent1)

    random_values = algorithm._rng.random((n_orientations, algorithm.n_samples, 2))
    cos_max_angle = np.cos(np.deg2rad(algorithm.max_angle))
    cos_angles = 1.0 - random_values[:, :, 0] * (1.0 - cos_max_angle)
    sin_angles = np.sqrt(np.maximum(0.0, 1.0 - cos_angles**2))
    azimuths = 2.0 * np.pi * random_values[:, :, 1]
    candidates = cos_angles[:, :, np.newaxis] * unit_orientations[:, np.newaxis, :]
    candidates += sin_angles[:, :, np.newaxis] * (
        np.cos(azimuths)[:, :, np.newaxis] * tangent1[:, np.newaxis, :]
        + np.sin(azimuths)[:, :, np.newaxis] * tangent2[:, np.newaxis, :]
    )

    repeated_models = np.repeat(local_models, algorithm.n_samples, axis=0)
    values = evaluate_local_model(
        algorithm.local_model, repeated_models, candidates.reshape(-1, 3)
    )[:, 0].reshape(n_orientations, algorithm.n_samples)
    weights = np.where(np.isfinite(values), np.maximum(values, 0.0), 0.0)
    totals = np.sum(weights, axis=1)
    result = unit_orientations.copy()
    valid = totals > 0.0
    if np.any(valid):
        targets = algorithm._rng.random(np.count_nonzero(valid)) * totals[valid]
        cumulative = np.cumsum(weights[valid], axis=1)
        selected = np.sum(cumulative <= targets[:, np.newaxis], axis=1)
        selected = np.minimum(selected, algorithm.n_samples - 1)
        result[valid] = candidates[valid, selected]
    return result.astype(result_dtype, copy=False)


def _deterministic(algorithm, local_models, orientations):
    result = np.array(
        orientations, dtype=np.result_type(orientations, np.float32), copy=True
    )
    for i, initial_orientation in enumerate(result):
        initial_orientation = np.asarray(initial_orientation, dtype=np.float64)
        initial_orientation /= np.linalg.norm(initial_orientation)
        parameters = local_models[i : i + 1]

        def objective(orientation):
            norm = np.linalg.norm(orientation)
            direction = orientation / norm
            model_value = evaluate_local_model(
                algorithm.local_model, parameters, direction[None, :]
            )[0]
            phi, theta, _ = cart2sph(*direction)
            st, ct = np.sin(theta), np.cos(theta)
            sp, cp = np.sin(phi), np.cos(phi)
            e1 = np.array([ct * cp, ct * sp, -st])
            e2 = np.array([-sp, cp, 0.0])
            gradient = model_value[1] * e1 + model_value[2] * e2
            gradient = (gradient - direction * np.dot(direction, gradient)) / norm
            return -model_value[0], -gradient

        if algorithm.max_iterations <= 0:
            result[i] = initial_orientation
            continue

        optimization = minimize(
            objective,
            initial_orientation,
            method="SLSQP",
            jac=True,
            constraints={
                "type": "eq",
                "fun": lambda orientation: np.dot(orientation, orientation) - 1.0,
                "jac": lambda orientation: 2.0 * orientation,
            },
            options={
                "ftol": algorithm.tolerance,
                "maxiter": algorithm.max_iterations,
            },
        )
        result[i] = optimization.x / np.linalg.norm(optimization.x)
    return result
