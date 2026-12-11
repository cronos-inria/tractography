import numpy as np
import pytest

import tractography as tg
from test.test_src.local_reference import evaluate, evaluate_diffusion_tensor
from tractography.opencl import OpenCLRuntime


def test_from_shape_selects_supported_local_models():
    dti = tg.local.from_shape((10, 10, 1, 6))
    sh = tg.local.from_shape((10, 10, 1, 45))

    assert isinstance(dti, tg.local.DiffusionTensorImaging)
    assert dti.opencl_model == "MODEL_DTI"
    assert isinstance(sh, tg.local.RealSymmetricSphericalHarmonics)
    assert sh.n_parameters == 45
    assert sh.opencl_model == "MODEL_SYMMETRIC_REAL_SPHERICAL_HARMONICS"


def test_from_shape_defaults_six_coefficients_to_dti():
    dti = tg.local.from_shape((2, 2, 2, 6))
    assert isinstance(dti, tg.local.DiffusionTensorImaging)

    # SH with lmax=2 can be selected explicitly, although it is not the
    # expected representation for six-coefficient tracking fields.
    sh = tg.local.from_shape((2, 2, 2, 6), model="sh")
    assert isinstance(sh, tg.local.RealSymmetricSphericalHarmonics)
    assert sh.n_parameters == 6


@pytest.mark.parametrize("n_parameters", [1, 15, 28, 45])
def test_from_shape_auto_selects_unambiguous_sh_counts(n_parameters):
    model = tg.local.from_shape((2, 2, 2, n_parameters))

    assert isinstance(model, tg.local.RealSymmetricSphericalHarmonics)
    assert model.n_parameters == n_parameters


@pytest.mark.parametrize("lmax, n_parameters", [(0, 1), (2, 6), (4, 15), (6, 28), (8, 45)])
def test_spherical_harmonic_model_from_lmax(lmax, n_parameters):
    model = tg.local.RealSymmetricSphericalHarmonics.from_lmax(lmax)

    assert model.n_parameters == n_parameters


@pytest.mark.parametrize("lmax", [-2, 1, 10, 2.5, True])
def test_spherical_harmonic_model_from_lmax_rejects_unsupported_degree(lmax):
    with pytest.raises(ValueError, match="lmax must be one of"):
        tg.local.RealSymmetricSphericalHarmonics.from_lmax(lmax)


def test_from_shape_rejects_unsupported_coefficient_counts():
    with pytest.raises(
        ValueError, match="Automatic model selection supports DTI with 6 coefficients"
    ):
        tg.local.from_shape((10, 10, 1, 12))

    with pytest.raises(ValueError, match="coefficient dimension"):
        tg.local.from_shape(())

    with pytest.raises(ValueError, match="DTI model selection requires exactly 6"):
        tg.local.from_shape((10, 10, 1, 15), model="dti")

    with pytest.raises(ValueError, match="n_parameters must be one of"):
        tg.local.from_shape((10, 10, 1, 12), model="sh")


def test_local_model_evaluate():
    """Test the basic evaluation of a local model."""

    # Some very basic image domain.
    n_angles = 100
    parameters = np.ones((n_angles, 45))
    phi = np.linspace(0, 2 * np.pi, n_angles, dtype=np.float32)
    theta = np.linspace(0, np.pi, n_angles, dtype=np.float32)
    orientations = np.stack(tg.utils.sph2cart(phi, theta, 1.0), axis=-1)

    model = tg.local.RealSymmetricSphericalHarmonics(parameters.shape[1])
    reference = evaluate(model, parameters, orientations)
    result = tg.local.evaluate(model, parameters, orientations)

    # The OpenCL harmonic formulas use float32 constants and arithmetic,
    # while the NumPy test reference uses SciPy's float64 spherical harmonics.
    assert np.allclose(result, reference, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("amplitude", [40.0, -40.0])
def test_spherical_harmonic_softplus_is_stable(amplitude):
    """Keep the softplus and its derivative finite at large amplitudes."""
    parameters = np.zeros((1, 15), dtype=np.float32)
    parameters[0, 0] = amplitude
    orientations = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    model = tg.local.RealSymmetricSphericalHarmonics(15)

    with np.errstate(over="raise", invalid="raise"):
        numpy_result = evaluate(model, parameters, orientations)
    opencl_result = tg.local.evaluate(model, parameters, orientations)

    assert np.all(np.isfinite(numpy_result))
    assert np.all(np.isfinite(opencl_result))
    np.testing.assert_allclose(opencl_result, numpy_result, rtol=1e-5, atol=1e-6)


def test_local_model_evaluate_per_orientation_parameters():
    """Evaluate each orientation with its corresponding coefficient row."""
    n_orientations = 12
    n_parameters = 45
    phi = np.linspace(0, 2 * np.pi, n_orientations, dtype=np.float32)
    theta = np.linspace(0, np.pi, n_orientations, dtype=np.float32)
    orientations = np.stack(tg.utils.sph2cart(phi, theta, 1.0), axis=-1)
    parameters = np.random.default_rng(42).normal(size=(n_orientations, n_parameters))
    model = tg.local.RealSymmetricSphericalHarmonics(n_parameters)

    reference = np.stack(
        [
            evaluate(model, parameters[i : i + 1], orientations[i : i + 1])[0]
            for i in range(n_orientations)
        ]
    )
    numpy_result = evaluate(model, parameters, orientations)
    opencl_result = tg.local.evaluate(model, parameters, orientations, OpenCLRuntime())

    assert np.allclose(numpy_result, reference, rtol=1e-6, atol=1e-6)
    assert np.allclose(opencl_result, reference, rtol=1e-4, atol=1e-4)


def test_diffusion_tensor_model_evaluate_and_opencl_match():
    """Evaluate DTI coefficients in diagonal and off-diagonal terms."""
    parameters = np.array(
        [
            [2.0, 1.5, 0.7, 0.3, -0.4, 0.2],
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    phi = np.array([0.7, 1.2], dtype=np.float32)
    theta = np.array([1.1, 0.8], dtype=np.float32)
    orientations = np.stack(tg.utils.sph2cart(phi, theta, 1.0), axis=-1)
    model = tg.local.DiffusionTensorImaging()

    expected = np.empty((2, 3), dtype=np.float64)
    for i, (coefficients, orientation) in enumerate(zip(parameters, orientations)):
        tensor = np.array(
            [
                [coefficients[0], coefficients[3], coefficients[4]],
                [coefficients[3], coefficients[1], coefficients[5]],
                [coefficients[4], coefficients[5], coefficients[2]],
            ]
        )
        phi_i, theta_i, _ = tg.utils.cart2sph(*orientation)
        e_theta = np.array(
            [
                np.cos(theta_i) * np.cos(phi_i),
                np.cos(theta_i) * np.sin(phi_i),
                -np.sin(theta_i),
            ]
        )
        e_phi = np.array([-np.sin(phi_i), np.cos(phi_i), 0.0])
        tensor_dot_u = tensor @ orientation
        expected[i] = [
            orientation @ tensor_dot_u,
            2.0 * tensor_dot_u @ e_theta,
            2.0 * tensor_dot_u @ e_phi,
        ]

    numpy_result = evaluate_diffusion_tensor(parameters, orientations)
    opencl_result = tg.local.evaluate(model, parameters, orientations, OpenCLRuntime())

    assert model.n_parameters == 6
    np.testing.assert_allclose(numpy_result, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(opencl_result, expected, rtol=1e-5, atol=1e-5)


def test_diffusion_tensor_model_empty_evaluation():
    """Return the standard empty local-model result shape."""
    model = tg.local.DiffusionTensorImaging()

    result = evaluate(model, np.empty((0, model.n_parameters)), np.empty((0, 3)))

    assert result.shape == (0, 3)
    assert result.dtype == np.float32
