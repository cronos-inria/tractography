import numpy as np

import tractography as tg


def test_public_package_namespace():
    """The package exports its supported modules and top-level API explicitly."""
    expected_exports = {
        "__version__",
        "algorithm",
        "data",
        "domain",
        "field",
        "kde",
        "local",
        "nifti",
        "opencl",
        "seeds",
        "tracking",
        "utils",
        "OpenCLRuntime",
        "connectome",
        "tod",
        "tractogram",
    }

    assert expected_exports <= set(tg.__all__)
    assert all(hasattr(tg, name) for name in tg.__all__)
    assert isinstance(tg.__version__, str) and tg.__version__
    assert tg.kde.__name__ == "tractography.kde"
    assert not hasattr(tg, "seeds_module")


def test_cart2sph_normalizes_and_handles_origin():
    points = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, -3.0, 0.0],
            [0.0, 0.0, -4.0],
            [0.0, 0.0, 0.0],
        ]
    )

    azimuth, colatitude, radius = tg.utils.cart2sph(*points.T)

    np.testing.assert_allclose(azimuth, [0.0, 1.5 * np.pi, 0.0, 0.0])
    np.testing.assert_allclose(colatitude, [0.5 * np.pi, 0.5 * np.pi, np.pi, 0.0])
    np.testing.assert_allclose(radius, [2.0, 3.0, 4.0, 0.0])


def test_ishtmtx_simple():
    """Test the simplest use-case"""

    azimuths, colatitudes = np.meshgrid(
        np.linspace(0, 2 * np.pi, 100), np.linspace(0, np.pi, 50)
    )
    azimuths = azimuths.ravel()
    colatitudes = colatitudes.ravel()
    n_coefficients = 15
    mtx, der = tg.utils.ishtmtx(azimuths, colatitudes, n_coefficients)
