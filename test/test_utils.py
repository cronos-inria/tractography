import numpy as np

import tractography as tg


def _wrap(azimuth: float, colatitude: float) -> tuple[float, float]:
    """Wrap angles to the valid azimuth and colatitude intervals."""
    colatitude = np.mod(colatitude, 2 * np.pi)
    if colatitude >= np.pi:
        colatitude = np.pi - np.mod(colatitude, np.pi)
        azimuth += np.pi
    azimuth = np.mod(azimuth, 2 * np.pi)
    return azimuth, colatitude


def test_normalize_odf_simple():
    """Test the tg.utils.normalize_odf function."""

    coeffs = np.random.rand(3, 3, 3, 45)
    normalized = tg.utils.normalize_odf(coeffs)
    np.testing.assert_array_almost_equal(
        normalized[..., 0] * np.sqrt(4 * np.pi), np.ones((3, 3, 3))
    )


def test_normalize_odf_is_idempotent():
    """Normalizing multiple times should have no effect."""
    coeffs = np.random.rand(3, 3, 3, 45)
    coeffs[0, 0, 0] = 0
    normalized = tg.utils.normalize_odf(coeffs)
    again = tg.utils.normalize_odf(normalized)
    np.testing.assert_array_almost_equal(normalized, again)


def test_wrap_angles():
    """Test angle wrapping."""

    # Valid angles should not change.
    azimuths = np.linspace(0, 2 * np.pi - 2 * np.pi / 20, 20)
    colatitudes = np.linspace(0, np.pi - np.pi / 20, 20)
    na, nc = zip(*[_wrap(a, c) for a, c in zip(azimuths, colatitudes)])
    np.testing.assert_array_almost_equal(np.array(na), azimuths)
    np.testing.assert_array_almost_equal(np.array(nc), colatitudes)

    # Test wrapping in the colatitude.
    tc = colatitudes + 2 * np.pi
    na, nc = zip(*[_wrap(a, c) for a, c in zip(azimuths, tc)])
    np.testing.assert_array_almost_equal(np.array(na), azimuths)
    np.testing.assert_array_almost_equal(np.array(nc), colatitudes)
    tc = colatitudes - 2 * np.pi
    na, nc = zip(*[_wrap(a, c) for a, c in zip(azimuths, tc)])
    np.testing.assert_array_almost_equal(np.array(na), azimuths)
    np.testing.assert_array_almost_equal(np.array(nc), colatitudes)

    # Test wrapping in the azimuth.
    ta = azimuths + 2 * np.pi
    na, nc = zip(*[_wrap(a, c) for a, c in zip(ta, colatitudes)])
    np.testing.assert_array_almost_equal(np.array(na), azimuths)
    np.testing.assert_array_almost_equal(np.array(nc), colatitudes)
    ta = azimuths - 2 * np.pi
    na, nc = zip(*[_wrap(a, c) for a, c in zip(ta, colatitudes)])
    np.testing.assert_array_almost_equal(np.array(na), azimuths)
    np.testing.assert_array_almost_equal(np.array(nc), colatitudes)

    # Test wrapping both angles.
    ta = azimuths - 2 * np.pi
    tc = colatitudes + 2 * np.pi
    na, nc = zip(*[_wrap(a, c) for a, c in zip(ta, tc)])
    np.testing.assert_array_almost_equal(np.array(na), azimuths)
    np.testing.assert_array_almost_equal(np.array(nc), colatitudes)
    ta = azimuths + 2 * np.pi
    tc = colatitudes - 2 * np.pi
    na, nc = zip(*[_wrap(a, c) for a, c in zip(ta, tc)])
    np.testing.assert_array_almost_equal(np.array(na), azimuths)
    np.testing.assert_array_almost_equal(np.array(nc), colatitudes)
