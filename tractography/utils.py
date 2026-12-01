import numpy as np
from numpy.typing import NDArray
import scipy
from typing import TypeAlias

RNGInput: TypeAlias = int | np.random.Generator | None


def as_rng(rng: RNGInput = None) -> np.random.Generator:
    """Return the supplied generator or construct one from an integer seed."""
    return np.random.default_rng(rng)


def rng_uint32(rng: RNGInput = None) -> int:
    """Draw a uint32-compatible seed from an RNG input."""
    return int(as_rng(rng).integers(0, 2**32))


def cart2sph(x, y, z):
    """Convert Cartesian coordinates to spherical coordinates.

    Azimuth is in ``[0, 2π)`` and colatitude is in ``[0, π]``. At the
    origin, where both angles are undefined, this function returns zero for
    both angles and zero for the radius.
    """
    x, y, z = np.broadcast_arrays(x, y, z)
    radius = np.sqrt(x**2 + y**2 + z**2)
    nonzero = radius > 0
    cos_colatitude = np.divide(
        z,
        radius,
        out=np.zeros_like(radius, dtype=np.result_type(radius, np.float32)),
        where=nonzero,
    )
    azimuth = np.mod(np.arctan2(y, x), 2 * np.pi)
    colatitude = np.arccos(np.clip(cos_colatitude, -1.0, 1.0))
    azimuth = np.where(nonzero, azimuth, 0.0)
    colatitude = np.where(nonzero, colatitude, 0.0)
    return azimuth, colatitude, radius


def sph2cart(azimuth, colatitude, radius):
    x = radius * np.sin(colatitude) * np.cos(azimuth)
    y = radius * np.sin(colatitude) * np.sin(azimuth)
    z = radius * np.cos(colatitude)
    return x, y, z


def ishtmtx(azimuths, colatitudes, n_coefficients):
    """Generate the MRtrix3-compatible inverse SH transform matrix."""
    matrix = np.zeros((n_coefficients, len(colatitudes)))
    matrix_derivative = np.zeros((n_coefficients, len(colatitudes), 2))
    degree = 0
    order = 0
    for i in range(n_coefficients):
        if order < 0:
            m, d = scipy.special.sph_harm_y(
                degree, -order, colatitudes, azimuths, diff_n=1
            )
            matrix[i] = np.sqrt(2) * np.imag(m)
            matrix_derivative[i] = np.sqrt(2) * np.imag(d)
        elif order == 0:
            m, d = scipy.special.sph_harm_y(
                degree, order, colatitudes, azimuths, diff_n=1
            )
            matrix[i] = np.real(m)
            matrix_derivative[i] = np.real(d)
        else:
            m, d = scipy.special.sph_harm_y(
                degree, order, colatitudes, azimuths, diff_n=1
            )
            matrix[i] = np.sqrt(2) * np.real(m)
            matrix_derivative[i] = np.sqrt(2) * np.real(d)

        if degree == order:
            degree += 2
            order = -degree
        else:
            order += 1

    return matrix.T, matrix_derivative.T


def fibonacci_sphere(samples=1000):
    """Generate approximately uniform points on a sphere using a Fibonacci lattice."""
    phi = (1 + np.sqrt(5)) / 2
    golden_angle = 2 * np.pi / phi

    indices = np.arange(samples)
    theta = golden_angle * indices
    z = 1 - (2 * indices / (samples - 1))
    radius = np.sqrt(1 - z**2)

    x = radius * np.cos(theta)
    y = radius * np.sin(theta)

    return np.vstack((x, y, z)).T


def normalize_odf(odf: NDArray):
    """Normalize a field of ODFs to have unit integral

    The ODFs are assumed to be represented using real spherical
    harmonics.

    Args:
        odf: The ODFs coefficients at every voxel.

    Returns:
        The normalized ODFs.
    """
    normalized = np.zeros_like(odf)
    np.divide(
        odf / np.sqrt(4 * np.pi), odf[..., :1], out=normalized, where=odf[..., :1] != 0
    )
    return normalized


