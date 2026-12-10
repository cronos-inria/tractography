import numpy as np
import scipy.special

from tractography.opencl import BufferAccess, OpenCLRuntime


def test_full_sphere_sh_matches_numpy_reference_and_antipodal_parity():
    """The OpenCL output follows the degree-major real-SH reference layout."""
    runtime = OpenCLRuntime()
    source = r"""
    #include "utils/spharm.cl"

    __kernel void evaluate(__global const float2* angles, __global float* values) {
        const uint gid = get_global_id(0);
        float ylm[81];
        evaluate_full_sphere_sh(angles[gid].x, angles[gid].y, ylm);
        for (uint i = 0; i < 81; ++i) values[gid * 81 + i] = ylm[i];
    }
    """
    program = runtime.build_program(source)

    azimuths = np.array([0.13, 1.2, 2.8, 0.13 + np.pi], dtype=np.float32)
    colatitudes = np.array([0.4, 1.1, 2.2, np.pi - 0.4], dtype=np.float32)
    angles = np.ascontiguousarray(np.column_stack((azimuths, colatitudes)))
    values = np.empty((len(angles), 81), dtype=np.float32)
    angles_buffer = runtime.buffer_from_array(angles, BufferAccess.READ_ONLY)
    values_buffer = runtime.buffer_from_array(values, BufferAccess.WRITE_ONLY)
    program.evaluate(runtime.queue, (len(angles),), None, angles_buffer, values_buffer)
    runtime.copy_from_buffer(values_buffer, values, is_blocking=True)

    expected = np.empty_like(values, dtype=np.float64)
    for degree in range(9):
        for order in range(-degree, degree + 1):
            index = degree * degree + order + degree
            harmonic = scipy.special.sph_harm_y(
                degree, abs(order), colatitudes, azimuths
            )
            if order < 0:
                expected[:, index] = np.sqrt(2.0) * np.imag(harmonic)
            elif order == 0:
                expected[:, index] = np.real(harmonic)
            else:
                expected[:, index] = np.sqrt(2.0) * np.real(harmonic)

    np.testing.assert_allclose(values, expected, rtol=2e-5, atol=2e-6)
    for degree in range(9):
        degree_slice = slice(degree * degree, (degree + 1) ** 2)
        np.testing.assert_allclose(
            values[3, degree_slice],
            (-1) ** degree * values[0, degree_slice],
            rtol=2e-5,
            atol=2e-6,
        )
