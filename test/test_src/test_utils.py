from importlib.resources import files

import numpy as np
import pyopencl as cl
import pytest

import tractography as tg
from tractography.opencl import BufferAccess, OpenCLRuntime


def _build_test_program(runtime, kernel_path, test_kernels):
    source = (
        files("tractography")
        .joinpath("resources", "kernels", kernel_path)
        .read_text(encoding="utf-8")
    )
    return runtime.build_program(f"{source}\n{test_kernels}")


_CORE_TEST_KERNELS = """
__kernel void randus(__global float* values, uint n_values) {
    uint2 state = {10, 4000};
    for (size_t i = 0; i < n_values; i++) {
        values[i] = randu(&state);
    }
}

__kernel void randis(__global uint* values, uint n_values, uint max) {
    uint2 state = {10, 4000};
    for (size_t i = 0; i < n_values; i++) {
        values[i] = randi(&state, max);
    }
}
"""

_SPHARM_TEST_KERNELS = """
__kernel void test_ishtmtx(
    global const float* azimuth,
    global const float* colatitude,
    uint n_values,
    global float values[100][45])
{
    float ylm[45];
    float ylm_dp[45];
    float ylm_dt[45];
    for (size_t i = 0; i < n_values; i++) {
        evaluate_sh(azimuth[i], colatitude[i], ylm, ylm_dp, ylm_dt);
        for (size_t j = 0; j < 45; j++) {
            values[i][j] = ylm[j];
        }
    }
}

__kernel void test_ishtmtx_dp(
    global const float* azimuth,
    global const float* colatitude,
    uint n_values,
    global float values[100][45])
{
    float ylm[45];
    float ylm_dp[45];
    float ylm_dt[45];
    for (size_t i = 0; i < n_values; i++) {
        evaluate_sh(azimuth[i], colatitude[i], ylm, ylm_dp, ylm_dt);
        for (size_t j = 0; j < 45; j++) {
            values[i][j] = ylm_dp[j];
        }
    }
}

__kernel void test_ishtmtx_dt(
    global const float* azimuth,
    global const float* colatitude,
    uint n_values,
    global float values[100][45])
{
    float ylm[45];
    float ylm_dp[45];
    float ylm_dt[45];
    for (size_t i = 0; i < n_values; i++) {
        evaluate_sh(azimuth[i], colatitude[i], ylm, ylm_dp, ylm_dt);
        for (size_t j = 0; j < 45; j++) {
            values[i][j] = ylm_dt[j];
        }
    }
}
"""


class TestCore:
    """Test the OpenCL implementation of core functions"""

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_runtime(cls):
        cls.runtime = OpenCLRuntime()

    def test_randu(self):
        """Test OpenCL generation of uniform floats"""

        # Compile the OpenCL program that implements Boltzmann tractography.
        program = _build_test_program(
            self.runtime, "utils/core.cl", _CORE_TEST_KERNELS
        )

        n_values = 1000000
        values = np.zeros((n_values,), dtype=np.float32)
        values_buffer = self.runtime.allocate_buffer(values.nbytes)
        program.randus(
            self.runtime.queue,
            (1,),
            None,
            values_buffer,
            np.uint32(n_values),
        )
        self.runtime.copy_from_buffer(values_buffer, values, is_blocking=True)
        assert values.min() > 0
        assert values.max() < 1

    def test_randi(self):
        """Test OpenCL generation of uniform integers"""

        # Compile the OpenCL program that implements Boltzmann tractography.
        program = _build_test_program(
            self.runtime, "utils/core.cl", _CORE_TEST_KERNELS
        )

        n_values = 1000000
        values = np.zeros((n_values,), dtype=np.uint32)
        values_buffer = self.runtime.allocate_buffer(values.nbytes)
        program.randis(
            self.runtime.queue,
            (1,),
            None,
            values_buffer,
            np.uint32(n_values),
            np.uint32(100),
        )
        self.runtime.copy_from_buffer(values_buffer, values, is_blocking=True)
        assert values.min() >= 0
        assert values.max() <= 99


class TestSpharm:
    """Test the OpenCL implementation of spherical harmonic functions"""

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_runtime(cls):
        cls.runtime = OpenCLRuntime()

    def test_ishtmtx_antipodal_symmetry(self):

        n = 20
        directions = tg.utils.fibonacci_sphere(n)
        azimuths, colatitudes, _ = tg.utils.cart2sph(*directions.T)

        antipodal_directions = -directions
        antipodal_azimuths, antipodal_colatitudes, _ = tg.utils.cart2sph(
            *antipodal_directions.T
        )

        values = np.zeros((n, 45), np.float32)
        antipodal_values = np.zeros((n, 45), np.float32)

        azimuths_buffer = self.runtime.buffer_from_array(
            azimuths.astype(np.float32), BufferAccess.READ_ONLY
        )
        colatitudes_buffer = self.runtime.buffer_from_array(
            colatitudes.astype(np.float32), BufferAccess.READ_ONLY
        )
        antipodal_azimuths_buffer = self.runtime.buffer_from_array(
            antipodal_azimuths.astype(np.float32), BufferAccess.READ_ONLY
        )
        antipodal_colatitudes_buffer = self.runtime.buffer_from_array(
            antipodal_colatitudes.astype(np.float32), BufferAccess.READ_ONLY
        )
        values_buffer = self.runtime.allocate_buffer(
            values.nbytes, BufferAccess.READ_WRITE
        )
        antipodal_values_buffer = self.runtime.allocate_buffer(
            antipodal_values.nbytes, BufferAccess.READ_WRITE
        )

        # Compile the OpenCL program that implements spherical harmonics.
        program = _build_test_program(
            self.runtime, "utils/spharm.cl", _SPHARM_TEST_KERNELS
        )
        ishtmtx_kernel = cl.Kernel(program, "test_ishtmtx")

        ishtmtx_kernel(
            self.runtime.queue,
            (1,),
            None,
            azimuths_buffer,
            colatitudes_buffer,
            np.uint32(len(azimuths)),
            values_buffer,
        )
        ishtmtx_kernel(
            self.runtime.queue,
            (1,),
            None,
            antipodal_azimuths_buffer,
            antipodal_colatitudes_buffer,
            np.uint32(len(antipodal_azimuths)),
            antipodal_values_buffer,
        )

        self.runtime.copy_from_buffer(values_buffer, values, is_blocking=True)
        self.runtime.copy_from_buffer(
            antipodal_values_buffer, antipodal_values, is_blocking=True
        )

        np.testing.assert_array_almost_equal(values, antipodal_values, 5)

    def test_ishtmtx(self):

        n = 100
        azimuths = np.linspace(0, 2 * np.pi - 2 * np.pi / n, n).astype(np.float32)
        colatitudes = np.linspace(0, np.pi - np.pi / n, n).astype(np.float32)
        values = tg.utils.ishtmtx(azimuths, colatitudes, 45)[0].astype(np.float32)

        azimuths_buffer = self.runtime.buffer_from_array(
            azimuths, BufferAccess.READ_ONLY
        )
        colatitudes_buffer = self.runtime.buffer_from_array(
            colatitudes, BufferAccess.READ_ONLY
        )
        values_buffer = self.runtime.allocate_buffer(
            values.nbytes, BufferAccess.READ_WRITE
        )

        # Compile the OpenCL program that implements Boltzmann tractography.
        program = _build_test_program(
            self.runtime, "utils/spharm.cl", _SPHARM_TEST_KERNELS
        )

        program.test_ishtmtx(
            self.runtime.queue,
            (1,),
            None,
            azimuths_buffer,
            colatitudes_buffer,
            np.uint32(len(azimuths)),
            values_buffer,
        )
        new_values = np.zeros(values.shape, np.float32)
        self.runtime.copy_from_buffer(values_buffer, new_values, is_blocking=True)
        np.testing.assert_array_almost_equal(new_values, values, 5)

    def test_ishtmtx_dt(self):

        n = 100
        azimuths = np.linspace(0, 2 * np.pi - 2 * np.pi / n, n).astype(np.float32)
        colatitudes = np.linspace(0, np.pi - np.pi / n, n).astype(np.float32)
        values = tg.utils.ishtmtx(azimuths, colatitudes, 45)[1][0].astype(np.float32)

        azimuths_buffer = self.runtime.buffer_from_array(
            azimuths, BufferAccess.READ_ONLY
        )
        colatitudes_buffer = self.runtime.buffer_from_array(
            colatitudes, BufferAccess.READ_ONLY
        )
        values_buffer = self.runtime.allocate_buffer(
            values.nbytes, BufferAccess.READ_WRITE
        )

        # Compile the OpenCL program that implements Boltzmann tractography.
        program = _build_test_program(
            self.runtime, "utils/spharm.cl", _SPHARM_TEST_KERNELS
        )

        program.test_ishtmtx_dt(
            self.runtime.queue,
            (1,),
            None,
            azimuths_buffer,
            colatitudes_buffer,
            np.uint32(len(azimuths)),
            values_buffer,
        )
        new_values = np.zeros(values.shape, np.float32)
        self.runtime.copy_from_buffer(values_buffer, new_values, is_blocking=True)
        np.testing.assert_array_almost_equal(new_values, values, 5)

    def test_ishtmtx_dp(self):

        n = 100
        azimuths = np.linspace(0, 2 * np.pi - 2 * np.pi / n, n).astype(np.float32)
        colatitudes = np.linspace(0, np.pi - np.pi / n, n).astype(np.float32)
        values = tg.utils.ishtmtx(azimuths, colatitudes, 45)[1][1].astype(np.float32)

        azimuths_buffer = self.runtime.buffer_from_array(
            azimuths, BufferAccess.READ_ONLY
        )
        colatitudes_buffer = self.runtime.buffer_from_array(
            colatitudes, BufferAccess.READ_ONLY
        )
        values_buffer = self.runtime.allocate_buffer(
            values.nbytes, BufferAccess.READ_WRITE
        )

        # Compile the OpenCL program that implements Boltzmann tractography.
        program = _build_test_program(
            self.runtime, "utils/spharm.cl", _SPHARM_TEST_KERNELS
        )

        program.test_ishtmtx_dp(
            self.runtime.queue,
            (1,),
            None,
            azimuths_buffer,
            colatitudes_buffer,
            np.uint32(len(azimuths)),
            values_buffer,
        )
        new_values = np.zeros(values.shape, np.float32)
        self.runtime.copy_from_buffer(values_buffer, new_values, is_blocking=True)
        np.testing.assert_array_almost_equal(new_values, values, 5)
