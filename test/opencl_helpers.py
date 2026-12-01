"""Helpers for compiling OpenCL kernels used only by tests."""

from pathlib import Path

from tractography.opencl import OpenCLRuntime


_TEST_KERNEL_DIR = Path(__file__).parent / "resources" / "kernels"


def build_test_kernel_program(runtime: OpenCLRuntime, name: str):
    """Build a test kernel with includes resolved from packaged kernels."""
    source = (_TEST_KERNEL_DIR / name).read_text(encoding="utf-8")
    return runtime.build_program(source)
