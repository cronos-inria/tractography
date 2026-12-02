import numpy as np
import pyopencl as cl
import pytest

import tractography.opencl as opencl
from tractography.opencl import BufferAccess, OpenCLRuntime


def test_runtime_builds_template_kernels_and_requires_all_values(tmp_path, monkeypatch):
    kernel_dir = tmp_path / "template kernels"
    kernel_dir.mkdir()
    (kernel_dir / "probe.cl").write_text(
        "#define INCLUDED_VALUE $value\n"
        "__kernel void probe(__global int *result) { *result = INCLUDED_VALUE; }",
        encoding="utf-8",
    )
    monkeypatch.setattr(opencl, "_KERNEL_DIR", kernel_dir)
    runtime = OpenCLRuntime()

    with pytest.raises(KeyError):
        runtime.build_kernel_program("probe.cl")

    program = runtime.build_kernel_program("probe.cl", {"value": 7})
    assert program.context.int_ptr == runtime.context.int_ptr


def test_runtime_rejects_queue_from_another_context():
    runtime = OpenCLRuntime()
    other_context = cl.Context(devices=[runtime.device])

    with pytest.raises(ValueError, match="supplied context"):
        OpenCLRuntime(context=other_context, queue=runtime.queue)


def test_runtime_quotes_packaged_include_path_with_spaces(tmp_path, monkeypatch):
    """Build a program when the packaged include directory contains spaces."""
    kernel_dir = tmp_path / "kernel resources"
    kernel_dir.mkdir()
    (kernel_dir / "probe.cl").write_text(
        "#define INCLUDED_VALUE 1\n", encoding="utf-8"
    )
    monkeypatch.setattr(opencl, "_KERNEL_DIR", kernel_dir)
    runtime = OpenCLRuntime()
    program = runtime.build_program(
        '#include "probe.cl"\n'
        "__kernel void test(__global int *value) { *value = INCLUDED_VALUE; }"
    )

    assert program.context.int_ptr == runtime.context.int_ptr


def test_runtime_buffer_transfers_round_trip_non_contiguous_data():
    runtime = OpenCLRuntime()
    data = np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::2]
    buffer = runtime.buffer_from_array(data, BufferAccess.READ_ONLY)
    result = np.empty_like(data)

    runtime.copy_from_buffer(buffer, result, is_blocking=True)

    np.testing.assert_array_equal(result, data)


def test_runtime_rejects_non_positive_buffer_sizes():
    runtime = OpenCLRuntime()

    with pytest.raises(ValueError, match="positive"):
        runtime.allocate_buffer(0)
