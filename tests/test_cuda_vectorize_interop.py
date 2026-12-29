# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc

import numpy as np
import pytest

from cuda.bindings import driver
from cuda.core import Buffer, Device
from cuda.core.utils import StridedMemoryView
from numba_cuda_mlir import cuda
from ufunc_gpu_utils import CAIOnly, check, to_gpu, from_gpu


class DLPackOnly:
    def __init__(self, values):
        self.values = values

    def __dlpack_device__(self):
        return self.values.__dlpack_device__()

    def __dlpack__(self, **kwargs):
        return self.values.__dlpack__(**kwargs)


def square_ufunc():
    return cuda.vectorize(["float32(float32)"])(lambda x: x * x)


@pytest.mark.parametrize("adapter", [lambda x: x, DLPackOnly, CAIOnly])
def test_external_protocol_input_and_output_identity(adapter):
    square = square_ufunc()
    values = adapter(to_gpu(np.array([2.0, -3.0], dtype=np.float32)))
    destination_view = to_gpu(np.empty(2, dtype=np.float32))
    destination = adapter(destination_view)
    assert square(values, out=destination) is destination
    np.testing.assert_array_equal(from_gpu(destination_view), [4.0, 9.0])
    result = square(values)
    assert isinstance(result, StridedMemoryView)
    np.testing.assert_array_equal(from_gpu(result), [4.0, 9.0])


def test_real_resource_and_foreign_out_identity():
    cp = pytest.importorskip("cupy")
    square = square_ufunc()
    values = cp.asarray([2.0, -3.0], dtype=cp.float32)
    destination = cp.empty_like(values)
    resource = Device().memory_resource
    assert square(values, out=destination, memory_resource=resource) is destination
    np.testing.assert_array_equal(cp.asnumpy(destination), [4.0, 9.0])
    allocated = square(values, memory_resource=resource)
    assert isinstance(allocated, cp.ndarray)
    np.testing.assert_array_equal(cp.asnumpy(allocated), [4.0, 9.0])


def test_host_and_native_arrays_rejected():
    function = square_ufunc()
    host = np.array([2.0, -3.0], dtype=np.float32)
    native = cuda.to_device(host)
    gpu = to_gpu(host)
    for value in (host, native):
        with pytest.raises(TypeError):
            function(value)
        with pytest.raises(TypeError):
            function(gpu, out=value)
    with pytest.raises(TypeError):
        function(StridedMemoryView.from_array_interface(host))
    with pytest.raises(TypeError):
        function(DLPackOnly(host))


def test_output_shape_dtype_and_readonly_rejected():
    function = square_ufunc()
    values = to_gpu(np.array([2.0, -3.0], dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        function(values, out=to_gpu(np.empty(3, dtype=np.float32)))
    with pytest.raises(TypeError, match="dtype"):
        function(values, out=to_gpu(np.empty(2, dtype=np.float64)))
    destination = to_gpu(np.empty(2, dtype=np.float32))
    with pytest.raises(ValueError, match="readonly"):
        function(values, out=CAIOnly(destination, readonly=True))
    readonly = StridedMemoryView.from_buffer(
        destination.exporting_obj,
        destination.shape,
        destination.strides,
        dtype=destination.dtype,
        is_readonly=True,
    )
    with pytest.raises(ValueError, match="readonly"):
        function(values, out=readonly)
    np.testing.assert_array_equal(from_gpu(function(CAIOnly(values, readonly=True))), [4.0, 9.0])


def test_overlapping_output_layout_rejected():
    function = square_ufunc()
    values = to_gpu(np.arange(3, dtype=np.float32))
    out = CAIOnly(to_gpu(np.zeros(1, dtype=np.float32)), shape=(3,), strides=(0,))
    with pytest.raises(ValueError, match="overlap"):
        function(values, out=out)


def test_output_layout_rejected_when_non_overlap_cannot_be_proven():
    square = cuda.vectorize(["uint8(uint8)"])(lambda x: x * x)
    values = to_gpu(np.arange(9, dtype=np.uint8).reshape(3, 3))
    out = CAIOnly(to_gpu(np.zeros(11, dtype=np.uint8)), shape=(3, 3), strides=(2, 3))
    with pytest.raises(ValueError, match="cannot be proven non-overlapping"):
        square(values, out=out)


def test_ufunc_exact_inplace_and_shifted_overlap():
    square = square_ufunc()
    values = to_gpu(np.arange(4, dtype=np.float32))
    assert square(values, out=values) is values
    np.testing.assert_array_equal(from_gpu(values), [0, 1, 4, 9])
    source = CAIOnly(values, shape=(3,), strides=(4,))
    out = CAIOnly(values, shape=(3,), strides=(4,), offset=4)
    with pytest.raises(ValueError, match="overlap|alias"):
        square(source, out=out)


def test_reversed_input_and_output():
    function = square_ufunc()
    storage = to_gpu(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    reversed_input = CAIOnly(storage, strides=(-4,), offset=12)
    destination = to_gpu(np.zeros(4, dtype=np.float32))
    reversed_output = CAIOnly(destination, strides=(-4,), offset=12)
    assert function(reversed_input, out=reversed_output) is reversed_output
    np.testing.assert_array_equal(from_gpu(destination), [1, 4, 9, 16])


def test_bindings_allocation_lifetime_and_result_ownership():
    class Allocation:
        def __init__(self, host):
            self.ptr = check(driver.cuMemAlloc(host.nbytes))
            check(driver.cuMemcpyHtoD(self.ptr, host.ctypes.data, host.nbytes))

        def __del__(self):
            driver.cuMemFree(self.ptr)

    Device().set_current()
    host = np.array([2.0, -3.0], dtype=np.float32)
    owner = Allocation(host)
    buffer = Buffer.from_handle(int(owner.ptr), host.nbytes, owner=owner)
    values = StridedMemoryView.from_buffer(buffer, host.shape, dtype=host.dtype)
    del owner, buffer
    gc.collect()
    result = square_ufunc()(values)
    del values
    gc.collect()
    churn = [to_gpu(np.full(2, -99, dtype=np.float32)) for _ in range(16)]
    np.testing.assert_array_equal(from_gpu(result), [4.0, 9.0])
    del churn
    again = square_ufunc()(result)
    np.testing.assert_array_equal(from_gpu(again), [16.0, 81.0])


def test_torch_input_output_and_dlpack_result():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Torch CUDA unavailable")
    values = torch.arange(6, device="cuda", dtype=torch.float32).reshape(2, 3).T
    destination = torch.empty((2, 3), device="cuda", dtype=torch.float32).T
    square = square_ufunc()
    assert square(values, out=destination) is destination
    np.testing.assert_array_equal(destination.cpu().numpy(), values.cpu().numpy() ** 2)
    result = square(values)
    assert isinstance(result, torch.Tensor)
    np.testing.assert_array_equal(result.cpu().numpy(), values.cpu().numpy() ** 2)


def test_other_device_input_output_and_resource_rejected():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("requires two CUDA devices")
    with cp.cuda.Device(0):
        values = cp.arange(3, dtype=cp.float32)
    with cp.cuda.Device(1):
        foreign = cp.empty(3, dtype=cp.float32)
        resource = Device(1).memory_resource
    with cp.cuda.Device(0):
        function = square_ufunc()
        with pytest.raises(ValueError, match="device"):
            function(foreign)
        with pytest.raises(ValueError, match="device"):
            function(values, out=foreign)
        with pytest.raises(ValueError, match="device"):
            function(values, memory_resource=resource)


def test_nondefault_producer_and_execution_streams():
    cp = pytest.importorskip("cupy")
    square = square_ufunc()
    producer = cp.cuda.Stream(non_blocking=True)
    execution = cuda.stream()
    with producer:
        values = cp.arange(128, dtype=cp.float32)
        values *= 3
        result = square(values, stream=execution)
    assert isinstance(result, cp.ndarray)
    execution.synchronize()
    observed = cp.asnumpy(result)
    expected = (np.arange(128, dtype=np.float32) * 3) ** 2
    np.testing.assert_array_equal(observed, expected)
    producer.synchronize()
    del result, values
    gc.collect()


def test_strict_dlpack_default_stream_and_output_identity():
    class StrictDLPack(DLPackOnly):
        def __dlpack__(self, *, stream=None, **kwargs):
            if stream == 0 or stream is None:
                raise ValueError("producer requires a valid consumer stream")
            return self.values.__dlpack__(stream=stream, **kwargs)

    square = square_ufunc()
    source = StrictDLPack(to_gpu(np.array([2.0, -3.0], dtype=np.float32)))
    allocated = square(source)
    np.testing.assert_array_equal(from_gpu(allocated), [4.0, 9.0])
    destination = StrictDLPack(to_gpu(np.zeros(2, dtype=np.float32)))
    assert square(source, out=destination) is destination
    np.testing.assert_array_equal(from_gpu(destination.values), [4.0, 9.0])


def test_direct_smv_kernel_launch_rejects_host_view():
    @cuda.jit
    def copy_1d(src, dst):
        i = cuda.grid(1)
        if i < src.shape[0]:
            dst[i] = src[i]

    host = np.arange(4, dtype=np.float32)
    dst = to_gpu(np.zeros(4, dtype=np.float32))
    host_smv = StridedMemoryView.from_array_interface(host)
    with pytest.raises(ValueError, match="device-accessible"):
        copy_1d[1, 4](host_smv, dst)


def test_scalar_operand_passes_by_value_without_h2d_transfer(monkeypatch):
    @cuda.vectorize(["float32(float32, float32)"])
    def add(a, b):
        return a + b

    values = to_gpu(np.array([1.0, 2.0, 3.0], dtype=np.float32))

    def forbid(*args, **kwargs):
        raise AssertionError("scalar operand must not trigger H2D transfer")

    monkeypatch.setattr(driver, "cuMemcpyHtoD", forbid)
    monkeypatch.setattr(driver, "cuMemcpyHtoDAsync", forbid)
    result = add(values, 2.5)
    np.testing.assert_array_equal(from_gpu(result), [3.5, 4.5, 5.5])


def test_worker_thread_stream_owner_retained_by_result():
    import threading
    import weakref

    from numba_cuda_mlir import _ufunc_storage as storage

    out = {}

    def storage_worker():
        stream = cuda.stream()
        out["ref"] = weakref.ref(stream)
        with storage.Storage(stream=stream) as owner:
            out["view"] = owner.allocate((4,), np.float32)
        stream.synchronize()

    thread = threading.Thread(target=storage_worker)
    thread.start()
    thread.join()

    gc.collect()
    if Device().properties.memory_pools_supported:
        assert out["ref"]() is not None
    out.pop("view")
    gc.collect()
    assert out["ref"]() is None

    square = square_ufunc()
    values = to_gpu(np.array([2.0, -3.0], dtype=np.float32))
    result_box = {}

    def ufunc_worker():
        stream = cuda.stream()
        result_box["result"] = square(values, stream=stream)
        stream.synchronize()

    thread = threading.Thread(target=ufunc_worker)
    thread.start()
    thread.join()
    gc.collect()
    np.testing.assert_array_equal(from_gpu(result_box["result"]), [4.0, 9.0])
