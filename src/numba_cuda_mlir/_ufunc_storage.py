# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause

"""Device-only storage for CUDA ufunc calls; no native array adapters."""

import math
import numbers
import numpy as np
from cuda.bindings import driver as binding
from cuda.core import Buffer, DeviceMemoryResource
from cuda.core.utils import StridedMemoryView
from cuda.core._layout import _StridedLayout
from numba_cuda_mlir import cuda
from numba_cuda_mlir.numba_cuda.cudadrv.driver import _to_core_stream
from numba_cuda_mlir.numba_cuda.cudadrv.devicearray import DeviceNDArrayBase


def is_scalar(obj):
    return isinstance(obj, (numbers.Number, np.number, np.bool_))


class Storage:
    def __init__(self, stream=0, memory_resource=None):
        self.stream = _to_core_stream(stream)
        # DLPack and CAI use 1 for the legacy default stream; CUDA uses 0.
        self.protocol_stream_ptr = int(self.stream.handle) or 1
        self.device_id = cuda.current_context().device.id
        self.resource = memory_resource
        self.retained = []
        if memory_resource is not None:
            if not memory_resource.is_device_accessible:
                raise ValueError("memory_resource must provide device-accessible memory")
            if memory_resource.device_id not in (-1, self.device_id):
                raise ValueError("memory_resource belongs to a different CUDA device")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.finish()

    def normalize(self, obj):
        if isinstance(obj, DeviceNDArrayBase):
            raise TypeError("CUDA ufunc operands require external GPU arrays, not DeviceNDArray")
        if isinstance(obj, StridedMemoryView):
            view = obj
        elif (
            hasattr(obj, "__cuda_array_interface__")
            and obj.__cuda_array_interface__.get("version", 0) >= 3
        ):
            view = StridedMemoryView.from_cuda_array_interface(
                obj, stream_ptr=self.protocol_stream_ptr
            )
        elif hasattr(obj, "__dlpack__") and hasattr(obj, "__dlpack_device__"):
            if obj.__dlpack_device__()[0] not in (2, 3, 13):
                raise TypeError("CUDA ufunc operands must be GPU arrays")
            view = StridedMemoryView.from_dlpack(obj, stream_ptr=self.protocol_stream_ptr)
        else:
            raise TypeError("CUDA ufunc operands must be GPU arrays or numeric scalars")
        if not view.is_device_accessible:
            raise TypeError("CUDA ufunc operands must be GPU arrays")
        if view.device_id not in (-1, self.device_id):
            raise ValueError("array device does not match the execution device")
        if view.dtype is None:
            raise TypeError("CUDA ufunc operands require a numeric dtype")
        try:
            _ = view._layout.strides_in_bytes
        except OverflowError as exc:
            raise ValueError(
                "invalid GPU array strides: byte strides overflow; "
                "a DLPack producer must export signed element strides"
            ) from exc
        self.retained.extend((obj, view))
        return view

    def allocate(self, shape, dtype):
        dtype = np.dtype(dtype)
        if self.resource is None:
            self.resource = DeviceMemoryResource(self.device_id)
        buffer = self.resource.allocate(
            max(1, math.prod(shape) * dtype.itemsize), stream=self.stream
        )
        view = StridedMemoryView.from_buffer(buffer, shape=tuple(shape), dtype=dtype)
        self.retained.extend((buffer, view))
        return view

    def scalar(self, value, dtype):
        host = np.asarray(value, dtype=dtype).reshape(())
        view = self.allocate((), dtype)
        self.retained.append(host)
        result = binding.cuMemcpyHtoDAsync(
            view.ptr, host.ctypes.data, host.nbytes, self.stream.handle
        )
        if result[0] != binding.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA scalar transfer failed: {result[0]}")
        return view

    def finish(self):
        self.stream.sync()


def copy_element(dst_ptr, src_ptr, nbytes, stream):
    result = binding.cuMemcpyDtoDAsync(dst_ptr, src_ptr, nbytes, stream.handle)
    if result[0] != binding.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA device copy failed: {result[0]}")


def slice_1d(view, start, length):
    byte_stride = strides(view)[0]
    layout = _StridedLayout((length,), (byte_stride,), view.dtype.itemsize, divide_strides=True)
    buffer = Buffer.from_handle(view.ptr + start * byte_stride, 0, owner=view)
    return StridedMemoryView.from_buffer(
        buffer,
        shape=layout.shape,
        strides=layout.strides,
        dtype=view.dtype,
        is_readonly=view.readonly,
    )


def strides(view):
    result = view._layout.strides_in_bytes
    if result is not None:
        return tuple(result)
    stride = view.dtype.itemsize
    result = []
    for size in reversed(view.shape):
        result.append(stride)
        stride *= size
    return tuple(reversed(result))


def broadcast(view, shape):
    if tuple(view.shape) == tuple(shape):
        return view
    byte_strides = strides(view)
    pad = len(shape) - len(view.shape)
    padded_shape = (1,) * pad + tuple(view.shape)
    padded_strides = (0,) * pad + tuple(byte_strides)
    new_strides = tuple(
        0 if old == 1 and new != 1 else stride
        for old, new, stride in zip(padded_shape, shape, padded_strides)
    )
    layout = _StridedLayout(
        tuple(shape),
        new_strides,
        view.dtype.itemsize,
        divide_strides=True,
    )
    return _view_layout(view, layout)


def _view_layout(view, layout):
    if view._layout.slice_offset == 0:
        return view.view(layout)
    # view.view(new_layout) starts at the underlying Buffer, not view.ptr.
    buffer = Buffer.from_handle(view.ptr, 0, owner=view)
    return StridedMemoryView.from_buffer(
        buffer,
        shape=layout.shape,
        strides=layout.strides,
        dtype=view.dtype,
        is_readonly=view.readonly,
    )


def validate_output(view, shape, dtype):
    if tuple(view.shape) != tuple(shape):
        raise ValueError("output shape mismatch")
    if view.dtype != np.dtype(dtype):
        raise TypeError("output dtype mismatch")
    if view.readonly:
        raise ValueError("output is readonly")
    if not math.prod(shape):
        return
    # Sorted strides prove an injective layout, including transposes and reversals.
    span = view.dtype.itemsize
    for stride, size in sorted((abs(s), n) for s, n in zip(strides(view), view.shape) if n > 1):
        if stride < span:
            raise ValueError("output layout cannot be proven non-overlapping")
        span += stride * (size - 1)


def _layout_interval(view):
    byte_strides = strides(view)
    if not math.prod(view.shape):
        return byte_strides, view.ptr, view.ptr
    low = high = view.ptr
    for size, stride in zip(view.shape, byte_strides):
        delta = (size - 1) * stride
        low += min(0, delta)
        high += max(0, delta)
    return byte_strides, low, high + view.dtype.itemsize


def validate_aliases(inputs, outputs, allow_inplace=False):
    input_layouts = [(view, *_layout_interval(view)) for view in inputs if math.prod(view.shape)]
    output_layouts = []
    for output in outputs:
        if not math.prod(output.shape):
            continue
        output_strides, low, high = _layout_interval(output)
        for other, other_strides, lo, hi in input_layouts:
            if low < hi and lo < high:
                exact = (
                    output.ptr == other.ptr
                    and output.shape == other.shape
                    and output.dtype == other.dtype
                    and output_strides == other_strides
                )
                if allow_inplace and exact:
                    continue
                raise ValueError("unsafe overlapping output storage")
        for _, _, lo, hi in output_layouts:
            if low < hi and lo < high:
                raise ValueError("unsafe overlapping output storage")
        output_layouts.append((output, output_strides, low, high))
