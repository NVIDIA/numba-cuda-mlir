# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External GPU storage for ufunc tests, without an optional array library."""

import numpy as np
from cuda.bindings import driver
from cuda.core import Device
from cuda.core.utils import StridedMemoryView


def check(result):
    error, *values = result
    if int(error) != 0:
        raise RuntimeError(f"CUDA driver error: {error}")
    return values[0] if len(values) == 1 else tuple(values)


def to_gpu(values):
    """Copy test data into a resource-owned SMV, preserving C/F layout."""
    host = np.asarray(values)
    host = np.array(host, copy=True, order="K")
    device = Device()
    device.set_current()
    stream = device.create_stream()
    buffer = device.memory_resource.allocate(max(host.nbytes, 1), stream=stream)
    stream.sync()
    if host.nbytes:
        check(driver.cuMemcpyHtoD(int(buffer.handle), host.ctypes.data, host.nbytes))
    return StridedMemoryView.from_buffer(
        buffer,
        host.shape,
        tuple(stride // host.itemsize for stride in host.strides),
        dtype=host.dtype,
    )


def from_gpu(values):
    """Read an SMV's logical values using the bindings, including strided views."""
    if not isinstance(values, StridedMemoryView):
        return values
    shape = values.shape
    strides = values._layout.strides_in_bytes
    if strides is None:
        stride = values.dtype.itemsize
        reverse_strides = []
        for size in reversed(shape):
            reverse_strides.append(stride)
            stride *= size
        strides = tuple(reversed(reverse_strides))
    if any(size == 0 for size in shape):
        return np.empty(shape, dtype=values.dtype)
    low = sum(min(0, (size - 1) * stride) for size, stride in zip(shape, strides))
    high = sum(max(0, (size - 1) * stride) for size, stride in zip(shape, strides))
    storage = np.empty(high - low + values.dtype.itemsize, dtype=np.uint8)
    check(driver.cuMemcpyDtoH(storage.ctypes.data, values.ptr + low, storage.nbytes))
    return np.ndarray(
        shape, dtype=values.dtype, buffer=storage, offset=-low, strides=strides
    ).copy()


class CAIOnly:
    def __init__(self, values, *, shape=None, strides=None, offset=0, readonly=False):
        self.values = values
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": values.shape if shape is None else shape,
            "strides": values._layout.strides_in_bytes if strides is None else strides,
            "typestr": values.dtype.str,
            "data": (values.ptr + offset, readonly),
            "stream": None,
        }
