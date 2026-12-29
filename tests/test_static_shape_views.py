# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from numba_cuda_mlir import cuda
from numba_cuda_mlir.numba_cuda.types import float64

ROWS, COLS = 4, 6
SOURCE = np.arange(ROWS * COLS, dtype=np.float64).reshape(ROWS, COLS)


@cuda.jit(device=True, inline=True)
def fill(m):
    for r in range(ROWS):
        for c in range(COLS):
            m[r, c] = r * COLS + c


@cuda.jit(device=True, inline=True)
def store(view, out):
    out[0] = view.shape[0]
    for i in range(view.shape[0]):
        out[i + 1] = view[i]


@cuda.jit
def local_column(out):
    m = cuda.local.array((ROWS, COLS), float64)
    fill(m)
    store(m[:, 2], out)


@cuda.jit
def shared_column(out):
    m = cuda.shared.array((ROWS, COLS), float64)
    fill(m)
    store(m[:, 2], out)


@cuda.jit
def local_rows(out):
    m = cuda.local.array((ROWS, COLS), float64)
    fill(m)
    store(m[1:3, 0], out)


@cuda.jit
def shared_rows(out):
    m = cuda.shared.array((ROWS, COLS), float64)
    fill(m)
    store(m[1:3, 0], out)


@pytest.mark.parametrize(
    "kernel, index",
    [
        pytest.param(local_column, (slice(None), 2), id="local-column"),
        pytest.param(shared_column, (slice(None), 2), id="shared-column"),
        pytest.param(local_rows, (slice(1, 3), 0), id="local-rows"),
        pytest.param(shared_rows, (slice(1, 3), 0), id="shared-rows"),
    ],
)
def test_tuple_index_of_static_shape_array(kernel, index):
    view = SOURCE[index]
    out = np.full(1 + max(ROWS, COLS), -1.0)
    kernel[1, 1](out)
    assert out[0] == view.shape[0]
    np.testing.assert_array_equal(out[1 : 1 + view.shape[0]], view)


@cuda.jit
def local_empty_tail(out):
    buf = cuda.local.array(3, float64)
    for i in range(3):
        buf[i] = i + 1
    alias = buf
    view = alias[3:]
    for i in range(view.size):
        view[i] = -1
    out[0] = view.size
    for i in range(3):
        out[i + 1] = buf[i]


def test_empty_tail_slice_of_local_array():
    buf = np.arange(1, 4, dtype=np.float64)
    out = np.full(4, -1.0)
    local_empty_tail[1, 1](out)
    assert out[0] == buf[3:].size
    np.testing.assert_array_equal(out[1:], buf)


@cuda.jit
def local_1d_transpose(out, out_shape, out_strides):
    buf = cuda.local.array(4, float64)
    for i in range(4):
        buf[i] = i + 1.0
    t = np.transpose(buf)
    out_shape[0] = t.shape[0]
    out_strides[0] = t.strides[0]
    t[1] = 99.0
    buf[2] = 77.0
    out[0] = buf[1]
    out[1] = t[2]
    for i in range(4):
        out[2 + i] = buf[i]


@cuda.jit
def shared_1d_transpose(out, out_shape, out_strides):
    buf = cuda.shared.array(4, float64)
    for i in range(4):
        buf[i] = i + 1.0
    t = np.transpose(buf)
    out_shape[0] = t.shape[0]
    out_strides[0] = t.strides[0]
    t[1] = 99.0
    buf[2] = 77.0
    out[0] = buf[1]
    out[1] = t[2]
    for i in range(4):
        out[2 + i] = buf[i]


@pytest.mark.parametrize(
    "kernel",
    [
        pytest.param(local_1d_transpose, id="local"),
        pytest.param(shared_1d_transpose, id="shared"),
    ],
)
def test_np_transpose_static_shape_1d(kernel):
    out = np.zeros(6, dtype=np.float64)
    out_shape = np.zeros(1, dtype=np.int64)
    out_strides = np.zeros(1, dtype=np.int64)
    kernel[1, 1](out, out_shape, out_strides)
    assert out_shape[0] == 4
    assert out_strides[0] == 8
    np.testing.assert_array_equal(out, np.array([99.0, 77.0, 1.0, 99.0, 77.0, 4.0]))


@pytest.mark.parametrize("space", ["local", "shared"])
@pytest.mark.parametrize("form", ["np_default", "np_axes", "attr_T", "method_default"])
def test_np_transpose_static_shape_2d(space, form):
    def make_kernel():
        if space == "local":

            @cuda.jit
            def kernel(out_view, out_buf, out_shape, out_strides, probe):
                buf = cuda.local.array((ROWS, COLS), float64)
                fill(buf)
                if form == "np_default":
                    t = np.transpose(buf)
                elif form == "np_axes":
                    t = np.transpose(buf, (1, 0))
                elif form == "attr_T":
                    t = buf.T
                else:
                    t = buf.transpose()
                out_shape[0] = t.shape[0]
                out_shape[1] = t.shape[1]
                out_strides[0] = t.strides[0]
                out_strides[1] = t.strides[1]
                for r in range(t.shape[0]):
                    for c in range(t.shape[1]):
                        out_view[r, c] = t[r, c]
                t[2, 1] = 99.0
                buf[3, 4] = 77.0
                probe[0] = buf[1, 2]
                probe[1] = t[4, 3]
                for r in range(ROWS):
                    for c in range(COLS):
                        out_buf[r, c] = buf[r, c]

            return kernel

        @cuda.jit
        def kernel(out_view, out_buf, out_shape, out_strides, probe):
            buf = cuda.shared.array((ROWS, COLS), float64)
            fill(buf)
            if form == "np_default":
                t = np.transpose(buf)
            elif form == "np_axes":
                t = np.transpose(buf, (1, 0))
            elif form == "attr_T":
                t = buf.T
            else:
                t = buf.transpose()
            out_shape[0] = t.shape[0]
            out_shape[1] = t.shape[1]
            out_strides[0] = t.strides[0]
            out_strides[1] = t.strides[1]
            for r in range(t.shape[0]):
                for c in range(t.shape[1]):
                    out_view[r, c] = t[r, c]
            t[2, 1] = 99.0
            buf[3, 4] = 77.0
            probe[0] = buf[1, 2]
            probe[1] = t[4, 3]
            for r in range(ROWS):
                for c in range(COLS):
                    out_buf[r, c] = buf[r, c]

        return kernel

    kernel = make_kernel()

    expected_buf = SOURCE.copy()
    expected_view = expected_buf.T.copy()
    expected_buf[1, 2] = 99.0
    expected_buf[3, 4] = 77.0

    out_view = np.zeros((COLS, ROWS), dtype=np.float64)
    out_buf = np.zeros((ROWS, COLS), dtype=np.float64)
    out_shape = np.zeros(2, dtype=np.int64)
    out_strides = np.zeros(2, dtype=np.int64)
    probe = np.zeros(2, dtype=np.float64)
    kernel[1, 1](out_view, out_buf, out_shape, out_strides, probe)

    assert tuple(out_shape) == (COLS, ROWS)
    assert tuple(out_strides) == (8, COLS * 8)
    np.testing.assert_array_equal(out_view, expected_view)
    np.testing.assert_array_equal(out_buf, expected_buf)
    np.testing.assert_array_equal(probe, np.array([99.0, 77.0]))


def test_np_transpose_shared_atomic_add_2d():
    @cuda.jit
    def kernel(out):
        s = cuda.shared.array((3, 4), float64)
        tid = cuda.threadIdx.x
        if tid == 0:
            for r in range(3):
                for c in range(4):
                    s[r, c] = r * 4 + c
        cuda.syncthreads()
        t = np.transpose(s)
        cuda.atomic.add(t, (tid, 1), 10.0)
        cuda.atomic.add(t, (2, 0), 1.0)
        cuda.syncthreads()
        if tid == 0:
            for r in range(3):
                for c in range(4):
                    out[r, c] = s[r, c]

    out = np.zeros((3, 4), dtype=np.float64)
    kernel[1, 4](out)
    expected = np.arange(12, dtype=np.float64).reshape(3, 4)
    expected[1, :] += 10.0
    expected[0, 2] += 4.0
    np.testing.assert_array_equal(out, expected)


def test_np_transpose_shared_atomic_add_1d():
    @cuda.jit
    def kernel(out):
        s = cuda.shared.array(4, float64)
        tid = cuda.threadIdx.x
        s[tid] = tid + 1.0
        cuda.syncthreads()
        t = np.transpose(s)
        cuda.atomic.add(t, 1, 2.0)
        cuda.syncthreads()
        out[tid] = s[tid]

    out = np.zeros(4, dtype=np.float64)
    kernel[1, 4](out)
    np.testing.assert_array_equal(out, np.array([1.0, 10.0, 3.0, 4.0]))
