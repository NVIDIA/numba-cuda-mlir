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
