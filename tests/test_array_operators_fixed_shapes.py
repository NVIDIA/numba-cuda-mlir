# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Array operators on arrays with static shapes, such as local and shared arrays."""

import operator

import numpy as np
import pytest
from numba_cuda_mlir import cuda

OPERATORS = (operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv)


@pytest.mark.parametrize("op", OPERATORS)
def test_operators_on_local_arrays(op):
    @cuda.jit
    def kernel(out):
        a = cuda.local.array((2, 3), np.float64)
        b = cuda.local.array((2, 3), np.float64)
        for i in range(2):
            for j in range(3):
                a[i, j] = i * 3 + j + 7
                b[i, j] = j + 2
        r = op(a, b)
        for i in range(2):
            for j in range(3):
                out[i, j] = r[i, j]

    out = np.zeros((2, 3))
    kernel[1, 1](out)
    a = np.arange(7.0, 13.0).reshape(2, 3)
    b = np.tile(np.arange(2.0, 5.0), (2, 1))
    np.testing.assert_allclose(out, op(a, b))


@pytest.mark.parametrize("op", OPERATORS[:4])
def test_broadcasting_operators_on_local_arrays(op):
    @cuda.jit
    def kernel(out):
        a = cuda.local.array((2, 3), np.float64)
        c = cuda.local.array((1, 3), np.float64)
        for i in range(2):
            for j in range(3):
                a[i, j] = i * 3 + j + 7
        for j in range(3):
            c[0, j] = j + 1
        r = op(a, c)
        for i in range(2):
            for j in range(3):
                out[i, j] = r[i, j]

    out = np.zeros((2, 3))
    kernel[1, 1](out)
    a = np.arange(7.0, 13.0).reshape(2, 3)
    c = np.arange(1.0, 4.0).reshape(1, 3)
    np.testing.assert_allclose(out, op(a, c))


@pytest.mark.parametrize("op", OPERATORS)
def test_operators_on_shared_and_argument_arrays(op):
    @cuda.jit
    def kernel(b, out):
        a = cuda.shared.array(4, np.int32)
        for i in range(4):
            a[i] = 3 * i + 10
        r = op(a, a)
        s = op(a, b)
        for i in range(4):
            out[0, i] = r[i]
            out[1, i] = s[i]

    b = np.arange(1, 5, dtype=np.int32)
    out = np.zeros((2, 4))
    kernel[1, 1](b, out)
    a = np.arange(10, 22, 3, dtype=np.int32)
    np.testing.assert_allclose(out, np.stack([op(a, a), op(a, b)]))
