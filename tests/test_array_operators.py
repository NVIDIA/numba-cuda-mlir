# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Array operators on local, shared and argument arrays, with broadcasting."""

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


@pytest.mark.parametrize("op", OPERATORS)
def test_broadcasting_operators_on_local_arrays(op):
    @cuda.jit
    def kernel(d, out):
        a = cuda.local.array((2, 3), np.float64)
        b = cuda.local.array((1, 3), np.float64)
        c = cuda.local.array(3, np.float64)
        for i in range(2):
            for j in range(3):
                a[i, j] = i * 3 + j + 7
        for j in range(3):
            b[0, j] = j + 1
            c[j] = 2 * j + 1
        r = op(a, b)
        s = op(c, a)
        t = op(a, d)
        for i in range(2):
            for j in range(3):
                out[0, i, j] = r[i, j]
                out[1, i, j] = s[i, j]
                out[2, i, j] = t[i, j]

    a = np.arange(7.0, 13.0).reshape(2, 3)
    b = np.arange(1.0, 4.0).reshape(1, 3)
    c = np.arange(1.0, 6.0, 2.0)
    d = np.array([[2.0], [3.0]])
    out = np.zeros((3, 2, 3))
    kernel[1, 1](d, out)
    np.testing.assert_allclose(out, np.stack([op(a, b), op(c, a), op(a, d)]))


@pytest.mark.parametrize("op", OPERATORS)
@pytest.mark.parametrize(
    "shape_a, shape_b", [((2, 3), (3,)), ((2, 1), (1, 3)), ((1, 3), (2, 3)), ((2, 3), (2, 1))]
)
def test_broadcasting_operators_on_argument_arrays(op, shape_a, shape_b):
    @cuda.jit
    def kernel(a, b, out):
        r = op(a, b)
        for i in range(r.shape[0]):
            for j in range(r.shape[1]):
                out[i, j] = r[i, j]

    a = np.arange(7.0, 7.0 + np.prod(shape_a)).reshape(shape_a)
    b = np.arange(1.0, 1.0 + np.prod(shape_b)).reshape(shape_b)
    expected = op(a, b)
    out = np.zeros_like(expected)
    kernel[1, 1](a, b, out)
    np.testing.assert_allclose(out, expected)


@pytest.mark.parametrize("op", OPERATORS)
@pytest.mark.parametrize("shared_size", [4, 0], ids=["static", "dynamic"])
def test_operators_on_shared_and_argument_arrays(op, shared_size):
    @cuda.jit
    def kernel(b, out):
        a = cuda.shared.array(shared_size, np.int32)
        for i in range(4):
            a[i] = 3 * i + 10
        r = op(a, a)
        s = op(a, b)
        for i in range(4):
            out[0, i] = r[i]
            out[1, i] = s[i]

    b = np.arange(1, 5, dtype=np.int32)
    out = np.zeros((2, 4))
    kernel[1, 1, 0, b.nbytes](b, out)
    a = np.arange(10, 22, 3, dtype=np.int32)
    np.testing.assert_allclose(out, np.stack([op(a, a), op(a, b)]))


@pytest.mark.parametrize(
    "func", [np.add, np.subtract, np.multiply, np.divide], ids=lambda func: func.__name__
)
def test_numpy_functions_on_local_arrays(func):
    @cuda.jit
    def kernel(out):
        a = cuda.local.array((2, 3), np.float64)
        b = cuda.local.array((2, 3), np.float64)
        for i in range(2):
            for j in range(3):
                a[i, j] = i * 3 + j + 7
                b[i, j] = j + 2
        r = func(a, b)
        for i in range(2):
            for j in range(3):
                out[i, j] = r[i, j]

    out = np.zeros((2, 3))
    kernel[1, 1](out)
    a = np.arange(7.0, 13.0).reshape(2, 3)
    b = np.tile(np.arange(2.0, 5.0), (2, 1))
    np.testing.assert_allclose(out, func(a, b))


def test_dot_of_scalar_and_array():
    @cuda.jit
    def kernel(a, out):
        r = np.dot(2.5, a)
        s = np.dot(a, -2.0)
        for i in range(2):
            for j in range(3):
                out[0, i, j] = r[i, j]
                out[1, i, j] = s[i, j]

    a = np.arange(6.0).reshape(2, 3)
    out = np.zeros((2, 2, 3))
    kernel[1, 1](a, out)
    np.testing.assert_allclose(out, np.stack([np.dot(2.5, a), np.dot(a, -2.0)]))


_OTHER_DTYPE_OPERANDS = {
    "bool": (np.array([True, False, True, False]), np.array([True, True, False, False])),
    "uint32-int32": (
        np.array([3_000_000_000, 5, 4_000_000_000, 6], np.uint32),
        np.array([-1, 7, -3, 2], np.int32),
    ),
    "float16": (
        np.array([1.5, -2.0, 3.25, 4.0], np.float16),
        np.array([0.5, 4.0, -0.25, 2.0], np.float16),
    ),
    "complex128-int32": (np.array([1 + 2j, -3j, 2.5, 1 - 1j]), np.array([-1, 7, -3, 2], np.int32)),
}
_OTHER_DTYPE_CASES = [
    (op, name)
    for name in _OTHER_DTYPE_OPERANDS
    for op in OPERATORS
    if (op, name) not in ((operator.sub, "bool"), (operator.floordiv, "complex128-int32"))
]


@pytest.mark.parametrize("op, operands", _OTHER_DTYPE_CASES)
def test_operators_on_arrays_of_other_dtypes(op, operands):
    a, b = _OTHER_DTYPE_OPERANDS[operands]
    dtype_a, dtype_b = a.dtype.type, b.dtype.type

    @cuda.jit
    def kernel(a, b, out):
        la = cuda.local.array(4, dtype_a)
        lb = cuda.local.array(4, dtype_b)
        for i in range(4):
            la[i] = a[i]
            lb[i] = b[i]
        r = op(a, b)
        s = op(la, lb)
        for i in range(4):
            out[0, i] = r[i]
            out[1, i] = s[i]

    with np.errstate(divide="ignore", invalid="ignore"):
        expected = op(a, b)
    out = np.zeros((2, 4), np.complex128 if expected.dtype.kind == "c" else np.float64)
    kernel[1, 1](a, b, out)
    np.testing.assert_allclose(out, np.stack([expected, expected]))


def _floor_division_operands(dtype):
    if np.issubdtype(dtype, np.floating):
        a = [5.5, -5.5, 5.5, -5.5, 1.0, 7.0, -0.0, 3.0]
        b = [2.9, 2.9, -2.9, -2.9, 0.1, 0.0, 2.0, -0.0]
    elif np.issubdtype(dtype, np.signedinteger):
        a = [7, -7, 7, -7, 6, np.iinfo(dtype).min, 5, 0]
        b = [2, 2, -2, -2, 3, -1, 0, 0]
    else:
        a = [7, 2**31 + 5, 6, 5]
        b = [2, 3, 3, 0]
    return np.array(a, dtype), np.array(b, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32, np.int64, np.uint32])
def test_floor_division_of_arrays(dtype):
    @cuda.jit
    def kernel(a, b, out):
        r = a // b
        for i in range(r.shape[0]):
            out[i] = r[i]

    a, b = _floor_division_operands(dtype)
    out = np.zeros_like(a)
    kernel[1, 1](a, b, out)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        expected = a // b
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_floor_division_of_local_arrays(dtype):
    @cuda.jit
    def kernel(x, y, out):
        a = cuda.local.array(8, dtype)
        b = cuda.local.array(8, dtype)
        for i in range(8):
            a[i] = x[i]
            b[i] = y[i]
        r = a // b
        for i in range(8):
            out[i] = r[i]

    a, b = _floor_division_operands(dtype)
    out = np.zeros_like(a)
    kernel[1, 1](a, b, out)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        np.testing.assert_array_equal(out, a // b)


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_floor_division_of_arrays_and_scalars(dtype):
    @cuda.jit
    def kernel(a, out):
        r = a // 3
        s = -7 // a
        for i in range(a.shape[0]):
            out[0, i] = r[i]
            out[1, i] = s[i]

    a, _ = _floor_division_operands(dtype)
    out = np.zeros((2, a.size))
    kernel[1, 1](a, out)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.testing.assert_array_equal(out, np.stack([a // 3, -7 // a]))


def test_local_arrays_of_incompatible_shapes():
    @cuda.jit(debug=True, opt=False)
    def kernel(out):
        a = cuda.local.array(4, np.float64)
        b = cuda.local.array(3, np.float64)
        for i in range(4):
            a[i] = i
        for i in range(3):
            b[i] = i
        r = a + b
        out[0] = r[0]

    with pytest.raises(ValueError):
        kernel[1, 1](np.zeros(1))


@pytest.mark.parametrize("size_a, size_b", [(4, 3), (3, 4)])
def test_argument_arrays_of_incompatible_shapes(size_a, size_b):
    @cuda.jit(debug=True, opt=False)
    def kernel(a, b, out):
        r = a + b
        out[0] = r[0]

    with pytest.raises(ValueError):
        kernel[1, 1](np.ones(size_a), np.ones(size_b), np.zeros(1))
