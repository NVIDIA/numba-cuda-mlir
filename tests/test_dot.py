# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""np.dot of arrays with more than one dimension inside a kernel."""

import numpy as np
import pytest
from numba_cuda_mlir import cuda


def values(shape, dtype=np.float64):
    x = np.arange(np.prod(shape)) % 23 - 7
    if np.issubdtype(dtype, np.bool_):
        return (np.arange(np.prod(shape)) % 3 != 0).reshape(shape)
    if np.issubdtype(dtype, np.floating):
        x = x + 0.5
    return x.astype(dtype).reshape(shape)


def assert_dot_matches_numpy(a, b):
    @cuda.jit
    def kernel(a, b, out):
        result = np.dot(a, b).ravel()
        for i in range(out.size):
            out[i] = result[i]

    # np.dot() of an N-D and an M-D array is deprecated since NumPy 2.6
    expected = np.tensordot(a, b, axes=(-1, max(-2, -b.ndim)))
    out = np.zeros(expected.size, dtype=expected.dtype)
    kernel[1, 1](a, b, out)
    np.testing.assert_array_equal(out.reshape(expected.shape), expected)


@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((2, 3), (3,)),
        ((2, 3, 4), (4,)),
        ((3,), (3, 4)),
        ((3,), (2, 3, 4)),
        ((2, 3, 4), (4, 5)),
        ((2, 3), (4, 3, 5)),
        ((2, 3, 4), (5, 4, 3)),
    ],
)
def test_dot_shapes(shape_a, shape_b):
    assert_dot_matches_numpy(values(shape_a), values(shape_b))


@pytest.mark.parametrize(
    "dtype_a,dtype_b",
    [
        (np.int64, np.float64),
        (np.float64, np.int32),
        (np.float32, np.float64),
        (np.int8, np.int8),
        (np.uint32, np.int32),
        (np.float16, np.float16),
    ],
)
def test_dot_dtypes(dtype_a, dtype_b):
    assert_dot_matches_numpy(values((2, 3), dtype_a), values(3, dtype_b))
    assert_dot_matches_numpy(values(3, dtype_a), values((3, 2), dtype_b))


BOOLEAN_DTYPE_PAIRS = [
    (np.bool_, np.bool_),
    (np.bool_, np.float64),
    (np.float64, np.bool_),
    (np.bool_, np.int32),
    (np.int32, np.bool_),
    (np.bool_, np.int8),
    (np.int8, np.bool_),
    (np.bool_, np.uint8),
    (np.uint8, np.bool_),
]


@pytest.mark.parametrize("dtype_a,dtype_b", BOOLEAN_DTYPE_PAIRS)
def test_dot_boolean(dtype_a, dtype_b):
    assert_dot_matches_numpy(values((2, 3), dtype_a), values(3, dtype_b))
    assert_dot_matches_numpy(values(3, dtype_a), values((3, 2), dtype_b))
    assert_dot_matches_numpy(values((2, 3), dtype_a), values((3, 4), dtype_b))


@pytest.mark.parametrize("dtype_a,dtype_b", BOOLEAN_DTYPE_PAIRS)
def test_dot_1d_boolean(dtype_a, dtype_b):
    @cuda.jit
    def kernel(a, b, out):
        out[0] = np.dot(a, b)

    a = values(6, dtype_a)
    b = values(6, dtype_b)
    expected = np.dot(a, b)
    out = np.zeros(1, dtype=np.asarray(expected).dtype)
    kernel[1, 1](a, b, out)
    np.testing.assert_array_equal(out[0], expected)


def test_dot_fortran_order():
    a = values((3, 4))
    assert_dot_matches_numpy(np.asfortranarray(a), values(4))
    assert_dot_matches_numpy(values(4), a.T)


def test_dot_slices():
    @cuda.jit
    def kernel(a, v, out):
        left = np.dot(a[::2, ::2], v[::3])
        right = np.dot(v[::-2], a[:, 1::3])
        for i in range(3):
            out[0, i] = left[i]
            out[1, i] = right[i]

    a = values((6, 8))
    v = values(12)
    out = np.zeros((2, 3))
    kernel[1, 1](a, v, out)
    np.testing.assert_array_equal(out, [a[::2, ::2] @ v[::3], v[::-2] @ a[:, 1::3]])


@pytest.mark.parametrize("shape_a,shape_b", [((2, 3), (4,)), ((4,), (3, 2))])
def test_dot_mismatched_dimensions(shape_a, shape_b):
    @cuda.jit(debug=True, opt=False)
    def kernel(a, b, out):
        out[0] = np.dot(a, b)[0]

    with pytest.raises(ValueError):
        kernel[1, 1](values(shape_a), values(shape_b), np.zeros(1))
