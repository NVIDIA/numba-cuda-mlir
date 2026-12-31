# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A size mismatch in np.dot raises ValueError without reading out of bounds."""

import numpy as np
import pytest
from numba_cuda_mlir import cuda


def test_dot_1d_matches_numpy():
    @cuda.jit
    def kernel(a, b, out):
        out[0] = np.dot(a, b)

    a = (np.arange(5) % 7 - 3).astype(np.float64)
    b = (np.arange(5) % 5 - 2).astype(np.float64)
    out = np.zeros(1)
    kernel[1, 1](a, b, out)
    np.testing.assert_array_equal(out[0], np.dot(a, b))


def test_dot_2d_matches_numpy():
    @cuda.jit
    def kernel(a, b, out):
        result = np.dot(a, b).ravel()
        for i in range(out.size):
            out[i] = result[i]

    a = (np.arange(6) % 7 - 3).reshape(2, 3).astype(np.float64)
    b = (np.arange(12) % 5 - 2).reshape(3, 4).astype(np.float64)
    out = np.zeros(8)
    kernel[1, 1](a, b, out)
    np.testing.assert_array_equal(out.reshape(2, 4), np.tensordot(a, b, axes=(-1, -2)))


@pytest.mark.parametrize("shape_a,shape_b", [((5,), (3,)), ((3,), (5,))])
def test_dot_1d_dimension_mismatch(shape_a, shape_b):
    @cuda.jit(debug=True, opt=False)
    def kernel(a, b, out):
        out[0] = np.dot(a, b)

    with pytest.raises(ValueError):
        kernel[1, 1](np.ones(shape_a), np.ones(shape_b), np.zeros(1))


@pytest.mark.parametrize("shape_a,shape_b", [((2, 3), (4, 5)), ((2, 4), (3, 5))])
def test_dot_2d_dimension_mismatch(shape_a, shape_b):
    @cuda.jit(debug=True, opt=False)
    def kernel(a, b, out):
        result = np.dot(a, b).ravel()
        for i in range(out.size):
            out[i] = result[i]

    with pytest.raises(ValueError):
        kernel[1, 1](np.ones(shape_a), np.ones(shape_b), np.zeros(10))
