# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""np.dot of a float16 vector and a float16 or integer vector inside a kernel."""

import numpy as np
import pytest
from numba_cuda_mlir import cuda

FLOATS = np.array([1.5, -2.0, 0.25], dtype=np.float16)


def assert_dot_matches_numpy(a, b):
    @cuda.jit
    def kernel(a, b, out):
        out[0] = np.dot(a, b)

    expected = np.dot(a, b)
    out = np.zeros(1, dtype=expected.dtype)
    kernel[1, 1](a, b, out)
    assert out[0] == expected


@pytest.mark.parametrize(
    "integers",
    [
        np.array([-100, 3, 7], dtype=np.int8),
        np.array([200, 3, 7], dtype=np.uint8),
        np.array([-30000, 3, 7], dtype=np.int16),
        np.array([60000, 3, 7], dtype=np.uint16),
        np.array([2**24 + 1, 3, 7], dtype=np.int32),
        np.array([3 * 10**9, 3, 7], dtype=np.uint32),
        np.array([2**63, 3, 7], dtype=np.uint64),
    ],
    ids=lambda array: array.dtype.name,
)
def test_dot_float16_and_integer_vectors(integers):
    assert_dot_matches_numpy(integers, FLOATS)
    assert_dot_matches_numpy(FLOATS, integers)


def test_dot_float16_rounds_once():
    floats = np.array([2048, 1, -2048], dtype=np.float16)
    assert_dot_matches_numpy(floats, np.ones(3, dtype=np.float16))
    assert_dot_matches_numpy(np.ones(3, dtype=np.int8), floats)


def test_dot_float16_multiplies_in_float32():
    a = np.array([1 + 2**-10, -1], dtype=np.float16)
    b = np.array([1 - 2**-10, 1], dtype=np.float16)
    assert_dot_matches_numpy(a, b)
    assert_dot_matches_numpy(b, a)
