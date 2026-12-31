# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import pytest

from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir import cuda
from numba_cuda_mlir.errors import TypingError


def test_complex32_signature():
    @cuda.jit
    def kernel(value, out):
        out[0] = value.real + value.imag

    kernel.compile("void(complex32, float16[:])")


def test_complex32_local_array_arithmetic():
    @cuda.jit
    def kernel(out):
        values = cuda.local.array(2, dtype=types.complex32)
        values[0] = types.complex32(1.5, -2.0)
        values[1] = values[0] * values[0] + values[0]
        out[0] = values[1].real
        out[1] = values[1].imag

    out = np.zeros(2, dtype=np.float16)
    kernel[1, 1](out)

    np.testing.assert_equal(out, np.array([-0.25, -8.0], dtype=np.float16))


class TestAtomicOnComplexComponents(unittest.TestCase):
    def test_atomic_on_real_1d(self):
        @cuda.jit
        def atomic_add_one(values):
            i = cuda.grid(1)
            cuda.atomic.add(values.real, i, 1)

        N = 32
        arr1 = np.arange(N) + np.arange(N) * 1j
        arr2 = arr1.copy()
        atomic_add_one[1, N](arr2)
        np.testing.assert_equal(arr1 + 1, arr2)

    def test_atomic_on_imag_1d(self):
        @cuda.jit
        def atomic_add_one_j(values):
            i = cuda.grid(1)
            cuda.atomic.add(values.imag, i, 1)

        N = 32
        arr1 = np.arange(N) + np.arange(N) * 1j
        arr2 = arr1.copy()
        atomic_add_one_j[1, N](arr2)
        np.testing.assert_equal(arr1 + 1j, arr2)

    def test_atomic_on_real_2d(self):
        @cuda.jit
        def atomic_add_one_2d(values):
            i, j = cuda.grid(2)
            if i < values.shape[0] and j < values.shape[1]:
                cuda.atomic.add(values.real, (i, j), 1)

        M, N = 4, 8
        arr1 = (np.arange(M * N) + np.arange(M * N) * 1j).reshape(M, N)
        arr2 = arr1.copy()
        atomic_add_one_2d[(1, 1), (M, N)](arr2)
        np.testing.assert_equal(arr1 + 1, arr2)

    def test_atomic_on_imag_2d(self):
        @cuda.jit
        def atomic_add_one_j_2d(values):
            i, j = cuda.grid(2)
            if i < values.shape[0] and j < values.shape[1]:
                cuda.atomic.add(values.imag, (i, j), 1)

        M, N = 4, 8
        arr1 = (np.arange(M * N) + np.arange(M * N) * 1j).reshape(M, N)
        arr2 = arr1.copy()
        atomic_add_one_j_2d[(1, 1), (M, N)](arr2)
        np.testing.assert_equal(arr1 + 1j, arr2)


N_SHARED = 32


@pytest.mark.parametrize(
    "complex_dtype,float_dtype",
    [
        (np.complex64, np.float32),
        (np.complex128, np.float64),
    ],
)
def test_shared_memory_complex_real_imag(complex_dtype, float_dtype):
    """Regression: .real/.imag on shared-memory complex arrays must preserve address space."""

    @cuda.jit
    def kernel(inp, out_real, out_imag):
        tid = cuda.threadIdx.x
        sm = cuda.shared.array(N_SHARED, dtype=complex_dtype)
        sm[tid] = inp[tid]
        cuda.syncthreads()
        out_real[tid] = sm.real[tid]
        out_imag[tid] = sm.imag[tid]

    rng = np.random.default_rng(42)
    inp = (rng.standard_normal(N_SHARED) + 1j * rng.standard_normal(N_SHARED)).astype(complex_dtype)
    out_real = np.zeros(N_SHARED, dtype=float_dtype)
    out_imag = np.zeros(N_SHARED, dtype=float_dtype)

    kernel[1, N_SHARED](inp, out_real, out_imag)

    np.testing.assert_allclose(out_real, inp.real)
    np.testing.assert_allclose(out_imag, inp.imag)


def test_shared_memory_complex32_real_imag():
    @cuda.jit
    def kernel(inp_real, inp_imag, out_real, out_imag):
        tid = cuda.threadIdx.x
        sm = cuda.shared.array(N_SHARED, dtype=types.complex32)
        sm[tid] = types.complex32(inp_real[tid], inp_imag[tid])
        cuda.syncthreads()
        out_real[tid] = sm.real[tid]
        out_imag[tid] = sm.imag[tid]

    rng = np.random.default_rng(42)
    inp_real = rng.standard_normal(N_SHARED).astype(np.float16)
    inp_imag = rng.standard_normal(N_SHARED).astype(np.float16)
    out_real = np.zeros(N_SHARED, dtype=np.float16)
    out_imag = np.zeros(N_SHARED, dtype=np.float16)

    kernel[1, N_SHARED](inp_real, inp_imag, out_real, out_imag)

    np.testing.assert_allclose(out_real, inp_real)
    np.testing.assert_allclose(out_imag, inp_imag)


@pytest.mark.parametrize(
    "complex_type",
    [
        np.complex64,
        np.complex128,
        complex,
        types.Complex("complex32", types.float16),
    ],
)
def test_complex_constructor_2args(complex_type):
    @cuda.jit
    def kernel(out):
        v = complex_type(1.5, -2.5)
        out[0] = np.complex128(v)

    out = np.zeros(1, dtype=np.complex128)
    kernel[1, 1](out)

    np.testing.assert_equal(out[0], np.complex128(1.5 - 2.5j))


@pytest.mark.parametrize(
    "conversion",
    ["assignment", "numpy", "builtin-1arg", "builtin-2arg"],
)
@pytest.mark.parametrize(
    "source,expected",
    [
        (np.uint64(2**63), np.complex128(2**63)),
        (np.int64(-1024), np.complex128(-1024)),
    ],
    ids=["unsigned", "signed"],
)
def test_integer_to_complex_preserves_signedness(conversion, source, expected):
    @cuda.jit
    def kernel(inp, out):
        if conversion == "numpy":
            out[0] = np.complex128(inp[0])
        elif conversion == "builtin-1arg":
            out[0] = complex(inp[0])
        elif conversion == "builtin-2arg":
            out[0] = complex(inp[0], 0)
        else:
            out[0] = inp[0]

    inp = np.array([source])
    out = np.zeros(1, dtype=np.complex128)
    kernel[1, 1](inp, out)

    np.testing.assert_equal(out[0], expected)


NAN = float("nan")

# (lhs, rhs, lhs == rhs). The zero and NaN rows distinguish an IEEE comparison
# of the components from a comparison of their bit patterns.
EQUALITY_CASES = [
    (1 + 2j, 1 + 2j, True),
    (1 + 2j, 3 + 4j, False),
    (1 + 2j, 3 + 2j, False),
    (1 + 2j, 1 - 2j, False),
    (complex(0.0, 0.0), complex(-0.0, 0.0), True),
    (complex(0.0, 0.0), complex(0.0, -0.0), True),
    (complex(0.0, 0.0), complex(-0.0, -0.0), True),
    (complex(NAN, 0.0), complex(NAN, 0.0), False),
    (complex(1.0, NAN), complex(1.0, NAN), False),
    (complex(NAN, NAN), complex(NAN, NAN), False),
    (complex(NAN, 0.0), 1 + 2j, False),
]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_equality_comparisons(dtype):
    @cuda.jit
    def kernel(lhs, rhs, equal, unequal):
        i = cuda.grid(1)
        if i < lhs.size:
            equal[i] = lhs[i] == rhs[i]
            unequal[i] = lhs[i] != rhs[i]

    lhs = np.array([case[0] for case in EQUALITY_CASES], dtype=dtype)
    rhs = np.array([case[1] for case in EQUALITY_CASES], dtype=dtype)
    expected = np.array([case[2] for case in EQUALITY_CASES], dtype=np.bool_)
    np.testing.assert_array_equal(expected, lhs == rhs)

    equal = np.zeros(lhs.size, dtype=np.bool_)
    unequal = np.zeros(lhs.size, dtype=np.bool_)
    kernel[1, lhs.size](lhs, rhs, equal, unequal)

    np.testing.assert_array_equal(equal, expected)
    np.testing.assert_array_equal(unequal, ~expected)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_equality_against_other_numbers(dtype):
    """Equality promotes a narrower complex or a real operand to a common complex type."""

    @cuda.jit
    def kernel(value, wide, out):
        z = value[0]
        out[0] = z == 0
        out[1] = z != 0j
        out[2] = z == 1.0
        out[3] = z == wide[0]

    value = np.array([1 + 0j], dtype=dtype)
    wide = np.array([1 + 0j], dtype=np.complex128)
    out = np.zeros(4, dtype=np.bool_)
    kernel[1, 1](value, wide, out)

    np.testing.assert_array_equal(out, [False, True, True, True])


def test_complex_ordering_is_rejected():
    """Python defines no ordering on complex values, so typing must refuse it."""

    @cuda.jit
    def less(a, b, out):
        out[0] = a[0] < b[0]

    @cuda.jit
    def less_equal(a, b, out):
        out[0] = a[0] <= b[0]

    signature = "void(complex128[:], complex128[:], bool_[:])"
    with pytest.raises(TypingError, match=r"lt\(complex128, complex128\)"):
        less.compile(signature)
    with pytest.raises(TypingError, match=r"le\(complex128, complex128\)"):
        less_equal.compile(signature)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_matrix_product(dtype):
    @cuda.jit
    def kernel(a, b, out):
        product = a @ b
        dot = np.dot(a, b)
        for i in range(product.shape[0]):
            for j in range(product.shape[1]):
                out[0, i, j] = product[i, j]
                out[1, i, j] = dot[i, j]

    a = np.array([[1 + 2j, -3j, 0.5], [2 - 1j, 4, -1 + 1j]], dtype=dtype)
    b = np.array([[1j, 2], [1 - 1j, -0.5j], [3, 2 + 2j]], dtype=dtype)
    out = np.zeros((2, 2, 2), dtype=dtype)
    kernel[1, 1](a, b, out)

    np.testing.assert_array_equal(out, [a @ b, a @ b])
