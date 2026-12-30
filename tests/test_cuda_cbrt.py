# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for operand coercion and type coverage in ``cuda.cbrt`` and ``cuda.fma``.

``Cuda_cbrt`` and ``Cuda_fma`` are ``ConcreteTemplate`` declarations offering
``float32`` and ``float64`` cases. Any operand that Numba converts to one of
those cases -- signed and unsigned integers, booleans, Python literals,
``float16``, and ``bfloat16`` -- is lowered by converting the operand to the
resolved result type with the source type's signedness before emitting the
``math`` dialect op.
"""

import sys

import numpy as np
import pytest

from numba_cuda_mlir import cuda
from numba_cuda_mlir.errors import TypingError


ALL_INT_DTYPES = [
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
]

SIGNED_INT_DTYPES = [np.int8, np.int16, np.int32, np.int64]

UNSIGNED_HIGH_BIT_CASES = [
    pytest.param(np.uint8, 255, np.float32, 1e-6, id="uint8-255"),
    pytest.param(np.uint16, 65535, np.float64, 1e-14, id="uint16-65535"),
    pytest.param(np.uint32, 2**31, np.float64, 1e-14, id="uint32-2pow31"),
    pytest.param(np.uint64, 2**63, np.float64, 1e-14, id="uint64-2pow63"),
]

# Cuda_cbrt resolves int8/int16/uint8 to float32 and wider integers to float64.
INT_EXPECTED_RESULT_DTYPE = {
    np.int8: (np.float32, 1e-6),
    np.int16: (np.float32, 1e-6),
    np.uint8: (np.float32, 1e-6),
    np.uint16: (np.float64, 1e-14),
    np.int32: (np.float64, 1e-14),
    np.uint32: (np.float64, 1e-14),
    np.int64: (np.float64, 1e-14),
    np.uint64: (np.float64, 1e-14),
}


@pytest.mark.parametrize("dtype", ALL_INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_cbrt_integer_positive(dtype):
    @cuda.jit
    def kernel(out, x):
        out[0] = cuda.cbrt(x)

    res_dtype, rtol = INT_EXPECTED_RESULT_DTYPE[dtype]
    out = cuda.device_array(1, dtype=res_dtype)
    kernel[1, 1](out, dtype(27))
    assert float(out.copy_to_host()[0]) == pytest.approx(3.0, rel=rtol)


@pytest.mark.parametrize("dtype", SIGNED_INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_cbrt_signed_integer_negative(dtype):
    @cuda.jit
    def kernel(out, x):
        out[0] = cuda.cbrt(x)

    res_dtype, rtol = INT_EXPECTED_RESULT_DTYPE[dtype]
    out = cuda.device_array(1, dtype=res_dtype)
    kernel[1, 1](out, dtype(-27))
    assert float(out.copy_to_host()[0]) == pytest.approx(-3.0, rel=rtol)


@pytest.mark.parametrize("dtype,value,res_dtype,rtol", UNSIGNED_HIGH_BIT_CASES)
def test_cbrt_unsigned_integer_high_bit(dtype, value, res_dtype, rtol):
    # High-bit unsigned values distinguish uitofp from sitofp: interpreting
    # the top bit as a sign bit produces a negative cube root.
    @cuda.jit
    def kernel(out, x):
        out[0] = cuda.cbrt(x)

    out = cuda.device_array(1, dtype=res_dtype)
    kernel[1, 1](out, dtype(value))
    expected = float(np.cbrt(res_dtype(value)))
    assert float(out.copy_to_host()[0]) == pytest.approx(expected, rel=rtol)


@pytest.mark.parametrize("value,expected", [(True, 1.0), (False, 0.0)], ids=["True", "False"])
def test_cbrt_bool_scalar(value, expected):
    @cuda.jit
    def kernel(out, x):
        out[0] = cuda.cbrt(x)

    out = cuda.device_array(1, dtype=np.float32)
    kernel[1, 1](out, np.bool_(value))
    assert float(out.copy_to_host()[0]) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("value,expected", [(True, 1.0), (False, 0.0)], ids=["True", "False"])
def test_cbrt_bool_array_element(value, expected):
    @cuda.jit
    def kernel(out, x):
        out[0] = cuda.cbrt(x[0])

    out = cuda.device_array(1, dtype=np.float32)
    inp = cuda.to_device(np.array([value], dtype=np.bool_))
    kernel[1, 1](out, inp)
    assert float(out.copy_to_host()[0]) == pytest.approx(expected, abs=1e-6)


def test_cbrt_python_literals():
    @cuda.jit
    def kernel(out):
        out[0] = cuda.cbrt(27)
        out[1] = cuda.cbrt(-27)
        out[2] = cuda.cbrt(True)
        out[3] = cuda.cbrt(False)

    out = cuda.device_array(4, dtype=np.float64)
    kernel[1, 1](out)
    got = out.copy_to_host()
    assert float(got[0]) == pytest.approx(3.0, rel=1e-14)
    assert float(got[1]) == pytest.approx(-3.0, rel=1e-14)
    assert float(got[2]) == pytest.approx(1.0, rel=1e-6)
    assert float(got[3]) == pytest.approx(0.0, abs=1e-6)


def test_cbrt_float16_computes_in_float32():
    @cuda.jit
    def kernel(out, x):
        out[0] = cuda.cbrt(x)

    out = cuda.device_array(1, dtype=np.float32)
    kernel[1, 1](out, np.float16(2.0))
    got = np.float32(out.copy_to_host()[0])
    expected_f32 = np.float32(np.cbrt(np.float32(2.0)))
    truncated_f16 = np.float32(np.float16(expected_f32))
    assert float(got) == pytest.approx(float(expected_f32), rel=1e-6)
    assert got != truncated_f16


@pytest.mark.skipif(sys.platform == "win32", reason="bfloat16 tests are disabled on Windows")
def test_cbrt_bfloat16_computes_in_float32():
    @cuda.jit
    def kernel(out, x):
        out[0] = cuda.cbrt(cuda.bfloat16(x))

    out = cuda.device_array(1, dtype=np.float32)
    kernel[1, 1](out, np.float32(2.0))
    got = np.float32(out.copy_to_host()[0])
    expected_f32 = np.float32(np.cbrt(np.float32(2.0)))
    # In bfloat16, cbrt(2.0) rounds to 1.2578125 (error > 2e-3 vs float32).
    assert float(got) == pytest.approx(float(expected_f32), rel=1e-6)
    assert abs(float(got) - float(expected_f32)) < 1e-5


@pytest.mark.parametrize(
    "dtype,rtol",
    [
        pytest.param(np.float32, 1e-6, id="float32"),
        pytest.param(np.float64, 1e-14, id="float64"),
    ],
)
@pytest.mark.parametrize("value", [2.0, -8.0])
def test_cbrt_float32_and_float64(dtype, rtol, value):
    @cuda.jit
    def kernel(out, x):
        out[0] = cuda.cbrt(x)

    out = cuda.device_array(1, dtype=dtype)
    kernel[1, 1](out, dtype(value))
    expected = float(np.cbrt(dtype(value)))
    assert float(out.copy_to_host()[0]) == pytest.approx(expected, rel=rtol)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128], ids=lambda d: np.dtype(d).name)
def test_cbrt_complex_raises_typing_error(dtype):
    @cuda.jit
    def kernel(out, x):
        out[0] = cuda.cbrt(x)

    out = cuda.device_array(1, dtype=dtype)
    with pytest.raises(TypingError):
        kernel[1, 1](out, dtype(1.0 + 2.0j))


@pytest.mark.parametrize(
    "a,b,c,expected",
    [
        pytest.param(np.bool_(True), np.float32(3.0), np.float32(4.0), 7.0, id="bool-f32-f32-true"),
        pytest.param(
            np.bool_(False), np.float32(3.0), np.float32(4.0), 4.0, id="bool-f32-f32-false"
        ),
        pytest.param(np.float32(2.0), np.bool_(True), np.float32(4.0), 6.0, id="f32-bool-f32-true"),
        pytest.param(
            np.float32(2.0), np.bool_(False), np.float32(4.0), 4.0, id="f32-bool-f32-false"
        ),
        pytest.param(np.float32(2.0), np.float32(3.0), np.bool_(True), 7.0, id="f32-f32-bool-true"),
        pytest.param(
            np.float32(2.0), np.float32(3.0), np.bool_(False), 6.0, id="f32-f32-bool-false"
        ),
        pytest.param(np.bool_(True), np.bool_(True), np.float32(4.0), 5.0, id="bool-bool-f32"),
        pytest.param(np.bool_(True), np.float32(3.0), np.bool_(True), 4.0, id="bool-f32-bool"),
        pytest.param(np.float32(2.0), np.bool_(True), np.bool_(True), 3.0, id="f32-bool-bool"),
        pytest.param(np.bool_(True), np.bool_(True), np.bool_(True), 2.0, id="bool-bool-bool-all"),
        pytest.param(
            np.bool_(True), np.bool_(False), np.bool_(True), 1.0, id="bool-bool-bool-mixed"
        ),
    ],
)
def test_fma_bool_operands(a, b, c, expected):
    @cuda.jit
    def kernel(out, x, y, z):
        out[0] = cuda.fma(x, y, z)

    out = cuda.device_array(1, dtype=np.float32)
    kernel[1, 1](out, a, b, c)
    assert float(out.copy_to_host()[0]) == pytest.approx(expected, rel=1e-6)


def test_fma_bool_with_float64_preserves_float64():
    @cuda.jit
    def kernel(out, a, b, c):
        out[0] = cuda.fma(a, b, c)

    out = cuda.device_array(1, dtype=np.float64)
    val = np.float64(1.0 + 1e-12)
    kernel[1, 1](out, np.bool_(True), val, np.float64(0.0))
    assert float(out.copy_to_host()[0]) == float(val)


def test_fma_bool_literals():
    @cuda.jit
    def kernel(out, x, y):
        out[0] = cuda.fma(True, x, y)
        out[1] = cuda.fma(x, True, y)
        out[2] = cuda.fma(x, y, True)
        out[3] = cuda.fma(False, x, y)

    out = cuda.device_array(4, dtype=np.float32)
    kernel[1, 1](out, np.float32(2.0), np.float32(3.0))
    got = out.copy_to_host()
    np.testing.assert_allclose(got, [5.0, 5.0, 7.0, 3.0], rtol=1e-6)
