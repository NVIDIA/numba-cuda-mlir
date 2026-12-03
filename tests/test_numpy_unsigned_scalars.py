# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests that the NumPy scalar lowerings respect the signedness of their operands.

MLIR integer types are signless: ``i32`` does not record whether it holds a
``uint32`` or an ``int32``. Every site that emits a conversion or picks between
a signed and an unsigned operation has to re-derive that from the Numba type it
still has in hand, and a site that forgets does not fail loudly -- it takes
``convert``'s default, which is sign-extension for int-to-float and
zero-extension for int-to-int.

So these are wrong only once the top bit of the operand is set, and correct
everywhere below it.
"""

import numpy as np
import pytest

from numba_cuda_mlir import cuda

UNSIGNED = [np.uint8, np.uint16, np.uint32, np.uint64]
SIGNED = [np.int8, np.int16, np.int32, np.int64]


def top_bit(dtype):
    """The smallest value of `dtype` whose sign bit is set."""
    return np.dtype(dtype).type(np.iinfo(dtype).max // 2 + 1)


@pytest.fixture
def run_binary():
    def _run(func, a, b, dtype, out_dtype):
        @cuda.jit
        def kernel(out, x, y):
            out[0] = func(x[0], y[0])

        out = cuda.device_array(1, dtype=out_dtype)
        kernel[1, 1](
            out,
            cuda.to_device(np.array([a], dtype=dtype)),
            cuda.to_device(np.array([b], dtype=dtype)),
        )
        return out.copy_to_host()[0]

    return _run


@pytest.fixture
def run_unary():
    def _run(func, a, dtype, out_dtype):
        @cuda.jit
        def kernel(out, x):
            out[0] = func(x[0])

        out = cuda.device_array(1, dtype=out_dtype)
        kernel[1, 1](out, cuda.to_device(np.array([a], dtype=dtype)))
        return out.copy_to_host()[0]

    return _run


# np.divide converts both operands to the float result type. Without the
# signedness those conversions are arith.sitofp, so a uint32 of 2**31 enters
# the division as -2147483648.0.
@pytest.mark.parametrize("dtype", UNSIGNED, ids=lambda d: np.dtype(d).name)
def test_divide_unsigned_at_the_top_bit(run_binary, dtype):
    value = top_bit(dtype)
    got = run_binary(np.divide, value, 2, dtype, np.float64)
    expected = float(np.divide(value, np.dtype(dtype).type(2)))
    assert got == pytest.approx(expected, rel=1e-12), (
        f"np.divide({dtype.__name__} {value}, 2): expected {expected}, got {got}"
    )


@pytest.mark.parametrize("dtype", UNSIGNED, ids=lambda d: np.dtype(d).name)
def test_divide_unsigned_at_the_maximum(run_binary, dtype):
    value = np.dtype(dtype).type(np.iinfo(dtype).max)
    got = run_binary(np.divide, value, 2, dtype, np.float64)
    expected = float(np.divide(value, np.dtype(dtype).type(2)))
    assert got == pytest.approx(expected, rel=1e-12), (
        f"np.divide({dtype.__name__} {value}, 2): expected {expected}, got {got}"
    )


# Below the top bit the signed and unsigned readings agree, so these pass
# either way and pin that the fix does not disturb them.
@pytest.mark.parametrize("dtype", UNSIGNED + SIGNED, ids=lambda d: np.dtype(d).name)
def test_divide_below_the_sign_boundary_is_unchanged(run_binary, dtype):
    got = run_binary(np.divide, 7, 2, dtype, np.float64)
    assert got == pytest.approx(3.5), f"np.divide({dtype.__name__} 7, 2): got {got}"


@pytest.mark.parametrize("dtype", SIGNED, ids=lambda d: np.dtype(d).name)
def test_divide_negative_signed_is_unchanged(run_binary, dtype):
    got = run_binary(np.divide, -7, 2, dtype, np.float64)
    assert got == pytest.approx(-3.5), f"np.divide({dtype.__name__} -7, 2): got {got}"


# Absolute value of an unsigned integer is the identity. Emitting math.absi
# reads the operand as signed, so uint8(255) becomes int8(-1) and comes back
# as 1.
@pytest.mark.parametrize("dtype", UNSIGNED, ids=lambda d: np.dtype(d).name)
def test_absolute_unsigned_is_the_identity(run_unary, dtype):
    value = np.dtype(dtype).type(np.iinfo(dtype).max)
    got = run_unary(np.absolute, value, dtype, dtype)
    assert int(got) == int(value), (
        f"np.absolute({dtype.__name__} {value}): expected {value}, got {got}"
    )


@pytest.mark.parametrize("dtype", UNSIGNED, ids=lambda d: np.dtype(d).name)
def test_absolute_unsigned_at_the_top_bit(run_unary, dtype):
    value = top_bit(dtype)
    got = run_unary(np.absolute, value, dtype, dtype)
    assert int(got) == int(value), (
        f"np.absolute({dtype.__name__} {value}): expected {value}, got {got}"
    )


@pytest.mark.parametrize("dtype", SIGNED, ids=lambda d: np.dtype(d).name)
def test_absolute_signed_is_unchanged(run_unary, dtype):
    for value in (-7, 7):
        got = run_unary(np.absolute, value, dtype, dtype)
        assert int(got) == 7, f"np.absolute({dtype.__name__} {value}): got {got}"


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name)
def test_absolute_float_is_unchanged(run_unary, dtype):
    got = run_unary(np.absolute, -2.5, dtype, dtype)
    assert got == pytest.approx(2.5), f"np.absolute({dtype.__name__} -2.5): got {got}"
