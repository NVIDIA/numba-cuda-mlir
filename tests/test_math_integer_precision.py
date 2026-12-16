# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests that ``math.<f>`` of an integer computes and is typed in float64.

Two halves, at two layers. The lowering picked the float domain from the bit
width of the operand, so any integer narrower than 64 bits computed in
float32 -- seven correct digits instead of sixteen. And the typing declared
the result to be the *same type as the input*, so an integer argument gave an
integer result and the float value was truncated the moment it was used in
another expression.

The second half is the one the filed symptom does not show, and it is wrong
for int64 and uint64 too, which the first half is not.

CPython's ``math`` is the oracle.
"""

import math

import numpy as np
import pytest

from numba_cuda_mlir import cuda

INT_DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]

# Functions that take one argument and return a real for a positive integer.
UNARY = [math.sqrt, math.log, math.log2, math.log10, math.exp, math.sin, math.cos, math.atan]


@pytest.fixture
def run_unary():
    def _run(func, value, dtype):
        @cuda.jit
        def kernel(out, x):
            out[0] = func(x[0])

        out = cuda.device_array(1, dtype=np.float64)
        kernel[1, 1](out, cuda.to_device(np.array([value], dtype=dtype)))
        return float(out.copy_to_host()[0])

    return _run


@pytest.mark.parametrize("func", UNARY, ids=lambda f: f.__name__)
@pytest.mark.parametrize("dtype", INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_unary_math_of_an_integer_computes_in_float64(run_unary, func, dtype):
    got = run_unary(func, 2, dtype)
    expected = func(2)
    assert got == pytest.approx(expected, rel=1e-15), (
        f"{func.__name__}({np.dtype(dtype).name} 2): expected {expected}, got {got}"
    )


# 2147483647 is exactly representable in float64 and not in float32, so a
# float32 round trip shows up as a changed value rather than as lost digits.
@pytest.mark.parametrize(
    "func", [math.fabs, math.floor, math.ceil, math.trunc], ids=lambda f: f.__name__
)
def test_exact_integers_survive(run_unary, func):
    value = 2147483647
    got = run_unary(func, value, np.int32)
    assert got == float(func(value)), f"{func.__name__}({value}): got {got}"


def test_hypot_of_an_integer_is_exact(run_unary):
    @cuda.jit
    def kernel(out, x):
        out[0] = math.hypot(x[0], 0.0)

    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](out, cuda.to_device(np.array([2147483647], dtype=np.int32)))
    assert float(out.copy_to_host()[0]) == 2147483647.0


def test_fmod_of_an_integer_is_exact(run_unary):
    @cuda.jit
    def kernel(out, x):
        out[0] = math.fmod(x[0], 3.0)

    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](out, cuda.to_device(np.array([2147483647], dtype=np.int32)))
    assert float(out.copy_to_host()[0]) == pytest.approx(math.fmod(2147483647, 3.0))


# The declared return type leaks: if math.sqrt(int) is typed as an integer,
# the value is truncated as soon as it takes part in another expression. This
# half is wrong for every integer width, int64 and uint64 included.
@pytest.mark.parametrize("dtype", INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_result_of_math_on_an_integer_is_a_float(dtype):
    @cuda.jit
    def kernel(out, x):
        value = math.sqrt(x[0])
        out[0] = value * value

    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](out, cuda.to_device(np.array([2], dtype=dtype)))
    got = float(out.copy_to_host()[0])
    assert got == pytest.approx(2.0, rel=1e-12), (
        f"sqrt({np.dtype(dtype).name} 2) squared: expected ~2.0, got {got}"
    )


@pytest.mark.parametrize("dtype", INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_math_result_keeps_its_fraction_when_subtracted(dtype):
    @cuda.jit
    def kernel(out, x):
        out[0] = math.sqrt(x[0]) - 1

    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](out, cuda.to_device(np.array([2], dtype=dtype)))
    got = float(out.copy_to_host()[0])
    assert got == pytest.approx(math.sqrt(2) - 1, rel=1e-12), (
        f"sqrt({np.dtype(dtype).name} 2) - 1: got {got}"
    )


# Float arguments are untouched: a float32 operand still computes in float32.
def test_float32_argument_still_computes_in_float32(run_unary):
    @cuda.jit
    def kernel(out, x):
        out[0] = math.sqrt(x[0])

    out = cuda.device_array(1, dtype=np.float32)
    kernel[1, 1](out, cuda.to_device(np.array([2.0], dtype=np.float32)))
    assert np.float32(out.copy_to_host()[0]) == np.float32(math.sqrt(2.0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name)
def test_float_arguments_are_unchanged(run_unary, dtype):
    got = run_unary(math.sqrt, 2.0, dtype)
    rel = 1e-6 if dtype is np.float32 else 1e-15
    assert got == pytest.approx(math.sqrt(2.0), rel=rel)


# floor/ceil/trunc of an integer are documented to return that integer, and
# the declared return type already says so.
@pytest.mark.parametrize("func", [math.floor, math.ceil, math.trunc], ids=lambda f: f.__name__)
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32], ids=lambda d: np.dtype(d).name)
def test_floor_ceil_trunc_of_an_integer_keep_the_value(func, dtype):
    @cuda.jit
    def kernel(out, x):
        out[0] = func(x[0])

    value = 2147483647
    out = cuda.device_array(1, dtype=np.int64)
    kernel[1, 1](out, cuda.to_device(np.array([value], dtype=dtype)))
    assert int(out.copy_to_host()[0]) == value


@pytest.mark.parametrize(
    ("lhs_type", "rhs_type", "expected_type"),
    [
        ("float32", "float16", "float32"),
        ("float16", "float32", "float32"),
        ("float32", "float64", "float64"),
        ("float16", "float64", "float64"),
        ("int32", "float32", "float64"),
        ("float32", "int32", "float64"),
        ("float16", "float16", "float16"),
        ("float32", "float32", "float32"),
        ("float64", "float64", "float64"),
    ],
)
def test_binary_math_mixed_operand_typing_matches_lowering(lhs_type, rhs_type, expected_type):
    from numba_cuda_mlir.descriptor import mlir_target
    from numba_cuda_mlir.numba_cuda import types

    typingctx = mlir_target.typing_context
    fn_type = typingctx.resolve_value_type(math.nextafter)
    lhs = getattr(types, lhs_type)
    rhs = getattr(types, rhs_type)
    expected = getattr(types, expected_type)
    sig = fn_type.get_call_type(typingctx, (lhs, rhs), {})
    assert sig.return_type == expected


@pytest.mark.parametrize(
    ("lhs_dtype", "rhs_dtype"),
    [(np.float32, np.float16), (np.float16, np.float32)],
)
def test_mixed_float32_float16_nextafter_computes_in_float32(lhs_dtype, rhs_dtype):
    @cuda.jit
    def kernel(out, x, y):
        out[0] = math.nextafter(x[0], y[0])

    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](
        out,
        cuda.to_device(np.array([1.0], dtype=lhs_dtype)),
        cuda.to_device(np.array([2.0], dtype=rhs_dtype)),
    )
    expected = float(np.nextafter(np.float32(1.0), np.float32(2.0)))
    assert float(out.copy_to_host()[0]) == expected
