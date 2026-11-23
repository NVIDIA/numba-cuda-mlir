# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from numba_cuda_mlir import types
from numba_cuda_mlir.experimental.host import host_jit
from numba_cuda_mlir.numba_cuda.core.errors import TypingError

UINT64_GLOBAL = np.uint64(2**64 - 1)


@pytest.mark.parametrize("value", [0, 2**63 - 1, 2**63, 2**64 - 1])
def test_uint64_captures(value, monkeypatch):
    captured = np.uint64(value)
    monkeypatch.setitem(globals(), "UINT64_GLOBAL", captured)

    @host_jit
    def read_global():
        return UINT64_GLOBAL

    @host_jit
    def read_closure():
        return captured

    assert read_global() == value
    assert read_closure() == value


@pytest.mark.parametrize(
    "dtype,values",
    [
        (np.bool_, [False, True]),
        (np.int8, [-128, 127]),
        (np.uint8, [0, 255]),
        (np.int16, [-32768, 32767]),
        (np.uint16, [0, 65535]),
        (np.int32, [-(2**31), 2**31 - 1]),
        (np.uint32, [0, 2**32 - 1]),
        (np.int64, [-(2**63), 2**63 - 1]),
        (np.uint64, [0, 2**64 - 1]),
        (np.float32, [-1.25, 3.5]),
        (np.float64, [-1.25, 3.5]),
    ],
)
def test_scalar_roundtrip(dtype, values):
    @host_jit
    def identity(value):
        return value

    for value in values:
        assert identity(dtype(value)) == dtype(value)


def test_arithmetic_branching_and_loops():
    @host_jit
    def compute(n):
        result = 0
        for i in range(n):
            if i % 2 == 0:
                result += i * 3
            else:
                result -= i
        while result < 0:
            result += 2
        return result

    for n in (0, 1, 2, 7, 20):
        assert compute(n) == compute.py_func(n)


def test_bitwise_unary_and_comparisons():
    @host_jit
    def compute(a, b):
        value = ~a
        value &= b
        value |= a
        value ^= b
        if a < b and a != b:
            return -value
        if a >= b or a == b:
            return +value
        return 0

    for args in ((5, 3), (-5, 3), (3, 3)):
        assert compute(*args) == compute.py_func(*args)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "a,b",
    [
        (float("nan"), 0.0),
        (0.0, float("nan")),
        (float("nan"), float("nan")),
        (1.0, 2.0),
        (1.0, 1.0),
        (0.0, -0.0),
    ],
)
def test_float_inequality(dtype, a, b):
    @host_jit
    def not_equal(a, b):
        return a != b

    assert not_equal(dtype(a), dtype(b)) == bool(dtype(a) != dtype(b))


@pytest.mark.parametrize(
    "args",
    [(7, 3), (-7, 3), (7, -3), (-7, -3), (7.5, 2.5)],
)
def test_division_and_remainder(args):
    @host_jit
    def divide(a, b):
        return a / b

    @host_jit
    def quotient(a, b):
        return a // b

    @host_jit
    def remainder(a, b):
        return a % b

    for compiled in (divide, quotient, remainder):
        expected = compiled.py_func(*args)
        assert compiled(*args) == expected
        with pytest.raises(ZeroDivisionError):
            compiled(args[0], 0)
        assert compiled(*args) == expected


@pytest.mark.parametrize("value", [0, 2, -2, 0.0, -0.0, 2.0, float("nan")])
def test_boolean_conversions(value):
    @host_jit
    def captured():
        return bool(value)

    @host_jit
    def runtime(value):
        return bool(value)

    assert captured() is bool(value)
    assert runtime(value) is bool(value)


def test_scalar_constructors():
    @host_jit
    def construct(value):
        result = float(np.int32(abs(int(value))))
        return result + 1.0 if bool(2) else result

    for value in (-3.75, 0.0, 2.5):
        assert construct(value) == construct.py_func(value)


@pytest.mark.parametrize(
    "dtype", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64]
)
@pytest.mark.parametrize("source_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("opt_level", [0, 3])
def test_float_to_integer_boundaries(dtype, source_dtype, opt_level):
    @host_jit(opt_level=opt_level)
    def convert(value):
        return dtype(value)

    limits = np.iinfo(dtype)
    lower = source_dtype(int(limits.min))
    upper = source_dtype(int(limits.max) + 1)
    last = np.nextafter(upper, source_dtype(-np.inf))
    for value in (source_dtype(-0.5), source_dtype(0.5), lower, last, source_dtype(1.5)):
        assert convert(value) == int(value)


@pytest.mark.parametrize(
    "value,error",
    [
        (float("nan"), ValueError),
        (float("inf"), OverflowError),
        (-float("inf"), OverflowError),
        (1e30, OverflowError),
    ],
)
@pytest.mark.parametrize("opt_level", [0, 3])
def test_float_to_integer_return_errors(value, error, opt_level):
    @host_jit(types.int64(types.float64), opt_level=opt_level)
    def return_cast(value):
        return value

    with pytest.raises(error):
        return_cast(value)
    assert return_cast(-2.75) == -2


@pytest.mark.parametrize("opt_level", [0, 3])
@pytest.mark.parametrize("inplace", [False, True])
def test_signed_remainder_boundary(opt_level, inplace):
    def ordinary(a, b):
        return a % b

    def mutate(a, b):
        a %= b
        return a

    remainder = host_jit(opt_level=opt_level)(mutate if inplace else ordinary)
    minimum = -(2**63)
    assert remainder(minimum, -1) == 0


@pytest.mark.parametrize("opt_level", [0, 3])
def test_mixed_integer_division_and_remainder(opt_level):
    @host_jit(opt_level=opt_level)
    def quotient(a, b):
        return a // b

    @host_jit(opt_level=opt_level)
    def remainder(a, b):
        return a % b

    @host_jit(opt_level=opt_level)
    def divide(a, b):
        return a / b

    # Widening a narrow -1 must preserve its sign before checking overflow.
    with pytest.raises(OverflowError):
        quotient(-(2**63), np.int8(-1))
    assert remainder(-(2**63), np.int8(-1)) == 0
    for compiled, expected in ((quotient, -3), (remainder, 2), (divide, -7 / 3)):
        assert compiled(np.int8(-7), np.uint32(3)) == expected


def test_signed_division_overflow():
    @host_jit
    def quotient(a, b):
        return a // b

    with pytest.raises(OverflowError):
        quotient(-(2**63), -1)
    assert quotient(-(2**63), 1) == -(2**63)


@pytest.mark.parametrize(
    "a,b",
    [
        (7.5, 2.0),
        (-7.5, 2.0),
        (7.5, -2.0),
        (-7.5, -2.0),
        (0.0, -2.0),
        (-0.0, 2.0),
        (1.0, 0.1),
    ],
)
def test_float_floor_division_and_remainder(a, b):
    @host_jit
    def quotient(a, b):
        return a // b

    @host_jit
    def remainder(a, b):
        return a % b

    for compiled, expected in ((quotient, a // b), (remainder, a % b)):
        actual = compiled(a, b)
        assert actual == expected
        assert np.signbit(actual) == np.signbit(expected)


@pytest.mark.parametrize("args", [(7, 3), (-7, 3), (7.5, 2.5)])
def test_inplace_arithmetic(args):
    @host_jit
    def compute(a, b):
        a += b
        a -= 1
        a *= 2
        a /= b
        a //= 2
        a %= 3
        return a

    assert compute(*args) == compute.py_func(*args)
    with pytest.raises(ZeroDivisionError):
        compute(args[0], 0)
    assert compute(*args) == compute.py_func(*args)


def test_reject_unsupported_scalar_operations():
    def power(value):
        return value**2

    def shift(value):
        return value << 1

    def attribute(value):
        return value.real

    def helper(value):
        return abs(value)

    def call(value):
        return helper(value)

    for function in (power, shift, attribute, call):
        with pytest.raises(TypingError):
            host_jit(function)(1)
