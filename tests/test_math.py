# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import logging

logging.basicConfig(level=logging.DEBUG)
import math
import operator
from numba_cuda_mlir import cuda
import numpy as np
import pytest


ARITHMETIC_SIGNEDNESS_CASES = [
    pytest.param(operator.add, np.int8(-56), np.int64(0), np.int64(-56), id="add"),
    pytest.param(operator.sub, np.int8(-56), np.int64(0), np.int64(-56), id="sub"),
    pytest.param(operator.mul, np.int8(-7), np.int64(2), np.int64(-14), id="mul"),
    pytest.param(
        operator.truediv,
        np.int8(-7),
        np.int64(2),
        np.float64(-3.5),
        id="truediv",
    ),
    pytest.param(
        operator.add,
        np.uint8(200),
        np.int64(0),
        np.int64(200),
        id="unsigned-control",
    ),
    pytest.param(
        operator.mod,
        np.uint8(200),
        np.int64(256),
        np.int64(200),
        id="mod-unsigned-source",
    ),
    pytest.param(
        operator.floordiv,
        np.uint8(200),
        np.int64(2),
        np.int64(100),
        id="floordiv-unsigned-source",
    ),
    pytest.param(
        operator.lshift,
        np.int8(-56),
        np.int64(1),
        np.int64(-112),
        id="lshift-signed-source",
    ),
    pytest.param(
        operator.rshift,
        np.int8(-56),
        np.int64(1),
        np.int64(-28),
        id="rshift-signed-source",
    ),
    pytest.param(
        operator.and_,
        np.int8(-56),
        np.int64(-1),
        np.int64(-56),
        id="and-signed-source",
    ),
    pytest.param(
        operator.or_,
        np.int8(-56),
        np.int64(0),
        np.int64(-56),
        id="or-signed-source",
    ),
    pytest.param(
        operator.xor,
        np.int8(-56),
        np.int64(0),
        np.int64(-56),
        id="xor-signed-source",
    ),
]


@pytest.mark.parametrize("op,lhs,rhs,expected", ARITHMETIC_SIGNEDNESS_CASES)
def test_arithmetic_operand_conversion_preserves_signedness(op, lhs, rhs, expected):
    @cuda.jit
    def kernel(lhs, rhs, out):
        out[0] = op(lhs[0], rhs[0])

    lhs = cuda.to_device(np.array([lhs]))
    rhs = cuda.to_device(np.array([rhs]))
    out = cuda.device_array(1, dtype=type(expected))
    kernel[1, 1](lhs, rhs, out)
    np.testing.assert_equal(out.copy_to_host()[0], expected)


@pytest.mark.parametrize("op", [operator.neg, operator.invert], ids=["neg", "invert"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32])
def test_unsigned_unary_wraparound(op, dtype):
    @cuda.jit
    def kernel(src, out):
        out[0] = op(src[0])

    limit = np.iinfo(dtype).max
    values = np.array([0, 1, 7, limit // 2, limit // 2 + 1, limit], dtype=dtype)
    expected = op(values).astype(np.int64)
    got = np.empty(values.size, dtype=np.int64)
    out = cuda.device_array(1, dtype=np.int64)
    for i, value in enumerate(values):
        src = cuda.to_device(np.array([value], dtype=dtype))
        kernel[1, 1](src, out)
        got[i] = out.copy_to_host()[0]
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_not_equal_nan(dtype):
    @cuda.jit
    def kernel(lhs, rhs, unequal, self_unequal):
        i = cuda.grid(1)
        if i < lhs.size:
            unequal[i] = lhs[i] != rhs[i]
            self_unequal[i] = lhs[i] != lhs[i]

    values = np.array([np.nan, -np.inf, -1.0, -0.0, 0.0, 1.0, np.inf], dtype=dtype)
    lhs = np.repeat(values, values.size)
    rhs = np.tile(values, values.size)
    unequal = cuda.device_array(lhs.size, dtype=np.bool_)
    self_unequal = cuda.device_array(lhs.size, dtype=np.bool_)
    kernel[1, lhs.size](cuda.to_device(lhs), cuda.to_device(rhs), unequal, self_unequal)

    np.testing.assert_array_equal(unequal.copy_to_host(), np.not_equal(lhs, rhs))
    np.testing.assert_array_equal(self_unequal.copy_to_host(), np.isnan(lhs))


# Every value below has its high bit set, so reading it as signed yields a
# negative number and the wrong answer is obvious rather than a rounding
# difference. math.ceil/floor/trunc of an integer are pure conversions, which
# makes them the most direct probe of the integer-to-float widening itself.
BIG_UINT64 = np.uint64(2**64 - 1024)
BIG_UINT64_AS_FLOAT = 1.8446744073709552e19
BIG_UINT32 = np.uint32(4000000000)

MATH_SIGNEDNESS_CASES = [
    pytest.param(math.floor, BIG_UINT64, BIG_UINT64_AS_FLOAT, id="floor-uint64"),
    pytest.param(math.ceil, BIG_UINT64, BIG_UINT64_AS_FLOAT, id="ceil-uint64"),
    pytest.param(math.trunc, BIG_UINT64, BIG_UINT64_AS_FLOAT, id="trunc-uint64"),
    pytest.param(math.fabs, BIG_UINT64, BIG_UINT64_AS_FLOAT, id="fabs-uint64"),
    pytest.param(math.sqrt, BIG_UINT64, 4294967296.0, id="sqrt-uint64"),
    pytest.param(math.log, BIG_UINT64, math.log(BIG_UINT64_AS_FLOAT), id="log-uint64"),
    pytest.param(math.floor, BIG_UINT32, 4000000000.0, id="floor-uint32"),
    pytest.param(math.sqrt, BIG_UINT32, math.sqrt(4000000000.0), id="sqrt-uint32"),
    pytest.param(math.floor, np.int64(-1024), -1024.0, id="floor-int64-control"),
    pytest.param(math.fabs, np.int64(-1024), 1024.0, id="fabs-int64-control"),
    pytest.param(math.sqrt, np.int64(1024), 32.0, id="sqrt-int64-control"),
    pytest.param(math.floor, np.int32(-4), -4.0, id="floor-int32-control"),
]


@pytest.mark.parametrize("fn,value,expected", MATH_SIGNEDNESS_CASES)
def test_math_operand_conversion_preserves_signedness(fn, value, expected):
    @cuda.jit
    def kernel(src, out):
        out[0] = fn(src[0])

    src = cuda.to_device(np.array([value]))
    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](src, out)
    np.testing.assert_allclose(out.copy_to_host()[0], expected, rtol=1e-6)


NARROW_INTEGER_CASES = [
    pytest.param(math.sqrt, np.uint8(200), math.sqrt(200), id="sqrt-uint8"),
    pytest.param(math.sqrt, np.int8(100), math.sqrt(100), id="sqrt-int8"),
    pytest.param(math.sqrt, np.uint16(60000), math.sqrt(60000), id="sqrt-uint16"),
    pytest.param(math.sqrt, np.int16(300), math.sqrt(300), id="sqrt-int16"),
    pytest.param(math.floor, np.uint8(200), 200.0, id="floor-uint8"),
    pytest.param(math.floor, np.int8(-56), -56.0, id="floor-int8"),
    pytest.param(math.floor, np.uint16(60000), 60000.0, id="floor-uint16"),
    pytest.param(math.floor, np.int16(-300), -300.0, id="floor-int16"),
    pytest.param(math.fabs, np.int8(-56), 56.0, id="fabs-int8"),
]


@pytest.mark.parametrize("fn,value,expected", NARROW_INTEGER_CASES)
def test_math_accepts_narrow_integer_widths(fn, value, expected):
    """8- and 16-bit sources used to raise ValueError instead of lowering."""

    @cuda.jit
    def kernel(src, out):
        out[0] = fn(src[0])

    src = cuda.to_device(np.array([value]))
    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](src, out)
    np.testing.assert_allclose(out.copy_to_host()[0], expected, rtol=1e-6)


def test_math_binary_operand_conversion_preserves_signedness():
    @cuda.jit
    def kernel(x, y, out):
        out[0] = math.hypot(x[0], y[0])

    x = cuda.to_device(np.array([BIG_UINT64]))
    y = cuda.to_device(np.array([np.uint64(0)]))
    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](x, y, out)
    np.testing.assert_allclose(out.copy_to_host()[0], BIG_UINT64_AS_FLOAT, rtol=1e-6)


INTEGER_ARGUMENT_UNARY_CASES = [
    pytest.param(math.sqrt, np.int64(2), id="sqrt-int64"),
    pytest.param(math.sin, np.int64(2), id="sin-int64"),
    pytest.param(math.exp, np.int32(2), id="exp-int32"),
    pytest.param(math.log, np.int64(10), id="log-int64"),
    pytest.param(math.floor, np.int32(16777217), id="floor-int32-above-f32-exact"),
    pytest.param(math.ceil, np.int32(-16777219), id="ceil-int32-above-f32-exact"),
    pytest.param(math.trunc, np.int32(2147483647), id="trunc-int32-max"),
]


@pytest.mark.parametrize("fn,value", INTEGER_ARGUMENT_UNARY_CASES)
def test_math_integer_argument_returns_float64(fn, value):
    @cuda.jit
    def kernel(src, out):
        out[0] = fn(src[0]) + 1

    src = cuda.to_device(np.array([value]))
    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](src, out)
    np.testing.assert_allclose(out.copy_to_host()[0], float(fn(int(value))) + 1, rtol=1e-12)


INTEGER_ARGUMENT_BINARY_CASES = [
    pytest.param(math.hypot, np.int64(2), np.int64(2), id="hypot-int-int"),
    pytest.param(math.atan2, np.int64(2), np.int64(3), id="atan2-int-int"),
    pytest.param(math.pow, np.int64(2), np.float64(0.5), id="pow-int-float"),
    pytest.param(math.pow, np.int32(3), np.int32(20), id="pow-int32-above-f32-exact"),
]


@pytest.mark.parametrize("fn,x,y", INTEGER_ARGUMENT_BINARY_CASES)
def test_math_binary_integer_argument_returns_float64(fn, x, y):
    @cuda.jit
    def kernel(x, y, out):
        out[0] = fn(x[0], y[0]) + 1

    x_dev = cuda.to_device(np.array([x]))
    y_dev = cuda.to_device(np.array([y]))
    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](x_dev, y_dev, out)
    np.testing.assert_allclose(out.copy_to_host()[0], fn(x.item(), y.item()) + 1, rtol=1e-12)


@pytest.mark.parametrize(
    "fn,np_fn", [(math.floor, np.floor), (math.ceil, np.ceil), (math.trunc, np.trunc)]
)
def test_math_rounding_float32_stays_float32(fn, np_fn):
    @cuda.jit
    def kernel(src, out):
        i = cuda.grid(1)
        if i < src.size:
            x = src[i]
            out[i] = x - np.float32(40) * fn(x)

    src = np.array([1.5, 41.2, -80.1, 3e9], dtype=np.float32)
    out = cuda.device_array(src.size, dtype=np.float32)
    kernel[1, 32](cuda.to_device(src), out)
    np.testing.assert_array_equal(out.copy_to_host(), src - np.float32(40) * np_fn(src))
    ptx = next(iter(kernel.inspect_asm().values()))
    assert ".f64" not in ptx


def test_math_pow_float32_integer_exponent_stays_float32():
    @cuda.jit
    def kernel(src, exponents, out):
        i = cuda.grid(1)
        if i < src.size:
            out[i] = math.pow(src[i], exponents[i])

    src = np.array([1.5, -2.0, 0.5, 3.0], dtype=np.float32)
    exponents = np.array([2, 3, -2, 5], dtype=np.int32)
    out = cuda.device_array(src.size, dtype=np.float32)
    kernel[1, 32](cuda.to_device(src), cuda.to_device(exponents), out)
    np.testing.assert_allclose(out.copy_to_host(), src ** exponents.astype(np.float32), rtol=1e-6)
    ptx = next(iter(kernel.inspect_asm().values()))
    assert ".f64" not in ptx


@pytest.mark.parametrize(
    "base_dtype, powi",
    [
        (np.float16, "__nv_powif"),
        (np.float32, "__nv_powif"),
        (np.float64, "__nv_powi"),
        (np.int32, "__nv_powi"),
    ],
)
def test_math_pow_int32_exponent_uses_powi(base_dtype, powi):
    @cuda.jit
    def kernel(src, exponents, out):
        i = cuda.grid(1)
        if i < src.size:
            out[i] = math.pow(src[i], exponents[i])

    src = np.array([-1, -1, 2], dtype=base_dtype)
    exponents = np.array([2**24 + 1, 2**24, 10], dtype=np.int32)
    out = cuda.device_array(src.size, dtype=np.float64)
    kernel[1, 32](cuda.to_device(src), cuda.to_device(exponents), out)
    np.testing.assert_array_equal(out.copy_to_host(), [-1.0, 1.0, 1024.0])
    llvm_ir = next(iter(kernel.inspect_llvm().values()))
    assert f"@{powi}(" in llvm_ir


def test_math_ceil():
    @cuda.jit()
    def math_ceil_kernel(x):
        x[0] = math.ceil(x[0])

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([1.5]))
    math_ceil_kernel[1, 1, 0, 0](x)
    result = x.copy_to_host()[0]
    assert result == 2


def test_complex_ops_1():
    ctx = cuda.current_context()

    @cuda.jit
    def k(x):
        x[0] = 3 + 4j

    x = cuda.to_device(np.array([1.0 + 2.0j], dtype=np.complex128))
    k[1, 1, 0, 0](x)
    result = x.copy_to_host()[0]
    assert result == 3 + 4j, result

    x = cuda.to_device(np.array([1.0 + 2.0j], dtype=np.complex64))
    k[1, 1, 0, 0](x)
    result = x.copy_to_host()[0]
    assert result == 3 + 4j, result


def test_complex_ops_2():
    @cuda.jit
    def k(x):
        e = x[0]
        e = e + 1j
        e = e * 1j
        e = e - 1j
        e = e / 1j
        e = e**2
        x[0] = e

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([1.0 + 2.0j], dtype=np.complex128))
    k[1, 1, 0, 0](x)
    result = x.copy_to_host()[0]
    np.testing.assert_almost_equal(result, -9.0 + 0.0j)


def test_trigonometric_functions():
    """Test sin, cos, tan"""

    @cuda.jit()
    def trig_kernel(x, y, z):
        x[0] = math.sin(x[0])
        y[0] = math.cos(y[0])
        z[0] = math.tan(z[0])

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([math.pi / 2]))
    y = cuda.to_device(np.array([0.0]))
    z = cuda.to_device(np.array([0.0]))

    trig_kernel[1, 1, 0, 0](x, y, z)

    x_result = x.copy_to_host()[0]
    y_result = y.copy_to_host()[0]
    z_result = z.copy_to_host()[0]

    np.testing.assert_almost_equal(x_result, 1.0, decimal=5)
    np.testing.assert_almost_equal(y_result, 1.0, decimal=5)
    np.testing.assert_almost_equal(z_result, 0.0, decimal=5)


def test_exponential_logarithmic():
    """Test exp, log, log2, log10"""

    @cuda.jit()
    def exp_log_kernel(a, b, c, d):
        a[0] = math.exp(a[0])
        b[0] = math.log(b[0])
        c[0] = math.log2(c[0])
        d[0] = math.log10(d[0])

    ctx = cuda.current_context()
    a = cuda.to_device(np.array([1.0]))
    b = cuda.to_device(np.array([math.e]))
    c = cuda.to_device(np.array([8.0]))
    d = cuda.to_device(np.array([100.0]))

    exp_log_kernel[1, 1, 0, 0](a, b, c, d)

    a_result = a.copy_to_host()[0]
    b_result = b.copy_to_host()[0]
    c_result = c.copy_to_host()[0]
    d_result = d.copy_to_host()[0]

    np.testing.assert_almost_equal(a_result, math.e, decimal=5)
    np.testing.assert_almost_equal(b_result, 1.0, decimal=5)
    np.testing.assert_almost_equal(c_result, 3.0, decimal=5)
    np.testing.assert_almost_equal(d_result, 2.0, decimal=5)


def test_sqrt():
    """Test square root"""

    @cuda.jit()
    def sqrt_kernel(x):
        x[0] = math.sqrt(x[0])

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([16.0]))
    sqrt_kernel[1, 1, 0, 0](x)
    result = x.copy_to_host()[0]
    np.testing.assert_almost_equal(result, 4.0, decimal=5)


def test_rounding_functions():
    """Test floor, trunc"""

    @cuda.jit()
    def rounding_kernel(a, b, c):
        a[0] = math.ceil(a[0])
        b[0] = math.floor(b[0])
        c[0] = math.trunc(c[0])

    ctx = cuda.current_context()
    a = cuda.to_device(np.array([2.3]))
    b = cuda.to_device(np.array([2.7]))
    c = cuda.to_device(np.array([-2.7]))

    rounding_kernel[1, 1, 0, 0](a, b, c)

    a_result = a.copy_to_host()[0]
    b_result = b.copy_to_host()[0]
    c_result = c.copy_to_host()[0]

    assert a_result == 3.0
    assert b_result == 2.0
    assert c_result == -2.0


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
)
def test_round_integer(dtype):
    @cuda.jit
    def kernel(values, out):
        i = cuda.grid(1)
        if i < values.size:
            out[i] = round(values[i])

    limits = np.iinfo(dtype)
    values = [limits.min, 0, 1, 7, limits.max]
    if limits.min < 0:
        values.extend([-7, -1])
    if limits.bits == 64:
        values.append(2**53 + 1)
    values = np.array(values, dtype=dtype)
    out = np.zeros(values.size, dtype=np.uint64 if dtype == np.uint64 else np.int64)
    kernel[1, 32](values, out)
    np.testing.assert_array_equal(out, values)


@pytest.mark.parametrize("value", [True, False])
def test_round_boolean(value):
    """round(bool) is 1 or 0.

    ``Boolean`` is not a subclass of ``Integer`` in Numba's type hierarchy, so
    the integer lowering does not cover it, and the generic lowering emits a
    float rounding op on an ``i1``.
    """

    @cuda.jit
    def kernel(values, out):
        i = cuda.grid(1)
        if i < values.size:
            out[i] = round(values[i])

    values = np.array([value], dtype=np.bool_)
    out = np.zeros(1, dtype=np.int64)
    kernel[1, 1](values, out)
    np.testing.assert_array_equal(out, [int(round(value))])


@pytest.mark.parametrize("dtype", [np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("ndigits", [3, 1, 0, -1, -2, -4])
def test_round_integer_ndigits(ndigits, dtype):
    """round(int, ndigits) computes through the float operand the signature declares.

    Numba types ``round(int64, int64)`` as ``(float64, int64) -> float64``, so
    the result is a float even though Python returns an int here.  Only the
    value is pinned.
    """

    @cuda.jit
    def kernel(values, digits, out):
        i = cuda.grid(1)
        if i < values.size:
            out[i] = round(values[i], digits[0])

    limits = np.iinfo(dtype)
    values = [0, 7, 12345, 98765]
    if limits.min < 0:
        values.append(-12345)
    else:
        values.extend([2 ** (limits.bits - 1), 2 ** (limits.bits - 1) + 1, limits.max])
    values = np.array(values, dtype=dtype)
    digits = np.array([ndigits], dtype=np.int64)
    out = np.zeros(values.size, dtype=np.float64)
    kernel[1, 8](values, digits, out)
    expected = np.array([round(float(v), ndigits) for v in values], dtype=np.float64)
    np.testing.assert_array_equal(out, expected)


def test_abs_fabs():
    """Test absolute value functions"""

    @cuda.jit()
    def abs_kernel(x):
        x[0] = math.fabs(x[0])

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([-5.5]))
    abs_kernel[1, 1, 0, 0](x)
    result = x.copy_to_host()[0]
    np.testing.assert_almost_equal(result, 5.5, decimal=5)


def test_unary_operators():
    """Test neg and pos operators"""

    @cuda.jit()
    def unary_kernel(x, y):
        x[0] = -x[0]
        y[0] = +y[0]

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([5.0]))
    y = cuda.to_device(np.array([3.0]))

    unary_kernel[1, 1, 0, 0](x, y)

    x_result = x.copy_to_host()[0]
    y_result = y.copy_to_host()[0]

    assert x_result == -5.0
    assert y_result == 3.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_negation_signs(dtype):
    """-x flips the sign of zeros and infinities too, in every component"""

    @cuda.jit()
    def neg_kernel(out, inp):
        i = cuda.grid(1)
        if i < out.shape[0]:
            out[i] = -inp[i]

    values = [0.0, -0.0, 1.5, -1.5, np.inf, -np.inf]
    if dtype == np.complex128:
        values = [complex(re, im) for re in values for im in values]
    inp = np.array(values, dtype=dtype)
    out = cuda.to_device(np.empty_like(inp))
    neg_kernel[1, inp.size, 0, 0](out, cuda.to_device(inp))

    result = out.copy_to_host()
    expected = -inp
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(np.signbit(result.real), np.signbit(expected.real))
    np.testing.assert_array_equal(np.signbit(result.imag), np.signbit(expected.imag))


def test_negated_constants():
    """Negated constants keep the sign of the negation when folded"""

    @cuda.jit()
    def const_kernel(out):
        zero = 0.0
        out[0] = -zero
        out[1] = -np.nan
        out[2] = -np.inf

    out = cuda.to_device(np.zeros(3))
    const_kernel[1, 1, 0, 0](out)

    np.testing.assert_array_equal(np.signbit(out.copy_to_host()), [True, True, True])


def test_floor_division():
    """Test floor division operator"""

    @cuda.jit()
    def floordiv_kernel(x, y):
        x[0] = x[0] // 3.0
        y[0] = y[0] // 3

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([7.0]))
    y = cuda.to_device(np.array([7], dtype=np.int64))

    floordiv_kernel[1, 1, 0, 0](x, y)

    x_result = x.copy_to_host()[0]
    y_result = y.copy_to_host()[0]

    assert x_result == 2.0
    assert y_result == 2


def test_combined_math_operations():
    """Test multiple math operations in a single kernel"""

    @cuda.jit()
    def combined_kernel(x):
        # Test various operations: sqrt(exp(log(x))) should equal x
        val = x[0]
        val = math.log(val)
        val = math.exp(val)
        val = math.sqrt(val)
        val = val * val
        x[0] = val

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([5.0]))
    combined_kernel[1, 1, 0, 0](x)
    result = x.copy_to_host()[0]
    np.testing.assert_almost_equal(result, 5.0, decimal=5)


def test_integer_operations():
    """Test math operations with integer types"""

    @cuda.jit()
    def int_kernel(x, y):
        x[0] = -x[0]
        y[0] = y[0] // 2

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([5], dtype=np.int32))
    y = cuda.to_device(np.array([7], dtype=np.int32))

    int_kernel[1, 1, 0, 0](x, y)

    x_result = x.copy_to_host()[0]
    y_result = y.copy_to_host()[0]

    assert x_result == -5
    assert y_result == 3


def test_modulo_operator():
    """Test modulo operator for integers and floats"""

    @cuda.jit()
    def mod_kernel(x, y, z):
        x[0] = x[0] % 3
        y[0] = y[0] % 4
        z[0] = z[0] % 2.5

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([10], dtype=np.int64))
    y = cuda.to_device(np.array([17], dtype=np.int32))
    z = cuda.to_device(np.array([7.5], dtype=np.float64))

    mod_kernel[1, 1, 0, 0](x, y, z)

    x_result = x.copy_to_host()[0]
    y_result = y.copy_to_host()[0]
    z_result = z.copy_to_host()[0]

    assert x_result == 1
    assert y_result == 1
    np.testing.assert_almost_equal(z_result, 0.0, decimal=5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "x, y",
    [
        (1.0, 0.1),
        (1e17, 3.0),
        (5.0, np.inf),
        (-5.0, np.inf),
        (-7.5, 2.0),
        (7.5, -2.0),
        (-0.0, 1.0),
        (0.0, -1.0),
        (-1e-30, 1.0),
        (5.0, 0.0),
    ],
)
def test_float_modulo_floordiv(dtype, x, y):
    """% and // on floats match Python's results, even where x / y rounds"""

    @cuda.jit()
    def mod_floordiv_kernel(out, x, y):
        out[0] = x[0] % y[0]
        out[1] = x[0] // y[0]

    xs, ys = np.array([x], dtype=dtype), np.array([y], dtype=dtype)
    out = cuda.to_device(np.zeros(2, dtype=dtype))
    mod_floordiv_kernel[1, 1, 0, 0](out, cuda.to_device(xs), cuda.to_device(ys))

    # NumPy's float scalars follow Python's algorithm, and give nan and x / 0 for
    # a zero divisor instead of raising
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.array([xs[0] % ys[0], xs[0] // ys[0]], dtype=dtype)
    result = out.copy_to_host()
    np.testing.assert_array_equal(result, expected)
    not_nan = ~np.isnan(expected)
    np.testing.assert_array_equal(np.signbit(result[not_nan]), np.signbit(expected[not_nan]))


def test_bitwise_shift_operators():
    """Test left shift and right shift operators"""

    @cuda.jit()
    def shift_kernel(a, b, c, d):
        a[0] = a[0] << 2
        b[0] = b[0] >> 1
        c[0] = c[0] << 4
        d[0] = d[0] >> 3

    ctx = cuda.current_context()
    a = cuda.to_device(np.array([5], dtype=np.int32))
    b = cuda.to_device(np.array([20], dtype=np.int32))
    c = cuda.to_device(np.array([3], dtype=np.int64))
    d = cuda.to_device(np.array([64], dtype=np.int64))

    shift_kernel[1, 1, 0, 0](a, b, c, d)

    a_result = a.copy_to_host()[0]
    b_result = b.copy_to_host()[0]
    c_result = c.copy_to_host()[0]
    d_result = d.copy_to_host()[0]

    assert a_result == 20  # 5 << 2
    assert b_result == 10  # 20 >> 1
    assert c_result == 48  # 3 << 4
    assert d_result == 8  # 64 >> 3


def test_bitwise_operators():
    """Test bitwise AND, OR, and XOR operators"""

    @cuda.jit()
    def bitwise_kernel(a, b, c):
        # Test AND
        a[0] = a[0] & 0x0F
        # Test OR
        b[0] = b[0] | 0x0F
        # Test XOR
        c[0] = c[0] ^ 0xFF

    ctx = cuda.current_context()
    a = cuda.to_device(np.array([0x5A], dtype=np.int32))
    b = cuda.to_device(np.array([0x50], dtype=np.int32))
    c = cuda.to_device(np.array([0xAA], dtype=np.int32))

    bitwise_kernel[1, 1, 0, 0](a, b, c)

    a_result = a.copy_to_host()[0]
    b_result = b.copy_to_host()[0]
    c_result = c.copy_to_host()[0]

    assert a_result == 0x0A  # 0x5A & 0x0F
    assert b_result == 0x5F  # 0x50 | 0x0F
    assert c_result == 0x55  # 0xAA ^ 0xFF


def test_combined_bitwise_operations():
    """Test combined bitwise operations"""

    @cuda.jit()
    def combined_bitwise_kernel(x):
        # Extract upper and lower 16 bits, swap, and recombine
        val = x[0]
        upper = (val >> 16) & 0xFFFF
        lower = val & 0xFFFF
        x[0] = (lower << 16) | upper

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([0x12345678], dtype=np.int32))
    combined_bitwise_kernel[1, 1, 0, 0](x)
    result = x.copy_to_host()[0]
    assert result == 0x56781234


import pytest


def test_math_with_integer_inputs():
    """Test that math functions properly convert integer inputs to float."""

    @cuda.jit()
    def int_math_kernel(results):
        # Trig functions with int input
        results[0] = math.sin(0)
        results[1] = math.cos(0)
        results[2] = math.tan(0)
        # Sqrt with int
        results[3] = math.sqrt(4)
        # Exp/log with int
        results[4] = math.exp(0)
        results[5] = math.log(1)
        results[6] = math.log2(8)
        results[7] = math.log10(100)
        # Rounding with int (should return same value as float)
        results[8] = math.floor(5)
        results[9] = math.ceil(5)
        results[10] = math.trunc(5)

    ctx = cuda.current_context()
    results = cuda.to_device(np.zeros(11, dtype=np.float64))
    int_math_kernel[1, 1, 0, 0](results)
    r = results.copy_to_host()

    np.testing.assert_almost_equal(r[0], 0.0, decimal=5)  # sin(0)
    np.testing.assert_almost_equal(r[1], 1.0, decimal=5)  # cos(0)
    np.testing.assert_almost_equal(r[2], 0.0, decimal=5)  # tan(0)
    np.testing.assert_almost_equal(r[3], 2.0, decimal=5)  # sqrt(4)
    np.testing.assert_almost_equal(r[4], 1.0, decimal=5)  # exp(0)
    np.testing.assert_almost_equal(r[5], 0.0, decimal=5)  # log(1)
    np.testing.assert_almost_equal(r[6], 3.0, decimal=5)  # log2(8)
    np.testing.assert_almost_equal(r[7], 2.0, decimal=5)  # log10(100)
    np.testing.assert_almost_equal(r[8], 5.0, decimal=5)  # floor(5)
    np.testing.assert_almost_equal(r[9], 5.0, decimal=5)  # ceil(5)
    np.testing.assert_almost_equal(r[10], 5.0, decimal=5)  # trunc(5)


def test_hyperbolic_functions():
    """Test sinh, cosh, tanh"""

    @cuda.jit()
    def hyperbolic_kernel(a, b, c):
        a[0] = math.sinh(a[0])
        b[0] = math.cosh(b[0])
        c[0] = math.tanh(c[0])

    ctx = cuda.current_context()
    a = cuda.to_device(np.array([0.0]))
    b = cuda.to_device(np.array([0.0]))
    c = cuda.to_device(np.array([0.0]))

    hyperbolic_kernel[1, 1, 0, 0](a, b, c)

    np.testing.assert_almost_equal(a.copy_to_host()[0], 0.0, decimal=5)  # sinh(0)
    np.testing.assert_almost_equal(b.copy_to_host()[0], 1.0, decimal=5)  # cosh(0)
    np.testing.assert_almost_equal(c.copy_to_host()[0], 0.0, decimal=5)  # tanh(0)


def test_inverse_trig_functions():
    """Test asin, acos, atan"""

    @cuda.jit()
    def inv_trig_kernel(a, b, c):
        a[0] = math.asin(a[0])
        b[0] = math.acos(b[0])
        c[0] = math.atan(c[0])

    ctx = cuda.current_context()
    a = cuda.to_device(np.array([0.0]))
    b = cuda.to_device(np.array([1.0]))
    c = cuda.to_device(np.array([0.0]))

    inv_trig_kernel[1, 1, 0, 0](a, b, c)

    np.testing.assert_almost_equal(a.copy_to_host()[0], 0.0, decimal=5)  # asin(0)
    np.testing.assert_almost_equal(b.copy_to_host()[0], 0.0, decimal=5)  # acos(1)
    np.testing.assert_almost_equal(c.copy_to_host()[0], 0.0, decimal=5)  # atan(0)


def test_inverse_hyperbolic_functions():
    """Test asinh, acosh, atanh"""

    @cuda.jit()
    def inv_hyp_kernel(a, b, c):
        a[0] = math.asinh(a[0])
        b[0] = math.acosh(b[0])
        c[0] = math.atanh(c[0])

    ctx = cuda.current_context()
    a = cuda.to_device(np.array([0.0]))
    b = cuda.to_device(np.array([1.0]))
    c = cuda.to_device(np.array([0.0]))

    inv_hyp_kernel[1, 1, 0, 0](a, b, c)

    np.testing.assert_almost_equal(a.copy_to_host()[0], 0.0, decimal=5)  # asinh(0)
    np.testing.assert_almost_equal(b.copy_to_host()[0], 0.0, decimal=5)  # acosh(1)
    np.testing.assert_almost_equal(c.copy_to_host()[0], 0.0, decimal=5)  # atanh(0)


def test_isnan_isinf_isfinite():
    """Test floating-point predicate functions"""

    @cuda.jit()
    def predicates_kernel(results, values):
        results[0] = 1 if math.isnan(values[0]) else 0
        results[1] = 1 if math.isnan(values[1]) else 0
        results[2] = 1 if math.isinf(values[2]) else 0
        results[3] = 1 if math.isinf(values[3]) else 0
        results[4] = 1 if math.isfinite(values[4]) else 0
        results[5] = 1 if math.isfinite(values[5]) else 0

    ctx = cuda.current_context()
    values = cuda.to_device(
        np.array(
            [
                float("nan"),  # isnan -> True
                1.0,  # isnan -> False
                float("inf"),  # isinf -> True
                1.0,  # isinf -> False
                1.0,  # isfinite -> True
                float("inf"),  # isfinite -> False
            ]
        )
    )
    results = cuda.to_device(np.zeros(6, dtype=np.float64))

    predicates_kernel[1, 1, 0, 0](results, values)
    r = results.copy_to_host()

    assert r[0] == 1  # isnan(nan) -> True
    assert r[1] == 0  # isnan(1.0) -> False
    assert r[2] == 1  # isinf(inf) -> True
    assert r[3] == 0  # isinf(1.0) -> False
    assert r[4] == 1  # isfinite(1.0) -> True
    assert r[5] == 0  # isfinite(inf) -> False


def test_predicates_with_integers():
    """Test that isnan/isinf/isfinite work correctly with integer inputs."""

    @cuda.jit()
    def int_predicates_kernel(results):
        # Integers are always finite and never NaN/inf
        results[0] = 1 if math.isnan(5) else 0
        results[1] = 1 if math.isinf(5) else 0
        results[2] = 1 if math.isfinite(5) else 0

    ctx = cuda.current_context()
    results = cuda.to_device(np.zeros(3, dtype=np.float64))
    int_predicates_kernel[1, 1, 0, 0](results)
    r = results.copy_to_host()

    assert r[0] == 0  # isnan(5) -> False
    assert r[1] == 0  # isinf(5) -> False
    assert r[2] == 1  # isfinite(5) -> True


def test_atan2():
    """Test atan2 function"""

    @cuda.jit()
    def atan2_kernel(result, y, x):
        result[0] = math.atan2(y[0], x[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    y = cuda.to_device(np.array([1.0]))
    x = cuda.to_device(np.array([1.0]))

    atan2_kernel[1, 1, 0, 0](result, y, x)

    np.testing.assert_almost_equal(result.copy_to_host()[0], math.pi / 4, decimal=5)


def test_exp2():
    """Test exp2 (2^x) function"""

    @cuda.jit()
    def exp2_kernel(result):
        result[0] = math.exp2(result[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([3.0]))
    exp2_kernel[1, 1, 0, 0](result)

    np.testing.assert_almost_equal(result.copy_to_host()[0], 8.0, decimal=5)


def test_log1p():
    """Test log1p (log(1+x)) function"""

    @cuda.jit()
    def log1p_kernel(result):
        result[0] = math.log1p(result[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    log1p_kernel[1, 1, 0, 0](result)

    np.testing.assert_almost_equal(result.copy_to_host()[0], 0.0, decimal=5)


def test_copysign():
    """Test copysign function"""

    @cuda.jit()
    def copysign_kernel(results, x, y):
        results[0] = math.copysign(x[0], y[0])

    ctx = cuda.current_context()
    results = cuda.to_device(np.array([0.0]))
    x = cuda.to_device(np.array([5.0]))
    y = cuda.to_device(np.array([-1.0]))

    copysign_kernel[1, 1, 0, 0](results, x, y)

    np.testing.assert_almost_equal(results.copy_to_host()[0], -5.0, decimal=5)


def test_hypot():
    """Test hypot function"""

    @cuda.jit()
    def hypot_kernel(result, x, y):
        result[0] = math.hypot(x[0], y[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    x = cuda.to_device(np.array([3.0]))
    y = cuda.to_device(np.array([4.0]))

    hypot_kernel[1, 1, 0, 0](result, x, y)

    np.testing.assert_almost_equal(result.copy_to_host()[0], 5.0, decimal=5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hypot_without_overflow(dtype):
    """hypot neither overflows nor underflows when its result is representable"""

    @cuda.jit()
    def hypot_kernel(np_out, math_out, array_out, x, y):
        i = cuda.grid(1)
        if i < x.size:
            np_out[i] = np.hypot(x[i], y[i])
            math_out[i] = math.hypot(x[i], y[i])
        if i == 0:
            np.hypot(x, y, array_out)

    # The squares of the first pair overflow and those of the second underflow
    big, small = (1e30, 1e-30) if dtype == np.float32 else (1e200, 1e-200)
    x = np.array([big, 3 * small, np.inf, 0.0, 3.0], dtype=dtype)
    y = np.array([big, 4 * small, np.nan, 0.0, 4.0], dtype=dtype)
    outs = [cuda.to_device(np.zeros_like(x)) for _ in range(3)]
    hypot_kernel[1, x.size, 0, 0](*outs, cuda.to_device(x), cuda.to_device(y))

    expected = np.hypot(x, y)
    rtol = 1e-6 if dtype == np.float32 else 1e-12
    for out in outs:
        np.testing.assert_allclose(out.copy_to_host(), expected, rtol=rtol)


def test_complex_from_different_float_types():
    """Test creating complex128 from float32 inputs (type conversion)."""

    @cuda.jit()
    def complex_kernel(result, real_f32, imag_f32):
        # Creating complex128 from float32 inputs - needs type conversion
        c = complex(real_f32[0], imag_f32[0])
        result[0] = c

    ctx = cuda.current_context()
    # Input as float32
    real_f32 = cuda.to_device(np.array([3.0], dtype=np.float32))
    imag_f32 = cuda.to_device(np.array([4.0], dtype=np.float32))
    # Output as complex128 (uses float64 element type)
    result = cuda.to_device(np.array([0.0 + 0.0j], dtype=np.complex128))

    complex_kernel[1, 1, 0, 0](result, real_f32, imag_f32)
    r = result.copy_to_host()[0]

    assert r == 3.0 + 4.0j, f"Expected 3+4j, got {r}"


@pytest.mark.parametrize(
    "input_val,expected_mantissa,expected_exp",
    [
        (0.5, 0.5, 0),
        (1.0, 0.5, 1),
        (2.0, 0.5, 2),
        (0.25, 0.5, -1),
        (-0.5, -0.5, 0),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_frexp(input_val, expected_mantissa, expected_exp, dtype):
    """Test math.frexp using LLVM intrinsic."""

    @cuda.jit()
    def frexp_kernel(x, mantissa_out, exp_out):
        m, e = math.frexp(x[0])
        mantissa_out[0] = m
        exp_out[0] = e

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([input_val], dtype=dtype))
    mantissa_out = cuda.to_device(np.zeros(1, dtype=dtype))
    exp_out = cuda.to_device(np.zeros(1, dtype=np.int32))

    frexp_kernel[1, 1, 0, 0](x, mantissa_out, exp_out)

    mantissa = mantissa_out.copy_to_host()[0]
    exp = exp_out.copy_to_host()[0]

    np.testing.assert_almost_equal(mantissa, expected_mantissa, decimal=5)
    assert exp == expected_exp


@pytest.mark.parametrize(
    "mantissa,exp,expected",
    [
        (0.5, 1, 1.0),  # 0.5 * 2^1 = 1.0
        (0.5, 2, 2.0),  # 0.5 * 2^2 = 2.0
        (0.5, 3, 4.0),  # 0.5 * 2^3 = 4.0
        (0.5, -1, 0.25),  # 0.5 * 2^-1 = 0.25
        (0.75, 2, 3.0),  # 0.75 * 2^2 = 3.0
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ldexp(mantissa, exp, expected, dtype):
    """Test math.ldexp using LLVM intrinsic."""

    @cuda.jit()
    def ldexp_kernel(x, e, result_out):
        result_out[0] = math.ldexp(x[0], e[0])

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([mantissa], dtype=dtype))
    e = cuda.to_device(np.array([exp], dtype=np.int32))
    result_out = cuda.to_device(np.zeros(1, dtype=dtype))

    ldexp_kernel[1, 1, 0, 0](x, e, result_out)

    result = result_out.copy_to_host()[0]
    np.testing.assert_almost_equal(result, expected, decimal=5)


def test_expm1():
    """Test expm1 (exp(x) - 1) function"""

    @cuda.jit()
    def expm1_kernel(result):
        result[0] = math.expm1(result[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    expm1_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 0.0, decimal=5)

    result = cuda.to_device(np.array([1.0]))
    expm1_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], math.e - 1, decimal=5)


def test_degrees():
    """Test degrees (radians to degrees) function"""

    @cuda.jit()
    def degrees_kernel(result):
        result[0] = math.degrees(result[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([math.pi]))
    degrees_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 180.0, decimal=5)


def test_radians():
    """Test radians (degrees to radians) function"""

    @cuda.jit()
    def radians_kernel(result):
        result[0] = math.radians(result[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([180.0]))
    radians_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], math.pi, decimal=5)


def test_erf():
    """Test erf (error function)"""

    @cuda.jit()
    def erf_kernel(result):
        result[0] = math.erf(result[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    erf_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 0.0, decimal=5)

    result = cuda.to_device(np.array([1.0]))
    erf_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], math.erf(1.0), decimal=5)


def test_erfc():
    """Test erfc (complementary error function)"""

    @cuda.jit()
    def erfc_kernel(result):
        result[0] = math.erfc(result[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    erfc_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 1.0, decimal=5)

    result = cuda.to_device(np.array([1.0]))
    erfc_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], math.erfc(1.0), decimal=5)


def test_gamma():
    """Test gamma function"""

    @cuda.jit()
    def gamma_kernel(result):
        result[0] = math.gamma(result[0])

    ctx = cuda.current_context()
    # gamma(1) = 0! = 1
    result = cuda.to_device(np.array([1.0]))
    gamma_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 1.0, decimal=5)

    # gamma(5) = 4! = 24
    result = cuda.to_device(np.array([5.0]))
    gamma_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 24.0, decimal=4)


def test_lgamma():
    """Test lgamma (log of gamma function)"""

    @cuda.jit()
    def lgamma_kernel(result):
        result[0] = math.lgamma(result[0])

    ctx = cuda.current_context()
    # lgamma(1) = log(0!) = log(1) = 0
    result = cuda.to_device(np.array([1.0]))
    lgamma_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 0.0, decimal=5)

    # lgamma(5) = log(4!) = log(24)
    result = cuda.to_device(np.array([5.0]))
    lgamma_kernel[1, 1, 0, 0](result)
    np.testing.assert_almost_equal(result.copy_to_host()[0], math.log(24.0), decimal=4)


def test_fmod():
    """Test fmod (floating-point remainder with sign of dividend)"""

    @cuda.jit()
    def fmod_kernel(result, x, y):
        result[0] = math.fmod(x[0], y[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    x = cuda.to_device(np.array([7.5]))
    y = cuda.to_device(np.array([2.5]))
    fmod_kernel[1, 1, 0, 0](result, x, y)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 0.0, decimal=5)

    x = cuda.to_device(np.array([-7.5]))
    y = cuda.to_device(np.array([2.5]))
    fmod_kernel[1, 1, 0, 0](result, x, y)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 0.0, decimal=5)


def test_remainder():
    """Test remainder (IEEE 754 remainder)"""

    @cuda.jit()
    def remainder_kernel(result, x, y):
        result[0] = math.remainder(x[0], y[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    x = cuda.to_device(np.array([7.0]))
    y = cuda.to_device(np.array([3.0]))
    remainder_kernel[1, 1, 0, 0](result, x, y)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 1.0, decimal=5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "x, y",
    [
        (1e17, 3.0),
        (5.0, np.inf),
        (-5.0, np.inf),
        (-0.0, 1.0),
        (-7.5, 2.0),
        (7.0, -2.0),
        (5.0, 2.0),
        (1.0, 0.1),
        (1e30, 1e-30),
    ],
)
def test_fmod_remainder_exact(dtype, x, y):
    """fmod and remainder are exact, even where x / y rounds"""

    @cuda.jit()
    def fmod_remainder_kernel(out, x, y):
        out[0] = math.fmod(x[0], y[0])
        out[1] = math.remainder(x[0], y[0])

    xs, ys = np.array([x], dtype=dtype), np.array([y], dtype=dtype)
    out = cuda.to_device(np.zeros(2, dtype=dtype))
    fmod_remainder_kernel[1, 1, 0, 0](out, cuda.to_device(xs), cuda.to_device(ys))

    # Both results are exact, so they are representable in dtype
    xf, yf = float(xs[0]), float(ys[0])
    expected = np.array([math.fmod(xf, yf), math.remainder(xf, yf)], dtype=dtype)
    result = out.copy_to_host()
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(np.signbit(result), np.signbit(expected))


def test_pow():
    """Test pow function"""

    @cuda.jit()
    def pow_kernel(result, x, y):
        result[0] = math.pow(x[0], y[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    x = cuda.to_device(np.array([2.0]))
    y = cuda.to_device(np.array([3.0]))
    pow_kernel[1, 1, 0, 0](result, x, y)
    np.testing.assert_almost_equal(result.copy_to_host()[0], 8.0, decimal=5)


# Numba resolves `**` between integers to int64 or uint64 whatever the operand
# widths are, so the exponentiation itself has to run at that width. 129 ** 2 is
# 16641, which no 8-bit accumulator can hold, and a negative result computed at
# 32 bits only survives the widening to 64 bits through sign extension. The
# positive cases are controls: they are correct at either width.
INTEGER_POWER_CASES = [
    pytest.param(np.int8, -2, 3, -8, id="int8-negative-base"),
    pytest.param(np.int16, -2, 3, -8, id="int16-negative-base"),
    pytest.param(np.int32, -2, 3, -8, id="int32-negative-base"),
    pytest.param(np.int32, -2, 5, -32, id="int32-negative-base-larger-exponent"),
    pytest.param(np.int64, -2, 3, -8, id="int64-negative-base"),
    pytest.param(np.uint8, 129, 2, 16641, id="uint8-exceeds-operand-width"),
    pytest.param(np.uint16, 32769, 2, 1073807361, id="uint16-exceeds-operand-width"),
    pytest.param(np.uint32, 2147483649, 2, 4611686022722355201, id="uint32-exceeds-operand-width"),
    pytest.param(np.int8, 3, 4, 81, id="int8-control"),
    pytest.param(np.int32, 3, 4, 81, id="int32-control"),
    pytest.param(np.int64, 3, 4, 81, id="int64-control"),
    pytest.param(np.uint32, 3, 4, 81, id="uint32-control"),
    pytest.param(np.uint64, 3, 4, 81, id="uint64-control"),
]


@pytest.mark.parametrize("dtype,base,exponent,expected", INTEGER_POWER_CASES)
def test_integer_power_runs_at_the_promoted_width(dtype, base, exponent, expected):
    @cuda.jit
    def kernel(base, exponent, out):
        out[0] = base[0] ** exponent[0]

    out = cuda.device_array(1, dtype=np.int64 if np.dtype(dtype).kind == "i" else np.uint64)
    kernel[1, 1](
        cuda.to_device(np.array([base], dtype=dtype)),
        cuda.to_device(np.array([exponent], dtype=dtype)),
        out,
    )
    assert int(out.copy_to_host()[0]) == expected


@pytest.mark.parametrize(
    "dtype",
    [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64],
)
def test_integer_base_with_float_exponent(dtype):
    @cuda.jit
    def kernel(base, exponent, out):
        out[0] = base[0] ** exponent[0]

    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](
        cuda.to_device(np.array([4], dtype=dtype)),
        cuda.to_device(np.array([0.5])),
        out,
    )
    np.testing.assert_allclose(out.copy_to_host()[0], 2.0, rtol=1e-12)


def test_unsigned_base_with_float_exponent_preserves_signedness():
    """A uint64 base above 2**63 must widen with uitofp, not sitofp."""

    @cuda.jit
    def kernel(base, exponent, out):
        out[0] = base[0] ** exponent[0]

    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](
        cuda.to_device(np.array([2**63 + 12345], dtype=np.uint64)),
        cuda.to_device(np.array([1.0])),
        out,
    )
    np.testing.assert_allclose(out.copy_to_host()[0], float(2**63 + 12345), rtol=1e-15)


# int8 ** float32 resolves to float32, but int32 cannot convert to float32
# safely, so int32 ** float32 resolves to float64. The arm has to follow the
# resolved type rather than assume double precision.
#
# 4 ** 0.5 cannot show the difference -- it is exactly 2.0 at either width -- so
# the int32 case raises 2**24 + 1 to the power 1. That value is exact in float64
# and rounds to 16777216.0 in float32, which is what computing at the operand's
# width and widening afterwards would produce.
@pytest.mark.parametrize(
    "base_dtype,base,exponent,result_dtype,expected,rtol",
    [
        (np.int8, 4, 0.5, np.float32, 2.0, 1e-6),
        (np.int32, 16777217, 1.0, np.float64, 16777217.0, 1e-12),
    ],
    ids=["int8-float32-exponent", "int32-float32-exponent"],
)
def test_integer_base_follows_the_resolved_float_width(
    base_dtype, base, exponent, result_dtype, expected, rtol
):
    @cuda.jit
    def kernel(base, exponent, out):
        out[0] = base[0] ** exponent[0]

    out = cuda.device_array(1, dtype=result_dtype)
    kernel[1, 1](
        cuda.to_device(np.array([base], dtype=base_dtype)),
        cuda.to_device(np.array([exponent], dtype=np.float32)),
        out,
    )
    np.testing.assert_allclose(out.copy_to_host()[0], expected, rtol=rtol, atol=0)


# An unsigned exponent with its top bit set is indistinguishable from a
# negative one once it is an MLIR i64, so ipowi's signed guard rejected it and
# aborted the kernel. Narrowing the exponent to the base's width used to hide
# this by truncating 2**63 to zero.
@pytest.mark.parametrize(
    "base_dtype",
    [np.uint8, np.uint16, np.uint32, np.uint64],
    ids=["uint8", "uint16", "uint32", "uint64"],
)
@pytest.mark.parametrize("exponent", [2**63, 2**64 - 1], ids=["sign-boundary", "maximum"])
def test_unsigned_exponent_above_the_sign_boundary(base_dtype, exponent):
    """One raised to any power is one, so the result does not depend on width."""

    @cuda.jit
    def kernel(base, exponent, out):
        out[0] = base[0] ** exponent[0]

    out = cuda.device_array(1, dtype=np.uint64)
    kernel[1, 1](
        cuda.to_device(np.array([1], dtype=base_dtype)),
        cuda.to_device(np.array([exponent], dtype=np.uint64)),
        out,
    )
    assert int(out.copy_to_host()[0]) == 1


def test_integer_base_with_float_exponent_spellings():
    """`**`, `pow()` and `**=` reach the lowering through separate registrations."""

    @cuda.jit
    def binop(base, out):
        out[0] = base[0] ** 0.5

    @cuda.jit
    def builtin(base, out):
        out[0] = pow(base[0], 0.5)

    @cuda.jit
    def inplace(base, out):
        value = base[0]
        value **= 0.5
        out[0] = value

    for kernel in (binop, builtin, inplace):
        out = cuda.device_array(1, dtype=np.float64)
        kernel[1, 1](cuda.to_device(np.array([4], dtype=np.int32)), out)
        np.testing.assert_allclose(out.copy_to_host()[0], 2.0, rtol=1e-12)


# complex.pow and complex.powi require one type across operands and result, and
# Numba resolves complex64 ** float64 to complex128, so both operands have to be
# lifted to the result type. Lifting only the exponent builds an ill-typed op;
# lifting only the result computes in single precision and widens afterwards,
# which contradicts the resolved type. (-4+0j) ** 0.5 separates the two: the
# real part is 1.2e-16 in double precision and -8.7e-08 in single.
MINUS_FOUR = complex(-4.0, 0.0)

COMPLEX_POWER_CASES = [
    pytest.param(np.complex64, np.float64, MINUS_FOUR**0.5, 1e-12, id="complex64-float64"),
    pytest.param(np.complex64, np.complex128, MINUS_FOUR**0.5, 1e-12, id="complex64-complex128"),
    pytest.param(np.complex128, np.complex64, MINUS_FOUR**0.5, 1e-12, id="complex128-complex64"),
    pytest.param(np.complex128, np.float64, MINUS_FOUR**0.5, 1e-12, id="complex128-control"),
    pytest.param(np.complex64, np.complex64, MINUS_FOUR**0.5, 1e-6, id="complex64-only-control"),
]


@pytest.mark.parametrize("base_dtype,exponent_dtype,expected,atol", COMPLEX_POWER_CASES)
def test_complex_power_promotes_both_operands(base_dtype, exponent_dtype, expected, atol):
    @cuda.jit
    def kernel(base, exponent, out):
        out[0] = base[0] ** exponent[0]

    out = cuda.device_array(1, dtype=np.complex128)
    kernel[1, 1](
        cuda.to_device(np.array([MINUS_FOUR], dtype=base_dtype)),
        cuda.to_device(np.array([0.5], dtype=exponent_dtype)),
        out,
    )
    np.testing.assert_allclose(out.copy_to_host()[0], expected, rtol=atol, atol=atol)


@pytest.mark.parametrize("base_dtype", [np.complex64, np.complex128])
def test_complex_power_with_integer_exponent(base_dtype):
    """complex64 ** int resolves to complex128, so the base moves and powi stays."""

    @cuda.jit
    def kernel(base, out):
        out[0] = base[0] ** 2

    out = cuda.device_array(1, dtype=np.complex128)
    kernel[1, 1](cuda.to_device(np.array([MINUS_FOUR], dtype=base_dtype)), out)
    np.testing.assert_allclose(out.copy_to_host()[0], 16.0, rtol=1e-9, atol=1e-9)


FLOAT_POWER_CASES = [
    pytest.param(np.float32, np.float32, np.float32, id="float32-float32"),
    pytest.param(np.float64, np.float64, np.float64, id="float64-float64"),
    pytest.param(np.float32, np.int32, np.float32, id="float32-int32"),
    pytest.param(np.float64, np.int32, np.float64, id="float64-int32"),
    pytest.param(np.float64, np.int64, np.float64, id="float64-int64"),
]


@pytest.mark.parametrize("base_dtype,exponent_dtype,result_dtype", FLOAT_POWER_CASES)
def test_float_power_is_unchanged(base_dtype, exponent_dtype, result_dtype):
    @cuda.jit
    def kernel(base, exponent, out):
        out[0] = base[0] ** exponent[0]

    out = cuda.device_array(1, dtype=result_dtype)
    kernel[1, 1](
        cuda.to_device(np.array([2], dtype=base_dtype)),
        cuda.to_device(np.array([3], dtype=exponent_dtype)),
        out,
    )
    np.testing.assert_allclose(out.copy_to_host()[0], 8.0, rtol=1e-6)


def test_nextafter():
    """Test nextafter function"""

    @cuda.jit()
    def nextafter_kernel(result, x, y):
        result[0] = math.nextafter(x[0], y[0])

    ctx = cuda.current_context()
    result = cuda.to_device(np.array([0.0]))
    x = cuda.to_device(np.array([1.0]))
    y = cuda.to_device(np.array([2.0]))
    nextafter_kernel[1, 1, 0, 0](result, x, y)
    # nextafter(1.0, 2.0) should be slightly greater than 1.0
    r = result.copy_to_host()[0]
    assert r > 1.0
    assert r < 1.0 + 1e-10


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_modf(dtype):
    """Test modf (returns fractional and integer parts)"""

    @cuda.jit()
    def modf_kernel(frac_out, int_out, x):
        f, i = math.modf(x[0])
        frac_out[0] = f
        int_out[0] = i

    ctx = cuda.current_context()
    x = cuda.to_device(np.array([3.5], dtype=dtype))
    frac_out = cuda.to_device(np.zeros(1, dtype=dtype))
    int_out = cuda.to_device(np.zeros(1, dtype=dtype))

    modf_kernel[1, 1, 0, 0](frac_out, int_out, x)

    frac = frac_out.copy_to_host()[0]
    int_part = int_out.copy_to_host()[0]

    np.testing.assert_almost_equal(frac, 0.5, decimal=5)
    np.testing.assert_almost_equal(int_part, 3.0, decimal=5)


if __name__ == "__main__":
    test_math_ceil()
    test_complex_ops_1()
    test_complex_ops_2()
    test_trigonometric_functions()
    test_exponential_logarithmic()
    test_sqrt()
    test_rounding_functions()
    test_abs_fabs()
    test_unary_operators()
    test_floor_division()
    test_combined_math_operations()
    test_integer_operations()
    test_modulo_operator()
    test_bitwise_shift_operators()
    test_bitwise_operators()
    test_combined_bitwise_operations()
    test_math_with_integer_inputs()
    test_hyperbolic_functions()
    test_inverse_trig_functions()
    test_inverse_hyperbolic_functions()
    test_isnan_isinf_isfinite()
    test_predicates_with_integers()
    test_atan2()
    test_exp2()
    test_log1p()
    test_copysign()
    test_hypot()
    test_complex_from_different_float_types()
    test_expm1()
    test_degrees()
    test_radians()
    test_erf()
    test_erfc()
    test_gamma()
    test_lgamma()
    test_fmod()
    test_remainder()
    test_pow()
    test_nextafter()
