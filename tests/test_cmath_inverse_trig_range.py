# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests that the inverse trigonometric complex functions hold across the range.

asin and asinh use Kahan's real-arithmetic form, ``a = (s + t)/2`` followed by
``log(a + sqrt(a*a - 1))``. That fails at both ends for reasons a correct
hypotenuse does not reach: ``a*a`` overflows for ``|z|`` above about 1.34e154,
and for tiny ``z`` the quantity ``s = t = 1`` exactly, so ``a*a - 1`` is zero
and ``log(1)`` discards the whole imaginary part.

acos and acosh derive from asin, so they fail in lockstep.

CPython's ``cmath`` is the oracle throughout.
"""

import cmath
import math

import numpy as np
import pytest

from numba_cuda_mlir import cuda


def assert_complex_close(got, expected, msg="", rtol=1e-11):
    """Compare two complex values, treating NaN and infinities exactly."""

    def check(g, e, part):
        if math.isnan(e):
            assert math.isnan(g), f"{msg}: {part} expected nan, got {g}"
        elif math.isinf(e):
            assert g == e, f"{msg}: {part} expected {e}, got {g}"
        elif e == 0.0:
            assert g == 0.0 and math.copysign(1.0, g) == math.copysign(1.0, e), (
                f"{msg}: {part} expected {e}, got {g}"
            )
        else:
            assert math.isclose(g, e, rel_tol=rtol), f"{msg}: {part} expected {e}, got {g}"

    check(got.real, expected.real, "real")
    check(got.imag, expected.imag, "imag")


@pytest.fixture
def run_unary():
    def _run(func, value, dtype=np.complex128):
        @cuda.jit
        def kernel(out, inp):
            out[0] = func(inp[0])

        out = np.empty(1, dtype=dtype)
        kernel[1, 1](out, np.array([value], dtype=dtype))
        return complex(out[0])

    return _run


# The small magnitudes exercise the cancellation end, where a*a - 1 rounds to
# zero; the large ones exercise the overflow end. The band between roughly
# 1e-8 and 1.34e154 is where the current form happens to work, so the moderate
# entries are controls.
MAGNITUDES = [
    pytest.param(complex(0.0, 1e-300), id="tiny-imaginary"),
    pytest.param(complex(1e-300, 0.0), id="tiny-real"),
    pytest.param(complex(1e-300, 1e-300), id="tiny-both"),
    pytest.param(complex(0.0, 1e-100), id="small-imaginary"),
    pytest.param(complex(1e-8, 1e-8), id="cancellation-onset"),
    pytest.param(complex(0.0, 0.5), id="moderate-imaginary-control"),
    pytest.param(complex(0.5, 0.5), id="moderate-both-control"),
    pytest.param(complex(0.5, 0.0), id="inside-unit-interval-control"),
    pytest.param(complex(2.0, 0.0), id="outside-unit-interval-control"),
    pytest.param(complex(-2.0, 0.0), id="negative-outside-unit-control"),
    pytest.param(complex(0.0, 1e200), id="large-imaginary"),
    pytest.param(complex(1e200, 0.0), id="large-real"),
    pytest.param(complex(1e300, 1e300), id="large-both"),
    pytest.param(complex(1e308, 0.0), id="near-dbl-max"),
]


@pytest.mark.parametrize("z", MAGNITUDES)
def test_asin_spans_the_representable_range(run_unary, z):
    assert_complex_close(run_unary(cmath.asin, z), cmath.asin(z), f"asin({z})")


@pytest.mark.parametrize("z", MAGNITUDES)
def test_asinh_spans_the_representable_range(run_unary, z):
    assert_complex_close(run_unary(cmath.asinh, z), cmath.asinh(z), f"asinh({z})")


@pytest.mark.parametrize("z", MAGNITUDES)
def test_acos_spans_the_representable_range(run_unary, z):
    assert_complex_close(run_unary(cmath.acos, z), cmath.acos(z), f"acos({z})")


@pytest.mark.parametrize("z", MAGNITUDES)
def test_acosh_spans_the_representable_range(run_unary, z):
    assert_complex_close(run_unary(cmath.acosh, z), cmath.acosh(z), f"acosh({z})")


# An infinite imaginary part with a finite real part gives a real part of
# copysign(0, x), not copysign(pi/2, x). pi/2 is the answer for the other
# branch -- infinite real, finite imaginary -- and the two were conflated.
ASIN_INFINITY_CASES = [
    pytest.param(complex(0.0, float("inf")), id="imaginary-infinity"),
    pytest.param(complex(1.0, float("inf")), id="finite-real-infinite-imag"),
    pytest.param(complex(-1.0, float("inf")), id="negative-real-infinite-imag"),
    pytest.param(complex(1.0, float("-inf")), id="finite-real-negative-infinite-imag"),
    pytest.param(complex(float("inf"), float("inf")), id="both-infinite"),
    pytest.param(complex(float("inf"), 1.0), id="infinite-real-finite-imag"),
    pytest.param(complex(float("-inf"), 1.0), id="negative-infinite-real-finite-imag"),
]


@pytest.mark.parametrize("z", ASIN_INFINITY_CASES)
def test_asin_infinities(run_unary, z):
    assert_complex_close(run_unary(cmath.asin, z), cmath.asin(z), f"asin({z})")


@pytest.mark.parametrize("z", ASIN_INFINITY_CASES)
def test_asinh_infinities(run_unary, z):
    assert_complex_close(run_unary(cmath.asinh, z), cmath.asinh(z), f"asinh({z})")


# Three of the NaN rows are wrong independently of the magnitude problem:
# asin(nan+0j) gives nan+0j for nan+nanj, asin(0+nanj) gives nan+nanj for
# 0+nanj, and asin(inf+nanj) gets the sign of the infinity backwards.
NAN_CASES = [
    pytest.param(complex(float("nan"), 0.0), id="real-nan"),
    pytest.param(complex(0.0, float("nan")), id="imag-nan"),
    pytest.param(complex(float("nan"), float("nan")), id="both-nan"),
    pytest.param(complex(float("nan"), 1.0), id="real-nan-finite-imag"),
    pytest.param(complex(1.0, float("nan")), id="finite-real-imag-nan"),
    pytest.param(complex(float("inf"), float("nan")), id="infinite-real-nan-imag"),
    pytest.param(complex(float("nan"), float("inf")), id="real-nan-infinite-imag"),
]


@pytest.mark.parametrize("z", NAN_CASES)
def test_asin_nan_cases(run_unary, z):
    assert_complex_close(run_unary(cmath.asin, z), cmath.asin(z), f"asin({z})")


# Signed zeros survive the rewrite: asin(0) is 0 with the sign of each part.
ZERO_CASES = [
    pytest.param(complex(0.0, 0.0), id="positive-zero"),
    pytest.param(complex(-0.0, 0.0), id="negative-real-zero"),
    pytest.param(complex(0.0, -0.0), id="negative-imag-zero"),
    pytest.param(complex(-0.0, -0.0), id="both-negative-zero"),
]


@pytest.mark.parametrize("z", ZERO_CASES)
def test_asin_signed_zeros(run_unary, z):
    assert_complex_close(run_unary(cmath.asin, z), cmath.asin(z), f"asin({z})")


@pytest.mark.parametrize("z", ZERO_CASES)
def test_asinh_signed_zeros(run_unary, z):
    assert_complex_close(run_unary(cmath.asinh, z), cmath.asinh(z), f"asinh({z})")


# sqrt(FLT_MAX) is 1.8e19, so complex64 hits the large-input cutoff well below
# float64's threshold; subnormal branch-point perturbations exercise scaled sqrt.
_FLOAT32_SUBNORMAL = float(np.nextafter(np.float32(0.0), np.float32(1.0)))


@pytest.mark.parametrize(
    "func,z",
    [
        pytest.param(cmath.asinh, complex(math.ulp(0.0), 1.0), id="asinh-branch-point-subnormal"),
        pytest.param(cmath.asin, complex(1.0, math.ulp(0.0)), id="asin-branch-point-subnormal"),
    ],
)
def test_inverse_trig_preserves_subnormal_branch_point(run_unary, func, z):
    assert_complex_close(run_unary(func, z), func(z), f"{func.__name__}({z})")


COMPLEX64_INVERSE_TRIG_CASES = [
    pytest.param(complex(_FLOAT32_SUBNORMAL, 0.0), id="subnormal-real"),
    pytest.param(complex(0.0, _FLOAT32_SUBNORMAL), id="subnormal-imag"),
    pytest.param(complex(_FLOAT32_SUBNORMAL, _FLOAT32_SUBNORMAL), id="subnormal-both"),
    pytest.param(complex(_FLOAT32_SUBNORMAL, 2.0**-25), id="subnormal-real-tiny-imag"),
    pytest.param(complex(2.0**-25, _FLOAT32_SUBNORMAL), id="tiny-real-subnormal-imag"),
    pytest.param(complex(_FLOAT32_SUBNORMAL, 0.75), id="subnormal-real-moderate-imag"),
    pytest.param(complex(0.75, _FLOAT32_SUBNORMAL), id="moderate-real-subnormal-imag"),
    pytest.param(complex(0.0, 1e-20), id="tiny-imaginary"),
    pytest.param(complex(0.0, 0.5), id="moderate-control"),
    pytest.param(complex(0.0, 1e30), id="large-imaginary"),
    pytest.param(complex(1e30, 0.0), id="large-real"),
    pytest.param(complex(3e38, 3e38), id="near-flt-max-both"),
]


# For subnormal float64 inputs near the origin, asinh(z) and asin(z) equal z
# to full precision (CPython's two-root formula flushes u/2 to 0 here).
@pytest.mark.parametrize("func", [cmath.asinh, cmath.asin], ids=["asinh", "asin"])
@pytest.mark.parametrize(
    "z",
    [
        pytest.param(complex(math.ulp(0.0), 0.0), id="subnormal-real"),
        pytest.param(complex(0.0, math.ulp(0.0)), id="subnormal-imag"),
        pytest.param(complex(math.ulp(0.0), math.ulp(0.0)), id="subnormal-both"),
    ],
)
def test_inverse_trig_preserves_subnormal_near_origin(run_unary, func, z):
    assert_complex_close(run_unary(func, z), z, f"{func.__name__}({z})")


@pytest.mark.parametrize("z", COMPLEX64_INVERSE_TRIG_CASES)
def test_asin_complex64_spans_the_representable_range(run_unary, z):
    got = run_unary(cmath.asin, z, dtype=np.complex64)
    expected = complex(np.complex64(cmath.asin(complex(np.complex64(z)))))
    assert_complex_close(got, expected, f"complex64 asin({z})", rtol=1e-4)


@pytest.mark.parametrize(
    "z",
    [
        *COMPLEX64_INVERSE_TRIG_CASES,
        pytest.param(complex(_FLOAT32_SUBNORMAL, 1.0), id="branch-point-subnormal"),
    ],
)
def test_asinh_complex64_spans_the_representable_range(run_unary, z):
    got = run_unary(cmath.asinh, z, dtype=np.complex64)
    expected = complex(np.complex64(cmath.asinh(complex(np.complex64(z)))))
    assert_complex_close(got, expected, f"complex64 asinh({z})", rtol=1e-4)
