# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests that atan and atanh hold across the representable range.

atan formed ``(1 + iz)/(1 - iz)`` by hand, squaring both components for the
divisor and again for the modulus of the quotient, so it returned NaN for a
real part above about 1.34e154. atanh went through
``0.5 * log((1 + z)/(1 - z))``, which loses the real part entirely once ``z``
is large and gets the sign of the imaginary part wrong for some quadrants.

Neither failure is the modulus on its own: a scaled modulus leaves atan wrong
on the same inputs, because the squared divisor and the cancellation near
``z = 0`` sit outside it.

CPython's ``cmath`` is the oracle, except at the poles where it raises and a
kernel cannot.
"""

import cmath
import math

import numpy as np
import pytest

from numba_cuda_mlir import cuda


def assert_complex_close(got, expected, msg="", rtol=1e-11):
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


MAGNITUDES = [
    pytest.param(complex(0.0, 1e-300), id="tiny-imaginary"),
    pytest.param(complex(0.0, 1e-200), id="small-imaginary"),
    pytest.param(complex(0.0, 1e-100), id="smallish-imaginary"),
    pytest.param(complex(1e-300, 1e-300), id="tiny-both"),
    pytest.param(complex(0.0, 1e-8), id="cancellation-onset"),
    pytest.param(complex(0.0, 0.5), id="moderate-imaginary-control"),
    pytest.param(complex(0.5, 0.5), id="moderate-both-control"),
    pytest.param(complex(0.5, -0.5), id="moderate-negative-imag-control"),
    pytest.param(complex(2.0, 0.0), id="outside-unit-interval-control"),
    pytest.param(complex(-2.0, 0.0), id="negative-outside-unit-control"),
    pytest.param(complex(1e8, 0.0), id="moderately-large-real"),
    pytest.param(complex(1e154, 0.0), id="at-sqrt-dbl-max"),
    pytest.param(complex(1e200, 0.0), id="large-real"),
    pytest.param(complex(-1e300, 0.0), id="large-negative-real"),
    pytest.param(complex(1e308, 0.0), id="near-dbl-max"),
    pytest.param(complex(1e300, 1e300), id="large-both"),
    pytest.param(complex(1e200, 1e-200), id="large-real-tiny-imag"),
]


@pytest.mark.parametrize("z", MAGNITUDES)
def test_atan_spans_the_representable_range(run_unary, z):
    assert_complex_close(run_unary(cmath.atan, z), cmath.atan(z), f"atan({z})")


@pytest.mark.parametrize("z", MAGNITUDES)
def test_atanh_spans_the_representable_range(run_unary, z):
    assert_complex_close(run_unary(cmath.atanh, z), cmath.atanh(z), f"atanh({z})")


INFINITY_CASES = [
    pytest.param(complex(0.0, float("inf")), id="imaginary-infinity"),
    pytest.param(complex(1.0, float("inf")), id="finite-real-infinite-imag"),
    pytest.param(complex(-1.0, float("-inf")), id="negative-real-negative-infinite-imag"),
    pytest.param(complex(float("inf"), 1.0), id="infinite-real-finite-imag"),
    pytest.param(complex(float("-inf"), 1.0), id="negative-infinite-real"),
    pytest.param(complex(float("inf"), float("inf")), id="both-infinite"),
    pytest.param(complex(float("-inf"), float("-inf")), id="both-negative-infinite"),
]


@pytest.mark.parametrize("z", INFINITY_CASES)
def test_atanh_infinities(run_unary, z):
    assert_complex_close(run_unary(cmath.atanh, z), cmath.atanh(z), f"atanh({z})")


@pytest.mark.parametrize("z", INFINITY_CASES)
def test_atan_infinities(run_unary, z):
    assert_complex_close(run_unary(cmath.atan, z), cmath.atan(z), f"atan({z})")


NAN_CASES = [
    pytest.param(complex(float("nan"), 1.0), id="real-nan"),
    pytest.param(complex(1.0, float("nan")), id="imag-nan"),
    pytest.param(complex(0.0, float("nan")), id="zero-real-imag-nan"),
    pytest.param(complex(float("nan"), float("nan")), id="both-nan"),
    pytest.param(complex(float("inf"), float("nan")), id="infinite-real-nan-imag"),
    pytest.param(complex(float("nan"), float("inf")), id="real-nan-infinite-imag"),
]


@pytest.mark.parametrize("z", NAN_CASES)
def test_atanh_nan_cases(run_unary, z):
    assert_complex_close(run_unary(cmath.atanh, z), cmath.atanh(z), f"atanh({z})")


ZERO_CASES = [
    pytest.param(complex(0.0, 0.0), id="positive-zero"),
    pytest.param(complex(-0.0, 0.0), id="negative-real-zero"),
    pytest.param(complex(0.0, -0.0), id="negative-imag-zero"),
]


@pytest.mark.parametrize("z", ZERO_CASES)
def test_atanh_signed_zeros(run_unary, z):
    assert_complex_close(run_unary(cmath.atanh, z), cmath.atanh(z), f"atanh({z})")


# CPython raises ValueError at the poles, so there is no oracle to compare
# against; C99 says the answer is an infinity with the sign of the approach.
@pytest.mark.parametrize(
    "z,expected_real",
    [
        pytest.param(complex(1.0, 0.0), float("inf"), id="positive-pole"),
        pytest.param(complex(-1.0, 0.0), float("-inf"), id="negative-pole"),
    ],
)
def test_atanh_poles_are_infinite(run_unary, z, expected_real):
    got = run_unary(cmath.atanh, z)
    assert got.real == expected_real, f"atanh({z}): expected {expected_real}, got {got.real}"


# At ay == sqrt(DBL_MIN) = 2^-511, 4 / ay^2 == 2^1024 overflows DBL_MAX in the
# general branch (including in CPython itself), so compare against the exact
# closed-form limit -log(sqrt(ay) / sqrt(|ay + 2j|)) + i * pi/4.
def test_atanh_at_sqrt_dbl_min_near_pole_stays_finite(run_unary):
    ay = 2.0**-511
    expected = complex(256.0 * math.log(2.0), math.pi / 4.0)
    assert_complex_close(run_unary(cmath.atanh, complex(1.0, ay)), expected, "atanh(1+2^-511j)")
    assert_complex_close(
        run_unary(cmath.atan, complex(-ay, 1.0)),
        complex(-expected.imag, expected.real),
        "atan(-2^-511+1j)",
    )


_FLOAT32_SUBNORMAL = float(np.nextafter(np.float32(0.0), np.float32(1.0)))

COMPLEX64_ATANH_CASES = [
    pytest.param(complex(1e20, 0.0), id="above-sqrt-flt-max"),
    pytest.param(complex(3e38, 3e38), id="near-flt-max-both"),
    pytest.param(complex(1.0, 1e-20), id="near-pole-below-sqrt-flt-min"),
    pytest.param(complex(1.0, 2.0**-63), id="near-pole-at-sqrt-flt-min"),
    pytest.param(complex(3.0 * _FLOAT32_SUBNORMAL, 2.0), id="subnormal-real-moderate-imag"),
]


@pytest.mark.parametrize("z", COMPLEX64_ATANH_CASES)
def test_atanh_complex64_extreme_regimes(run_unary, z):
    got = run_unary(cmath.atanh, z, dtype=np.complex64)
    expected = complex(np.complex64(cmath.atanh(complex(np.complex64(z)))))
    assert_complex_close(got, expected, f"complex64 atanh({z})", rtol=1e-4)


@pytest.mark.parametrize(
    "z",
    [
        pytest.param(complex(0.0, 1e20), id="above-sqrt-flt-max"),
        pytest.param(complex(3e38, 3e38), id="near-flt-max-both"),
        pytest.param(complex(-1e-20, 1.0), id="near-pole-below-sqrt-flt-min"),
        pytest.param(complex(-(2.0**-63), 1.0), id="near-pole-at-sqrt-flt-min"),
        pytest.param(complex(2.0, 3.0 * _FLOAT32_SUBNORMAL), id="moderate-real-subnormal-imag"),
    ],
)
def test_atan_complex64_extreme_regimes(run_unary, z):
    got = run_unary(cmath.atan, z, dtype=np.complex64)
    expected = complex(np.complex64(cmath.atan(complex(np.complex64(z)))))
    assert_complex_close(got, expected, f"complex64 atan({z})", rtol=1e-4)
