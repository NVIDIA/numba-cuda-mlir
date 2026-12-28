# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests that complex functions keep working across the full representable range.

The modulus of ``z`` is representable whenever ``z`` is, but ``x*x + y*y`` is
not: in float64 it overflows once either component passes ``sqrt(DBL_MAX)``,
about 1.34e154, and flushes to zero below about 1.57e-162. Any function that
takes its modulus that way fails outside that band even though the answer is an
ordinary finite number. float32 makes the same band much narrower --
``sqrt(FLT_MAX)`` is 1.8e19.

CPython's ``cmath`` is the oracle throughout.
"""

import cmath
import math

import numpy as np
import pytest

from numba_cuda_mlir import cuda


def assert_complex_close(got, expected, msg="", rtol=1e-12):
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
    """Run a one-argument cmath function on the device and return its result."""

    def _run(func, value, dtype=np.complex128):
        @cuda.jit
        def kernel(out, inp):
            out[0] = func(inp[0])

        out = np.empty(1, dtype=dtype)
        kernel[1, 1](out, np.array([value], dtype=dtype))
        return complex(out[0])

    return _run


# Magnitudes chosen either side of the two float64 thresholds the naive
# modulus imposes: sqrt(DBL_MAX) = 1.34e154 above, and 1.57e-162 below, with
# the subnormal-squared region from there to sqrt(DBL_MIN) = 1.49e-154 in
# between. The moderate values are controls that pass either way.
FLOAT64_MAGNITUDES = [
    pytest.param(complex(0.0, 1e-300), id="tiny-imaginary"),
    pytest.param(complex(1e-300, 0.0), id="tiny-real"),
    pytest.param(complex(1e-300, 1e-300), id="tiny-both"),
    pytest.param(complex(0.0, 1e-200), id="below-subnormal-square"),
    pytest.param(complex(0.0, 4.0), id="moderate-imaginary-control"),
    pytest.param(complex(4.0, 0.0), id="moderate-real-control"),
    pytest.param(complex(3.0, 4.0), id="moderate-both-control"),
    pytest.param(complex(-4.0, 0.0), id="negative-real-axis-control"),
    pytest.param(complex(0.0, 1e200), id="large-imaginary"),
    pytest.param(complex(1e200, 0.0), id="large-real"),
    pytest.param(complex(1e300, 1e300), id="large-both"),
    pytest.param(complex(1e308, 0.0), id="near-dbl-max"),
]


# Subnormal inputs and finite inputs whose modulus exceeds the float range,
# where sqrt, log, and log10 still have finite answers. Kept separate from
# FLOAT64_MAGNITUDES because polar returns the modulus directly.
FLOAT64_EXTREME_MAGNITUDES = [
    pytest.param(complex(math.ulp(0.0), 0.0), id="subnormal-real"),
    pytest.param(complex(0.0, math.ulp(0.0)), id="subnormal-imag"),
    pytest.param(complex(math.ulp(0.0), math.ulp(0.0)), id="subnormal-both"),
    pytest.param(complex(-math.ulp(0.0), -0.0), id="negative-subnormal-real-neg-zero-imag"),
    pytest.param(complex(1.7e308, 1.7e308), id="overflowing-modulus"),
    pytest.param(complex(-1.7e308, 1.7e308), id="overflowing-modulus-negative-real"),
    pytest.param(complex(1e308, 8e-170), id="large-real-tiny-imag"),
    pytest.param(complex(-1e308, 8e-170), id="large-negative-real-tiny-imag"),
]


@pytest.mark.parametrize("z", FLOAT64_MAGNITUDES + FLOAT64_EXTREME_MAGNITUDES)
def test_sqrt_spans_the_representable_range(run_unary, z):
    assert_complex_close(run_unary(cmath.sqrt, z), cmath.sqrt(z), f"sqrt({z})")


@pytest.mark.parametrize("z", FLOAT64_MAGNITUDES + FLOAT64_EXTREME_MAGNITUDES)
def test_log_spans_the_representable_range(run_unary, z):
    assert_complex_close(run_unary(cmath.log, z), cmath.log(z), f"log({z})")


@pytest.mark.parametrize("z", FLOAT64_MAGNITUDES + FLOAT64_EXTREME_MAGNITUDES)
def test_log10_spans_the_representable_range(run_unary, z):
    assert_complex_close(run_unary(cmath.log10, z), cmath.log10(z), f"log10({z})")


@pytest.mark.parametrize("z", FLOAT64_MAGNITUDES)
def test_polar_spans_the_representable_range(z):
    """polar returns a tuple, so it needs its own kernel shape."""

    @cuda.jit
    def kernel(out_r, out_phi, inp):
        r, phi = cmath.polar(inp[0])
        out_r[0] = r
        out_phi[0] = phi

    out_r = np.empty(1, dtype=np.float64)
    out_phi = np.empty(1, dtype=np.float64)
    kernel[1, 1](out_r, out_phi, np.array([z], dtype=np.complex128))

    expected_r, expected_phi = cmath.polar(z)
    assert math.isclose(out_r[0], expected_r, rel_tol=1e-12), (
        f"polar({z}) modulus: expected {expected_r}, got {out_r[0]}"
    )
    assert math.isclose(out_phi[0], expected_phi, rel_tol=1e-12, abs_tol=1e-300), (
        f"polar({z}) phase: expected {expected_phi}, got {out_phi[0]}"
    )


# sqrt(1e-300 + 0j) is the quiet one: the modulus underflows to zero while
# abs(x) survives, so the result comes back finite, plausible and wrong by
# exactly sqrt(2). Nothing about it looks like a failure unless it is checked.
def test_sqrt_of_a_tiny_real_is_not_off_by_sqrt_two(run_unary):
    got = run_unary(cmath.sqrt, complex(1e-300, 0.0))
    assert_complex_close(got, complex(1e-150, 0.0), "sqrt(1e-300+0j)")


# sqrt(FLT_MAX) is 1.8446744e19, so complex64 fails at magnitudes a float32
# program would hit routinely.
_FLOAT32_SUBNORMAL = float(np.nextafter(np.float32(0.0), np.float32(1.0)))

COMPLEX64_MAGNITUDES = [
    pytest.param(complex(_FLOAT32_SUBNORMAL, 0.0), id="subnormal-real"),
    pytest.param(complex(0.0, _FLOAT32_SUBNORMAL), id="subnormal-imag"),
    pytest.param(complex(_FLOAT32_SUBNORMAL, _FLOAT32_SUBNORMAL), id="subnormal-both"),
    pytest.param(complex(0.0, 1e-23), id="tiny-imaginary"),
    pytest.param(complex(0.0, 1e-22), id="small-imaginary"),
    pytest.param(complex(0.0, 4.0), id="moderate-control"),
    pytest.param(complex(0.0, 1.8e19), id="below-sqrt-flt-max"),
    pytest.param(complex(0.0, 1.9e19), id="above-sqrt-flt-max"),
    pytest.param(complex(1e30, 0.0), id="large-real"),
    pytest.param(complex(1e38, 4e-26), id="large-real-tiny-imag"),
    pytest.param(complex(-1e38, 4e-26), id="large-negative-real-tiny-imag"),
    pytest.param(complex(3e38, 3e38), id="overflowing-modulus"),
]


@pytest.mark.parametrize("z", COMPLEX64_MAGNITUDES)
def test_sqrt_complex64_spans_the_representable_range(run_unary, z):
    got = run_unary(cmath.sqrt, z, dtype=np.complex64)
    expected = complex(np.complex64(cmath.sqrt(complex(np.complex64(z)))))
    assert_complex_close(got, expected, f"complex64 sqrt({z})", rtol=1e-5)


@pytest.mark.parametrize("z", COMPLEX64_MAGNITUDES)
def test_log_complex64_spans_the_representable_range(run_unary, z):
    got = run_unary(cmath.log, z, dtype=np.complex64)
    expected = complex(np.complex64(cmath.log(complex(np.complex64(z)))))
    assert_complex_close(got, expected, f"complex64 log({z})", rtol=1e-5)


@pytest.mark.parametrize("z", COMPLEX64_MAGNITUDES)
def test_log10_complex64_spans_the_representable_range(run_unary, z):
    got = run_unary(cmath.log10, z, dtype=np.complex64)
    expected = complex(np.complex64(cmath.log10(complex(np.complex64(z)))))
    assert_complex_close(got, expected, f"complex64 log10({z})", rtol=1e-5)


# The special-value branches are the part of these functions that is already
# right, and the scaled modulus must not disturb them. Every one of these is a
# control: it passes before the change as well as after.
SPECIAL_VALUES = [
    pytest.param(complex(0.0, 0.0), id="positive-zero"),
    pytest.param(complex(-0.0, 0.0), id="negative-real-zero"),
    pytest.param(complex(0.0, -0.0), id="negative-imag-zero"),
    pytest.param(complex(float("inf"), 0.0), id="positive-real-infinity"),
    pytest.param(complex(float("-inf"), 0.0), id="negative-real-infinity"),
    pytest.param(complex(0.0, float("inf")), id="imaginary-infinity"),
    pytest.param(complex(0.0, float("-inf")), id="negative-imaginary-infinity"),
    pytest.param(complex(float("inf"), float("inf")), id="both-infinite"),
    pytest.param(complex(float("nan"), 0.0), id="real-nan"),
    pytest.param(complex(0.0, float("nan")), id="imag-nan"),
    pytest.param(complex(float("nan"), float("nan")), id="both-nan"),
    pytest.param(complex(1.0, float("inf")), id="finite-real-infinite-imag"),
    pytest.param(complex(float("inf"), float("nan")), id="infinite-real-nan-imag"),
]


@pytest.mark.parametrize("z", SPECIAL_VALUES)
def test_sqrt_special_values_are_unchanged(run_unary, z):
    assert_complex_close(run_unary(cmath.sqrt, z), cmath.sqrt(z), f"sqrt({z})")
