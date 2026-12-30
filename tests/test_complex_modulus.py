# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for C99/IEEE 754 complex modulus semantics across scalar and array APIs.

C99 Annex G.6 and IEEE 754 define ``|+-inf + nan*j| == |nan +- inf*j| == +inf``
(an infinite component dominates NaN) while preserving overflow/underflow
safety across the full representable range. These tests cover ``abs``,
``cmath.polar``, ``cmath.log``, ``cmath.log10``, ``np.abs``, and
``np.absolute`` on both ``complex128`` and ``complex64`` scalars and arrays.
"""

import cmath
import math

import numpy as np
import pytest

from numba_cuda_mlir import cuda, types
from numba_cuda_mlir.descriptor import mlir_target
from numba_cuda_mlir.typing.numpy import (
    AbsTemplate,
    NumpyAbsTemplate,
    NumpyAbsoluteTemplate,
)

INF = float("inf")
NAN = float("nan")

COMMON_CASES = [
    pytest.param(complex(INF, NAN), id="inf-nan"),
    pytest.param(complex(NAN, -INF), id="nan-neginf"),
    pytest.param(complex(-INF, NAN), id="neginf-nan"),
    pytest.param(complex(NAN, INF), id="nan-inf"),
    pytest.param(complex(INF, INF), id="inf-inf"),
    pytest.param(complex(-INF, -INF), id="neginf-neginf"),
    pytest.param(complex(3.0, 4.0), id="finite-3-4"),
    pytest.param(complex(0.0, 0.0), id="zero"),
    pytest.param(complex(NAN, NAN), id="nan-nan"),
    pytest.param(complex(NAN, 0.0), id="nan-zero"),
    pytest.param(complex(0.0, NAN), id="zero-nan"),
]

COMPLEX128_CASES = COMMON_CASES + [
    pytest.param(complex(1e300, 1e300), id="large-1e300"),
    pytest.param(complex(1e-300, 1e-300), id="tiny-1e-300"),
    pytest.param(complex(1e308, 1e308), id="near-max-1e308"),
    pytest.param(complex(1e-320, 1e-320), id="subnormal-1e-320"),
]

COMPLEX64_CASES = COMMON_CASES + [
    pytest.param(complex(1e30, 1e30), id="large-1e30"),
    pytest.param(complex(1e-30, 1e-30), id="tiny-1e-30"),
    pytest.param(complex(2e38, 2e38), id="near-max-2e38"),
    pytest.param(complex(1e-40, 1e-40), id="subnormal-1e-40"),
]

DTYPE_CONFIGS = [
    (np.complex128, np.float64, 1e-12, COMPLEX128_CASES),
    (np.complex64, np.float32, 1e-5, COMPLEX64_CASES),
]


def _assert_float_close(got, expected, msg="", rtol=1e-12):
    got_f = float(got)
    exp_f = float(expected)
    if math.isnan(exp_f):
        assert math.isnan(got_f), f"{msg}: expected nan, got {got_f!r}"
    elif math.isinf(exp_f):
        assert got_f == exp_f, f"{msg}: expected {exp_f!r}, got {got_f!r}"
    elif exp_f == 0.0:
        assert got_f == 0.0, f"{msg}: expected 0.0, got {got_f!r}"
    else:
        assert math.isclose(got_f, exp_f, rel_tol=rtol), f"{msg}: expected {exp_f!r}, got {got_f!r}"


def _assert_complex_close(got, expected, msg="", rtol=1e-12):
    _assert_float_close(got.real, expected.real, f"{msg} (real)", rtol=rtol)
    _assert_float_close(got.imag, expected.imag, f"{msg} (imag)", rtol=rtol)


def _extract_values(params):
    return [p.values[0] for p in params]


@pytest.mark.parametrize("complex_dtype,float_dtype,rtol,cases", DTYPE_CONFIGS)
def test_builtin_abs_scalar(complex_dtype, float_dtype, rtol, cases):
    @cuda.jit
    def kernel(inp, out):
        i = cuda.grid(1)
        if i < inp.size:
            out[i] = abs(inp[i])

    values = _extract_values(cases)
    inp = np.array(values, dtype=complex_dtype)
    out = np.empty(inp.size, dtype=float_dtype)
    kernel[1, inp.size](inp, out)

    expected = np.abs(inp)
    for z, g, e in zip(inp, out, expected):
        _assert_float_close(g, e, f"abs({z!r})", rtol=rtol)


@pytest.mark.parametrize("complex_dtype,float_dtype,rtol,cases", DTYPE_CONFIGS)
def test_cmath_polar(complex_dtype, float_dtype, rtol, cases):
    @cuda.jit
    def kernel(inp, out_r, out_phi):
        i = cuda.grid(1)
        if i < inp.size:
            r, phi = cmath.polar(inp[i])
            out_r[i] = r
            out_phi[i] = phi

    values = _extract_values(cases)
    inp = np.array(values, dtype=complex_dtype)
    out_r = np.empty(inp.size, dtype=float_dtype)
    out_phi = np.empty(inp.size, dtype=float_dtype)
    kernel[1, inp.size](inp, out_r, out_phi)

    for z, gr, gphi in zip(inp, out_r, out_phi):
        exp_r, exp_phi = cmath.polar(complex(z))
        _assert_float_close(gr, float_dtype(exp_r), f"cmath.polar({z!r})[0]", rtol=rtol)
        _assert_float_close(gphi, float_dtype(exp_phi), f"cmath.polar({z!r})[1]", rtol=rtol)


@pytest.mark.parametrize("complex_dtype,float_dtype,rtol,cases", DTYPE_CONFIGS)
def test_cmath_log(complex_dtype, float_dtype, rtol, cases):
    @cuda.jit
    def kernel(inp, out):
        i = cuda.grid(1)
        if i < inp.size:
            out[i] = cmath.log(inp[i])

    values = _extract_values(cases)
    inp = np.array(values, dtype=complex_dtype)
    out = np.empty(inp.size, dtype=complex_dtype)
    kernel[1, inp.size](inp, out)

    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.log(inp)
    for z, g, e in zip(inp, out, expected):
        _assert_complex_close(complex(g), complex(e), f"cmath.log({z!r})", rtol=rtol)


@pytest.mark.parametrize("complex_dtype,float_dtype,rtol,cases", DTYPE_CONFIGS)
def test_cmath_log10(complex_dtype, float_dtype, rtol, cases):
    @cuda.jit
    def kernel(inp, out):
        i = cuda.grid(1)
        if i < inp.size:
            out[i] = cmath.log10(inp[i])

    values = _extract_values(cases)
    inp = np.array(values, dtype=complex_dtype)
    out = np.empty(inp.size, dtype=complex_dtype)
    kernel[1, inp.size](inp, out)

    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.log10(inp)
    for z, g, e in zip(inp, out, expected):
        _assert_complex_close(complex(g), complex(e), f"cmath.log10({z!r})", rtol=rtol)


@pytest.mark.parametrize("func", [np.abs, np.absolute], ids=["np.abs", "np.absolute"])
@pytest.mark.parametrize("complex_dtype,float_dtype,rtol,cases", DTYPE_CONFIGS)
def test_numpy_abs_scalar(func, complex_dtype, float_dtype, rtol, cases):
    @cuda.jit
    def kernel(inp, out):
        i = cuda.grid(1)
        if i < inp.size:
            out[i] = func(inp[i])

    values = _extract_values(cases)
    inp = np.array(values, dtype=complex_dtype)
    out = np.empty(inp.size, dtype=float_dtype)
    kernel[1, inp.size](inp, out)

    expected = np.abs(inp)
    for z, g, e in zip(inp, out, expected):
        _assert_float_close(g, e, f"{func.__name__}({z!r})", rtol=rtol)


@pytest.mark.parametrize(
    "func", [np.abs, np.absolute, abs], ids=["np.abs", "np.absolute", "builtin_abs"]
)
@pytest.mark.parametrize("complex_dtype,float_dtype,rtol,cases", DTYPE_CONFIGS)
def test_array_abs(func, complex_dtype, float_dtype, rtol, cases):
    @cuda.jit
    def kernel(inp, out):
        res = func(inp)
        for i in range(inp.shape[0]):
            out[i] = res[i]

    values = _extract_values(cases)
    inp = np.array(values, dtype=complex_dtype)
    out = np.empty(inp.size, dtype=float_dtype)
    kernel[1, 1](inp, out)

    expected = np.abs(inp)
    for z, g, e in zip(inp, out, expected):
        _assert_float_close(g, e, f"{func.__name__}(array)[{z!r}]", rtol=rtol)


@pytest.mark.parametrize(
    "complex_ty,float_ty",
    [
        (types.complex128, types.float64),
        (types.complex64, types.float32),
    ],
)
def test_complex_abs_typing_returns_underlying_float(complex_ty, float_ty):
    """Complex abs/np.abs/np.absolute must type to the underlying float type, not complex."""
    typingctx = mlir_target.typing_context
    typingctx.refresh()

    arr_ty = types.Array(dtype=complex_ty, ndim=1, layout="C")

    # End-to-end typing context resolution for builtin abs, np.abs, np.absolute.
    for fn in (abs, np.abs, np.absolute):
        fn_ty = typingctx.resolve_value_type(fn)
        scalar_sig = typingctx.resolve_function_type(fn_ty, (complex_ty,), {})
        assert scalar_sig.return_type == float_ty, (
            f"{fn.__name__}({complex_ty}) typed as {scalar_sig.return_type}, expected {float_ty}"
        )

        arr_sig = typingctx.resolve_function_type(fn_ty, (arr_ty,), {})
        assert isinstance(arr_sig.return_type, types.Array)
        assert arr_sig.return_type.dtype == float_ty, (
            f"{fn.__name__}({arr_ty}) typed with dtype {arr_sig.return_type.dtype}, "
            f"expected {float_ty}"
        )

    # Direct template checks for NumpyAbsoluteTemplate, NumpyAbsTemplate, AbsTemplate.
    for tmpl_cls in (NumpyAbsoluteTemplate, NumpyAbsTemplate, AbsTemplate):
        tmpl = tmpl_cls(typingctx)
        arr_sig = tmpl.apply((arr_ty,), {})
        assert isinstance(arr_sig.return_type, types.Array)
        assert arr_sig.return_type.dtype == float_ty

    scalar_sig = NumpyAbsoluteTemplate(typingctx).apply((complex_ty,), {})
    assert scalar_sig.return_type == float_ty


@pytest.mark.parametrize(
    "complex_dtype,float_dtype,numba_float_ty",
    [
        (np.complex128, np.float64, types.float64),
        (np.complex64, np.float32, types.float32),
    ],
)
def test_abs_array_device_return_is_float_not_complex(complex_dtype, float_dtype, numba_float_ty):
    """Prove abs(complex_array) produces a float array rather than a complex array."""

    @cuda.jit(device=True)
    def take_float_array(a):
        return a[0]

    @cuda.jit
    def kernel(inp, out):
        res = abs(inp)
        # Ensure res.dtype is a float type, not complex.
        out[0] = take_float_array(res)

    inp = np.array([complex(INF, NAN), complex(3.0, 4.0)], dtype=complex_dtype)
    out = np.empty(1, dtype=float_dtype)
    kernel[1, 1](inp, out)
    assert math.isinf(float(out[0])) and float(out[0]) > 0

    # Verify the compiled IR allocates a float tensor/memref for abs(inp), not complex.
    cres = next(iter(kernel.overloads.values()))
    res_var_types = [
        ty
        for ty in cres.fndesc.typemap.values()
        if isinstance(ty, types.Array) and ty.dtype == numba_float_ty
    ]
    assert len(res_var_types) >= 2, (
        f"Expected both output arg and abs(inp) result to be {numba_float_ty} arrays, "
        f"got typemap array dtypes: "
        f"{[ty.dtype for ty in cres.fndesc.typemap.values() if isinstance(ty, types.Array)]}"
    )
