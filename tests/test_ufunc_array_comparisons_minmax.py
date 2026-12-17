# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Comparison and min/max ufuncs across array, scalar-to-array, and scalar forms.

Covers unsigned/signed integers with high-bit values, booleans, floating-point
NaN handling (including np.not_equal), mixed-sign and mixed-width operand pairs,
and explicit output arrays whose dtype differs from the computation type.
"""

import numpy as np
import pytest
from numba_cuda_mlir import cuda

MINMAX_UFUNCS = [np.maximum, np.minimum, np.fmax, np.fmin]
COMPARISON_UFUNCS = [
    np.greater,
    np.greater_equal,
    np.less,
    np.less_equal,
    np.equal,
    np.not_equal,
]


def _unsigned_pair(dtype):
    info = np.iinfo(dtype)
    hi = 1 << (info.bits - 1)
    a = np.array([0, 1, hi - 1, hi, hi + 1, info.max, info.max, hi, 0], dtype=dtype)
    b = np.array([info.max, hi, hi, hi - 1, 1, 0, info.max, hi, 0], dtype=dtype)
    return a, b


def _signed_pair(dtype):
    info = np.iinfo(dtype)
    a = np.array([info.min, info.min, -1, -1, 0, 1, info.max, info.max, -5], dtype=dtype)
    b = np.array([info.max, info.min, 0, 1, -1, -1, info.min, info.max, -2], dtype=dtype)
    return a, b


def _float_pair(dtype):
    a = np.array(
        [np.nan, 1.0, np.nan, -0.0, 0.0, -np.inf, np.inf, -2.5, 3.5, 1.5],
        dtype=dtype,
    )
    b = np.array(
        [1.0, np.nan, np.nan, 0.0, -0.0, np.inf, -np.inf, 3.5, -2.5, 1.5],
        dtype=dtype,
    )
    return a, b


SAME_DTYPE_OPERANDS = {
    "uint8": _unsigned_pair(np.uint8),
    "uint16": _unsigned_pair(np.uint16),
    "uint32": _unsigned_pair(np.uint32),
    "uint64": _unsigned_pair(np.uint64),
    "int8": _signed_pair(np.int8),
    "int16": _signed_pair(np.int16),
    "int32": _signed_pair(np.int32),
    "int64": _signed_pair(np.int64),
    "bool": (
        np.array([False, False, True, True], dtype=np.bool_),
        np.array([False, True, False, True], dtype=np.bool_),
    ),
    "float32": _float_pair(np.float32),
    "float64": _float_pair(np.float64),
}

_UINT64_MIX = np.array([0, 1, 2**63 - 1, 2**63, 2**63, 2**64 - 1], dtype=np.uint64)
_INT64_MIX = np.array([-1, 0, 2**63 - 1, 2**63 - 1, -(2**63), -1], dtype=np.int64)

MIXED_OPERANDS = {
    "uint8-int8": (
        np.array([0, 1, 127, 128, 200, 255, 255], dtype=np.uint8),
        np.array([-1, -128, 127, -128, -1, 127, -1], dtype=np.int8),
    ),
    "uint8-uint16": (
        np.array([0, 128, 200, 255, 255, 10], dtype=np.uint8),
        np.array([0, 128, 40000, 255, 65535, 32768], dtype=np.uint16),
    ),
    "uint32-int32": (
        np.array([0, 1, 2**31 - 1, 2**31, 3_000_000_000, 2**32 - 1], dtype=np.uint32),
        np.array([-1, -(2**31), 2**31 - 1, -(2**31), -1, 2**31 - 1], dtype=np.int32),
    ),
    "uint64-int64": (_UINT64_MIX, _INT64_MIX),
    "int64-uint64": (_INT64_MIX, _UINT64_MIX),
    "float32-float64": (
        np.array([np.nan, -1.5, 0.0, 1.5, 1.0, np.inf], dtype=np.float32),
        np.array([1.0, -1.5, -0.0, 2.0, np.nan, np.inf], dtype=np.float64),
    ),
    "bool-int8": (
        np.array([False, False, True, True], dtype=np.bool_),
        np.array([-1, 0, -1, 1], dtype=np.int8),
    ),
    "bool-uint8": (
        np.array([False, False, True, True], dtype=np.bool_),
        np.array([0, 200, 0, 1], dtype=np.uint8),
    ),
}

MISMATCHED_OUT_MINMAX = {
    "uint8-to-float32": (
        np.array([0, 128, 200, 255], dtype=np.uint8),
        np.array([255, 127, 10, 0], dtype=np.uint8),
        np.float32,
    ),
    "int8-to-int16": (
        np.array([-128, -5, -1, 127], dtype=np.int8),
        np.array([-1, -2, -10, -128], dtype=np.int8),
        np.int16,
    ),
    "uint8-to-int16": (
        np.array([0, 128, 200, 255], dtype=np.uint8),
        np.array([255, 127, 10, 0], dtype=np.uint8),
        np.int16,
    ),
    "uint8-int8-to-float32": (
        np.array([0, 128, 200, 255], dtype=np.uint8),
        np.array([-1, -128, -1, 127], dtype=np.int8),
        np.float32,
    ),
    "bool-to-int32": (
        np.array([False, False, True, True], dtype=np.bool_),
        np.array([False, True, False, True], dtype=np.bool_),
        np.int32,
    ),
    "bool-to-float32": (
        np.array([False, False, True, True], dtype=np.bool_),
        np.array([False, True, False, True], dtype=np.bool_),
        np.float32,
    ),
}

MISMATCHED_OUT_COMPARISON = {
    "uint8-to-int32": (
        np.array([0, 128, 200, 255], dtype=np.uint8),
        np.array([255, 127, 10, 255], dtype=np.uint8),
        np.int32,
    ),
    "uint8-to-float32": (
        np.array([0, 128, 200, 255], dtype=np.uint8),
        np.array([255, 127, 10, 255], dtype=np.uint8),
        np.float32,
    ),
    "bool-to-int32": (
        np.array([False, False, True, True], dtype=np.bool_),
        np.array([False, True, False, True], dtype=np.bool_),
        np.int32,
    ),
    "uint64-int64-to-int32": (_UINT64_MIX, _INT64_MIX, np.int32),
    "float32-nan-to-int32": (*_float_pair(np.float32), np.int32),
}


def run_array_to_array(ufunc, a, b, out):
    @cuda.jit
    def kernel(a, b, out):
        ufunc(a, b, out)

    kernel[1, 1](a, b, out)


def run_array(ufunc, a, b, out):
    @cuda.jit
    def kernel(a, b, out):
        res = ufunc(a, b)
        for i in range(out.size):
            out[i] = res[i]

    kernel[1, 1](a, b, out)


def run_scalar_to_array(ufunc, a, b, out):
    @cuda.jit
    def kernel(a, b, out):
        i = cuda.grid(1)
        if i < out.size:
            ufunc(a[i], b[i], out[i:])

    kernel[1, out.size](a, b, out)


def run_scalar(ufunc, a, b, out):
    @cuda.jit
    def kernel(a, b, out):
        i = cuda.grid(1)
        if i < out.size:
            out[i] = ufunc(a[i], b[i])

    kernel[1, out.size](a, b, out)


MINMAX_RUNS = {
    "array-to-array": run_array_to_array,
    "array": run_array,
    "scalar-to-array": run_scalar_to_array,
    "scalar": run_scalar,
}

COMPARISON_RUNS = {
    "array-to-array": run_array_to_array,
    "scalar-to-array": run_scalar_to_array,
    "scalar": run_scalar,
}

OUT_RUNS = {
    "array-to-array": run_array_to_array,
    "scalar-to-array": run_scalar_to_array,
}


@pytest.mark.parametrize("run", MINMAX_RUNS.values(), ids=MINMAX_RUNS.keys())
@pytest.mark.parametrize("ufunc", MINMAX_UFUNCS, ids=lambda u: u.__name__)
@pytest.mark.parametrize("a, b", SAME_DTYPE_OPERANDS.values(), ids=SAME_DTYPE_OPERANDS.keys())
def test_minmax_same_dtype(run, ufunc, a, b):
    expected = ufunc(a, b)
    out = np.zeros_like(expected)
    run(ufunc, a, b, out)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("run", COMPARISON_RUNS.values(), ids=COMPARISON_RUNS.keys())
@pytest.mark.parametrize("ufunc", COMPARISON_UFUNCS, ids=lambda u: u.__name__)
@pytest.mark.parametrize("a, b", SAME_DTYPE_OPERANDS.values(), ids=SAME_DTYPE_OPERANDS.keys())
def test_comparison_same_dtype(run, ufunc, a, b):
    expected = ufunc(a, b)
    out = np.zeros_like(expected)
    run(ufunc, a, b, out)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("run", MINMAX_RUNS.values(), ids=MINMAX_RUNS.keys())
@pytest.mark.parametrize("ufunc", MINMAX_UFUNCS, ids=lambda u: u.__name__)
@pytest.mark.parametrize("a, b", MIXED_OPERANDS.values(), ids=MIXED_OPERANDS.keys())
def test_minmax_mixed_dtypes(run, ufunc, a, b):
    expected = ufunc(a, b)
    out = np.zeros_like(expected)
    run(ufunc, a, b, out)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("run", COMPARISON_RUNS.values(), ids=COMPARISON_RUNS.keys())
@pytest.mark.parametrize("ufunc", COMPARISON_UFUNCS, ids=lambda u: u.__name__)
@pytest.mark.parametrize("a, b", MIXED_OPERANDS.values(), ids=MIXED_OPERANDS.keys())
def test_comparison_mixed_dtypes(run, ufunc, a, b):
    expected = ufunc(a, b)
    out = np.zeros_like(expected)
    run(ufunc, a, b, out)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("run", OUT_RUNS.values(), ids=OUT_RUNS.keys())
@pytest.mark.parametrize("ufunc", MINMAX_UFUNCS, ids=lambda u: u.__name__)
@pytest.mark.parametrize(
    "a, b, out_dtype", MISMATCHED_OUT_MINMAX.values(), ids=MISMATCHED_OUT_MINMAX.keys()
)
def test_minmax_mismatched_out_dtype(run, ufunc, a, b, out_dtype):
    expected = ufunc(a, b, out=np.zeros(a.shape, dtype=out_dtype))
    out = np.zeros_like(expected)
    run(ufunc, a, b, out)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("run", OUT_RUNS.values(), ids=OUT_RUNS.keys())
@pytest.mark.parametrize("ufunc", COMPARISON_UFUNCS, ids=lambda u: u.__name__)
@pytest.mark.parametrize(
    "a, b, out_dtype",
    MISMATCHED_OUT_COMPARISON.values(),
    ids=MISMATCHED_OUT_COMPARISON.keys(),
)
def test_comparison_mismatched_out_dtype(run, ufunc, a, b, out_dtype):
    expected = ufunc(a, b, out=np.zeros(a.shape, dtype=out_dtype))
    out = np.zeros_like(expected)
    run(ufunc, a, b, out)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("run", COMPARISON_RUNS.values(), ids=COMPARISON_RUNS.keys())
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_not_equal_nan_regression(run, dtype):
    """np.not_equal returns True whenever either operand is NaN (NVBug 7233295)."""
    a = np.array([np.nan, np.nan, 1.0, 0.0, -0.0, np.inf], dtype=dtype)
    b = np.array([np.nan, 1.0, np.nan, 0.0, 0.0, np.inf], dtype=dtype)
    expected = np.not_equal(a, b)
    out = np.zeros_like(expected)
    run(np.not_equal, a, b, out)
    np.testing.assert_array_equal(out, expected)
