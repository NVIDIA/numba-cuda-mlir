# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re

import numpy as np

from numba_cuda_mlir import cuda, types


def _compiled_mlir(kernel):
    return next(iter(kernel.inspect_mlir().values()))


def _pick_last_positive(inp, out):
    flag = inp[0] > 0
    for i in range(1, inp.size):
        if inp[i] != 0:
            flag = inp[i] > 0
    out[0] = flag


def _running_max(a, out):
    best = a[0]
    for i in range(1, a.size):
        if a[i] > best:
            best = a[i]
    out[0] = best


def _last_above_half(a, out):
    found = None
    for i in range(a.size):
        if a[i] > np.float32(0.5):
            found = a[i]
    if found is not None:
        out[0] = found
    else:
        out[0] = np.float32(-1.0)


def _sum_over_chosen_range(out, n):
    r = range(n)
    if n > 3:
        r = range(1, n, 2)
    total = 0
    for i in r:
        total += i
    out[0] = total


def test_multiply_assigned_boolean_local_uses_value_form_slot():
    kernel = cuda.jit(_pick_last_positive)
    for inp in (
        np.array([1, -2, 0, 3], dtype=np.int32),
        np.array([1, 2, -3, 0], dtype=np.int32),
    ):
        out = np.zeros(1, dtype=np.bool_)
        expected = np.zeros(1, dtype=np.bool_)
        kernel[1, 1](inp, out)
        _pick_last_positive(inp, expected)
        np.testing.assert_array_equal(out, expected)

    assert re.search(r"memref\.alloca\(\) : memref<1xi1>", _compiled_mlir(kernel))


def test_multiply_assigned_float16_local_uses_value_form_slot():
    kernel = cuda.jit(_running_max)
    a = np.array([0.25, 3.5, -1.0, 2.0], dtype=np.float16)
    out = np.zeros(1, dtype=np.float16)
    expected = np.zeros(1, dtype=np.float16)
    kernel[1, 1](a, out)
    _running_max(a, expected)
    np.testing.assert_array_equal(out, expected)

    assert re.search(r"memref\.alloca\(\) : memref<1xf16>", _compiled_mlir(kernel))


def test_multiply_assigned_optional_local_uses_value_form_slot():
    kernel = cuda.jit(_last_above_half)
    for a in (
        np.array([0.75, 0.25, 0.9, 0.1], dtype=np.float32),
        np.array([0.25, 0.1], dtype=np.float32),
    ):
        out = np.zeros(1, dtype=np.float32)
        expected = np.zeros(1, dtype=np.float32)
        kernel[1, 1](a, out)
        _last_above_half(a, expected)
        np.testing.assert_array_equal(out, expected)

    assert re.search(r"llvm\.alloca .* x !llvm\.struct<\(f32, i1\)>", _compiled_mlir(kernel))


def test_loop_carried_boolean_local_is_a_predicate_in_ptx():
    def kernel(dts, out, n):
        t = np.float32(0.0)
        t64 = 0.0
        finished = False
        truncated = False
        i = 0
        while not finished:
            dt_raw = dts[i % n]
            if truncated:
                t64 = t64 + np.float64(dt_raw)
            remaining = np.float32(50.0) - t
            dt_eff = dt_raw
            truncated = False
            if dt_raw > remaining:
                dt_eff = remaining
                truncated = dt_raw > np.float32(2.0) * remaining
            t += dt_eff
            i += 1
            finished = finished or t >= np.float32(50.0) or i > 1000
        out[0] = t + np.float32(t64)

    sig = (types.float32[::1], types.float32[::1], types.int64)
    ptx = cuda.jit(sig)(kernel).inspect_asm(sig)
    assert re.search(r"\bmov\.pred\b", ptx)


def test_range_in_multiply_assigned_local():
    kernel = cuda.jit(_sum_over_chosen_range)
    for n in (3, 8):
        out = np.zeros(1, dtype=np.int64)
        expected = np.zeros(1, dtype=np.int64)
        kernel[1, 1](out, n)
        _sum_over_chosen_range(expected, n)
        np.testing.assert_array_equal(out, expected)


def test_boolean_array_reads_every_nonzero_byte_as_true():
    @cuda.jit
    def kernel(flags, direct, via_local):
        i = cuda.grid(1)
        if i < flags.size:
            direct[i] = 1 if flags[i] else 0
            flag = False
            if i >= 0:
                flag = flags[i]
            via_local[i] = 1 if flag else 0

    flags = np.arange(4, dtype=np.uint8).view(np.bool_)
    direct = np.full(flags.size, -1, dtype=np.int32)
    via_local = np.full(flags.size, -1, dtype=np.int32)
    kernel[1, flags.size](flags, direct, via_local)

    expected = (flags.view(np.uint8) != 0).astype(np.int32)
    np.testing.assert_array_equal(direct, expected)
    np.testing.assert_array_equal(via_local, expected)
