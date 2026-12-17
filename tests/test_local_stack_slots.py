# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from numba_cuda_mlir import cuda, types


def _newton(x0, out, limit):
    x = x0[0]
    converged = False
    failed = False
    k = 0
    while not (converged or failed):
        f = x * x - np.float32(2.0)
        x = x - f / (np.float32(2.0) * x)
        converged |= abs(f) < np.float32(1e-6)
        failed |= k >= limit
        k += 1
    if failed:
        x = np.float32(-1.0)
    out[0] = x


def test_boolean_loop_flags_have_no_16_bit_registers_in_ptx():
    sig = (types.float32[::1], types.float32[::1], types.int64)
    kernel = cuda.jit(sig)(_newton)
    for limit in (0, 50):
        x0 = np.array([1.0], dtype=np.float32)
        out = np.zeros(1, dtype=np.float32)
        expected = np.zeros(1, dtype=np.float32)
        kernel[1, 1](x0, out, limit)
        _newton(x0, expected, limit)
        np.testing.assert_array_equal(out, expected)

    assert ".reg .b16" not in kernel.inspect_asm(sig)


def _last_above_half(a, out):
    found = None
    for i in range(a.size):
        if a[i] > np.float32(0.5):
            found = a[i]
    if found is not None:
        out[0] = found
    else:
        out[0] = np.float32(-1.0)


def test_optional_local_has_no_16_bit_registers_in_ptx():
    sig = (types.float32[::1], types.float32[::1])
    kernel = cuda.jit(sig)(_last_above_half)
    for a in (
        np.array([0.75, 0.25, 0.9, 0.1], dtype=np.float32),
        np.array([0.25, 0.1], dtype=np.float32),
    ):
        out = np.zeros(1, dtype=np.float32)
        expected = np.zeros(1, dtype=np.float32)
        kernel[1, 1](a, out)
        _last_above_half(a, expected)
        np.testing.assert_array_equal(out, expected)

    assert ".reg .b16" not in kernel.inspect_asm(sig)


def _last_above_half_f16(a, out):
    found = None
    for i in range(a.size):
        if a[i] > np.float16(0.5):
            found = a[i]
    out[0] = np.float16(-1.0) if found is None else found


def test_multiply_assigned_optional_float16_local():
    kernel = cuda.jit(_last_above_half_f16)
    for a in (
        np.array([0.75, 0.25, 0.875, 0.125], dtype=np.float16),
        np.array([0.25, 0.125], dtype=np.float16),
    ):
        out = np.zeros(1, dtype=np.float16)
        expected = np.zeros(1, dtype=np.float16)
        kernel[1, 1](a, out)
        _last_above_half_f16(a, expected)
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
