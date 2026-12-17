# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``<<`` and ``>>`` operators keep the operands' width, as NumPy does.

The operators used to be typed through a case table that forced the result to
the pointer width, so ``uint32 >> uint32`` became a 64-bit shift as soon as the
count was not a constant (see issue #488). The operators are now typed through
the same ufunc loop resolution as ``np.left_shift`` and ``np.right_shift``.
"""

import numpy as np
import pytest
from numba_cuda_mlir import cuda

DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]

# PTX has no 8-bit or 16-bit shifts: LLVM widens them, so only the 32-bit and
# 64-bit types can be told apart in the generated code. The LLVM IR keeps the
# width the shift was lowered with, which is what the cache of the bug depends
# on, so the width is asserted there.
LLVM_SHIFTS = {
    np.int32: "ashr i32",
    np.uint32: "lshr i32",
    np.int64: "ashr i64",
    np.uint64: "lshr i64",
}


def shift_kernel():
    """A kernel shifting an array element by a per-element, runtime count."""

    @cuda.jit
    def kernel(values, counts, output):
        i = cuda.grid(1)
        if i < output.size:
            output[i] = (values[i] >> counts[i]) + (values[i] << counts[i])

    return kernel


def operands(dtype):
    """Values of dtype and in-range counts, so the result is well defined."""
    info = np.iinfo(dtype)
    bits = info.bits
    values = np.array([1, 3, 5, info.max], dtype=dtype)
    counts = np.array([0, 1, bits // 2, bits - 1], dtype=dtype)
    return values, counts


@pytest.mark.parametrize("dtype", DTYPES)
def test_operator_shifts_match_numpy(dtype):
    values, counts = operands(dtype)
    output = np.zeros(values.size, dtype=dtype)
    shift_kernel()[1, values.size](values, counts, output)
    cuda.synchronize()
    expected = (values >> counts) + (values << counts)
    np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize("dtype", sorted(LLVM_SHIFTS, key=lambda t: t.__name__))
def test_operator_shift_width_matches_operands(dtype):
    """A shift of N-bit operands is a single N-bit shift instruction."""
    values, counts = operands(dtype)
    kernel = shift_kernel()
    kernel[1, values.size](values, counts, np.zeros(values.size, dtype=dtype))
    cuda.synchronize()
    llvm = next(iter(kernel.inspect_llvm().values()))
    assert LLVM_SHIFTS[dtype] in llvm
    if dtype in (np.int32, np.uint32):
        # The operands are 32 bits, so nothing should be shifted as 64 bits.
        assert "lshr i64" not in llvm
        assert "ashr i64" not in llvm


@pytest.mark.parametrize("dtype", DTYPES)
def test_operator_shift_by_constant(dtype):
    values, _ = operands(dtype)
    output = np.zeros(values.size, dtype=dtype)

    @cuda.jit
    def kernel(values, output):
        i = cuda.grid(1)
        if i < output.size:
            output[i] = values[i] >> 2

    kernel[1, values.size](values, output)
    cuda.synchronize()
    np.testing.assert_array_equal(output, values >> 2)


def shift_template(operator):
    """Instantiate a shift template without a typing context."""
    return operator.__new__(operator)


def test_shift_result_type_follows_numpy():
    """The operator result type is the type of the equivalent ufunc loop."""
    from numba_cuda_mlir import types
    from numba_cuda_mlir.numba_cuda.np import numpy_support
    from numba_cuda_mlir.numba_cuda.typing import builtins

    pairs = [
        (types.uint32, types.uint32),
        (types.int32, types.int32),
        (types.int32, types.uint32),
        (types.uint64, types.uint64),
        (types.uint8, types.uint8),
        (types.int16, types.uint16),
    ]
    for lhs, rhs in pairs:
        for operator, ufunc in (
            (builtins.BitwiseLeftShift, np.left_shift),
            (builtins.BitwiseRightShift, np.right_shift),
        ):
            sig = shift_template(operator).generic((lhs, rhs), {})
            loop = numpy_support.ufunc_find_matching_loop(ufunc, (lhs, rhs))
            assert loop.outputs[0] == sig.return_type, (lhs, rhs, sig)


def test_shift_without_integer_loop_widens_to_pointer_width():
    """Operands with no integer loop (uint64 with int64) keep the old rule."""
    from numba_cuda_mlir import types
    from numba_cuda_mlir.numba_cuda.np import numpy_support
    from numba_cuda_mlir.numba_cuda.typing import builtins

    # NumPy has no integer loop for this combination.
    loop = numpy_support.ufunc_find_matching_loop(np.right_shift, (types.uint64, types.int64))
    assert loop is None

    sig = shift_template(builtins.BitwiseRightShift).generic((types.uint64, types.int64), {})
    assert sig.return_type == types.uint64


def shift_kernel_by_count():
    """A kernel shifting one value by one runtime count."""

    @cuda.jit
    def kernel(value, count, output):
        output[0] = value >> count
        output[1] = value << count

    return kernel


@pytest.mark.parametrize("dtype", DTYPES)
def test_shift_by_at_least_the_width(dtype):
    """Counts at or beyond the width give 0, or -1 for a signed right shift.

    MLIR's shifts give poison there, so the lowering clamps the count and selects
    the result, as ``npy_lshift`` and ``npy_rshift`` do.
    """
    bits = np.iinfo(dtype).bits
    signed = np.issubdtype(dtype, np.signedinteger)
    value = np.array([-3 if signed else 3], dtype=dtype)[0]
    output = np.zeros(2, dtype=dtype)
    counts = [bits, bits + 1]
    if bits == 64:
        # A count that only fits above the low 32 bits: libNVVM folds a select
        # back into a shift by the low 32 bits of a 64-bit count, so the clamp
        # has to keep this one out of range.
        counts.append(2**32)
    for count in counts:
        shift_kernel_by_count()[1, 1](value, dtype(count), output)
        expected = (value >> dtype(count), value << dtype(count))
        assert tuple(output) == expected, (dtype, count, tuple(output), expected)
        assert output[0] == (-1 if (signed and value < 0) else 0)
        assert output[1] == 0
