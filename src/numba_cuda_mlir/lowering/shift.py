# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared lowering helper for the shift operations."""

from numba_cuda_mlir.mlir.dialect_exts import arith


def shift_fn(left, signed):
    """A shift as NumPy defines it (npy_lshift, npy_rshift).

    Shifting by the bit width or more, or by a negative count, gives 0, or -1 for a
    right shift of a negative value. MLIR's shifts give poison there, so shift by the
    count clamped to width - 1 and select 0 for the counts out of range.
    """

    def shift(a, n):
        def const(value):
            return arith.constant(result=a.type, value=value)

        width = a.type.width
        in_range = arith.cmpi(arith.CmpIPredicate.ult, n, const(width))
        # Clamp even though the select drops the result: for sm_100+, libNVVM 13.4 folds a
        # select of the unclamped shift into a PTX shift by the low 32 bits of a 64-bit
        # count, so 1 << 2**32 gave 1. A clamp written as a select on in_range gets folded
        # away the same way.
        count = arith.minui(n, const(width - 1))
        if signed and not left:
            # Shifting by width - 1 fills the value with its sign bit, giving 0 or -1
            return arith.shrsi(a, count)
        shifted = arith.shli(a, count) if left else arith.shrui(a, count)
        return arith.select(in_range, shifted, const(0))

    return shift
