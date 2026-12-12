# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith
from numba_cuda_mlir._mlir.extras import types as T
from numba_cuda_mlir.lowering_utilities import (
    convert,
    get_type_size_bytes,
    index_of,
    try_extract_constant,
)


def test_get_type_size_bytes_bf16_and_i1():
    with ir.Context():
        assert get_type_size_bytes(T.bf16()) == 2
        assert get_type_size_bytes(ir.IntegerType.get_signless(1)) == 1


def test_index_of_and_try_extract_constant_signedness():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            c_u8 = arith.constant(T.i8(), 255)
            u8_idx = index_of(c_u8, signed=False)
            assert isinstance(u8_idx.owner.opview, arith.IndexCastUIOp)
            assert try_extract_constant(u8_idx) == 255

            s8_idx = index_of(c_u8, signed=True)
            assert isinstance(s8_idx.owner.opview, arith.IndexCastOp)
            assert try_extract_constant(s8_idx) == -1

            c_i1 = arith.constant(ir.IntegerType.get_signless(1), 1)
            i1_idx = index_of(c_i1)
            assert isinstance(i1_idx.owner.opview, arith.IndexCastUIOp)
            assert try_extract_constant(i1_idx) == 1

            narrow_i8 = convert(index_of(256), T.i8(), signed=False)
            assert isinstance(narrow_i8.owner.opview, arith.IndexCastUIOp)
            assert try_extract_constant(narrow_i8) == 0
