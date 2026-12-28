# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys

import numpy as np
from enum import IntEnum
from types import SimpleNamespace

import pytest
from gpu_utils import requires_nvvm_arch
from numba_cuda_mlir import cuda
from numba_cuda_mlir import types, compiler, mlir_optimization, testing
from numba_cuda_mlir.numba_cuda.types.ext_types import bfloat16
from numba_cuda_mlir.numba_cuda.np import numpy_support


def k_scalar_add(out, a, b):
    out[0] = a + b


def k_local_var(out, a, b):
    c = a + b
    out[0] = c


def k_reassigned_local(out, a, b):
    c = a + b
    c = c + 1
    out[0] = c


# fmt: off
def k_paren_rhs_local(out, a, b):
    c = (
        a +
        b
    )
    out[0] = c
# fmt: on


def k_loop_accumulator(out, n):
    total = 0
    for i in range(n):
        total = total + i
    out[0] = total


def k_bool_kernel(out, flag):
    if flag:
        out[0] = 1
    else:
        out[0] = 0


def k_array_2d(a):
    i = cuda.threadIdx.x
    a[0, i] = a[0, i] + 1.0


def k_shape_local(a, out):
    n = a.shape[0]
    i = cuda.grid(1)
    if i < n:
        out[i] = a[i] + n


def k_size_local(a, out):
    n = a.size
    i = cuda.grid(1)
    if i < n:
        out[i] = a[i] + n


def test_mlir_emission_kind_full():
    """debug=True must set emissionKind = Full (not LineTablesOnly)."""
    mlir = compiler.compile_mlir(
        k_scalar_add,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: emissionKind = Full
        CHECK-NOT: emissionKind = LineTablesOnly
        """,
        mlir,
    )


def test_mlir_emission_kind_debug_directives_only():
    """lineinfo=True must set emissionKind = DebugDirectivesOnly (not Full)."""
    sig = types.void(types.int32[:], types.int32, types.int32)
    mlir = compiler.compile_mlir(k_scalar_add, sig, lineinfo=True, opt=False)
    testing.filecheck(
        """
        CHECK: emissionKind = DebugDirectivesOnly
        CHECK-NOT: emissionKind = Full
        """,
        mlir,
    )


def test_mlir_no_debug_info_default():
    """Default compilation (no debug/lineinfo) must not emit DI attributes or dbg.value."""
    sig = types.void(types.int32[:], types.int32, types.int32)
    mlir = compiler.compile_mlir(k_scalar_add, sig, opt=False)
    testing.filecheck(
        """
        CHECK-NOT: emissionKind = Full
        CHECK-NOT: llvm.intr.dbg.value
        CHECK-NOT: di_local_variable
        """,
        mlir,
    )


def test_mlir_di_basic_type_int():
    """debug=True emits DIBasicType with int32 for int32 arguments."""
    mlir = compiler.compile_mlir(
        k_scalar_add,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: name = "int32"
        CHECK-SAME: sizeInBits = 32
        CHECK-SAME: encoding = DW_ATE_signed
        """,
        mlir,
    )


def test_mlir_di_basic_type_float():
    """debug=True emits DIBasicType with float64 for float64 arguments."""
    mlir = compiler.compile_mlir(
        k_scalar_add,
        types.void(types.float64[:], types.float64, types.float64),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: name = "float64"
        CHECK-SAME: sizeInBits = 64
        CHECK-SAME: encoding = DW_ATE_float
        """,
        mlir,
    )


def test_mlir_di_basic_type_bool():
    """debug=True emits DIBasicType with bool for boolean arguments."""
    mlir = compiler.compile_mlir(
        k_bool_kernel,
        types.void(types.int32[:], types.boolean),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: name = "bool"
        CHECK-SAME: sizeInBits = 8
        CHECK-SAME: encoding = DW_ATE_boolean
        """,
        mlir,
    )


def test_mlir_di_local_variable_args():
    """Function arguments appear as DILocalVariable with arg = N."""
    mlir = compiler.compile_mlir(
        k_scalar_add,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: name = "a"
        CHECK-SAME: arg = 2
        CHECK: name = "b"
        CHECK-SAME: arg = 3
        """,
        mlir,
    )


def test_mlir_di_local_variable_locals():
    """Assigned local variables appear as DILocalVariable without arg."""
    mlir = compiler.compile_mlir(
        k_local_var,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: di_local_variable<{{.*}}name = "c"
        CHECK-NOT: arg =
        CHECK-SAME: type =
        """,
        mlir,
    )


def test_mlir_di_local_variable_line_paren_rhs():
    """A multi-line parenthesised value ending in a bare ``)`` keeps the assignment's line."""
    mlir = compiler.compile_mlir(
        k_paren_rhs_local,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    assign_line = k_paren_rhs_local.__code__.co_firstlineno + 1
    testing.filecheck(
        f"""
        CHECK: di_local_variable<{{{{.*}}}}name = "c"{{{{.*}}}}line = {assign_line},
        """,
        mlir,
    )


def test_mlir_non_boolean_scalar_avoids_dbg_value():
    """Only booleans may use dbg.value; every other scalar gets a stack slot.

    dbg.value lowers to a range-limited location, so a variable described that
    way is invisible before its defining instruction -- including at the kernel
    entry breakpoint.  Booleans keep dbg.value to dodge an NVVM crash; see
    ``test_mlir_dbg_value_bool_arg``.
    """
    mlir = compiler.compile_mlir(
        k_local_var,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK-NOT: llvm.intr.dbg.value
        """,
        mlir,
    )


def test_mlir_dbg_declare_ops():
    """Scalar (non-boolean) args use dbg.declare on a stack alloca."""
    mlir = compiler.compile_mlir(
        k_scalar_add,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: llvm.intr.dbg.declare
        """,
        mlir,
    )


def test_mlir_dbg_value_bool_arg():
    """Boolean args use dbg.value (not dbg.declare) due to NVVM workaround."""
    mlir = compiler.compile_mlir(
        k_bool_kernel,
        types.void(types.int32[:], types.boolean),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[FLAG_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "flag"
        CHECK: llvm.intr.dbg.value #[[FLAG_VAR]] = %{{.*}} : i1
        """,
        mlir,
    )


def test_mlir_scalar_arg_slot_is_volatile():
    """A scalar arg's debug slot takes a volatile store, like an aggregate's.

    A non-volatile slot can be promoted back into a register, which leaves the
    variable with a range-limited location that does not cover the kernel entry
    breakpoint, and the debugger then reports it as ``<optimized out>``.
    """
    mlir = compiler.compile_mlir(
        k_scalar_add,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: %[[SLOT:[0-9]+]] = llvm.alloca %{{.*}} x i32
        CHECK: llvm.store volatile %arg1, %[[SLOT]]
        CHECK: llvm.intr.dbg.declare #[[VAR:di_local_variable[0-9]*]] = %[[SLOT]]
        """,
        mlir,
    )


def test_mlir_scalar_local_is_declared_not_valued():
    """The local ``c`` is described by dbg.declare on a slot, not by dbg.value.

    ``dbg.value`` describes a value at a point, so NVVM lowers it to a
    range-limited ``.debug_loc`` entry that does not cover the kernel entry
    breakpoint.  ``dbg.declare`` on a slot gives one frame offset valid for the
    whole scope.  Tied to the variable's own name so the check cannot be
    satisfied by the array argument's slot.
    """
    mlir = compiler.compile_mlir(
        k_local_var,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[C_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "c"
        CHECK: llvm.intr.dbg.declare #[[C_VAR]] = %{{[0-9]+}}
        """,
        mlir,
    )


def test_mlir_reassigned_scalar_keeps_one_slot():
    """Reassigning a local stores into its declared slot, not a second one.

    Numba's SSA renaming gives ``c`` and ``c.1``, which both resolve to the one
    DILocalVariable named ``c``.  dbg.declare carries no PC range, so a second
    declare for the same variable at a different address is not an update -- a
    consumer keeps one location and the debugger then reports whichever slot it
    kept, which is stale after the reassignment.
    """
    mlir = compiler.compile_mlir(
        k_reassigned_local,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[C_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "c"
        CHECK: llvm.intr.dbg.declare #[[C_VAR]] = %[[SLOT:[0-9]+]]
        CHECK: llvm.store volatile %{{[0-9]+}}, %[[SLOT]]
        CHECK-NOT: llvm.intr.dbg.declare #[[C_VAR]]
        """,
        mlir,
    )


def test_mlir_loop_accumulator_keeps_one_slot():
    """An accumulator assigned once per iteration still gets a single declare.

    The loop body is the common case for repeated assignment: ``total`` has
    four SSA versions here, and one declare each would leave the debugger
    reading the pre-loop value for the whole kernel.
    """
    mlir = compiler.compile_mlir(
        k_loop_accumulator,
        types.void(types.int64[:], types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[T_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "total"
        CHECK: llvm.intr.dbg.declare #[[T_VAR]] = %[[SLOT:[0-9]+]]
        CHECK: llvm.store volatile %{{[0-9a-z_]+}}, %[[SLOT]]
        CHECK-NOT: llvm.intr.dbg.declare #[[T_VAR]]
        """,
        mlir,
    )


def test_mlir_grid_group_type():
    """Emits GridGroup as an opaque 64-bit unsigned DI basic type."""

    def k_grid_group_sync(out):
        grid = cuda.cg.this_grid()
        out[0] = grid.sync()

    mlir = compiler.compile_mlir(
        k_grid_group_sync,
        types.void(types.int32[:]),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: di_basic_type<tag = DW_TAG_base_type, name = "GridGroup"
        CHECK-SAME: sizeInBits = 64
        CHECK-SAME: encoding = DW_ATE_unsigned
        """,
        mlir,
    )


def test_mlir_cpointer_type():
    """Emits pointer DI with int32 pointee for CPointer(int32)."""

    def k_cpointer(p):
        i = cuda.threadIdx.x
        p[i] = i

    mlir = compiler.compile_mlir(
        k_cpointer,
        types.void(types.CPointer(types.int32)),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: di_basic_type<tag = DW_TAG_base_type, name = "int32"
        CHECK-SAME: sizeInBits = 32
        CHECK-SAME: encoding = DW_ATE_signed
        CHECK: di_derived_type<tag = DW_TAG_pointer_type
        CHECK-SAME: baseType = #di_basic_type
        CHECK-SAME: sizeInBits = 64
        """,
        mlir,
    )


def test_mlir_enummember_type():
    """debug=True emits stable scalar DI for EnumMember locals."""

    class Color(IntEnum):
        RED = 0
        GREEN = 1
        BLUE = 2

    def k_enum(out):
        i = cuda.threadIdx.x
        c = Color.GREEN
        out[i] = c.value

    mlir = compiler.compile_mlir(
        k_enum,
        types.void(types.int32[::1]),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: di_basic_type<tag = DW_TAG_base_type, name = "IntEnum<int64>(Color)"
        CHECK-SAME: sizeInBits = 64
        CHECK-SAME: encoding = DW_ATE_signed
        """,
        mlir,
    )


@pytest.mark.parametrize(
    "arg_type, expected_name",
    [
        (types.NPDatetime("ms")[::1], "datetime64[ms]"),
        (types.NPTimedelta("ms")[::1], "timedelta64[ms]"),
    ],
)
def test_mlir_named_scalar_type(arg_type, expected_name):
    """Emits signed 64-bit DI basic type for datetime64/timedelta64 units."""

    def k_named_scalar(arg):
        i = cuda.threadIdx.x
        x = arg[i]  # noqa: F841

    mlir = compiler.compile_mlir(
        k_named_scalar,
        types.void(arg_type),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        f"""
        CHECK: di_basic_type<tag = DW_TAG_base_type, name = "{expected_name}"
        CHECK-SAME: sizeInBits = 64
        CHECK-SAME: encoding = DW_ATE_signed
        """,
        mlir,
    )


def test_mlir_bfloat16_type():
    """Emits __nv_bfloat16 as a 16-bit float DI type."""

    def k_bfloat16(a, b, out):
        i = cuda.threadIdx.x
        c = a[i] + b[i]
        out[i] = c

    mlir = compiler.compile_mlir(
        k_bfloat16,
        types.void(bfloat16[::1], bfloat16[::1], bfloat16[::1]),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: di_basic_type<tag = DW_TAG_base_type, name = "__nv_bfloat16"
        CHECK-SAME: sizeInBits = 16
        CHECK-SAME: encoding = DW_ATE_float
        """,
        mlir,
    )


def d_complex_add(a, b):
    # A device function that returns a value.
    c = a + b
    return c


def test_mlir_fusedloc_tags_complex():
    """Complex vars are tagged for deferred dbg.declare emission."""
    mlir = compiler.compile_mlir(
        d_complex_add,
        (types.complex64, types.complex64),
        debug=True,
        opt=False,
        device=True,
    )
    testing.filecheck(
        """
        CHECK: loc("dbg_var:a")
        CHECK: loc("dbg_var:b")
        CHECK: loc("dbg_var:c")
        """,
        mlir,
    )


def test_mlir_deferred_dbg_declare_complex():
    """Deferred pass emits dbg.declare and complex DI type."""
    optimized_mlir = compiler.compile_mlir(
        d_complex_add,
        (types.complex128, types.complex128),
        optimized=True,
        debug=True,
        opt=False,
        device=True,
    )
    testing.filecheck(
        """
        CHECK: loc(
        CHECK-NOT: loc("dbg_var:
        CHECK: di_derived_type<tag = DW_TAG_member, name = "real"{{.*}}sizeInBits = 64
        CHECK: di_derived_type<tag = DW_TAG_member, name = "imag"{{.*}}sizeInBits = 64, offsetInBits = 64
        CHECK: di_composite_type<tag = DW_TAG_structure_type, name = "complex128", sizeInBits = 128
        CHECK: di_local_variable<{{.*}}name = "a"{{.*}}type = #di_composite_type
        CHECK: di_local_variable<{{.*}}name = "b"{{.*}}type = #di_composite_type
        CHECK: di_local_variable<{{.*}}name = "c"{{.*}}type = #di_composite_type
        CHECK-COUNT-3: llvm.intr.dbg.declare
        """,
        optimized_mlir,
    )


def test_mlir_mixed_complex_scalar():
    """Regular and deferred emission paths must share same di_subprogram scope."""

    def k_mixed(out, scale, z1, z2, flag):
        result = z1 + z2
        scaled_real = scale * result.real
        if flag:
            out[0] = scaled_real

    optimized_mlir = compiler.compile_mlir(
        k_mixed,
        (
            types.float32[:],
            types.int32,
            types.complex64,
            types.complex64,
            types.boolean,
        ),
        optimized=True,
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK-COUNT-1: = #llvm.di_subprogram<
        CHECK-DAG: name = "scale"
        CHECK-DAG: name = "z1"
        CHECK-DAG: name = "z2"
        CHECK-DAG: name = "flag"
        CHECK-DAG: name = "result"
        """,
        optimized_mlir,
    )


def test_mlir_unituple_type():
    """UniTuple local uses dbg.declare and llvm.di_composite_type with DW_TAG_array_type."""

    def k_tuple_uniform(out, a, b, c):
        i = cuda.threadIdx.x
        t = (a, b, c)
        out[i] = t[0] + t[1] + t[2]

    mlir = compiler.compile_mlir(
        k_tuple_uniform,
        types.void(types.int64[::1], types.int64, types.int64, types.int64),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[TUPLE_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, name = "UniTuple(int64 x 3) ([3 x i64])"
        CHECK-SAME: elements = #llvm.di_subrange<count = 3 : i64>
        CHECK: #[[TUPLE_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "t"
        CHECK-SAME: type = #[[TUPLE_TYPE]]
        CHECK: llvm.intr.dbg.declare #[[TUPLE_VAR]] = %{{[0-9]+}} : !llvm.ptr
        """,
        mlir,
    )


def test_mlir_basetuple_type():
    """Base tuple local uses dbg.declare and llvm.di_composite_type with DW_TAG_structure_type."""

    def k_tuple_hetero(out, a, b):
        i = cuda.threadIdx.x
        t = (a, b)
        out[i] = t[0] + int(t[1])

    mlir = compiler.compile_mlir(
        k_tuple_hetero,
        types.void(types.int64[::1], types.int64, types.float64),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[TUPLE_MEMBER0:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "f0"
        CHECK-SAME: sizeInBits = 64
        CHECK: #[[TUPLE_MEMBER1:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "f1"
        CHECK-SAME: sizeInBits = 64
        CHECK-SAME: offsetInBits = 64
        CHECK: #[[TUPLE_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_structure_type, name = "Tuple(int64, float64) ({i64, double})"
        CHECK-SAME: elements = #[[TUPLE_MEMBER0]], #[[TUPLE_MEMBER1]]
        CHECK: #[[TUPLE_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "t"
        CHECK-SAME: type = #[[TUPLE_TYPE]]
        CHECK: llvm.intr.dbg.declare #[[TUPLE_VAR]] = %{{[0-9]+}} : !llvm.ptr
        """,
        mlir,
    )


def test_mlir_basetuple_type_with_alignment_padding():
    """Base tuple size and member offsets include LLVM struct alignment padding."""

    def k_tuple_padded(out, a, b, c):
        i = cuda.threadIdx.x
        t = (a, b, c)
        out[i] = t[0] + int(t[1]) + int(t[2])

    mlir = compiler.compile_mlir(
        k_tuple_padded,
        types.void(types.int64[::1], types.int32, types.float64, types.boolean),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[TUPLE_MEMBER0:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "f0"
        CHECK-SAME: sizeInBits = 32
        CHECK: #[[TUPLE_MEMBER1:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "f1"
        CHECK-SAME: sizeInBits = 64
        CHECK-SAME: offsetInBits = 64
        CHECK: #[[TUPLE_MEMBER2:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "f2"
        CHECK-SAME: sizeInBits = 8
        CHECK-SAME: offsetInBits = 128
        CHECK: #[[TUPLE_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_structure_type, name = "Tuple(int32, float64, bool) ({i32, double, i8})"
        CHECK-SAME: sizeInBits = 192
        CHECK-SAME: elements = #[[TUPLE_MEMBER0]], #[[TUPLE_MEMBER1]], #[[TUPLE_MEMBER2]]
        CHECK: #[[TUPLE_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "t"
        CHECK-SAME: type = #[[TUPLE_TYPE]]
        CHECK: llvm.intr.dbg.declare #[[TUPLE_VAR]] = %{{[0-9]+}} : !llvm.ptr
        """,
        mlir,
    )


def test_mlir_record_type():
    """Record local uses dbg.declare and llvm.di_composite_type with DW_TAG_structure_type."""

    record_dtype = np.dtype([("a", np.int32), ("b", np.float64)], align=True)
    record_type = numpy_support.from_dtype(record_dtype)

    def k_record_local(records, out):
        i = cuda.threadIdx.x
        r = records[i]
        out[i] = r.a + int(r.b)

    mlir = compiler.compile_mlir(
        k_record_local,
        types.void(types.Array(record_type, 1, "C"), types.int64[::1]),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[RECORD_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_structure_type, name = "Record(a[type=int32;offset=0],b[type=float64;offset=8];16;True)"
        CHECK: #[[RECORD_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "r"
        CHECK-SAME: type = #[[RECORD_TYPE]]
        CHECK: llvm.intr.dbg.declare #[[RECORD_VAR]] = %{{[0-9]+}} : !llvm.ptr
        """,
        mlir,
    )


def test_mlir_array_1d_kernel_arg_type():
    """Array kernel args emit dbg.declare with descriptor struct DI."""

    def k_array_1d(a):
        i = cuda.threadIdx.x
        a[i] = a[i] + 1.0

    mlir = compiler.compile_mlir(
        k_array_1d,
        types.void(types.float32[::1]),
        optimized=True,
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[TUPLE_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, name = "UniTuple(int64 x 1) ([1 x i64])"
        CHECK-SAME: sizeInBits = 64
        CHECK: #[[ITEMSIZE:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "itemsize"
        CHECK-SAME: offsetInBits = 192
        CHECK: #[[DATA:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "data"
        CHECK-SAME: offsetInBits = 256
        CHECK: #[[SHAPE:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "shape"
        CHECK-SAME: baseType = #[[TUPLE_TYPE]]
        CHECK-SAME: offsetInBits = 320
        CHECK: #[[STRIDES:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "strides"
        CHECK-SAME: baseType = #[[TUPLE_TYPE]]
        CHECK-SAME: offsetInBits = 384
        CHECK: #[[ARRAY_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_structure_type, name = "array(float32, 1d, C) ({i8*, i8*, i64, i64, float*, [1 x i64], [1 x i64]})"
        CHECK-SAME: sizeInBits = 448
        CHECK-SAME: elements = {{.*}}#[[ITEMSIZE]], #[[DATA]], #[[SHAPE]], #[[STRIDES]]
        CHECK: #[[ARRAY_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "a"
        CHECK-SAME: type = #[[ARRAY_TYPE]]
        CHECK: llvm.intr.dbg.declare #[[ARRAY_VAR]] = %{{[0-9]+}} : !llvm.ptr
        """,
        mlir,
    )


def test_mlir_array_2d_c_order_kernel_arg_type():
    """C-order 2d array kernel args size shape/strides by ndim."""

    mlir = compiler.compile_mlir(
        k_array_2d,
        types.void(types.float32[:, ::1]),
        optimized=True,
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[TUPLE_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, name = "UniTuple(int64 x 2) ([2 x i64])"
        CHECK-SAME: sizeInBits = 128
        CHECK: #[[SHAPE:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "shape"
        CHECK-SAME: baseType = #[[TUPLE_TYPE]]
        CHECK-SAME: sizeInBits = 128
        CHECK-SAME: offsetInBits = 320
        CHECK: #[[STRIDES:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "strides"
        CHECK-SAME: baseType = #[[TUPLE_TYPE]]
        CHECK-SAME: sizeInBits = 128
        CHECK-SAME: offsetInBits = 448
        CHECK: #[[ARRAY_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_structure_type, name = "array(float32, 2d, C) ({i8*, i8*, i64, i64, float*, [2 x i64], [2 x i64]})"
        CHECK-SAME: sizeInBits = 576
        CHECK: #[[ARRAY_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "a"
        CHECK-SAME: type = #[[ARRAY_TYPE]]
        CHECK: %[[ITEMSIZE:[0-9]+]] = llvm.mlir.constant(4 : i64) : i64
        CHECK: %[[STRIDE0_BYTES:[0-9]+]] = llvm.mul %arg5, %[[ITEMSIZE]] : i64
        CHECK: %[[STRIDES0:[0-9]+]] = llvm.insertvalue %[[STRIDE0_BYTES]], %{{[0-9]+}}[0] : !llvm.array<2 x i64>
        CHECK: %[[STRIDE1_BYTES:[0-9]+]] = llvm.mul %arg6, %[[ITEMSIZE]] : i64
        CHECK: %[[STRIDES:[0-9]+]] = llvm.insertvalue %[[STRIDE1_BYTES]], %[[STRIDES0]][1] : !llvm.array<2 x i64>
        CHECK: %[[DESC:[0-9]+]] = llvm.insertvalue %[[STRIDES]], %{{[0-9]+}}[6] : !llvm.struct<(ptr, ptr, i64, i64, ptr, array<2 x i64>, array<2 x i64>)>
        CHECK: llvm.intr.dbg.declare #[[ARRAY_VAR]] = %{{[0-9]+}} : !llvm.ptr
        """,
        mlir,
    )


def test_mlir_array_2d_f_order_kernel_arg_type():
    """F-order 2d array kernel args size shape/strides by ndim."""

    mlir = compiler.compile_mlir(
        k_array_2d,
        types.void(types.float32[::1, :]),
        optimized=True,
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[TUPLE_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, name = "UniTuple(int64 x 2) ([2 x i64])"
        CHECK-SAME: sizeInBits = 128
        CHECK: #[[SHAPE:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "shape"
        CHECK-SAME: baseType = #[[TUPLE_TYPE]]
        CHECK-SAME: sizeInBits = 128
        CHECK-SAME: offsetInBits = 320
        CHECK: #[[STRIDES:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "strides"
        CHECK-SAME: baseType = #[[TUPLE_TYPE]]
        CHECK-SAME: sizeInBits = 128
        CHECK-SAME: offsetInBits = 448
        CHECK: #[[ARRAY_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_structure_type, name = "array(float32, 2d, F) ({i8*, i8*, i64, i64, float*, [2 x i64], [2 x i64]})"
        CHECK-SAME: sizeInBits = 576
        CHECK: #[[ARRAY_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "a"
        CHECK-SAME: type = #[[ARRAY_TYPE]]
        CHECK: %[[ITEMSIZE:[0-9]+]] = llvm.mlir.constant(4 : i64) : i64
        CHECK: %[[STRIDE0_BYTES:[0-9]+]] = llvm.mul %arg5, %[[ITEMSIZE]] : i64
        CHECK: %[[STRIDES0:[0-9]+]] = llvm.insertvalue %[[STRIDE0_BYTES]], %{{[0-9]+}}[0] : !llvm.array<2 x i64>
        CHECK: %[[STRIDE1_BYTES:[0-9]+]] = llvm.mul %arg6, %[[ITEMSIZE]] : i64
        CHECK: %[[STRIDES:[0-9]+]] = llvm.insertvalue %[[STRIDE1_BYTES]], %[[STRIDES0]][1] : !llvm.array<2 x i64>
        CHECK: %[[DESC:[0-9]+]] = llvm.insertvalue %[[STRIDES]], %{{[0-9]+}}[6] : !llvm.struct<(ptr, ptr, i64, i64, ptr, array<2 x i64>, array<2 x i64>)>
        CHECK: llvm.intr.dbg.declare #[[ARRAY_VAR]] = %{{[0-9]+}} : !llvm.ptr
        """,
        mlir,
    )


def test_mlir_local_array_type():
    """cuda.local.array locals use descriptor struct DI over a debug descriptor slot."""

    def k_local_array(out):
        tmp = cuda.local.array((4,), types.float32)
        i = cuda.threadIdx.x
        tmp[0] = out[i]
        out[i] = tmp[0]

    mlir = compiler.compile_mlir(
        k_local_array,
        types.void(types.float32[::1]),
        optimized=True,
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[TUPLE_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, name = "UniTuple(int64 x 1) ([1 x i64])"
        CHECK-SAME: sizeInBits = 64
        CHECK: #[[ITEMSIZE:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "itemsize"
        CHECK-SAME: offsetInBits = 192
        CHECK: #[[DATA:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "data"
        CHECK-SAME: offsetInBits = 256
        CHECK: #[[SHAPE:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "shape"
        CHECK-SAME: baseType = #[[TUPLE_TYPE]]
        CHECK-SAME: offsetInBits = 320
        CHECK: #[[STRIDES:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "strides"
        CHECK-SAME: baseType = #[[TUPLE_TYPE]]
        CHECK-SAME: offsetInBits = 384
        CHECK: #[[ARRAY_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_structure_type, name = "array(float32, 1d, C) ({i8*, i8*, i64, i64, float*, [1 x i64], [1 x i64]})"
        CHECK-SAME: sizeInBits = 448
        CHECK: #[[LOCAL_VAR:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "tmp"
        CHECK-SAME: type = #[[ARRAY_TYPE]]
        CHECK: llvm.intr.dbg.declare #[[LOCAL_VAR]] = %{{[0-9]+}} : !llvm.ptr
        """,
        mlir,
    )


def test_mlir_poly_scalar_var():
    """Polymorphic scalar locals use discriminated-union DI and dbg.declare."""

    def k_poly_scalar_var(out, flag1, flag2):
        x = 1
        if flag1:
            x = 2.5
        elif flag2:
            x = np.uint32(3)
        else:
            x = True
        out[0] = x

    mlir = compiler.compile_mlir(
        k_poly_scalar_var,
        types.void(types.float64[:], types.boolean, types.boolean),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK-DAG: #[[DISCRIM:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "discriminator-bool.float64.int64.uint32"{{.*}}flags = Artificial
        CHECK-DAG: #[[BOOL_MEMBER:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "_bool"{{.*}}sizeInBits = 8{{.*}}extraData = 0 : i8
        CHECK-DAG: #[[FLOAT_MEMBER:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "_float64"{{.*}}sizeInBits = 64{{.*}}extraData = 1 : i8
        CHECK-DAG: #[[INT_MEMBER:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "_int64"{{.*}}sizeInBits = 64{{.*}}extraData = 2 : i8
        CHECK-DAG: #[[UINT_MEMBER:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "_uint32"{{.*}}sizeInBits = 32{{.*}}extraData = 3 : i8
        CHECK-DAG: #[[VARIANT_PART:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_variant_part, name = "variant_part"{{.*}}discriminator = #[[DISCRIM]]{{.*}}elements = #[[BOOL_MEMBER]], #[[FLOAT_MEMBER]], #[[INT_MEMBER]], #[[UINT_MEMBER]]
        CHECK-DAG: #[[WRAPPER_TYPE:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_structure_type, name = "variant_wrapper_struct"{{.*}}elements = #[[VARIANT_PART]]
        CHECK: di_local_variable<{{.*}}name = "x"
        CHECK-SAME: type = #[[WRAPPER_TYPE]]
        CHECK: %[[POLY_SLOT:[0-9]+]] = llvm.alloca
        CHECK-SAME: !llvm.array<2 x i64>
        CHECK: llvm.intr.dbg.declare {{.*}} = %[[POLY_SLOT]] : !llvm.ptr
        """,
        mlir,
    )


def test_mlir_poly_scalar_var_runtime_debug():
    """Polymorphic scalar locals preserve runtime values under debug=True."""

    def k_poly_scalar_var_runtime(out, use_float, use_uint, use_bool):
        x = 1
        if use_float:
            x = 2.5
        elif use_uint:
            x = np.uint32(3)
        elif use_bool:
            x = True
        else:
            x = x + 10
        out[0] = x

    kernel = cuda.jit(
        types.void(types.float64[:], types.boolean, types.boolean, types.boolean),
        debug=True,
        opt=False,
    )(k_poly_scalar_var_runtime)

    for flags, expected in [
        ((False, False, False), 11.0),
        ((True, False, False), 2.5),
        ((False, True, False), 3.0),
        ((False, False, True), 1.0),
    ]:
        out = cuda.device_array(1, dtype=np.float64)
        kernel[1, 1](out, *flags)
        assert out.copy_to_host()[0] == expected


def test_mlir_di_bitwise_result_int32():
    """Bitwise AND/OR/XOR on int32 operands must appear as int32 in DWARF."""

    def k(out, a, b):
        result_and = a & b
        result_or = a | b
        result_xor = a ^ b
        out[0] = result_and
        out[1] = result_or
        out[2] = result_xor

    mlir = compiler.compile_mlir(
        k,
        types.void(types.int32[:], types.int32, types.int32),
        debug=True,
        opt=False,
    )
    testing.filecheck(
        """
        CHECK: #[[INT32:di_basic_type[0-9]*]] = #llvm.di_basic_type<{{.*}}name = "int32"{{.*}}sizeInBits = 32{{.*}}DW_ATE_signed
        CHECK: di_local_variable<{{.*}}name = "result_and"{{.*}}type = #[[INT32]]
        CHECK: di_local_variable<{{.*}}name = "result_or"{{.*}}type = #[[INT32]]
        CHECK: di_local_variable<{{.*}}name = "result_xor"{{.*}}type = #[[INT32]]
        """,
        mlir,
    )


@pytest.mark.skipif(not cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize(
    "int_arg, expected_name, size_bits, encoding",
    [
        (np.int8, "int8", 8, "DW_ATE_signed"),
        (np.int16, "int16", 16, "DW_ATE_signed"),
        (np.int32, "int32", 32, "DW_ATE_signed"),
        (np.int64, "int64", 64, "DW_ATE_signed"),
        (np.uint8, "uint8", 8, "DW_ATE_unsigned"),
        (np.uint16, "uint16", 16, "DW_ATE_unsigned"),
        (np.uint32, "uint32", 32, "DW_ATE_unsigned"),
        (np.uint64, "uint64", 64, "DW_ATE_unsigned"),
    ],
)
def test_mlir_scalar_int_arg_type(int_arg, expected_name, size_bits, encoding):
    """A numpy integer scalar arg keeps its width on the lazy JIT path."""

    @cuda.jit(debug=True, opt=False)
    def k(out, x):
        out[0] = x

    out = np.zeros(1, dtype=np.int64)
    # Signature-less launch: the scalar's type is inferred from the value.
    k[1, 1](out, int_arg(42))

    (sig,) = k.overloads
    mlir = k.inspect_mlir(sig)
    testing.filecheck(
        f"""
        CHECK: di_basic_type<tag = DW_TAG_base_type, name = "{expected_name}"
        CHECK-SAME: sizeInBits = {size_bits}
        CHECK-SAME: encoding = {encoding}
        """,
        mlir,
    )


@pytest.mark.parametrize("fn", [k_shape_local, k_size_local], ids=["shape", "size"])
def test_llvm_ir_index_local_is_i64(fn):
    """A local holding an array extent is described by an i64, not an index.

    memref.dim yields index type, needs to cast to the DI variable's own integer width.
    The cast is checked through the variable's stack slot, which is what carries
    its debug location.
    """
    kernel = cuda.jit(debug=True, opt=False)(fn)
    sig = (types.float32[:], types.float32[:])
    kernel.compile(types.void(*sig))
    llvm_ir = kernel.inspect_llvm(sig)

    testing.filecheck(
        """
        CHECK: %[[SLOT:[0-9]+]] = alloca i64
        CHECK: store volatile i64 %{{[0-9]+}}, {{.*}}%[[SLOT]],
        CHECK: dbg{{[._]}}declare({{(metadata )?}}{{.*}}%[[SLOT]], {{(metadata )?}}![[N_VAR:[0-9]+]]
        CHECK: ![[N_VAR]] = !DILocalVariable(name: "n",
        """,
        llvm_ir,
    )


def test_llvm_ir_array_arg_is_parameter_of_descriptor_type():
    """An array arg is described by its full descriptor type in the LLVM IR."""

    @cuda.jit(debug=True, opt=False)
    def k(input_arr, output_arr):
        idx = cuda.grid(1)
        output_arr[idx] = input_arr[idx] * 2

    sig = (types.int32[:], types.int32[:])
    k.compile(types.void(*sig))
    llvm_ir = k.inspect_llvm(sig)

    testing.filecheck(
        """
        CHECK: ![[VAR:[0-9]+]] = !DILocalVariable(name: "input_arr", arg: 1,{{.*}}type: ![[TY:[0-9]+]])
        CHECK: ![[TY]] = {{(distinct )?}}!DICompositeType(tag: DW_TAG_structure_type,{{.*}}size: 448, {{.*}}elements: ![[ELEMS:[0-9]+]])
        CHECK: ![[ELEMS]] = !{
        CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "meminfo",{{.*}}size: 64)
        CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "nitems",{{.*}}offset: 128)
        CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "itemsize",{{.*}}offset: 192)
        CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "data",{{.*}}offset: 256)
        CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "shape",{{.*}}offset: 320)
        CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "strides",{{.*}}offset: 384)
        CHECK-DAG: !DIDerivedType(tag: DW_TAG_pointer_type,{{.*}}size: 64
        CHECK-DAG: !DICompositeType(tag: DW_TAG_array_type,{{.*}}elements: ![[DIMS:[0-9]+]])
        CHECK-DAG: !DISubrange(count: 1)
        CHECK-DAG: !DILocalVariable(name: "output_arr", arg: 2,{{.*}}type: ![[TY]])
        """,
        llvm_ir,
    )


# Variant parts need two C++ DIBuilder entry points the LLVM-C API does not
# cover, which the LLVM70 bridge resolves by Itanium-mangled name. Only the ELF
# build exports those (cext/mlir-llvm70/llvm7-exports-itanium.txt); MSVC mangles
# differently, so on Windows the lookup misses and the bridge takes its
# documented fallback of omitting the variant part. sm_120 is checked
# everywhere because it does not go through the LLVM70 bridge.
@pytest.mark.parametrize(
    "chip",
    [
        pytest.param(
            "sm_80",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="LLVM-C.dll exports no mangled C++ DIBuilder symbols, "
                "so variant parts degrade to the fallback there",
            ),
        ),
        pytest.param("sm_120", marks=requires_nvvm_arch("120")),
    ],
)
def test_llvm_ir_poly_scalar_var_variant_part(chip):
    """A polymorphic local keeps its whole variant part in the LLVM IR.

    sm_100+ reaches LLVM through the upstream MLIR translator, everything below
    goes through the LLVM70 one; both have to describe the variable the same way.
    """

    def k_poly_scalar_var(out, flag1, flag2):
        x = np.int64(1)
        if flag1:
            x = np.int32(2)
        elif flag2:
            x = np.float32(3.5)
        out[0] = x

    k = cuda.jit(debug=True, opt=False, chip=chip)(k_poly_scalar_var)
    sig = (types.float64[:], types.boolean, types.boolean)
    k.compile(types.void(*sig))
    llvm_ir = k.inspect_llvm(sig)

    testing.filecheck(
        """
        CHECK-DAG: ![[DISCRIM:[0-9]+]] = !DIDerivedType(tag: DW_TAG_member, name: "discriminator-float32.float64.int32.int64"{{.*}}size: 8{{.*}}flags: DIFlagArtificial)
        CHECK-DAG: !DICompositeType(tag: DW_TAG_variant_part, name: "variant_part"{{.*}}elements: ![[VARIANTS:[0-9]+]]{{.*}}discriminator: ![[DISCRIM]])
        CHECK-DAG: ![[VARIANTS]] = !{![[FLOAT32:[0-9]+]], ![[FLOAT64:[0-9]+]], ![[INT32:[0-9]+]], ![[INT64:[0-9]+]]}
        CHECK-DAG: ![[FLOAT32]] = !DIDerivedType(tag: DW_TAG_member, name: "_float32"{{.*}}size: 32{{.*}}extraData: i8 0)
        CHECK-DAG: ![[FLOAT64]] = !DIDerivedType(tag: DW_TAG_member, name: "_float64"{{.*}}size: 64{{.*}}extraData: i8 1)
        CHECK-DAG: ![[INT32]] = !DIDerivedType(tag: DW_TAG_member, name: "_int32"{{.*}}size: 32{{.*}}extraData: i8 2)
        CHECK-DAG: ![[INT64]] = !DIDerivedType(tag: DW_TAG_member, name: "_int64"{{.*}}size: 64{{.*}}extraData: i8 3)
        """,
        llvm_ir,
    )


def test_llvm_ir_subprogram_name():
    """The subprogram is named after the source, not the mangled symbol."""

    @cuda.jit(debug=True, opt=False)
    def k_foo(out, a):
        out[0] = a + 1

    sig = (types.int32[:], types.int32)
    k_foo.compile(types.void(*sig))
    llvm_ir = k_foo.inspect_llvm(sig)

    testing.filecheck(
        """
        CHECK: !DISubprogram(name: "k_foo",
        """,
        llvm_ir,
    )


# struct Node { int32 value; Node *next; }. MLIR attributes are immutable and
# uniqued, so #di_node cannot appear inside its own element list; the cycle goes
# through #di_self instead, a composite carrying nothing but the same
# recId = distinct[2]<> that #di_node carries. Following "next" leads
# #di_next -> #di_next_ptr -> #di_self, never back to #di_node itself, so the
# shared recursion id is all a translator has to reconnect them.
_RECURSIVE_TYPE_MODULE = """
#di_file = #llvm.di_file<"test.py" in ".">
#di_cu = #llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_C, file = #di_file, isOptimized = false, emissionKind = Full>
#di_i32 = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "int32", sizeInBits = 32, encoding = DW_ATE_signed>
#di_subroutine = #llvm.di_subroutine_type<types = #di_i32>
#di_subprogram = #llvm.di_subprogram<id = distinct[1]<>, compileUnit = #di_cu, scope = #di_file, name = "rec_kernel", file = #di_file, line = 5, subprogramFlags = "Definition", type = #di_subroutine>
#di_self = #llvm.di_composite_type<recId = distinct[2]<>, isRecSelf = true>
#di_next_ptr = #llvm.di_derived_type<tag = DW_TAG_pointer_type, baseType = #di_self, sizeInBits = 64>
#di_value = #llvm.di_derived_type<tag = DW_TAG_member, name = "value", baseType = #di_i32, sizeInBits = 32>
#di_next = #llvm.di_derived_type<tag = DW_TAG_member, name = "next", baseType = #di_next_ptr, sizeInBits = 64, offsetInBits = 64>
#di_node = #llvm.di_composite_type<recId = distinct[2]<>, tag = DW_TAG_structure_type, name = "Node", file = #di_file, line = 3, sizeInBits = 128, elements = #di_value, #di_next>
#di_var_node = #llvm.di_local_variable<scope = #di_subprogram, name = "node", file = #di_file, line = 5, type = #di_node>
#di_var_head = #llvm.di_local_variable<scope = #di_subprogram, name = "head", file = #di_file, line = 5, type = #di_next_ptr>
#loc_fn = loc(fused<#di_subprogram>["test.py":5:0])
#loc_stmt = loc(fused<#di_subprogram>["test.py":6:0])

module attributes {gpu.container_module} {
  gpu.module @kernels {
    llvm.func @rec_kernel(%out: !llvm.ptr<1>) attributes {gpu.kernel} {
      %one = llvm.mlir.constant(1 : i64) : i64
      %slot = llvm.alloca %one x !llvm.struct<(i32, ptr)> : (i64) -> !llvm.ptr loc(#loc_stmt)
      llvm.intr.dbg.declare #di_var_node = %slot : !llvm.ptr loc(#loc_stmt)
      %head = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr loc(#loc_stmt)
      llvm.intr.dbg.declare #di_var_head = %head : !llvm.ptr loc(#loc_stmt)
      %c = llvm.mlir.constant(42 : i32) : i32
      llvm.store %c, %out : i32, !llvm.ptr<1> loc(#loc_stmt)
      llvm.return loc(#loc_stmt)
    } loc(#loc_fn)
  }
}
"""


def test_recursive_type_refers_back_to_itself():
    """A type that reaches itself survives translation instead of going opaque.

    The "head" variable reaches the cycle without going through the composite,
    which is the case that regresses if self-references are only resolved while
    the composite is being translated.
    """
    options = {"debug": True, "opt": False}
    cres = SimpleNamespace(
        metadata={
            "mlir_module_optimized": _RECURSIVE_TYPE_MODULE,
            "targetoptions": options,
        }
    )
    llvm_ir = mlir_optimization.get_llvmir(cres, options)

    testing.filecheck(
        """
        CHECK: ![[NODE:[0-9]+]] = {{(distinct )?}}!DICompositeType(tag: DW_TAG_structure_type, name: "Node",{{.*}}size: 128, elements: ![[ELEMS:[0-9]+]])
        CHECK: ![[ELEMS]] = !{![[VALUE:[0-9]+]], ![[NEXT:[0-9]+]]}
        CHECK: ![[VALUE]] = !DIDerivedType(tag: DW_TAG_member, name: "value",{{.*}}size: 32)
        CHECK: ![[NEXT]] = !DIDerivedType(tag: DW_TAG_member, name: "next",{{.*}}baseType: ![[PTR:[0-9]+]], size: 64, offset: 64)
        CHECK: ![[PTR]] = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: ![[NODE]], size: 64
        CHECK: !DILocalVariable(name: "head",{{.*}}type: ![[PTR]])
        """,
        llvm_ir,
    )
