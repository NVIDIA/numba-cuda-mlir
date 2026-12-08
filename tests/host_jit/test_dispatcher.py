# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import weakref

import numpy as np
import pytest

from numba_cuda_mlir import types
from numba_cuda_mlir.experimental.host import host_jit
from numba_cuda_mlir.numba_cuda.core.errors import TypingError


def test_signature_annotation_precedence():
    def identity(value: types.int32):
        return value

    with pytest.raises(TypeError):
        host_jit(types.int64(types.int64))(identity)
    with pytest.raises(TypeError):
        host_jit([types.int32(types.int32), types.int64(types.int64)])(identity)

    compiled = host_jit(types.int32(types.int32))(identity)
    assert compiled(np.int32(41)) == 41


@pytest.mark.parametrize("value", [np.arange(3), (1, 2), [1, 2], 1 + 2j, "text"])
@pytest.mark.parametrize("annotated", [False, True])
def test_reject_non_scalar_arguments(value, annotated):
    @host_jit
    def inferred(value):
        return value

    @host_jit
    def annotated_identity(value: types.int64):
        return value

    identity = annotated_identity if annotated else inferred

    with pytest.raises((TypeError, ValueError)):
        identity(value)
    assert identity(41) == 41
    with pytest.raises((TypeError, ValueError)):
        identity(value)
    assert identity(42) == 42


def test_reject_non_scalar_return():
    @host_jit
    def pair(value):
        return value, value

    with pytest.raises(TypingError):
        pair(1)


def test_argument_count_and_keywords():
    @host_jit
    def add(a, b):
        return a + b

    with pytest.raises(TypeError):
        add(1)
    with pytest.raises(TypeError):
        add(a=1, b=2)
    assert add(1, 2) == 3


def test_entry_point_retains_engine_until_released():
    def compile_entry_point():
        @host_jit
        def quotient(a, b):
            return a // b

        assert quotient(7, 3) == 2
        result = quotient.overloads[(types.int64, types.int64)]
        return result.entry_point, weakref.ref(result.execution_engine)

    entry_point, engine_ref = compile_entry_point()
    gc.collect()
    assert engine_ref() is not None
    with pytest.raises(ZeroDivisionError):
        entry_point(7, 0)
    assert entry_point(7, 3) == 2
    del entry_point
    gc.collect()
    assert engine_ref() is None


@pytest.mark.parametrize("compile_name", ["compile_to_llvm_dialect", "compile"])
def test_direct_compile_boundaries(compile_name):
    from numba_cuda_mlir.experimental.host import compiler
    from numba_cuda_mlir.experimental.host.execution import ExecutionEngine

    def add_one(value):
        return value + 1

    dispatcher = host_jit(add_one)
    compile_function = getattr(compiler, compile_name)
    result = compile_function(add_one, None, (types.int64,), dispatcher.targetoptions)
    if compile_name == "compile_to_llvm_dialect":
        result, module = result
        engine = ExecutionEngine(
            module,
            result.signature,
            result.metadata["mlir_entry"].symbol,
            dispatcher.targetoptions,
        )
        assert engine.get_callable()(41) == 42
    else:
        assert result.entry_point(41) == 42

    def pair(value):
        return value, value

    with pytest.raises(TypingError):
        compile_function(pair, None, (types.int64,), dispatcher.targetoptions)


@pytest.mark.parametrize(
    "options", [{"opt_level": -1}, {"opt_level": 4}, {"dump": 1}, {"cache": True}]
)
def test_reject_unsupported_options(options):
    with pytest.raises((TypeError, ValueError)):
        host_jit(**options)


@pytest.mark.parametrize("opt_level", [0, 3])
def test_optimization_levels(opt_level):
    @host_jit(opt_level=opt_level)
    def compute(value):
        return value * 3 - 1

    assert compute(7) == 20


def test_reject_empty_signature_list():
    with pytest.raises(ValueError):
        host_jit([])


@pytest.mark.parametrize("argtypes", [(types.int32,), (types.int32,) * 3])
def test_reject_signature_arity_mismatch(argtypes):
    def add(left: types.int32, right: types.int32):
        return left + right

    with pytest.raises((TypeError, ValueError)):
        host_jit(types.int32(*argtypes))(add)


def test_signature_list():
    @host_jit([types.int32(types.int32), types.float64(types.float64)])
    def identity(value):
        return value

    assert identity(np.int32(41)) == 41
    assert identity(1.25) == 1.25
    with pytest.raises(TypeError):
        identity(41)


def test_reject_conflicting_signature_list_return_types():
    def identity(value):
        return value

    with pytest.raises(TypeError):
        host_jit([types.int32(types.int32), types.float64(types.int32)])(identity)


@pytest.mark.parametrize("infer_return_type", [False, True])
def test_compile_return_type_conflict_preserves_overload(infer_return_type):
    @host_jit
    def identity(value):
        return value

    signature = (types.int8,) if infer_return_type else types.int8(types.int8)
    identity.compile(signature)
    with pytest.raises(TypeError):
        identity.compile(types.int64(types.int8))

    identity.compile(types.int8(types.int8))
    assert identity(np.int8(-7)) == -7


def test_reject_unsupported_parameter_forms():
    def variadic(*args):
        return 1

    def keyword_only(*, value):
        return value

    for function in (variadic, keyword_only):
        with pytest.raises(TypeError):
            host_jit(function)


@pytest.mark.parametrize("annotated", [False, True])
def test_none_return(annotated):
    def no_result(value):
        if value:
            return

    if annotated:
        no_result.__annotations__ = {"value": types.int64, "return": None}
    compiled = host_jit(no_result)
    assert compiled(0) is None
    assert compiled(1) is None


@pytest.mark.parametrize(
    "typ,cases",
    [
        (types.int8, [(128, -128), (-129, 127)]),
        (types.uint8, [(-1, 255), (256, 0)]),
        (types.float32, [(16777217, 16777216.0), (7, 7.0), (1.25, 1.25)]),
    ],
)
def test_annotated_argument_coercion(typ, cases):
    @host_jit
    def identity(value: typ) -> typ:
        return value

    for value, expected in cases:
        assert identity(value) == expected


def test_integer_argument_rejection_and_recovery():
    @host_jit
    def identity(value: types.int8):
        return value

    # Reject before first compilation and after a specialization exists.
    with pytest.raises(TypeError):
        identity(1.5)
    assert identity(7) == 7
    with pytest.raises(TypeError):
        identity(1.0)
    assert identity(9) == 9

    # Direct entry points bypass dispatch, but retain the slot conversion policy.
    entry_point = identity.compile((types.int8,)).entry_point
    assert entry_point(128) == -128
    with pytest.raises(TypeError):
        entry_point(1.5)
    assert entry_point(7) == 7


def test_inferred_annotated_and_explicit_argument_specialization():
    @host_jit
    def inferred(value):
        return value

    @host_jit
    def annotated(value: types.int8):
        return value

    @host_jit(types.int8(types.int8))
    def explicit(value):
        return value

    assert inferred(128) == 128
    assert inferred(1.5) == 1.5
    assert annotated(7) == 7
    with pytest.raises(TypeError):
        explicit(128)
    assert explicit(np.int8(7)) == 7


def test_no_argument_return():
    @host_jit
    def answer():
        return 42

    assert answer() == 42
