# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from numba_cuda_mlir import types
from numba_cuda_mlir._mlir import ir as mlir_ir
from numba_cuda_mlir.experimental import host
from numba_cuda_mlir.lowering_utilities import context as mlir_context
from numba_cuda_mlir.numba_cuda.core import ir


@pytest.mark.parametrize("inline", ["sometimes", True])
def test_invalid_inline_policy(inline):
    with pytest.raises(ValueError):
        host.host_jit(inline=inline)(lambda x: x)


@pytest.mark.parametrize("recursive", [False, True])
def test_failed_inline_policy_preserves_independent_compilation(recursive):
    @host.host_jit
    def dependency(x):
        if recursive and x < 0:
            return helper(x + 1)
        return x + 1

    @host.host_jit
    def helper(x):
        if x == 0:
            return 1
        return dependency(x)

    should_fail = True

    def policy(expr, caller_ir, callee_ir):
        assert helper(-1) == (1 if recursive else 0)
        if should_fail:
            raise ValueError("inline policy failed")
        return False

    @host.host_jit(inline=policy)
    def leaf(x):
        return x

    @host.host_jit
    def fail(x):
        return leaf(x)

    with pytest.raises(ValueError, match="inline policy failed"):
        fail(1)

    assert helper(1) == 2
    helper.disable_compile()

    @host.host_jit
    def caller(x):
        return helper(x) + dependency(x)

    assert caller(1) == 4
    assert caller(-1) == (2 if recursive else 0)

    should_fail = False
    assert fail(1) == 1


def _inline_argument_calls(expr, caller_ir, callee_ir):
    return isinstance(caller_ir.get_definition(expr.args[0]), ir.Arg)


def _native_call_count(module_text, caller_symbol, callee_symbol):
    def operations(operation):
        yield operation
        for region in operation.regions:
            for block in region.blocks:
                for child in block.operations:
                    yield from operations(child.operation)

    with mlir_context.get_context():
        module = mlir_ir.Module.parse(module_text)
        caller = next(
            op
            for op in operations(module.operation)
            if op.name == "llvm.func"
            and mlir_ir.StringAttr(op.attributes["sym_name"]).value == caller_symbol
        )
        return sum(
            op.name == "llvm.call"
            and "callee" in op.attributes
            and mlir_ir.FlatSymbolRefAttr(op.attributes["callee"]).value == callee_symbol
            for op in operations(caller)
        )


@pytest.mark.parametrize(
    ("policy", "expected_calls"),
    [
        ("always", 0),
        ("never", 2),
        (lambda expr, caller_ir, callee_ir: True, 0),
        (lambda expr, caller_ir, callee_ir: False, 2),
        (_inline_argument_calls, 1),
    ],
    ids=["always", "never", "callable-true", "callable-false", "call-context"],
)
def test_native_inline_eligibility(policy, expected_calls):
    @host.host_jit(inline=policy)
    def callee(x):
        return x * 3 + 2

    @host.host_jit
    def root(x):
        return callee(x) + callee(x + 1)

    assert root(4) == 31
    assert root(-2) == -5
    llvm_dialect = root.inspect_llvm_dialect((types.int64,))
    symbol = callee.compile_for_call((types.int64,)).metadata["mlir_entry"].symbol
    caller_symbol = next(iter(root.overloads.values())).metadata["mlir_entry"].symbol
    # Inspect MLIR inlining before LLVM performs independent native optimizations.
    assert _native_call_count(llvm_dialect, caller_symbol, symbol) == expected_calls
