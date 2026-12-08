# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Numba IR transformation passes for numba_cuda_mlir
from numba_cuda_mlir.numba_cuda.core.compiler_lock import global_compiler_lock
from numba_cuda_mlir.numba_cuda.core.untyped_passes import (
    FunctionPass,
    register_pass,
    TransformLiteralUnrollConstListToTuple,
    IterLoopCanonicalization,
    RewriteSemanticConstants,
    MixedContainerUnroller,
    GenericRewrites,
    InlineInlinables,
)
from numba_cuda_mlir.numba_cuda.core import untyped_passes as untyped_passes_module
from numba_cuda_mlir.numba_cuda.core.typed_passes import PartialTypeInference
from numba_cuda_mlir.numba_cuda.core import ir
from numba_cuda_mlir.numba_cuda.core.ir_utils import guard, resolve_func_from_module
from numba_cuda_mlir.numba_cuda.misc.special import literal_unroll
from numba_cuda_mlir._whole_function_planners import _planner_registry


@register_pass(mutates_CFG=True, analysis_only=False)
class NumbaCudaMlirLiteralUnroll(FunctionPass):
    """
    Implement the literal_unroll semantics.
    This is a numba_cuda_mlir-specific version that accepts both numba.misc.special.literal_unroll
    and numba.cuda.misc.special.literal_unroll.
    """

    _name = "numba_cuda_mlir_literal_unroll"

    def __init__(self):
        FunctionPass.__init__(self)

    def _is_literal_unroll(self, value):
        """Check if value is either version of literal_unroll."""
        if value is literal_unroll:
            return True
        return False

    def run_pass(self, state):
        # Determine whether to even attempt this pass... if there's no
        # `literal_unroll` as a global or as a freevar then just skip.
        found = False
        func_ir = state.func_ir
        for blk in func_ir.blocks.values():
            for asgn in blk.find_insts(ir.Assign):
                if isinstance(asgn.value, (ir.Global, ir.FreeVar)):
                    if self._is_literal_unroll(asgn.value.value):
                        found = True
                        break
            if found:
                break
        if not found:
            return False

        # run as subpipeline
        from numba_cuda_mlir.numba_cuda.core.compiler_machinery import PassManager

        pm = PassManager("literal_unroll_subpipeline")
        # get types where possible to help with list->tuple change
        pm.add_pass(PartialTypeInference, "performs partial type inference")
        # make const lists tuples
        pm.add_pass(TransformLiteralUnrollConstListToTuple, "switch const list for tuples")
        # recompute partial typemap following IR change
        pm.add_pass(PartialTypeInference, "performs partial type inference")
        # canonicalise loops - use our patched version
        pm.add_pass(
            NumbaCudaMlirIterLoopCanonicalization,
            "switch iter loops for range driven loops",
        )
        # rewrite consts
        pm.add_pass(RewriteSemanticConstants, "rewrite semantic constants")
        # do the unroll - we patched the module-level literal_unroll above,
        # so the standard MixedContainerUnroller will work
        pm.add_pass(MixedContainerUnroller, "performs mixed container unroll")
        # rewrite dynamic getitem to static getitem as it's possible some more
        # getitems will now be statically resolvable
        pm.add_pass(GenericRewrites, "Generic Rewrites")
        pm.add_pass(RewriteSemanticConstants, "rewrite semantic constants")
        pm.finalize()
        pm.run(state)
        return True


@register_pass(mutates_CFG=True, analysis_only=False)
class NumbaCudaMlirIterLoopCanonicalization(IterLoopCanonicalization):
    """
    numba_cuda_mlir-specific version of IterLoopCanonicalization that accepts both
    numba.misc.special.literal_unroll and numba.cuda.misc.special.literal_unroll.
    """

    _name = "numba_cuda_mlir_iter_loop_canonicalisation"

    _accepted_calls = (literal_unroll,)


@register_pass(mutates_CFG=True, analysis_only=False)
class NumbaCudaMlirInlineInlinables(InlineInlinables):
    """Respect frontend-inline eligibility and avoid expanding recursive call cycles."""

    _name = "numba_cuda_mlir_inline_inlinables"

    def _do_work(self, state, work_list, block, i, expr, inline_worker):
        try:
            to_inline = state.func_ir.get_definition(expr.func)
            callee = (
                guard(resolve_func_from_module, state.func_ir, to_inline)
                if getattr(to_inline, "op", None) == "getattr"
                else getattr(to_inline, "value", None)
            )
            if not getattr(callee, "_inline_before_typing", True):
                # Untyped inlining would erase the host callee's argument/return
                # conversions (e.g. int64 to an annotated int32 parameter).
                # Typed lowering must emit that boundary before MLIR inlining.
                return False
            if getattr(callee, "py_func", None) and callee.targetoptions.get("inline") != "never":
                if self._is_recursive(callee.py_func):
                    return False
        except Exception:
            pass
        return super()._do_work(state, work_list, block, i, expr, inline_worker)

    @staticmethod
    def _is_recursive(root):
        """Follow dispatcher references through globals, closures and module attributes."""
        import dis
        import types

        visited = set()
        todo = [root]
        while todo:
            function = todo.pop()
            if function in visited:
                continue
            visited.add(function)
            cells = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
            value = None
            for instruction in dis.get_instructions(function):
                name = instruction.argval
                if instruction.opname in ("LOAD_GLOBAL", "LOAD_DEREF"):
                    # Eager decoration can run before the recursive name is bound.
                    if function is root and name == root.__name__:
                        return True
                    if instruction.opname == "LOAD_GLOBAL":
                        value = function.__globals__.get(name)
                    else:
                        try:
                            value = cells[name].cell_contents
                        except (KeyError, ValueError):
                            value = None
                elif instruction.opname in ("LOAD_ATTR", "LOAD_METHOD") and isinstance(
                    value, types.ModuleType
                ):
                    value = vars(value).get(name)
                else:
                    value = None
                callee = getattr(value, "py_func", None)
                if callee is root:
                    return True
                if isinstance(callee, types.FunctionType) and callee not in visited:
                    todo.append(callee)
        return False


@register_pass(mutates_CFG=True, analysis_only=False)
class PostInlineWholeFunctionPlanners(FunctionPass):
    """Run extension planners after device-function inlining."""

    _name = "post_inline_whole_function_planners"

    def __init__(self):
        FunctionPass.__init__(self)

    def run_pass(self, state):
        return _planner_registry.apply(state)
