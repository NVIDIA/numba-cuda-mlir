# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import operator

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, cf, func, math
from numba_cuda_mlir.lowering_utilities import constant, get_or_insert_function
from numba_cuda_mlir.lowering_utilities.module_assembly import CalleeRef, FunctionRef
from numba_cuda_mlir import mlir_lowering
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.compiler import run_frontend
from numba_cuda_mlir.numba_cuda.core import ir as numba_ir
from numba_cuda_mlir.numba_cuda.core.errors import TypingError
from numba_cuda_mlir.runtime_errors import ErrorCode
from numba_cuda_mlir.experimental.host import call_graph
from numba_cuda_mlir.tools import get_dispatcher_symbol
from numba_cuda_mlir.experimental.host.dispatcher import Dispatcher as HostDispatcher


class Lower(mlir_lowering.MLIRLower):
    def get_function_type(self, args, return_type):
        return ir.FunctionType.get(
            [self.get_mlir_type(arg) for arg in args],
            [] if isinstance(return_type, types.NoneType) else [self.get_return_type(return_type)],
        )

    def setup_func_op(self):
        name = self.get_function_name()
        function_type = self.get_function_type(self.fndesc.argtypes, self.fndesc.restype)
        with ir.InsertionPoint(self.mlir_module.body):
            self.mlir_funcOp = func.FuncOp(name, function_type, loc=self.mlir_loc)
            self.mlir_funcOp.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
            self.mlir_funcOp.add_entry_block()

    def lower_block(self, offset, block):
        self._host_active_block = self.blkmap[offset]
        for inst in block.body:
            with ir.InsertionPoint(self._host_active_block):
                self.lower_inst(inst)

    def _fail_if(self, failed, code):
        """Emit a conditional error exit for a checked host scalar operation.

        On failure, the generated code reports `code` through `host_scalar_error`
        and returns zero-valued placeholders for the function results. The Python
        execution wrapper raises the corresponding exception after the native
        call returns.

        Set `self._host_active_block` to a new continuation block for the
        non-failing path. The current insertion point is unchanged: callers must
        enter an insertion point on the continuation before emitting more code.

        `code` is a `runtime_errors.ErrorCode` value.
        """
        error_block = self.mlir_funcOp.body.blocks.append()
        continuation = self.mlir_funcOp.body.blocks.append()
        cf.cond_br(failed, [], [], error_block, continuation)
        with ir.InsertionPoint(error_block):
            callback = getattr(self, "_scalar_error_callback", None)
            if callback is None:
                callback = get_or_insert_function(
                    "host_scalar_error",
                    ir.FunctionType.get([ir.IntegerType.get_signless(32)], []),
                    self.mlir_module.operation,
                )
                callback.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
                self._scalar_error_callback = callback
            func.call(
                [],
                callback.name.value,
                [
                    arith.constant(ir.IntegerType.get_signless(32), code)
                    if isinstance(code, int)
                    else code
                ],
            )
            results = self.mlir_funcOp.function_type.value.results
            func.ReturnOp(
                [arith.constant(ty, 0.0 if isinstance(ty, ir.FloatType) else 0) for ty in results]
            )
        self._host_active_block = continuation

    def checked_range_step_context(self, step):
        """Validate the range step and return the continuation insertion context."""
        self._fail_if(
            arith.cmpi(arith.CmpIPredicate.eq, step, arith.constant(step.type, 0)),
            ErrorCode.RANGE_STEP_ZERO,
        )
        return ir.InsertionPoint(self._host_active_block)

    def lower_inst(self, inst):
        if not isinstance(
            inst,
            (
                numba_ir.Assign,
                numba_ir.Branch,
                numba_ir.Jump,
                numba_ir.Del,
                numba_ir.Return,
            ),
        ):
            raise TypingError(f"host_jit does not support {type(inst).__name__}: {inst}")
        super().lower_inst(inst)

    def lower_expr_assign(self, target, expr):
        if expr.op not in (
            "binop",
            "inplace_binop",
            "unary",
            "cast",
            "call",
            "getattr",
            "getiter",
            "iternext",
            "pair_first",
            "pair_second",
            "null",
        ):
            raise TypingError(f"host_jit does not support expression {expr.op}")
        super().lower_expr_assign(target, expr)

    def lower_assign(self, inst):
        typ = types.unliteral(self.get_numba_type(inst.target.name))
        if isinstance(typ, (types.Array, types.BaseTuple, types.Complex, types.Optional)):
            raise TypingError(f"host_jit supports scalar values only; got {typ}")
        super().lower_assign(inst)

    def lower_free_var_assign(self, target, free_var):
        if isinstance(types.unliteral(self.get_numba_type(target.name)), types.Integer):
            self.lower_const_assign(target, numba_ir.Const(free_var.value, free_var.loc))
        else:
            super().lower_free_var_assign(target, free_var)

    def _check_float_to_integer(self, source_type, target_type, value):
        source_type = types.unliteral(source_type)
        target_type = types.unliteral(target_type)
        if not isinstance(source_type, types.Float) or not isinstance(target_type, types.Integer):
            return
        if not isinstance(value, ir.Value):
            value = arith.constant(self.get_mlir_type(source_type), float(value))
        self._fail_if(arith.cmpf(arith.CmpFPredicate.UNO, value, value), ErrorCode.FLOAT_TO_INT_NAN)
        with ir.InsertionPoint(self._host_active_block):
            # Check the truncated value, so e.g. uint8(-0.5) remains valid.
            truncated = math.trunc(value)
            lower = -(1 << (target_type.bitwidth - 1)) if target_type.signed else 0
            upper = 1 << (target_type.bitwidth - int(target_type.signed))
            overflow = arith.ori(
                arith.cmpf(
                    arith.CmpFPredicate.OLT, truncated, arith.constant(value.type, float(lower))
                ),
                arith.cmpf(
                    arith.CmpFPredicate.OGE, truncated, arith.constant(value.type, float(upper))
                ),
            )
            self._fail_if(overflow, ErrorCode.FLOAT_TO_INT_OVERFLOW)

    def scalar_conversion_context(self):
        return ir.InsertionPoint(self._host_active_block)

    def lower_cast(self, source_type, target_type, value):
        if not isinstance(value, ir.Value) and isinstance(
            types.unliteral(source_type), (types.Number, types.Boolean)
        ):
            value = constant(value, self.get_mlir_type(source_type))
        self._check_float_to_integer(source_type, target_type, value)
        with self.scalar_conversion_context():
            return super().lower_cast(source_type, target_type, value)

    def lower_getattr_assign(self, target, value, attr):
        typ = self.get_numba_type(target.name)
        # Module attributes identifying supported scalar constructors may be
        # resolved by shared lowering; scalar/custom attribute access is not.
        if not isinstance(typ, (types.NumberClass, types.Dispatcher)):
            raise TypingError(f"host_jit does not support attribute access {attr!r}")
        super().lower_getattr_assign(target, value, attr)

    def declare_callee(self, callee, signature) -> CalleeRef:
        if not isinstance(callee, HostDispatcher):
            return super().declare_callee(callee, signature)
        symbol = get_dispatcher_symbol(callee, signature.args)
        specialization = call_graph.pending_body(symbol)
        caller_symbol = self.mlir_funcOp.name.value
        if specialization is None or specialization.result is not None:
            cres = callee.compile_for_call(signature)
            reference = self.declare_compiled_function(cres)
        else:
            reference = self.declare_forward_callee(specialization, signature)

        call_graph.record_dependency(caller_symbol, symbol)
        return reference

    def _lower_host_call(self, target, dispatcher, args, expr):
        signature = self.fndesc.calltypes[expr]
        callee = self.declare_callee(dispatcher, signature)
        operands = [
            super(Lower, self).lower_cast(
                self.get_numba_type(arg.name), arg_type, self.load_var(arg)
            )
            for arg, arg_type in zip(args, signature.args, strict=True)
        ]
        result = func.CallOp(callee.function_type.results, callee.symbol, operands)
        inline_policy = dispatcher.targetoptions["inline"]
        inline = inline_policy == "always" or (
            callable(inline_policy)
            and inline_policy(expr, self.func_ir, run_frontend(dispatcher.py_func))
        )
        # Inlining recursive back edges can repeatedly expand the same cycle.
        if not inline or not isinstance(callee, FunctionRef):
            result.attributes["no_inline"] = ir.UnitAttr.get()
        status = get_or_insert_function(
            "host_scalar_status",
            ir.FunctionType.get([], [ir.IntegerType.get_signless(32)]),
            self.mlir_module.operation,
        )
        status.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        code = func.call([ir.IntegerType.get_signless(32)], status.name.value, [])
        self._fail_if(arith.cmpi(arith.CmpIPredicate.ne, code, arith.constant(code.type, 0)), code)
        with ir.InsertionPoint(self._host_active_block):
            value = (
                self.from_return(signature.return_type, result.results[0])
                if result.results
                else None
            )
            self.store_var(target, value)

    def lower_call_expr_assign(self, target, fn, args, kws, expr=None):
        typ = self.get_numba_type(fn.name)
        if isinstance(typ, types.Dispatcher) and isinstance(typ.dispatcher, HostDispatcher):
            return self._lower_host_call(target, typ.dispatcher, args, expr)
        value = self.load_var(fn)
        if value not in (range, bool, int, float, abs) and not isinstance(typ, types.NumberClass):
            raise TypingError(
                f"host_jit does not support calls to {getattr(value, '__qualname__', value)!r}"
            )
        if value not in (range, abs) and (kws or len(args) != 1):
            raise TypingError("host_jit scalar constructors require one positional argument")
        super().lower_call_expr_assign(target, fn, args, kws, expr)

    def lower_binop_expr_assign(self, target, fn, lhs, rhs):
        if fn in (
            operator.pow,
            operator.ipow,
            operator.lshift,
            operator.rshift,
            operator.ilshift,
            operator.irshift,
        ):
            raise TypingError(f"host_jit does not support operator {fn.__name__}")
        return super().lower_binop_expr_assign(target, fn, lhs, rhs)

    def lower_float_remainder(self, x: ir.Value, y: ir.Value) -> ir.Value:
        """Emit native floating-point remainder."""
        return arith.remf(x, y)

    def checked_division_context(self, operation, typ, left, right):
        """Check the converted operands immediately before division or remainder."""
        zero = arith.constant(right.type, 0.0 if isinstance(right.type, ir.FloatType) else 0)
        failed = (
            arith.cmpf(arith.CmpFPredicate.OEQ, right, zero)
            if isinstance(right.type, ir.FloatType)
            else arith.cmpi(arith.CmpIPredicate.eq, right, zero)
        )
        self._fail_if(failed, ErrorCode.ZERO_DIVISION)
        typ = types.unliteral(typ)
        with ir.InsertionPoint(self._host_active_block):
            if operation is operator.floordiv and isinstance(typ, types.Integer) and typ.signed:
                minimum = arith.constant(left.type, -(1 << (typ.bitwidth - 1)))
                minus_one = arith.constant(right.type, -1)
                overflow = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, left, minimum),
                    arith.cmpi(arith.CmpIPredicate.eq, right, minus_one),
                )
                self._fail_if(overflow, ErrorCode.SIGNED_DIVISION_OVERFLOW)
        return ir.InsertionPoint(self._host_active_block)
