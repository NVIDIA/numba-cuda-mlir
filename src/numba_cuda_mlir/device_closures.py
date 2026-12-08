# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dis
import inspect
from dataclasses import dataclass
from types import CellType, CodeType, FunctionType

from numba_cuda_mlir._mlir import ir as mlir_ir
from numba_cuda_mlir.data_packer import DataPacker
from numba_cuda_mlir.models import PrimitiveModel, register_model
from numba_cuda_mlir.numba_cuda import types, typing
from numba_cuda_mlir.numba_cuda.core import errors, ir, postproc
from numba_cuda_mlir.numba_cuda.core.compiler_machinery import FunctionPass, register_pass
from numba_cuda_mlir.numba_cuda.core.ir_utils import (
    build_definitions,
    dead_code_elimination,
    get_definition,
    guard,
)
from numba_cuda_mlir.numba_cuda.typing.templates import signature
from numba_cuda_mlir.tools import generate_mangled_name


@register_pass(mutates_CFG=False, analysis_only=True)
class _FinishClosureTyping(FunctionPass):
    _name = "finish_closure_typing"

    def __init__(self):
        super().__init__()

    def run_pass(self, state):
        state.cr = state.return_type
        return False


def _type_closure_body(typingctx, targetctx, closure, bound_args):
    from numba_cuda_mlir.mlir_compiler import MLIRTypeInference
    from numba_cuda_mlir.numba_cuda.compiler import CompilerBase
    from numba_cuda_mlir.numba_cuda.core.compiler_machinery import PassManager
    from numba_cuda_mlir.numba_cuda.core.target_extension import target_override
    from numba_cuda_mlir.numba_cuda.flags import CUDAFlags
    from numba_cuda_mlir.numbair_transforms import define_mlir_untyped_pipeline

    class _ClosureTypingPipeline(CompilerBase):
        @staticmethod
        def define_untyped_pipeline(state):
            return define_mlir_untyped_pipeline(state, run_planners=False)

        def define_pipelines(self):
            pm = PassManager("closure_typing")
            pm.passes.extend(self.define_untyped_pipeline(self.state).passes)
            pm.add_pass(MLIRTypeInference, "mlir frontend")
            pm.add_pass(_FinishClosureTyping, "finish closure typing")
            pm.finalize()
            return [pm]

    flags = CUDAFlags()
    flags.no_compile = True
    flags.no_cpython_wrapper = True
    flags.no_cfunc_wrapper = True
    flags.error_model = "python"

    body = closure.lift_body()
    with target_override("numba_cuda_mlir"):
        pipeline = _ClosureTypingPipeline(
            typingctx, targetctx, None, (closure, *bound_args), None, flags, {}
        )
        return pipeline.compile_ir(body)


class DeviceClosure(types.Callable):
    """One lexical body and the types of its per-instance environment fields."""

    def __init__(self, function, captures):
        self.function = function
        self.captures = captures
        self.parameters = inspect.signature(function)
        self._specializations = {}
        super().__init__(f"DeviceClosure({function.__qualname__}, {captures})")

    @property
    def key(self):
        return id(self.function.__code__), id(self.function.__globals__), self.captures

    @property
    def mangling_args(self):
        code, namespace, captures = self.key
        return "DeviceClosure", (code, namespace, *captures)

    def bind_types(self, args, kws):
        def normal_handler(index, param, value):
            return value

        def default_handler(index, param, default):
            return types.Omitted(default)

        def stararg_handler(index, param, values):
            return types.StarArgTuple.from_types(values)

        try:
            return tuple(
                typing.fold_arguments(
                    self.parameters,
                    tuple(args),
                    dict(kws),
                    normal_handler,
                    default_handler,
                    stararg_handler,
                )
            )
        except (TypeError, errors.TypingError) as exc:
            raise errors.TypingError(str(exc)) from exc

    def bind_vars(self, args, kws):
        def normal_handler(index, param, value):
            return value

        def default_handler(index, param, default):
            return None

        def stararg_handler(index, param, values):
            return tuple(values)

        return tuple(
            typing.fold_arguments(
                self.parameters,
                tuple(args),
                dict(kws),
                normal_handler,
                default_handler,
                stararg_handler,
            )
        )

    def get_call_type(self, context, args, kws):
        from numba_cuda_mlir.descriptor import mlir_target

        bound = self.bind_types(args, kws)
        if bound not in self._specializations:
            mlir_target.ensure_initialized()
            ret_type = _type_closure_body(context, mlir_target.target_context, self, bound)
            self._specializations[bound] = signature(ret_type, *bound)
        return self._specializations[bound]

    def compile_body(self, arg_types, targetoptions):
        from numba_cuda_mlir.mlir_compiler import compile_mlir

        opts = {
            k: targetoptions[k]
            for k in (
                "chip",
                "features",
                "fastmath",
                "opt_level",
                "debug",
                "lineinfo",
                "lto",
                "extensions",
            )
            if k in targetoptions
        }
        body = self.lift_body()
        name = generate_mangled_name(body.func_id.unique_name, (self, *arg_types))
        opts.update(device=True, abi_info={"abi_name": name})
        result = compile_mlir(self.function, None, (self, *arg_types), opts, func_ir=body)
        return name, result

    def get_call_signatures(self):
        return [], True

    def get_impl_key(self, sig):
        return self

    def lift_body(self):
        from numba_cuda_mlir.numba_cuda.compiler import run_frontend

        body = run_frontend(self.function)
        entry = body.blocks[min(body.blocks)]
        env = entry.scope.define("$closure_env", entry.loc)
        for block in body.blocks.values():
            for stmt in block.body:
                if isinstance(stmt, ir.Assign):
                    value = stmt.value
                    if isinstance(value, ir.Arg):
                        stmt.value = ir.Arg(value.name, value.index + 1, value.loc)
                    elif isinstance(value, ir.FreeVar):
                        stmt.value = ir.Expr(
                            "read_capture",
                            value.loc,
                            env=env,
                            index=value.index,
                            dtype=self.captures[value.index],
                        )
        entry.body.insert(0, ir.Assign(ir.Arg(env.name, 0, entry.loc), env, entry.loc))
        body.arg_names = (env.name, *body.arg_names)
        body.arg_count += 1
        body._definitions = build_definitions(body.blocks)
        return body


@register_model(DeviceClosure)
class DeviceClosureModel(PrimitiveModel):
    """Carry packed data unchanged through device arguments and returns."""

    def __init__(self, dmm, ty):
        self.packer = DataPacker(dmm, ty.captures)
        storage = self.packer.data_type if self.packer.data_type.body else mlir_ir.NoneType.get()
        super().__init__(dmm, ty, storage)

    def pack(self, builder, values):
        if isinstance(self.be_type, mlir_ir.NoneType):
            return mlir_ir.NoneType.get()
        return self.packer.as_data(builder, tuple(values))

    def read(self, builder, env, index):
        return self.packer.from_field(builder, env, index)


class MakeClosureConstraint:
    def __init__(self, target, expr):
        self.target = target
        self.expr = expr
        self.loc = expr.loc

    def __call__(self, infer):
        fields = [infer.typevars[var.name] for var in self.expr.captures]
        if all(field.defined for field in fields):
            captures = tuple(types.unliteral(field.getone()) for field in fields)
            infer.add_type(
                self.target, DeviceClosure(self.expr.function, captures), loc=self.expr.loc
            )


def annotate_closure_captures(func_ir):
    """Prove snapshot safety before inlining and SSA erase shared-cell identity."""
    closures = [
        (label, index, stmt.value)
        for label, block in func_ir.blocks.items()
        for index, stmt in enumerate(block.body)
        if isinstance(stmt, ir.Assign)
        and isinstance(stmt.value, ir.Expr)
        and stmt.value.op == "make_function"
        and stmt.value.code.co_freevars
    ]
    if not closures:
        return

    from numba_cuda_mlir.numba_cuda.core.analysis import compute_cfg_from_blocks

    code = func_ir.func_id.func.__code__
    cfg = compute_cfg_from_blocks(func_ir.blocks)
    dominators = cfg.dominators()
    names = {name for _, _, node in closures for name in node.code.co_freevars}
    definitions = {name: [] for name in names}
    for label in cfg.nodes():
        for index, stmt in enumerate(func_ir.blocks[label].body):
            if isinstance(stmt, ir.Assign) and stmt.target.name in definitions:
                definitions[stmt.target.name].append((label, index))

    def nonlocal_writes(parent, shared):
        written = set()
        for child in parent.co_consts:
            if isinstance(child, CodeType):
                child_shared = shared.intersection(child.co_freevars)
                if child_shared:
                    written.update(
                        instruction.argval
                        for instruction in dis.get_instructions(child)
                        if instruction.opname in ("STORE_DEREF", "DELETE_DEREF")
                        and instruction.argval in child_shared
                    )
                    written.update(nonlocal_writes(child, child_shared))
        return written

    mutated = nonlocal_writes(code, names)
    deleted = {
        instruction.argval
        for instruction in dis.get_instructions(code)
        if instruction.opname == "DELETE_DEREF"
    }
    for label, index, node in closures:
        error = None
        for name in node.code.co_freevars:
            if name in deleted:
                error = "Escaping closure captures a deleted shared cell '%s'" % name
            elif name in mutated:
                error = "Escaping closure shares a mutable nonlocal cell '%s'" % name
            elif name in code.co_freevars and not definitions[name]:
                continue
            elif len(definitions[name]) != 1:
                error = "Escaping closure captures reassigned shared cell '%s'" % name
            else:
                definition_label, definition_index = definitions[name][0]
                if cfg.in_loops(definition_label):
                    error = "Escaping closure captures loop-carried shared cell '%s'" % name
                elif definition_label not in dominators[label] or (
                    definition_label == label and definition_index >= index
                ):
                    error = "Escaping closure captures an uninitialized shared cell '%s'" % name
            if error is not None:
                break
        node._kws["_device_capture_error"] = error


@register_pass(mutates_CFG=True, analysis_only=False)
class ConvertDeviceClosures(FunctionPass):
    _name = "convert_device_closures"

    def __init__(self):
        super().__init__()

    def run_pass(self, state):
        func_ir = state.func_ir
        parent = func_ir.func_id.func
        changed = False
        for block in func_ir.blocks.values():
            for stmt in block.body:
                if not isinstance(stmt, ir.Assign) or not isinstance(stmt.value, ir.Expr):
                    continue
                node = stmt.value
                if node.op != "make_function":
                    continue
                names = node.code.co_freevars
                if not names:
                    continue
                if node.defaults is not None:
                    defaults = guard(get_definition, func_ir, node.defaults)
                    if not (isinstance(defaults, ir.Const) and defaults.value is None):
                        raise errors.UnsupportedError(
                            "Escaping closures with default arguments are unsupported",
                            loc=stmt.loc,
                        )
                if node.code.co_flags & inspect.CO_VARKEYWORDS:
                    raise errors.UnsupportedError(
                        "Escaping closures with **kwargs are unsupported",
                        loc=stmt.loc,
                    )
                if node.code.co_cellvars:
                    raise errors.UnsupportedError(
                        "Escaping closure bodies containing nested shared cells are unsupported",
                        loc=stmt.loc,
                    )
                if any(
                    i.opname in ("STORE_DEREF", "DELETE_DEREF")
                    for i in dis.get_instructions(node.code)
                ):
                    raise errors.UnsupportedError(
                        "Escaping closures do not support nonlocal mutation",
                        loc=stmt.loc,
                    )
                captures = []
                if node.closure is not None:
                    bundle = guard(get_definition, func_ir, node.closure)
                    if not isinstance(bundle, ir.Expr) or bundle.op != "build_tuple":
                        raise errors.UnsupportedError(
                            "Cannot resolve escaping closure environment", loc=stmt.loc
                        )
                    captures = list(bundle.items)
                if "_device_capture_error" not in node._kws:
                    raise errors.UnsupportedError(
                        "Cannot prove escaping closure capture safety", loc=stmt.loc
                    )
                capture_error = node._kws["_device_capture_error"]
                if capture_error is not None:
                    raise errors.UnsupportedError(capture_error, loc=stmt.loc)
                function = FunctionType(
                    node.code, parent.__globals__, closure=tuple(CellType(None) for _ in names)
                )
                stmt.value = ir.Expr("make_closure", node.loc, function=function, captures=captures)
                changed = True
        if changed:
            func_ir._definitions = build_definitions(func_ir.blocks)
            dead_code_elimination(func_ir)
            postproc.PostProcessor(func_ir).run()
        return changed


@dataclass(frozen=True)
class CallableSpecialization:
    signature: object
    code_identity: object
    capture_names: tuple
    capture_types: tuple


def get_callable_specialization(callable_type, argument_types, typing_context=None):
    """Resolve callable signature and code identity without compiling MLIR."""
    if typing_context is None:
        from numba_cuda_mlir.descriptor import mlir_target

        mlir_target.ensure_initialized()
        typing_context = mlir_target.typing_context
    try:
        if isinstance(callable_type, DeviceClosure):
            sig = callable_type.get_call_type(typing_context, tuple(argument_types), {})
            if sig is None:
                return None
            code = callable_type.function.__code__
            return CallableSpecialization(
                sig,
                (code, id(callable_type.function.__globals__)),
                code.co_freevars,
                callable_type.captures,
            )
        if isinstance(callable_type, types.Dispatcher):
            sig = callable_type.get_call_type(typing_context, tuple(argument_types), {})
            if sig is None:
                return None
            function = callable_type.dispatcher.py_func
            return CallableSpecialization(
                sig,
                (function.__code__, id(function.__globals__)),
                (),
                (),
            )
    except errors.TypingError:
        return None
    raise errors.TypingError(
        "Expected a DeviceClosure or device Dispatcher, got %s" % callable_type
    )
