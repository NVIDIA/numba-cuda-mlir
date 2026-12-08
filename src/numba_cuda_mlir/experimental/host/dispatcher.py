# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
from functools import update_wrapper

from numba_cuda_mlir.experimental.host.execution import scalar_ctype
from numba_cuda_mlir.experimental.host import call_graph
from numba_cuda_mlir.numba_cuda import types, typing
from numba_cuda_mlir.numba_cuda.core import sigutils
from numba_cuda_mlir.numba_cuda.core.compiler_lock import global_compiler_lock
from numba_cuda_mlir.numba_cuda.core.errors import TypingError
from numba_cuda_mlir.numba_cuda.typing.typeof import Purpose, typeof
from numba_cuda_mlir.tools import get_dispatcher_symbol


class Dispatcher:
    """Stand in for the decorated function and own its compiled overloads.

    Calls select argument types, reuse a matching overload or compile one when
    compilation is enabled, then invoke its native entry point. Overloads are
    keyed by argument-type tuples.

    Preserves the original function's metadata and exposes compiled signatures
    and IR through the inspection methods.
    """

    _inline_before_typing = False

    def __init__(self, py_func, targetoptions):
        self.py_func = py_func
        self.targetoptions = targetoptions
        self.overloads = {}
        self._call_overloads = {}
        # Allow new overloads until explicit-signature setup disables compilation.
        self._can_compile = True
        self._signature = inspect.signature(py_func)
        self._arg_annotations = tuple(
            parameter.annotation for parameter in self._signature.parameters.values()
        )
        self._validate_parameters()
        update_wrapper(self, py_func)

    def __repr__(self):
        return repr(self.py_func)

    def _validate_parameters(self):
        for parameter in self._signature.parameters.values():
            if parameter.kind not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                raise TypeError("host_jit supports only fixed positional parameters")
        for annotation in self._arg_annotations:
            if annotation is not inspect.Signature.empty:
                if not isinstance(annotation, types.Type):
                    raise TypeError("host_jit annotations must be Numba scalar types")
                scalar_ctype(annotation)

    @property
    def _numba_type_(self):
        return types.Dispatcher(self)

    @property
    def is_compiling(self):
        # Resolve recursive calls through the host call template for all callee forms.
        return False

    @global_compiler_lock
    def compile_for_call(self, sig):
        """Compile a reusable typed MLIR entry without creating an execution engine.

        The result exposes signature and metadata. metadata["mlir_entry"] retains
        the source unit and supplies the authoritative native ABI symbol and type.
        """
        return self._compile_for_call(sig, typing_dependency=False)

    def _compile_for_call(self, sig, *, typing_dependency):
        argtypes, return_type = sigutils.normalize_signature(sig)
        argtypes = tuple(types.unliteral(typ) for typ in argtypes)
        if len(argtypes) != len(self._arg_annotations):
            raise TypeError(f"expected {len(self._arg_annotations)} arguments, got {len(argtypes)}")
        for typ in argtypes:
            scalar_ctype(typ)
        symbol = get_dispatcher_symbol(self, argtypes)
        specialization = call_graph.pending_body(symbol)
        if specialization is not None and specialization.result is None:
            raise TypingError("recursive host_jit specialization is still compiling")
        result = (
            self._call_overloads.get(argtypes) if specialization is None else specialization.result
        )
        if result is not None:
            if return_type is not None and return_type != result.signature.return_type:
                raise TypeError("host_jit specialization already has a different return type")
            return result
        if not self._can_compile:
            raise TypeError(f"no matching host_jit signature for {argtypes}")
        if return_type is None:
            annotation = self._signature.return_annotation
            if annotation is not inspect.Signature.empty:
                return_type = types.none if annotation is None else annotation
        return call_graph.compile_body(
            self, argtypes, symbol, return_type, typing_dependency=typing_dependency
        )

    @global_compiler_lock
    def get_call_template(self, args, kws):
        if kws:
            raise TypeError("host_jit calls do not support keyword arguments")
        if len(args) != len(self._arg_annotations):
            raise TypeError(f"expected {len(self._arg_annotations)} arguments, got {len(args)}")
        argtypes = tuple(
            annotation if isinstance(annotation, types.Type) else types.unliteral(actual)
            for annotation, actual in zip(self._arg_annotations, args, strict=True)
        )
        for actual, expected in zip(args, argtypes, strict=True):
            actual = types.unliteral(actual)
            scalar_ctype(actual)
            # Match the Python entry point's ctypes integer-argument policy.
            if isinstance(actual, types.Float) and isinstance(expected, types.Integer):
                raise TypeError(
                    "host_jit integer parameters do not accept floating-point arguments"
                )
        pending = call_graph.pending_body(get_dispatcher_symbol(self, argtypes))
        if pending is None or pending.result is not None:
            signature = self._compile_for_call(argtypes, typing_dependency=True).signature
        else:
            signature = call_graph.recursive_signature(pending)
        template = typing.make_concrete_template(
            f"CallTemplate({self.py_func.__name__})", self.py_func.__name__, [signature]
        )
        return template, self._signature, args, {}

    def compile(self, sig):
        argtypes, return_type = sigutils.normalize_signature(sig)
        argtypes = tuple(argtypes)
        if len(argtypes) != len(self._arg_annotations):
            raise TypeError(
                f"expected {len(self._arg_annotations)} argument types, got {len(argtypes)}"
            )
        existing = self._get_overload(argtypes, return_type)
        if existing is not None:
            return existing
        with global_compiler_lock:
            # Another caller may have published this overload while we waited.
            existing = self._get_overload(argtypes, return_type)
            if existing is not None:
                return existing
            from numba_cuda_mlir.experimental.host.compiler import build_executable

            cres = self.compile_for_call(sig)
            linked = call_graph.executable_dependencies(self, cres.signature.args)
            result = build_executable(cres, self.targetoptions)
            call_graph.publish(linked)
            self.overloads[argtypes] = result
            return result

    def _get_overload(self, argtypes, return_type):
        existing = self.overloads.get(argtypes)
        if existing is not None:
            if return_type is not None and existing.signature.return_type != return_type:
                raise TypeError(
                    f"host_jit signature {argtypes} already compiled with return type "
                    f"{existing.signature.return_type}, not {return_type}"
                )
        return existing

    def disable_compile(self):
        self._can_compile = False

    def __call__(self, *args, **kwargs):
        argtypes = self._process_args(args, kwargs)
        result = self.compile(argtypes)
        return result.entry_point(*args)

    def _process_args(self, args, kwargs):
        if kwargs:
            raise TypeError("host_jit does not support keyword arguments")
        if len(args) != len(self._arg_annotations):
            raise TypeError(f"expected {len(self._arg_annotations)} arguments, got {len(args)}")
        # Validate actual scalars before annotations select the specialization;
        # execution owns their subsequent Python-to-native slot conversion.
        actual_types = tuple(typeof(value, Purpose.argument) for value in args)
        for typ in actual_types:
            scalar_ctype(typ)
        return tuple(
            annotation if isinstance(annotation, types.Type) else actual_type
            for annotation, actual_type in zip(self._arg_annotations, actual_types, strict=True)
        )

    @property
    def signatures(self):
        return list(self.overloads)

    def inspect_mlir(self, signature=None):
        if signature is None:
            return {sig: result.mlir for sig, result in self.overloads.items()}
        argtypes, _ = sigutils.normalize_signature(signature)
        return self.overloads[tuple(argtypes)].mlir

    def inspect_llvm_dialect(self, signature=None):
        if signature is None:
            return {sig: result.llvm_mlir for sig, result in self.overloads.items()}
        argtypes, _ = sigutils.normalize_signature(signature)
        return self.overloads[tuple(argtypes)].llvm_mlir
