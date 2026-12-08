# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schedule and link Host JIT specializations under the global compiler lock.

A worklist compiles ordinary callees before retrying their callers. For a
cycle, it uses the suspended callers' typing constraints to infer the return
types needed by forward declarations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from numba_cuda_mlir.numba_cuda import types, typing
from numba_cuda_mlir.numba_cuda.core.errors import ForceLiteralArg, TypingError
from numba_cuda_mlir.tools import get_dispatcher_symbol

if TYPE_CHECKING:
    from numba_cuda_mlir.numba_cuda.core.typeinfer import TypeInferer

    from .dispatcher import Dispatcher


class _RecursiveReturnTypeChanged(Exception):
    def __init__(self, return_type):
        self.return_type = return_type


class _CalleeNeeded(BaseException):
    """Suspend typing through Numba's exception handlers and resume at the worklist."""

    def __init__(self, specialization):
        self.specialization = specialization


@dataclass(eq=False)
class _PendingBody:
    """One specialization from first request until its typed body can be cached."""

    dispatcher: Dispatcher
    argtypes: tuple
    symbol: str
    requested_return_type: types.Type | None
    assumed_return_type: types.Type | None = field(init=False)
    result: object | None = None
    suspended_inferer: TypeInferer | None = None
    recursive_return_types: set[types.Type] = field(default_factory=set)
    dependencies: set[_PendingBody] = field(default_factory=set)
    retried_return_types: set[types.Type] = field(default_factory=set)
    failed_dependencies: dict = field(default_factory=dict)

    def __post_init__(self):
        self.assumed_return_type = self.requested_return_type


# The compiler lock serializes access. Nested calls share this table until the
# outermost compile_for_call can publish every body or discard the whole group.
_pending_bodies: dict[str, _PendingBody] = {}
_active_worklist = None


def pending_body(symbol):
    """Look up a body in this compilation, including completed bodies awaiting publication."""
    return _pending_bodies.get(symbol)


def compile_body(dispatcher, argtypes, symbol, return_type, *, typing_dependency):
    global _active_worklist

    specialization = _PendingBody(dispatcher, argtypes, symbol, return_type)
    if typing_dependency and _active_worklist is not None and _active_worklist.is_typing_current():
        _active_worklist.defer(specialization)

    outermost = not _pending_bodies
    previous_worklist = _active_worklist
    _pending_bodies[symbol] = specialization
    try:
        if outermost or not typing_dependency:
            _active_worklist = _CompilationWorklist(specialization)
            _active_worklist.run()
        else:
            _compile_specialization(specialization)
        if outermost:
            # A mutually recursive callee can reference a body still being compiled.
            # Publish the group only after those bodies and their types are known.
            _validate_recursive_callees(_pending_bodies.values())
            publish(_pending_bodies.values())
        return specialization.result
    except BaseException:
        # A failed callee may be retried by type inference. Discard its descendants too.
        _discard_descendants(symbol)
        del _pending_bodies[symbol]
        raise
    finally:
        _active_worklist = previous_worklist
        if outermost:
            _pending_bodies.clear()


class _CompilationWorklist:
    """The stack ends at the callee whose typing or lowering runs next."""

    def __init__(self, root):
        self.stack = [root]
        self.inferring_cycle = False

    def is_typing_current(self):
        from numba_cuda_mlir.experimental.host.descriptor import target

        callstack = target.typing_context.callstack
        current = self.stack[-1]
        return (
            bool(callstack)
            and callstack[0].func_id.func is current.dispatcher.py_func
            and callstack[0].args == current.argtypes
        )

    def defer(self, specialization):
        from numba_cuda_mlir.experimental.host.descriptor import target

        current = self.stack[-1]
        if recorded := current.failed_dependencies.get(specialization.symbol):
            failure, traceback = recorded
            raise failure.with_traceback(traceback)

        current.suspended_inferer = target.typing_context.callstack[0].typeinfer
        raise _CalleeNeeded(specialization)

    def infer_recursive_return(self, pending):
        from numba_cuda_mlir.experimental.host.descriptor import target

        # Partial inference skips unresolved calls. Propagate any base-case
        # types around this cycle until the requested signature is known.
        cycle = self.stack[self.stack.index(pending) :]
        cycle[-1].suspended_inferer = target.typing_context.callstack[0].typeinfer
        self.inferring_cycle = True
        try:
            while True:
                progress = False
                for body in reversed(cycle):
                    if body.assumed_return_type is None:
                        inferred = body.suspended_inferer.return_types_from_partial()
                        if inferred is not None:
                            body.assumed_return_type = inferred
                            progress = True
                if pending.assumed_return_type is not None:
                    return pending.assumed_return_type
                if not progress:
                    raise TypingError("cannot infer return type of recursive host_jit call")
        finally:
            self.inferring_cycle = False

    def run(self):
        # Restart typing once each requested callee is available.
        while self.stack:
            current = self.stack[-1]
            try:
                _compile_specialization(current)
            except _CalleeNeeded as exc:
                callee = exc.specialization
                _pending_bodies[callee.symbol] = callee
                self.stack.append(callee)
            except (TypingError, ForceLiteralArg) as exc:
                # Let the caller's constraint propagation handle this diagnostic
                # just as it would have handled a synchronous callee failure.
                if len(self.stack) == 1:
                    raise
                _discard_descendants(current.symbol)
                del _pending_bodies[current.symbol]
                self.stack.pop()
                self.stack[-1].failed_dependencies[current.symbol] = (exc, exc.__traceback__)
            else:
                current.failed_dependencies.clear()
                current.suspended_inferer = None
                self.stack.pop()


def _compile_specialization(specialization):
    from numba_cuda_mlir.experimental.host.compiler import compile_for_link

    dispatcher = specialization.dispatcher
    while True:
        specialization.dependencies.clear()
        try:
            specialization.result = compile_for_link(
                dispatcher.py_func,
                specialization.requested_return_type,
                specialization.argtypes,
                dispatcher.targetoptions,
                abi_name=specialization.symbol,
            )
        except _RecursiveReturnTypeChanged as exc:
            # Retype calls that referred to the old result, including compiled dependencies.
            retried_return_types = specialization.retried_return_types
            if exc.return_type in retried_return_types or len(retried_return_types) == 16:
                raise TypingError("host_jit recursive return type does not converge") from exc
            retried_return_types.add(exc.return_type)
            _discard_descendants(specialization.symbol)
            specialization.recursive_return_types.clear()
            specialization.assumed_return_type = exc.return_type
            specialization.failed_dependencies.clear()
        else:
            return


def _discard_descendants(symbol):
    while next(reversed(_pending_bodies)) != symbol:
        _pending_bodies.popitem()


def recursive_signature(pending):
    worklist = _active_worklist
    return_type = pending.assumed_return_type
    if return_type is None:
        if pending not in worklist.stack or worklist.inferring_cycle:
            raise TypingError("cannot infer return type of recursive host_jit call")
        return_type = worklist.infer_recursive_return(pending)
    if not worklist.inferring_cycle:
        pending.recursive_return_types.add(return_type)
    return typing.signature(return_type, *pending.argtypes)


def check_recursive_return_type(targetoptions, return_type):
    abi_info = targetoptions.get("abi_info") or {}
    specialization = _pending_bodies.get(abi_info.get("abi_name"))
    if specialization is not None and specialization.recursive_return_types - {return_type}:
        raise _RecursiveReturnTypeChanged(return_type)


def record_dependency(caller_symbol, callee_symbol):
    caller = pending_body(caller_symbol)
    callee = pending_body(callee_symbol)
    if caller is not None and callee is not None and caller is not callee:
        caller.dependencies.add(callee)


def executable_dependencies(dispatcher, argtypes):
    # An inline policy can invoke an independent Python entry point while
    # its caller is still compiling. Commit the bodies used by that entry
    # point together with the executable so caller rollback preserves them.
    specialization = _pending_bodies.get(get_dispatcher_symbol(dispatcher, argtypes))
    linked = set()
    pending = [specialization] if specialization is not None else []
    while pending:
        callee = pending.pop()
        if callee in linked:
            continue
        if callee.result is None:
            raise TypingError("host_jit recursive specialization is still compiling")
        linked.add(callee)
        pending.extend(callee.dependencies)
    _validate_recursive_callees(linked)
    return linked


def _validate_recursive_callees(specializations):
    for compiled in specializations:
        for callee, expected_return in compiled.result.metadata.get("forward_callees", ()):
            if callee.result is None or callee.result.signature.return_type != expected_return:
                raise TypingError("host_jit recursive calls require a stable return type")


def publish(specializations):
    for compiled in specializations:
        compiled.dispatcher._call_overloads[compiled.argtypes] = compiled.result
        compiled.dependencies.clear()
