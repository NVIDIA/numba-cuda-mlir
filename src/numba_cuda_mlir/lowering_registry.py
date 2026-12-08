# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from functools import wraps
from inspect import Parameter, Signature, currentframe, signature

from numba_cuda_mlir.numba_cuda.core import ir as numba_ir
from numba_cuda_mlir.numba_cuda.core.imputils import Registry


def is_signature_lowering(callback):
    """Identify ``(lowerer, signature, args)`` callbacks by their signature."""
    classified = getattr(callback, "_numba_cuda_mlir_signature_api", None)
    if classified is not None:
        return classified
    try:
        callback_signature = signature(callback)
    except (TypeError, ValueError):
        return False
    return _is_signature_lowering(callback_signature)


def _is_signature_lowering(callback_signature):
    positional_count = 0
    for parameter in callback_signature.parameters.values():
        if parameter.kind is Parameter.VAR_POSITIONAL:
            return False
        if parameter.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
            positional_count += 1
    return positional_count == 3


_NO_KEYWORDS = object()


class RetrievedBuilder:
    """A signature-API lowering that still accepts the legacy invocation.

    ``MLIRLower.get_registered_builder`` lets a lowering reuse a registered
    implementation of another function. Callers of it invoke the result
    themselves, so they are bound to the callback contract just as registrants
    are: they pass ``(lowerer, target, args, kwargs)`` with ``args`` as IR
    variables and read the result back out of ``target``. Keep honouring that
    invocation, with the same deprecation warning registrants get, so the
    contract change is staged rather than breaking those callers outright.
    """

    _numba_cuda_mlir_signature_api = True

    def __init__(self, callback, signature):
        self.callback = callback
        self.signature = signature

    @property
    def __wrapped__(self):
        return self.callback

    def __call__(self, lowerer, signature_or_target, args, kwargs=_NO_KEYWORDS):
        if kwargs is _NO_KEYWORDS:
            return self.callback(lowerer, signature_or_target, args)
        if kwargs:
            raise NotImplementedError(
                "Keyword arguments are not supported when invoking a retrieved "
                "lowering as (lowerer, target, args, kwargs); pass "
                "(lowerer, signature, args) instead."
            )
        caller = currentframe()
        lowerer._warn_legacy_invocation(
            self.callback, caller.f_back if caller is not None else None
        )
        target = signature_or_target
        values = [lowerer.load_var(arg) if isinstance(arg, numba_ir.Var) else arg for arg in args]
        result = self.callback(lowerer, self._selected_signature(lowerer, target), values)
        if target is not None:
            lowerer.store_var(target, result)
        return None

    def _selected_signature(self, lowerer, target):
        """The signature the implementation was looked up with.

        A lookup may be keyed by argument types alone, in which case the result
        type comes from the target the caller expects to receive it.
        """
        if hasattr(self.signature, "return_type"):
            return self.signature
        if target is None:
            raise NotImplementedError(
                "A lowering looked up by argument types alone cannot be invoked "
                "as (lowerer, target, args, kwargs) without a target to take the "
                "result type from; pass (lowerer, signature, args) instead."
            )
        return lowerer.get_numba_type(target.name)(*self.signature)


def register_lowering(callback):
    """Wrap a callback with its once-computed lowering API classification."""
    try:
        callback_signature = signature(callback)
    except (TypeError, ValueError):
        callback_signature = Signature(
            (
                Parameter("args", Parameter.VAR_POSITIONAL),
                Parameter("kwargs", Parameter.VAR_KEYWORD),
            )
        )
    signature_api = getattr(callback, "_numba_cuda_mlir_signature_api", None)
    if signature_api is None:
        signature_api = _is_signature_lowering(callback_signature)

    @wraps(callback)
    def registered(*args, **kwargs):
        return callback(*args, **kwargs)

    registered.__signature__ = callback_signature
    registered._numba_cuda_mlir_signature_api = signature_api
    return registered


class LoweringRegistry(Registry):
    """
    Registry for MLIR-based lowering implementations.

    Each lowering module should create its own instance of this registry:
        registry = LoweringRegistry()
        lower = registry.lower
    """

    def __init__(self):
        super().__init__(name="numba_cuda_mlir")

    def lower(self, func, *argtys):
        """Register a signature or legacy callback without replacing it."""

        def decorate(callback):
            registered = register_lowering(callback)
            super(LoweringRegistry, self).lower(func, *argtys)(registered)
            return callback

        return decorate
