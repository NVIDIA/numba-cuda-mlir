# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from contextvars import ContextVar

import numpy as np

NO_OVERRIDE = object()
_override_call = ContextVar("cuda_ufunc_override_call", default=None)


def finish_override_leaf(ufunc, args, result):
    if _override_call.get() is not ufunc:
        return result
    return _convert_cupy_override_leaf(args, result)


def normalize_out(out, nout):
    if out is None:
        return (None,) * nout
    out = out if isinstance(out, tuple) else (out,)
    if len(out) != nout:
        raise ValueError(f"expected {nout} output arrays")
    return out


def normalize_call(args, kwargs, nin, nout):
    """Separate outputs without inspecting or converting array objects."""
    kwargs = kwargs.copy()
    if len(args) not in (nin, nin + nout):
        raise TypeError(f"expected {nin} inputs or {nin + nout} inputs and outputs")
    if len(args) > nin:
        if "out" in kwargs:
            raise ValueError("cannot specify argument 'out' as both positional and keyword")
        kwargs["out"] = args[nin:]
        args = args[:nin]
    if "out" in kwargs:
        kwargs["out"] = normalize_out(kwargs["out"], nout)
    return args, kwargs


def dispatch_override(ufunc, args, kwargs, method="__call__"):
    """Negotiate distinct operand types in NEP-13 precedence order."""
    candidates = []
    seen = set()
    seen_override = False
    for operand in args + kwargs.get("out", ()):
        cls = type(operand)
        if cls in seen:
            continue
        seen.add(cls)
        hook = getattr(cls, "__array_ufunc__", NO_OVERRIDE)
        if hook is NO_OVERRIDE:
            continue
        if hook is None:
            raise TypeError(f"{cls.__name__} does not support ufuncs (__array_ufunc__=None)")
        if hook is np.ndarray.__array_ufunc__ or _is_cupy_default_hook(hook):
            continue
        seen_override = True
        candidates.append((operand, hook))
    while candidates:
        position = next(
            i
            for i, (operand, _) in enumerate(candidates)
            if not any(
                type(other) is not type(operand) and issubclass(type(other), type(operand))
                for other, _ in candidates
            )
        )
        operand, hook = candidates.pop(position)
        token = _override_call.set(ufunc)
        try:
            result = hook(operand, ufunc, method, *args, **kwargs)
        finally:
            _override_call.reset(token)
        if result is not NotImplemented:
            return result
    if seen_override:
        raise TypeError(f"all operands returned NotImplemented for {ufunc.__name__}")
    return NO_OVERRIDE


def _is_cupy_default_hook(hook):
    cupy = sys.modules.get("cupy")
    return cupy is not None and hook is cupy.ndarray.__array_ufunc__


def _convert_cupy_override_leaf(args, result):
    cupy = sys.modules.get("cupy")
    if cupy is None or not any(isinstance(arg, cupy.ndarray) for arg in args):
        return result
    from cuda.core.utils import StridedMemoryView

    def convert(value):
        return cupy.from_dlpack(value) if isinstance(value, StridedMemoryView) else value

    if isinstance(result, tuple):
        return tuple(convert(value) for value in result)
    return convert(result)
