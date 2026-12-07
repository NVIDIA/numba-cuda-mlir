# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause

import inspect
import math
import threading
import warnings
from collections import OrderedDict
from typing import Any
import numpy as np

from numba_cuda_mlir import cuda
from numba_cuda_mlir import _ufunc_storage as storage
from numba_cuda_mlir.numba_cuda import deviceufunc, serialize
from numba_cuda_mlir.numba_cuda.core import sigutils
from numba_cuda_mlir.numba_cuda.core.typeinfer import register_dispatcher
from numba_cuda_mlir.numba_cuda.np.numpy_support import from_dtype
from numba_cuda_mlir.numba_cuda.np.ufunc.ufuncbuilder import parse_identity
from numba_cuda_mlir.numba_cuda.typing import signature


def _normalize_out(out, nout):
    if out is None:
        return (None,) * nout
    out = out if isinstance(out, tuple) else (out,)
    if len(out) != nout:
        raise ValueError(f"expected {nout} output arrays")
    return out


def _normalize_call(args, kwargs, nin, nout):
    kwargs = kwargs.copy()
    if len(args) not in (nin, nin + nout):
        raise TypeError(f"expected {nin} inputs or {nin + nout} inputs and outputs")
    if len(args) > nin:
        if "out" in kwargs:
            raise ValueError("cannot specify argument 'out' as both positional and keyword")
        kwargs["out"] = args[nin:]
        args = args[:nin]
    elif "out" in kwargs:
        kwargs["out"] = _normalize_out(kwargs["out"], nout)
    return args, kwargs


def _coordinates(rank):
    lines = [
        "    __tid__ = __cuda__.grid(1)",
        "    if __tid__ < __count__:",
    ]
    if rank:
        lines.append("        __remaining__ = __tid__")
        for axis in reversed(range(rank)):
            lines += [
                f"        __i{axis}__ = __remaining__ % __shape__[{axis}]",
                f"        __remaining__ = __remaining__ // __shape__[{axis}]",
            ]
    return lines


def _index(rank):
    if rank == 0:
        return "()"
    return ", ".join(f"__i{i}__" for i in range(rank)) + ("," if rank == 1 else "")


class CUDAUFuncDispatcher(serialize.ReduceMixin):
    """
    Invoke the CUDA ufunc specialization for the given inputs.
    """

    def __init__(self, builder):
        self.functions = builder.functions
        self._builder = builder
        self._compile_lock = threading.RLock()
        self._stagers = {}
        self.__name__ = builder.pyfunc.__name__
        self.__doc__ = builder.pyfunc.__doc__
        self.nin = len(inspect.signature(builder.pyfunc).parameters)
        self.nout = 1
        self.nargs = self.nin + self.nout

    def _reduce_states(self):
        return {"builder_state": self._builder._reduce_state()}

    @classmethod
    def _rebuild(cls, builder_state):
        return cls(CUDAVectorize._rebuild(builder_state))

    def __call__(self, *args, **kws) -> Any:
        args, kws = _normalize_call(args, kws, self.nin, self.nout)
        stream = kws.pop("stream", 0)
        out = kws.pop("out", (None,))[0]
        memory_resource = kws.pop("memory_resource", None)
        if kws:
            raise TypeError("unrecognized keywords: %s" % ", ".join(kws))
        with storage.Storage(stream, memory_resource) as owner:
            inputs = [None if storage.is_scalar(arg) else owner.normalize(arg) for arg in args]
            exact_dtypes = tuple(
                np.asarray(arg).dtype if view is None else view.dtype
                for arg, view in zip(args, inputs)
            )
            array_dtypes = tuple(None if view is None else view.dtype for view in inputs)
            argtypes, restype = self._resolve(exact_dtypes, array_dtypes)
            shape = np.broadcast_shapes(*(view.shape for view in inputs if view is not None))
            output = owner.allocate(shape, restype) if out is None else owner.normalize(out)
            storage.validate_output(output, shape, restype)
            count = math.prod(shape)
            if count:
                inputs = [
                    owner.scalar(arg, dtype) if view is None else view
                    for arg, view, dtype in zip(args, inputs, argtypes)
                ]
                inputs = [storage.broadcast(view, shape) for view in inputs]
                storage.validate_aliases(inputs, [output], allow_inplace=True)
                kernel = self._get_stager(argtypes, len(shape))
                kernel.forall(count, stream=owner.stream)(*inputs, output, shape, count)
        return output if out is None else out

    def reduce(self, arg, stream=0, **kws) -> Any:
        if self.nin != 2:
            raise ValueError("reduce only supported for binary ufuncs")
        out = _normalize_out(kws.pop("out", None), self.nout)[0]
        memory_resource = kws.pop("memory_resource", None)
        if kws:
            raise TypeError("unrecognized keywords: %s" % ", ".join(kws))
        with storage.Storage(stream, memory_resource) as owner:
            view = owner.normalize(arg)
            if len(view.shape) != 1:
                raise ValueError("reduce requires a 1-D GPU array")
            n = view.shape[0]
            if n == 0:
                raise TypeError("Reduction on an empty array.")
            argtypes, restype = self._resolve((view.dtype, view.dtype))
            if restype != view.dtype:
                raise TypeError("reduce requires matching input and return dtypes")
            output = owner.allocate((), restype) if out is None else owner.normalize(out)
            storage.validate_output(output, (), restype)
            src = view
            if n > 1:
                kernel = self._get_stager(argtypes, 1)
                scratch = owner.allocate((n // 2,), restype)
                tails = []
                while n > 1:
                    # numba-cuda folds each odd tail in after its even prefix.
                    if n % 2:
                        tails.append(storage.slice_1d(src, n - 1, 1))
                    half = n // 2
                    left = storage.slice_1d(src, 0, half)
                    right = storage.slice_1d(src, half, half)
                    dst = left if src is scratch else scratch
                    kernel.forall(half, stream=owner.stream)(left, right, dst, (half,), half)
                    src = scratch
                    n = half
                if tails:
                    first = storage.slice_1d(scratch, 0, 1)
                    apply_tail = kernel.forall(1, stream=owner.stream)
                    for tail in reversed(tails):
                        apply_tail(first, tail, first, (1,), 1)
            if output.ptr != src.ptr:
                storage.copy_element(output.ptr, src.ptr, restype.itemsize, owner.stream)
        return output if out is None else out

    def _get_stager(self, argtypes, rank):
        with self._compile_lock:
            key = (argtypes, rank)
            kernel = self._stagers.get(key)
            if kernel is None:
                names = ["a%d" % i for i in range(self.nin)]
                lines = ["def __stager__(%s, __out__, __shape__, __count__):" % ", ".join(names)]
                lines += _coordinates(rank)
                idx = _index(rank)
                items = ", ".join("%s[%s]" % (name, idx) for name in names)
                lines.append("        __out__[%s] = __core__(%s)" % (idx, items))
                glbl = self._builder._get_globals(self.functions[argtypes][1])
                exec("\n".join(lines), glbl)
                kernel = cuda.jit(glbl["__stager__"])
                self._stagers[key] = kernel
            return kernel

    def _ensure_specialization(self, dtypes):
        if dtypes in self.functions or not self._builder._can_compile:
            return
        self._builder.add(tuple(from_dtype(dtype) for dtype in dtypes))

    def _resolve(self, exact_dtypes, array_dtypes=None):
        with self._compile_lock:
            self._ensure_specialization(exact_dtypes)
            argtypes = deviceufunc.resolve_signature(
                self.functions,
                exact_dtypes if array_dtypes is None else array_dtypes,
                exact_dtypes,
            )
            restype, _ = self.functions[argtypes]
        return argtypes, restype


class CUDAVectorize:
    def __init__(self, func, identity=None, cache=False, targetoptions=None):
        if cache:
            raise TypeError("caching is not supported")
        for opt in targetoptions or {}:
            if opt == "nopython":
                warnings.warn(
                    "nopython kwarg for cuda target is redundant",
                    RuntimeWarning,
                )
            else:
                raise KeyError(
                    f"Unrecognized options. cuda vectorize target does not support option: '{opt}'"
                )
        self.py_func = func
        self._identity = identity
        self.identity = parse_identity(identity)
        self._can_compile = True
        self.functions = OrderedDict()
        self._signatures = OrderedDict()

    @property
    def pyfunc(self):
        return self.py_func

    def disable_compile(self):
        self._can_compile = False

    def add(self, sig=None):
        args, return_type = sigutils.normalize_signature(sig)
        devfnsig = signature(return_type, *args)
        corefn = cuda.jit(device=True, inline="always", annotations_as_signatures=False)(
            self.pyfunc
        )
        with register_dispatcher(corefn):
            cres = corefn._compile_as_device_callee(devfnsig)
        corefn.disable_compile()
        restype = cres.signature.return_type
        argdtypes = tuple(deviceufunc.to_dtype(t) for t in args)
        resdtype = deviceufunc.to_dtype(restype)
        self.functions[argdtypes] = (resdtype, corefn)
        self._signatures[argdtypes] = devfnsig

    def _get_globals(self, corefn):
        glbl = self.pyfunc.__globals__.copy()
        glbl.update({"__cuda__": cuda, "__core__": corefn})
        return glbl

    def build_ufunc(self):
        return CUDAUFuncDispatcher(self)

    def _reduce_state(self):
        return {
            "pyfunc": self.pyfunc,
            "identity": self._identity,
            "can_compile": self._can_compile,
            "signatures": tuple(self._signatures.values()),
        }

    @classmethod
    def _rebuild(cls, state):
        builder = cls(state["pyfunc"], identity=state["identity"])
        for sig in state["signatures"]:
            builder.add(sig)
        if not state["can_compile"]:
            builder.disable_compile()
        return builder
