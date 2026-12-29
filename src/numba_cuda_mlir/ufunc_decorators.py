# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause

from numba_cuda_mlir.decorators import _check_conflicting_annotations


def vectorize(ftylist_or_function=(), target="cuda", **kws):
    """vectorize(ftylist_or_function=(), target='cuda', identity=None, **kws)

    A decorator that creates a NumPy-like ufunc object using Numba compiled
    code. When no signatures are given, compilation/specialization occurs
    lazily at call time.
    """
    function = ftylist_or_function if callable(ftylist_or_function) else None
    if isinstance(ftylist_or_function, str):
        ftylist = [ftylist_or_function]
    elif function is not None or ftylist_or_function is None:
        ftylist = ()
    else:
        ftylist = tuple(ftylist_or_function)

    identity = kws.pop("identity", None)
    cache = kws.pop("cache", False)

    def wrap(func):
        if target != "cuda":
            raise ValueError(f"Unsupported target: {target}")
        from numba_cuda_mlir.vectorizers import CUDAUFuncDispatcher

        dispatcher = CUDAUFuncDispatcher(
            func, identity=identity, cache=cache, targetoptions=kws.copy()
        )
        if ftylist:
            _check_conflicting_annotations(func, allow_opt_out=False)
            for sig in ftylist:
                dispatcher.add(sig)
            dispatcher.disable_compile()
        return dispatcher

    return wrap(function) if function is not None else wrap
