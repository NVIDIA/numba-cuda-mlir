# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable, Iterable
from typing import Any, overload

from numba_cuda_mlir.vectorizers import CUDAUFuncDispatcher

from .intrin import *
from .libdevice import *
from .jit import *

@overload
def vectorize(
    ftylist_or_function: Callable[..., Any], target: str = "cuda", **kws: Any
) -> CUDAUFuncDispatcher: ...
@overload
def vectorize(
    ftylist_or_function: Iterable[Any] | None = (), target: str = "cuda", **kws: Any
) -> Callable[[Callable[..., Any]], CUDAUFuncDispatcher]: ...
def syncthreads() -> None: ...
def syncwarp() -> None: ...
def consteval(value: Any) -> Any:
    """
    Force evaluation of an expression at compile time.
    """

def literal_unroll(value: Any) -> Any:
    """
    Unroll a loop at compile time.

    For compile-time range unrolling, use ``consteval`` from
    ``cuda.experimental``:

        >>> from numba_cuda_mlir.cuda.experimental import consteval
        >>> for i in consteval(range(10)):
        ...     array[i] = i
    """
