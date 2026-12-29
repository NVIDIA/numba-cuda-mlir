# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import weakref

import numpy as np

from numba_cuda_mlir import cuda


class _Local:
    pass


def test_compile_frees_caller_locals_without_collector():
    def launch():
        local = _Local()

        @cuda.jit
        def kernel(x):
            cuda.atomic.add(x, cuda.grid(1), 1.0)

        kernel[1, 4](np.zeros(4, dtype=np.float32))
        return weakref.ref(local)

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        local_ref = launch()
        assert local_ref() is None
    finally:
        if gc_was_enabled:
            gc.enable()
