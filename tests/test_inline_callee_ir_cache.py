# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda import literal_unroll

GLOBAL_SCALE = 2.0


def test_global_change_recompiles_inlined_callee():
    global GLOBAL_SCALE
    GLOBAL_SCALE = 2.0
    try:

        @cuda.jit(device=True, inline="always")
        def callee(x):
            return x * GLOBAL_SCALE

        @cuda.jit
        def kernel(a):
            a[0] = callee(a[0])

        a = np.ones(1, dtype=np.float64)
        kernel[1, 1](a)
        assert a[0] == 2.0

        GLOBAL_SCALE = 10.0
        b = np.ones(1, dtype=np.float32)
        kernel[1, 1](b)
        assert b[0] == 10.0

        GLOBAL_SCALE = 20.0
        kernel.recompile()
        c = np.ones(1, dtype=np.float64)
        kernel[1, 1](c)
        assert c[0] == 20.0
    finally:
        GLOBAL_SCALE = 2.0


def test_closure_cell_change_recompiles_inlined_callee():
    def make_callee():
        c = 3.0

        @cuda.jit(device=True, inline="always")
        def callee(x):
            return x + c

        def set_c(value):
            nonlocal c
            c = value

        return callee, set_c

    callee, set_c = make_callee()

    @cuda.jit
    def kernel(a):
        a[0] = callee(a[0])

    a = np.zeros(1, dtype=np.float64)
    kernel[1, 1](a)
    assert a[0] == 3.0

    set_c(7.0)
    b = np.zeros(1, dtype=np.float32)
    kernel[1, 1](b)
    assert b[0] == 7.0

    set_c(11.0)
    kernel.recompile()
    c = np.zeros(1, dtype=np.float64)
    kernel[1, 1](c)
    assert c[0] == 11.0


def test_literal_unroll_in_inlined_callee():
    @cuda.jit(device=True, inline="always")
    def callee(x):
        for value in literal_unroll((1, 2.0)):
            x += value
        return x

    @cuda.jit
    def kernel(out, inp):
        out[0] = callee(inp[0])
        out[1] = callee(inp[1])

    inp = np.array([0.5, 1.5], dtype=np.float64)
    out = np.zeros(2, dtype=np.float64)
    kernel[1, 1](out, inp)
    assert out[0] == callee.py_func(inp[0])
    assert out[1] == callee.py_func(inp[1])
