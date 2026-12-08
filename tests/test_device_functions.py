# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from numba_cuda_mlir import cuda
from numba_cuda_mlir.errors import TypingError
import inspect
import sys
import numpy as np
import pytest

import logging

logging.basicConfig(level=logging.DEBUG)


def test_device_functions():
    @cuda.jit(device=False)
    def bar():
        return cuda.grid(1)

    @cuda.jit(dump=True, print_after_all=False, dump_cubin=False)
    def foo(a: cuda.DeviceNDArray):
        a[0] = bar()

    a = cuda.to_device(np.array([1], dtype=np.int32))
    foo[1, 1, 0, 0](a)
    a = a.copy_to_host()
    print(a)
    assert a[0] == 0


def test_nonvoid_kernel_rejected_before_launch():
    """A kernel with a non-void return type is rejected at compile time."""

    @cuda.jit
    def returns_value(a, out):
        out[0] = a[0]
        return 1

    source, first_line = inspect.getsourcelines(returns_value.py_func)
    return_line = first_line + next(i for i, line in enumerate(source) if "return 1" in line)

    with pytest.raises(TypingError) as excinfo:
        returns_value[1, 1](np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64))
    msg = str(excinfo.value)
    assert "must have void return type" in msg
    assert 'test_device_functions.py", line %d:' % return_line in msg


def test_self_recursion():
    """Self-recursive device function"""

    @cuda.jit(device=True)
    def fib(n):
        if n <= 1:
            return n
        return fib(n - 1) + fib(n - 2)

    @cuda.jit
    def kernel(out):
        out[0] = fib(10)

    out = np.zeros(1, dtype=np.int64)
    kernel[1, 1](out)
    assert out[0] == 55


@pytest.mark.parametrize("odd_first", [False, True])
@pytest.mark.parametrize("inline", ["always", "never"])
def test_mutual_recursion_from_either_entry(odd_first, inline):
    @cuda.jit(device=True, inline=inline)
    def even(n):
        return odd(n - 1) if n else True

    @cuda.jit(device=True, inline=inline)
    def odd(n):
        return even(n - 1) if n else False

    def make_kernel(entry):
        @cuda.jit
        def kernel(values, out):
            i = cuda.grid(1)
            out[i] = entry(values[i])

        return kernel

    values = np.arange(8, dtype=np.int64)
    for entry in (odd, even) if odd_first else (even, odd):
        out = np.empty_like(values)
        make_kernel(entry)[1, values.size](values, out)
        np.testing.assert_array_equal(out, values % 2 == int(entry is odd))


def test_mutual_recursion_retries_callee_after_ancestor_failure(monkeypatch):
    from numba_cuda_mlir import mlir_compiler

    @cuda.jit(device=True, inline="never")
    def even(n):
        return odd(n - 1) if n else True

    @cuda.jit(device=True, inline="never")
    def odd(n):
        return even(n - 1) if n else False

    @cuda.jit
    def call_even(values, out):
        i = cuda.grid(1)
        out[i] = even(values[i])

    @cuda.jit
    def call_odd(values, out):
        i = cuda.grid(1)
        out[i] = odd(values[i])

    compile_mlir = mlir_compiler.compile_mlir
    odd_compilations = 0
    fail_ancestor = True

    def fail_even_once(pyfunc, return_type, args, targetoptions):
        nonlocal odd_compilations, fail_ancestor
        cres = compile_mlir(pyfunc, return_type, args, targetoptions)
        if pyfunc is odd.py_func:
            odd_compilations += 1
        if pyfunc is even.py_func and fail_ancestor:
            fail_ancestor = False
            raise RuntimeError("injected recursive ancestor compilation failure")
        return cres

    values = np.arange(8, dtype=np.int64)
    out = np.empty_like(values)
    monkeypatch.setattr(mlir_compiler, "compile_mlir", fail_even_once)
    with pytest.raises(RuntimeError, match="injected recursive ancestor compilation failure"):
        call_even[1, values.size](values, out)

    call_odd[1, values.size](values, out)
    np.testing.assert_array_equal(out, values % 2)
    call_even[1, values.size](values, out)
    np.testing.assert_array_equal(out, values % 2 == 0)

    # Correct output alone does not prove the failed ancestor's callee was retried.
    assert odd_compilations == 2


def test_recursive_module_calls_with_different_signatures(monkeypatch):
    module = sys.modules[__name__]

    @cuda.jit(device=True, inline="never")
    def even(n):
        return module.parity_odd(n - 1, False) if n else True

    @cuda.jit(device=True, inline="never")
    def odd(n, base):
        return module.parity_even(n - 1) if n else base

    monkeypatch.setattr(module, "parity_even", even, raising=False)
    monkeypatch.setattr(module, "parity_odd", odd, raising=False)

    @cuda.jit
    def kernel(values, out):
        i = cuda.grid(1)
        out[i] = even(values[i])

    values = np.arange(8, dtype=np.int64)
    out = np.empty_like(values)
    kernel[1, values.size](values, out)
    np.testing.assert_array_equal(out, values % 2 == 0)


def test_none_equality_in_device_func():
    """Device function that compares a value against None."""

    @cuda.jit(device=True)
    def maybe_default(x):
        z = None
        if x == z:
            return -1
        return x

    @cuda.jit
    def kernel(out):
        out[0] = maybe_default(10)

    out = np.zeros(1, dtype=np.int64)
    kernel[1, 1](out)
    assert out[0] == 10


def test_factory_device_functions_keep_captures_separate():
    def make_leaf(offset):
        @cuda.jit(device=True, inline="never")
        def leaf(value):
            return value + offset

        return leaf

    first = make_leaf(3)
    second = make_leaf(5)

    @cuda.jit
    def kernel(out):
        out[0] = second(first(0))

    out = np.zeros(1, dtype=np.int64)
    kernel[1, 1](out)
    assert out[0] == 8


def test_native_optimization_preserves_device_composition():
    from numba_cuda_mlir import types
    from numba_cuda_mlir.mlir_optimization import optimize

    @cuda.jit(device=True, inline="never")
    def increment(value):
        return value + 1

    @cuda.jit
    def first(out):
        out[0] = increment(out[1])

    out = np.array([0, 41], dtype=np.int64)
    first[1, 1](out)
    assert out[0] == 42

    # Native code generation must not consume the reusable source specialization.
    optimize(increment.overloads[(types.int64,)].cres)

    @cuda.jit
    def second(out):
        out[0] = increment(out[1]) + 1

    second[1, 1](out)
    assert out[0] == 43


def test_default_argument_placements_use_distinct_device_symbols():
    @cuda.jit(device=True, inline="never")
    def combine(a=2, b=10):
        return a * 100 + b

    @cuda.jit
    def kernel(out, x):
        out[0] = combine(x)
        out[1] = combine(b=x)

    out = np.zeros(2, dtype=np.int64)
    kernel[1, 1](out, np.int64(5))
    assert out[0] == 510
    assert out[1] == 205


def test_recompiled_device_function_keeps_distinct_symbol_generation():
    @cuda.jit(device=True, inline="never")
    def leaf(x):
        return x + 1

    @cuda.jit(device=True, inline="never")
    def left(x):
        return leaf(x) * 2

    @cuda.jit(device=True, inline="never")
    def right(x):
        return leaf(x) * 3

    @cuda.jit
    def warm_left(out, x):
        out[0] = left(x)

    @cuda.jit
    def combined(out, x):
        out[0] = left(x) + right(x)

    out = np.zeros(1, dtype=np.int64)
    warm_left[1, 1](out, np.int64(4))
    assert out[0] == 10

    leaf.recompile()

    combined[1, 1](out, np.int64(4))
    assert out[0] == 25


def test_inherited_callbacks_are_scoped_per_specialization_and_not_cached():
    from numba_cuda_mlir.caching import MLIRCacheImpl
    from numba_cuda_mlir.numba_cuda.cudadrv.linkable_code import CUSource

    setup_calls = []
    source = CUSource(
        'extern "C" __device__ int linked_inc(int x) { return x + 1; }',
        setup_callback=lambda module: setup_calls.append(module),
    )
    linked_inc = cuda.declare_device("linked_inc", "int32(int32)", abi="c", link=[source])

    @cuda.jit(device=True, inline="never")
    def call_linked(x):
        return linked_inc(x)

    @cuda.jit
    def kernel(out, x):
        if out.ndim == 1:
            out[0] = call_linked(x)
        else:
            out[0, 0] = x + 2

    out_1d = np.zeros(1, dtype=np.int32)
    kernel[1, 1](out_1d, np.int32(41))
    assert out_1d[0] == 42
    assert len(setup_calls) == 1

    out_2d = np.zeros((1, 1), dtype=np.int32)
    kernel[1, 1](out_2d, np.int32(41))
    assert out_2d[0, 0] == 43
    assert len(setup_calls) == 1

    cache_impl = MLIRCacheImpl(kernel.py_func)
    linked_cres = next(cres for sig, cres in kernel.overloads.items() if sig[0].ndim == 1)
    plain_cres = next(cres for sig, cres in kernel.overloads.items() if sig[0].ndim == 2)
    assert not cache_impl.check_cachable(linked_cres)
    assert cache_impl.check_cachable(plain_cres)


if __name__ == "__main__":
    test_device_functions()
    test_self_recursion()
    test_none_equality_in_device_func()
