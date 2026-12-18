# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda.experimental import consteval, current_target_options
from numba_cuda_mlir.errors import TypingError
from numba_cuda_mlir.experimental.host import host_jit
from numba_cuda_mlir.extending import overload, typing_registry
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.core.errors import ArgumentBindingError
from numba_cuda_mlir.numba_cuda.misc.special import literally
import numpy as np
import pytest


def test_inlined_callee_consteval_loop():
    """Test that a consteval loop in an inlined callee compiles and runs."""
    n = 4

    @cuda.jit(device=True, inline=True)
    def fill(out, base):
        for i in consteval(range(n)):
            out[i] = base + i

    @cuda.jit
    def kernel(out):
        fill(out, 10)

    out = np.zeros(8, dtype=np.int32)
    kernel[1, 1](out)
    np.testing.assert_array_equal(out, [10, 11, 12, 13, 0, 0, 0, 0])


def test_inlined_callee_keyword_only_default():
    """Test that a transformed inlined callee keeps its keyword-only default."""

    @cuda.jit(device=True, inline=True)
    def fill(out, *, base=7):
        out[0] = consteval(1) + base

    @cuda.jit
    def kernel(out):
        fill(out)

    out = np.zeros(1, dtype=np.int32)
    kernel[1, 1](out)
    assert out[0] == 8


def test_inlined_callee_sees_caller_target_options():
    """Test that current_target_options() in nested inlined callees is the kernel's."""

    @cuda.jit(device=True, inline=True, fastmath=False)
    def inner(out):
        out[1] = consteval(1 if current_target_options().get("fastmath") else 0)

    @cuda.jit(device=True, inline=True, fastmath=False)
    def outer(out):
        out[0] = consteval(1 if current_target_options().get("fastmath") else 0)
        inner(out)

    @cuda.jit(fastmath=True)
    def kernel(out):
        outer(out)

    out = np.zeros(2, dtype=np.int32)
    kernel[1, 1](out)
    np.testing.assert_array_equal(out, [1, 1])


def _inlined_and_called(body):
    """Return the same device function compiled to be inlined and to be called."""
    return cuda.jit(device=True, inline=True)(body), cuda.jit(device=True)(body)


def _assert_inlined_matches_called(kernel, *args):
    """Run a kernel that writes the inlined result to out[0] and the called one to out[1]."""
    out = np.zeros(2, dtype=np.int64)
    kernel[1, 1](out, *args)
    assert out[0] == out[1]


def test_inlined_callee_keyword_argument_types_match_call():
    """Test that a keyword argument resolves as it does in a call."""

    def body(out, i, v):
        out[i] = consteval(v.bitwidth)

    inlined, called = _inlined_and_called(body)

    @cuda.jit
    def kernel(out, a):
        inlined(out, 0, v=a * 2)
        called(out, 1, v=a * 2)

    _assert_inlined_matches_called(kernel, np.float32(1.5))


def test_inlined_callee_consteval_block_reads_parameter():
    """Test that a with consteval() block reads a parameter as it does in a call."""

    def body(out, i, v):
        with consteval():
            width = v.bitwidth
        out[i] = consteval(width)

    inlined, called = _inlined_and_called(body)

    @cuda.jit
    def kernel(out, a):
        inlined(out, 0, a * 2)
        called(out, 1, a * 2)

    _assert_inlined_matches_called(kernel, np.float32(1.5))


def test_inlined_callee_argument_from_inlined_call_matches_call():
    """Test that an argument returned by an inlined callee resolves under the kernel's options."""

    @cuda.jit(device=True, inline=True, experimental_ast_transforms=False)
    def widen(a):
        return a * consteval(2.0)

    def body(out, i, v):
        out[i] = consteval(v.bitwidth)

    inlined, called = _inlined_and_called(body)

    @cuda.jit
    def kernel(out, a):
        v = widen(a)
        if a > 0:
            inlined(out, 0, v)
            called(out, 1, v)

    _assert_inlined_matches_called(kernel, np.float32(1.5))


def test_inlined_overload_parameter_matches_call():
    """Test that a parameter in an inline="always" overload resolves as in a called overload."""

    def inlined(x):
        raise NotImplementedError

    def called(x):
        raise NotImplementedError

    def _ol(x):
        def impl(x):
            return consteval(x.bitwidth)

        return impl

    overload(inlined, strict=False, typing_registry=typing_registry, inline="always")(_ol)
    overload(called, strict=False, typing_registry=typing_registry)(_ol)

    @cuda.jit
    def kernel(out, a):
        out[0] = inlined(a)
        out[1] = called(a)

    _assert_inlined_matches_called(kernel, np.float32(1.5))


def test_inlined_overload_sees_caller_target_options():
    """Test that an inline="always" overload has the target options of the function it's
    inlined into.
    """

    def fast(x):
        raise NotImplementedError

    @overload(fast, strict=False, typing_registry=typing_registry, inline="always")
    def _ol_fast(x):
        def impl(x):
            return consteval(1 if current_target_options().get("fastmath") else 0)

        return impl

    @cuda.jit(device=True, inline="never")
    def device(a):
        return fast(a)

    @cuda.jit(fastmath=True)
    def kernel(out, a):
        out[0] = fast(a)
        out[1] = device(a)

    out = np.zeros(2, dtype=np.int64)
    kernel[1, 1](out, np.float32(1.5))
    np.testing.assert_array_equal(out, [1, 0])


def test_host_jit_calls_inlined_overload():
    """Test that a host_jit function compiles a call to an inline="always" overload."""

    def one():
        raise NotImplementedError

    @overload(one, strict=False, typing_registry=typing_registry, inline="always")
    def _ol_one():
        return lambda: 1

    @host_jit
    def function():
        return one()

    assert function() == 1


def test_inlined_callee_omitted_default_matches_call():
    """Test that an omitted default resolves as Omitted, as it does in a call."""

    def body(out, i, n=4):
        out[i] = consteval(isinstance(n, types.Omitted))

    inlined, called = _inlined_and_called(body)

    @cuda.jit
    def kernel(out):
        inlined(out, 0)
        called(out, 1)

    _assert_inlined_matches_called(kernel)


def test_inlined_callee_tuple_splat_matches_call():
    """Test that *consteval() of a tuple parameter expands into arguments as it does in a call."""

    @cuda.jit(device=True)
    def digits(a, b, c):
        return a * 100 + b * 10 + c

    def body(out, i, extra):
        out[i] = digits(*consteval(extra))

    inlined, called = _inlined_and_called(body)

    @cuda.jit
    def kernel(out, a):
        inlined(out, 0, (a, a + 1, a + 2))
        called(out, 1, (a, a + 1, a + 2))

    _assert_inlined_matches_called(kernel, 1)


def test_inlined_callee_call_sites_resolve_separately():
    """Test that calls to one callee with different argument types each resolve their own."""

    def body(out, i, v):
        out[i] = consteval(isinstance(v, types.Integer))

    inlined, called = _inlined_and_called(body)

    @cuda.jit
    def kernel(out, x, n):
        inlined(out, 0, x)
        inlined(out, 1, n)
        called(out, 2, x)
        called(out, 3, n)

    out = np.zeros(4, dtype=np.int64)
    kernel[1, 1](out, np.float32(1.5), np.int64(2))
    np.testing.assert_array_equal(out[:2], out[2:])
    assert out[0] != out[1]


def test_nested_inlined_callee_parameter_types_match_call():
    """Test that a callee inlined inside another inlined callee resolves as in a call."""

    def body(out, i, v):
        out[i] = consteval(v.bitwidth)

    inner, called = _inlined_and_called(body)

    @cuda.jit(device=True, inline=True)
    def outer(out, i, a):
        inner(out, i, a * 2)

    @cuda.jit
    def kernel(out, a):
        outer(out, 0, a)
        called(out, 1, a * 2)

    _assert_inlined_matches_called(kernel, np.float32(1.5))


def test_inlined_callee_literally_matches_call():
    """Test that literally() on a parameter gives the same result inlined and called."""

    def body(out, i, n):
        literally(n)
        out[i] = consteval(isinstance(n, types.IntegerLiteral))

    inlined, called = _inlined_and_called(body)

    @cuda.jit
    def kernel(out, n):
        inlined(out, 0, n)
        called(out, 1, n)

    _assert_inlined_matches_called(kernel, 3)


def test_inlined_callee_untyped_argument_raises_typing_error():
    """Test that an argument that fails to type raises the caller's typing error."""

    @cuda.jit(device=True, inline=True)
    def fill(out, v):
        out[0] = consteval(v.bitwidth)

    @cuda.jit
    def kernel(out):
        fill(out, out.no_such_attribute)

    with pytest.raises(TypingError, match="Unknown attribute 'no_such_attribute'"):
        kernel.compile("void(int64[:])")


def test_inlined_callee_imprecise_argument_raises_typing_error_at_call():
    """Test that an argument whose type stays imprecise raises a typing error at the call."""

    @cuda.jit(device=True, inline=True)
    def fill(out, v):
        out[0] = consteval(v.bitwidth)

    @cuda.jit
    def kernel(out):
        fill(out, [])

    with pytest.raises(
        TypingError, match="Cannot determine the argument types of the call to fill"
    ) as excinfo:
        kernel.compile("void(int64[:])")
    assert "fill(out, [])" in str(excinfo.value)


def test_inlined_callee_binding_error_points_at_call():
    """Test that a call that does not bind to a parameter-reading callee raises at the call."""

    @cuda.jit(device=True, inline=True)
    def width(a, b):
        return a + consteval(b.bitwidth)

    @cuda.jit
    def kernel(out):
        out[0] = width(out[0], 1, 2)

    with pytest.raises(ArgumentBindingError) as excinfo:
        kernel.compile("void(int64[:])")
    assert "width(out[0], 1, 2)" in str(excinfo.value)


def test_caller_option_controls_transform():
    """Test that the kernel's experimental_ast_transforms decides whether a callee is transformed."""
    n = 2

    @cuda.jit(device=True, inline=True, experimental_ast_transforms=False)
    def callee_off(out):
        for i in consteval(range(n)):
            out[i] = 1

    @cuda.jit(experimental_ast_transforms=True)
    def kernel_on(out):
        callee_off(out)

    out = np.zeros(2, dtype=np.int32)
    kernel_on[1, 1](out)
    np.testing.assert_array_equal(out, [1, 1])

    @cuda.jit(device=True, inline=True, experimental_ast_transforms=True)
    def callee_on(out):
        for i in consteval(range(n)):
            out[i] = 1

    @cuda.jit(experimental_ast_transforms=False)
    def kernel_off(out):
        callee_on(out)

    with pytest.raises(TypingError, match="consteval"):
        kernel_off.compile("void(int32[:])")


def test_typed_inlinee_is_not_compiled():
    """Test that typing a caller doesn't compile an inlined callee on its own."""

    @cuda.jit(device=True, inline=True)
    def fill(out, v):
        out[0] = consteval(v.bitwidth)

    @cuda.jit
    def kernel(out, a):
        fill(out, a * 2)

    kernel.compile("void(int64[:], float32)")
    assert not fill.overloads


def test_inlined_callee_argument_from_never_inlined_callee():
    """Test that a callee that is never inlined still compiles normally when its caller is
    partially typed.
    """

    @cuda.jit(device=True, inline=False, experimental_ast_transforms=False)
    def sum_prefix(values, count):
        count = literally(count)
        total = 0.0
        for i in range(count):
            total += values[i]
        return total

    @cuda.jit(device=True, inline=True)
    def first(values):
        if consteval(values.ndim == 1):
            return values[0]
        return values[0, 0]

    @cuda.jit
    def kernel(out, values):
        out[0] = sum_prefix(values, 2) + first(values)

    out = np.zeros(1)
    kernel[1, 1](out, np.array([1.0, 2.0]))
    assert out[0] == 4.0


def test_inlined_callee_argument_from_recursive_callee():
    """Test that an argument returned by a self-recursive callee compiles that callee."""

    @cuda.jit(device=True, inline=True)
    def gcd(a, b):
        if b == 0:
            return a
        return gcd(b, a % b)

    @cuda.jit(device=True, inline=True)
    def store(out, value):
        if consteval(out.ndim == 1):
            out[0] = value
        else:
            out[0, 0] = value

    @cuda.jit
    def kernel(out, a, b):
        store(out, gcd(a, b))

    out = np.zeros(1, dtype=np.int64)
    kernel[1, 1](out, 12, 8)
    assert out[0] == 4
