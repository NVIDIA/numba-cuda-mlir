# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys

import numpy as np
import pytest

from numba_cuda_mlir import types
from numba_cuda_mlir.experimental import host
from numba_cuda_mlir.numba_cuda.core.errors import TypingError


@host.host_jit
def square(x):
    return x * x


def test_default_global_and_module_calls_in_loop(monkeypatch):
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "square", host.host_jit(square.py_func))

    @host.host_jit
    def caller(n):
        total = 0
        for i in range(n):
            total += square(i) + module.square(i)
        return total

    assert caller(0) == 0
    assert caller(5) == 60


@pytest.mark.parametrize("policy", ["never", "always"])
def test_nested_specializations_and_return_types(policy):
    @host.host_jit(inline=policy)
    def twice(x):
        if x < 0:
            return -x
        return x + x

    @host.host_jit
    def outer(x):
        return twice(twice(x))

    for value, expected in (
        (np.int32(-3), 6),
        (np.float32(1.5), 6.0),
        (np.float64(2.5), 10.0),
    ):
        assert outer(value) == expected


@pytest.mark.parametrize("policy", ["never", "always"])
@pytest.mark.parametrize("literal", [True, False])
def test_composed_boolean_literal_identity(policy, literal):
    @host.host_jit(inline=policy)
    def predicate(x):
        return x > 0

    @host.host_jit
    def caller(x):
        return predicate(x) is literal

    assert caller(1) is literal
    assert caller(0) is (not literal)


@pytest.mark.parametrize("policy", ["never", "always"])
def test_annotated_native_argument_narrowing(policy):
    @host.host_jit(inline=policy)
    def callee(x: types.int32):
        return x + 1

    @host.host_jit
    def caller(x):
        return callee(x)

    assert caller(2**32 + 3) == 4


@pytest.mark.parametrize("policy", ["never", "always"])
def test_annotated_native_return_narrowing(policy):
    @host.host_jit(inline=policy)
    def callee(x: types.int64) -> types.int32:
        return x

    @host.host_jit
    def caller(x):
        return callee(x) + 1

    assert caller(2**32 + 3) == 4


@pytest.mark.parametrize("policy", ["never", "always"])
def test_explicit_native_signature_rejects_unlisted_arguments(policy):
    @host.host_jit(types.float32(types.float32), inline=policy)
    def callee(x):
        return x * 2

    @host.host_jit
    def caller(x):
        return callee(x)

    with pytest.raises((TypingError, TypeError)):
        caller(np.float64(1.5))
    assert caller(np.float32(1.5)) == 3.0


@pytest.mark.parametrize("policy", ["never", "always"])
def test_annotated_native_integer_rejects_floats(policy):
    @host.host_jit(inline=policy)
    def callee(x: types.int32):
        return x + 1

    @host.host_jit
    def caller(x):
        return callee(x)

    for value in (1.5, np.float32(1.5), np.nan, np.inf):
        with pytest.raises((TypingError, TypeError)):
            caller(value)
    assert caller(3) == 4


def test_same_named_functions_keep_captures_separate():
    def make(offset):
        @host.host_jit
        def shifted(x):
            return x + offset

        return shifted

    first, second = make(1), make(2)

    @host.host_jit
    def caller(x):
        return first(x) + second(x)

    assert caller(3) == 9


def test_diamond_calls_share_transitive_dependency():
    @host.host_jit
    def square(x):
        return x * x

    @host.host_jit
    def left(x):
        return square(x) + 1

    @host.host_jit
    def right(x):
        return square(x) + 2

    @host.host_jit
    def caller(x):
        return left(x) + right(x) + left(x)

    assert caller(3) == 31


@pytest.mark.parametrize("kind", ["keyword", "arity", "argument", "return"])
def test_invalid_composed_calls(kind):
    callee = host.host_jit(lambda x: (x, x) if kind == "return" else x)
    if kind == "keyword":

        def caller(x):
            return callee(x=x)
    elif kind == "arity":

        def caller(x):
            return callee(x, x)
    elif kind == "argument":

        def caller(x):
            return callee((x, x))
    else:

        def caller(x):
            return callee(x)

    with pytest.raises((TypingError, TypeError)):
        host.host_jit(caller)(1)


def test_cold_deep_call_chain():
    def step(previous):
        @host.host_jit
        def wrapper(x):
            return previous(x) + 1

        return wrapper

    root = host.host_jit(lambda x: x)
    for _ in range(64):
        root = step(root)

    recursion_limit = sys.getrecursionlimit()
    assert root(0) == 64
    assert root(1) == 65
    assert sys.getrecursionlimit() == recursion_limit
