# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from numba_cuda_mlir import types
from numba_cuda_mlir.experimental import host
from numba_cuda_mlir.numba_cuda.core.errors import TypingError


@pytest.mark.parametrize("policy", ["never", "always"])
def test_self_recursion_infers_widened_return(policy):
    @host.host_jit(inline=policy)
    def half_steps(n):
        if n <= 0:
            return 0
        return half_steps(n - 1) + 0.5

    assert half_steps(7) == 3.5
    assert half_steps(0) == 0.0


@pytest.mark.parametrize("policy", ["never", "always"])
@pytest.mark.parametrize("odd_first", [False, True])
def test_mutual_recursion_can_link_from_either_entry(policy, odd_first):
    @host.host_jit(inline=policy)
    def even(n):
        return odd(n - 1) if n else True

    @host.host_jit(inline=policy)
    def odd(n):
        return even(n - 1) if n else False

    first, second = (odd, even) if odd_first else (even, odd)
    assert first(8) is (not odd_first)

    assert second(8) is odd_first
    assert first(7) is odd_first
    assert second(7) is (not odd_first)

    @host.host_jit
    def caller(n):
        return even(n) == odd(n + 1)

    assert caller(13) is True


def test_eager_self_recursion():
    @host.host_jit(types.int64(types.int64))
    def factorial(n):
        return n * factorial(n - 1) if n > 1 else 1

    assert factorial(6) == 720


def test_uninferable_recursion_can_retry_after_callee_replacement():
    @host.host_jit
    def first(n):
        return second(n)

    @host.host_jit
    def second(n):
        return first(n)

    for entry in (first, second):
        with pytest.raises(
            TypingError, match="cannot infer return type of recursive host_jit call"
        ):
            entry(0)

    second = host.host_jit(lambda n: n + 1)
    assert first(3) == 4


def test_concurrent_cold_calls_into_recursive_overloads():
    @host.host_jit
    def even(n):
        return odd(n - 1) + 1 if n else 0.5

    @host.host_jit
    def odd(n):
        return even(n - 1) + 1 if n else 0.5

    barrier = Barrier(4)

    def call(entry_and_type):
        entry, dtype = entry_and_type
        barrier.wait()
        return entry(dtype(4))

    cases = [(entry, dtype) for entry in (even, odd) for dtype in (np.int32, np.int64)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(call, cases)) == [4.5, 4.5, 4.5, 4.5]
    for entry, dtype in cases:
        assert entry(dtype(5)) == 5.5


def test_deep_mutual_recursion_with_one_base_case():
    # Only the last body has a base case. Its type must reach the first
    # through the suspended callers before the closing edge can be lowered.
    size = 64
    namespace = {}
    for index in range(size):
        successor = (index + 1) % size
        expression = f"1 + step{successor}(n - 1)"
        if index == size - 1:
            expression += " if n > 0 else 0"
        name = f"step{index}"
        exec(f"def {name}(n): return {expression}", namespace)
        namespace[name] = host.host_jit(namespace[name])

    limit = sys.getrecursionlimit()
    assert namespace["step0"](2 * size - 1) == 2 * size - 1
    assert namespace["step32"](size - 33) == size - 33
    assert sys.getrecursionlimit() == limit
