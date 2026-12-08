# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
from concurrent.futures import ThreadPoolExecutor

import pytest

from numba_cuda_mlir._mlir import execution_engine
from numba_cuda_mlir.experimental import host
from numba_cuda_mlir.runtime_errors import ErrorCode


@pytest.mark.parametrize("policy", ["never", "always"])
@pytest.mark.parametrize("failure", ["division", "range", "overflow", "none"])
def test_nested_errors_stop_caller_and_recover(policy, failure, monkeypatch):
    reported_errors = []
    callbacks = []
    register_runtime = execution_engine.ExecutionEngine.register_runtime

    def register_error_probe(engine, name, callback):
        if name == "host_scalar_error":
            report_error = callback

            @ctypes.CFUNCTYPE(None, ctypes.c_int32)
            def record_error(code):
                reported_errors.append(code)
                report_error(code)

            callbacks.append(record_error)
            callback = record_error
        register_runtime(engine, name, callback)

    monkeypatch.setattr(execution_engine.ExecutionEngine, "register_runtime", register_error_probe)

    @host.host_jit(inline=policy)
    def leaf(x):
        if failure == "range":
            total = 0
            for i in range(0, 6, x):
                total += i
            return total
        if failure == "overflow":
            return x // -1
        if failure == "none":
            value = 12 // x
            return
        return 12 // x

    @host.host_jit
    def middle(x):
        return leaf(x)

    @host.host_jit
    def caller(x, call_middle, probe):
        if call_middle:
            middle(x)
        # Observe this error report directly: the runtime preserves the first
        # error even if a broken checked exit lets execution continue here.
        if x == 0 or x == -(2**63):
            return 1 // (x - x) if failure == "overflow" else probe // -1
        return 42

    error = (
        ValueError
        if failure == "range"
        else OverflowError
        if failure == "overflow"
        else ZeroDivisionError
    )
    invalid = -(2**63) if failure == "overflow" else 0
    downstream_code = (
        ErrorCode.ZERO_DIVISION if failure == "overflow" else ErrorCode.SIGNED_DIVISION_OVERFLOW
    )
    downstream_error = ZeroDivisionError if failure == "overflow" else OverflowError
    with pytest.raises(downstream_error):
        caller(invalid, False, -(2**63))
    assert reported_errors == [downstream_code]
    reported_errors.clear()

    with pytest.raises(error):
        caller(invalid, True, -(2**63))
    assert downstream_code not in reported_errors

    assert caller(2, True, -(2**63)) == 42


def test_recursive_error_propagates_and_next_call_recovers():
    @host.host_jit
    def divide(n, divisor):
        if n == 0:
            return 12 // divisor
        return divide(n - 1, divisor) + 1

    with pytest.raises(ZeroDivisionError):
        divide(10, 0)
    assert divide(10, 2) == 16


def test_native_call_errors_are_thread_local():
    @host.host_jit
    def divide(x):
        return 12 // x

    @host.host_jit
    def caller(x):
        return divide(x) + 1

    assert caller(2) == 7

    def run(x):
        try:
            return caller(x)
        except ZeroDivisionError:
            return "zero"

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(run, [0, 2, 3, 0, 4, 2])) == ["zero", 7, 5, "zero", 4, 7]
