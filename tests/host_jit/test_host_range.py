# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from numba_cuda_mlir.experimental.host import host_jit


@pytest.mark.parametrize(
    "args",
    [
        (0, 10, 2),
        (10, -3, -2),
        (3, 1, 1),
        (2**63 - 2, 2**63 - 1, 2),
        (-(2**63) + 1, -(2**63), -2),
        (-(2**63), 2**63 - 1, 2**63 - 1),
        (2**63 - 1, -(2**63), -(2**63)),
        (np.int8(-128), np.int8(127), np.int8(1)),
        (np.int8(127), np.int8(-128), np.int8(-1)),
        (np.uint64(0), np.uint64(2**64 - 1), np.uint64(2**63)),
        (np.uint64(2**64 - 1), np.uint64(0), np.uint64(1)),
    ],
)
def test_range_iteration(args):
    @host_jit
    def count(start, stop, step):
        total = 0
        for _ in range(start, stop, step):
            total += 1
        return total

    assert count(*args) == len(range(*(int(value) for value in args)))


def test_range_values_and_errors():
    @host_jit
    def sum_range(start, stop, step):
        total = 0
        for value in range(start, stop, step):
            total += value
        return total

    assert sum_range(np.int8(-128), np.int8(127), np.int8(1)) == -255
    with pytest.raises(ValueError):
        sum_range(0, 10, 0)
    assert sum_range(0, 10, 2) == 20


@pytest.mark.parametrize("args", [(0, 4, 1), (4, -1, -2), (3, 1, 1)])
def test_range_reuse(args):
    @host_jit
    def compute(start, stop, step):
        values = range(start, stop, step)
        total = 0
        for value in values:
            total += value
        for value in values:
            total += value
        for outer in values:
            for inner in values:
                total += outer * inner
        return total

    assert compute(*args) == compute.py_func(*args)


@pytest.mark.parametrize("opt_level", [0, 3])
@pytest.mark.parametrize(
    "args",
    [
        (0, 4, 1),
        (4, -1, -2),
        (3, 3, 1),
        (np.int8(-128), np.int8(127), np.int8(1)),
        (np.uint64(2**64 - 4), np.uint64(2**64 - 1), np.uint64(1)),
    ],
)
def test_range_branch_merge_reuse(opt_level, args):
    @host_jit(opt_level=opt_level)
    def compute(start, stop, step, choose):
        if choose:
            values = range(start, stop, step)
        else:
            values = range(stop, start, step)
        result = 0
        for value in values:
            result = (result * 3 + (value & 255)) & 2147483647
            if value & 1:
                break
        for outer in values:
            if outer & 1:
                continue
            for inner in values:
                result = (result * 5 + ((outer ^ inner) & 255)) & 2147483647
        for value in values:
            result = (result * 7 + (value & 255)) & 2147483647
        return result

    plain_args = tuple(int(value) for value in args)
    for choose in (False, True):
        assert compute(*args, choose) == compute.py_func(*plain_args, choose)


@pytest.mark.parametrize("opt_level", [0, 3])
def test_range_branch_merge_promoted_dtype(opt_level):
    @host_jit(opt_level=opt_level)
    def count(start, stop, step, other_start, other_stop, other_step, choose):
        if choose:
            values = range(start, stop, step)
        else:
            values = range(other_start, other_stop, other_step)
        total = 0
        for value in values:
            total += 1
            if total == 300:
                break
        return total

    args = (
        np.int8(-128),
        np.int8(127),
        np.int8(1),
        np.int64(-(2**63)),
        np.int64(2**63 - 1),
        np.int64(2**63 - 1),
    )
    for choose in (False, True):
        assert count(*args, choose) == count.py_func(*(int(value) for value in args), choose)


@pytest.mark.parametrize("opt_level", [0, 3])
def test_range_branch_merge_checked_step(opt_level):
    @host_jit(opt_level=opt_level)
    def compute(step, choose):
        if choose:
            values = range(0, 4, step)
        else:
            values = range(4, 0, -1)
        total = 0
        for value in values:
            total += value
        return total

    assert compute(0, False) == 10
    with pytest.raises(ValueError):
        compute(0, True)
    assert compute(1, True) == 6
