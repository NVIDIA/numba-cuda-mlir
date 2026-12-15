# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NRT accounting on the lane a zero divisor stops.

The zero-division guard terminates the faulting lane from the lowering, at a
point numba's liveness analysis never saw, so that lane emits no ``ir.Del`` and
skips the decrefs for anything it still owns. See issue #526; an explicit
``raise`` is unaffected, because liveness does see that branch.
"""

import numpy as np
import pytest

from numba_cuda_mlir import cuda
from numba_cuda_mlir.memory_management.rtsys import rtsys
from numba_cuda_mlir.mlir_optimization import _supports_nvvm_latest
from numba_cuda_mlir.tools import get_gpu_compute_capability

# Through the upstream translator, a kernel's DISubprogram also lands on the
# NRT_incref declaration it generates, which LLVM rejects with "DISubprogram
# attached to more than one function". Both tests here need debug info and an
# NRT allocation at once, so neither can run where that applies.
pytestmark = pytest.mark.skipif(
    get_gpu_compute_capability(tuple) >= (10, 0) or _supports_nvvm_latest(),
    reason="debug info plus NRT does not translate through the upstream LLVM IR translator",
)


@pytest.fixture
def nrt_stats():
    rtsys.ensure_initialized()
    rtsys.memsys_enable_stats()
    yield


def _allocation_delta(launch):
    before = rtsys.get_allocation_stats()
    launch()
    after = rtsys.get_allocation_stats()
    return tuple(int(a) - int(b) for a, b in zip(after, before))


@cuda.jit(debug=True, opt=False)
def _divide_holding_a_string(out, divisor):
    text = "hello".upper()
    out[0] = 1.0 / divisor
    out[1] = len(text)


def test_nonzero_divisor_balances(nrt_stats):
    """The ordinary path frees what it allocates, so the test below is honest."""
    out = cuda.to_device(np.ones(2))

    def launch():
        _divide_holding_a_string[1, 1](out, 2.0)

    allocated, freed, mi_allocated, mi_freed = _allocation_delta(launch)
    assert allocated == freed
    assert mi_allocated == mi_freed


@pytest.mark.xfail(
    reason="the faulting lane exits without the decrefs liveness would emit, issue #526",
)
def test_zero_divisor_frees_the_live_string(nrt_stats):
    """A stopped lane must still release what it owns."""
    out = cuda.to_device(np.ones(2))

    def launch():
        with pytest.raises(ZeroDivisionError):
            _divide_holding_a_string[1, 1](out, 0.0)

    allocated, freed, mi_allocated, mi_freed = _allocation_delta(launch)
    assert allocated == freed
    assert mi_allocated == mi_freed
