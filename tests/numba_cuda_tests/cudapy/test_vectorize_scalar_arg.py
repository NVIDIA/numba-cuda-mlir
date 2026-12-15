# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause

import numpy as np
from numba_cuda_mlir.cuda import vectorize
from numba_cuda_mlir.numba_cuda.types import float64
from numba_cuda_mlir.testing import NumbaCUDATestCase
from ufunc_gpu_utils import to_gpu, from_gpu

sig = [float64(float64, float64)]


class TestCUDAVectorizeScalarArg(NumbaCUDATestCase):
    def test_vectorize_scalar_arg(self):
        @vectorize(sig, target="cuda")
        def vector_add(a, b):
            return a + b

        A = np.arange(10, dtype=np.float64)
        dA = to_gpu(A)
        v = vector_add(1.0, dA)

        np.testing.assert_array_almost_equal(from_gpu(v), np.arange(1, 11, dtype=np.float64))

    def test_vectorize_all_scalars(self):
        @vectorize(sig, target="cuda")
        def vector_add(a, b):
            return a + b

        v = vector_add(1.0, 1.0)

        np.testing.assert_almost_equal(2.0, from_gpu(v))
