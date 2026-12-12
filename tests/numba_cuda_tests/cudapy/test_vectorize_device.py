# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause

from numba_cuda_mlir.cuda import vectorize
import numba_cuda_mlir
from numba_cuda_mlir.numba_cuda.types import float32
import numpy as np
from numba_cuda_mlir.testing import NumbaCUDATestCase
from ufunc_gpu_utils import to_gpu, from_gpu


class TestCudaVectorizeDeviceCall(NumbaCUDATestCase):
    def test_cuda_vectorize_device_call(self):
        @numba_cuda_mlir.cuda.jit(float32(float32, float32, float32), device=True)
        def cu_device_fn(x, y, z):
            return x**y / z

        def cu_ufunc(x, y, z):
            return cu_device_fn(x, y, z)

        ufunc = vectorize([float32(float32, float32, float32)], target="cuda")(cu_ufunc)

        N = 100

        X = np.array(np.random.sample(N), dtype=np.float32)
        Y = np.array(np.random.sample(N), dtype=np.float32)
        Z = np.array(np.random.sample(N), dtype=np.float32) + 0.1

        out = from_gpu(ufunc(to_gpu(X), to_gpu(Y), to_gpu(Z)))

        gold = (X**Y) / Z

        self.assertTrue(np.allclose(out, gold))
