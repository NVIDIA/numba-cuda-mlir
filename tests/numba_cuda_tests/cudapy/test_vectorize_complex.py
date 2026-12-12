# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause

import numpy as np
from numba_cuda_mlir.cuda import vectorize
from numba_cuda_mlir.testing import NumbaCUDATestCase
from ufunc_gpu_utils import to_gpu, from_gpu


class TestVectorizeComplex(NumbaCUDATestCase):
    def test_vectorize_complex(self):
        @vectorize(["complex128(complex128)"], target="cuda")
        def vcomp(a):
            return a * a + 1.0

        A = np.arange(5, dtype=np.complex128) + 1j * np.arange(5, 10)
        B = from_gpu(vcomp(to_gpu(A)))
        self.assertTrue(np.allclose(A * A + 1.0, B))
