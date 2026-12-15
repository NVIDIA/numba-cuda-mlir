# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from numba_cuda_mlir import cuda

ak = pytest.importorskip("awkward")
cp = pytest.importorskip("cupy")


@pytest.mark.parametrize("signatures", [(), ("float64(float64)",)])
def test_jagged_square_preserves_cuda_backend(signatures):
    square = cuda.vectorize(signatures)(lambda x: x * x)
    values = ak.to_backend(ak.Array([[1.5, -2.0], [], [3.0], []]), "cuda")
    result = square(values)
    assert ak.backend(result) == "cuda"
    assert ak.to_list(result) == [[2.25, 4.0], [], [9.0], []]
    assert ak.to_numpy(ak.to_backend(ak.flatten(result), "cpu")).dtype == np.dtype(np.float64)


@pytest.mark.parametrize("signatures", [(), ("float64(float64)",)])
def test_unflattened_ragged_array_preserves_cuda_backend(signatures):
    @cuda.vectorize(signatures)
    def affine(x):
        return x * 2.0 + 1.0

    rng = np.random.default_rng(0)
    counts = rng.poisson(3, 100)
    flat = rng.normal(0.0, 1.0, int(counts.sum()))
    ragged_gpu = ak.to_backend(ak.unflatten(flat, counts), "cuda")
    result = affine(ragged_gpu)
    assert ak.backend(result) == "cuda"
    np.testing.assert_allclose(
        ak.to_numpy(ak.to_backend(ak.flatten(result), "cpu")), flat * 2.0 + 1.0
    )


def test_jagged_scalar_and_regular_broadcasting():
    @cuda.vectorize()
    def add(x, y):
        return x + y

    values = ak.to_backend(ak.Array([[1.0, 2.0], [], [3.0]]), "cuda")
    scalar_result = add(values, 2.0)
    assert ak.backend(scalar_result) == "cuda"
    assert ak.to_list(scalar_result) == [[3.0, 4.0], [], [5.0]]
    regular = ak.Array(cp.asarray([10.0, 20.0, 30.0]))
    regular_result = add(values, regular)
    assert ak.backend(regular_result) == "cuda"
    assert ak.to_list(regular_result) == [[11.0, 12.0], [], [33.0]]


def test_two_jagged_operands_and_all_empty_leaves():
    @cuda.vectorize()
    def add(x, y):
        return x + y

    left = ak.to_backend(ak.Array([[1.0], [], [2.0, 3.0]]), "cuda")
    right = ak.to_backend(ak.Array([[4.0], [], [5.0, 6.0]]), "cuda")
    result = add(left, right)
    assert ak.backend(result) == "cuda"
    assert ak.to_list(result) == [[5.0], [], [7.0, 9.0]]
    empty = ak.to_backend(ak.Array([[1.0], [], [2.0, 3.0]])[:, :0], "cuda")
    empty_result = add(empty, empty)
    assert ak.backend(empty_result) == "cuda"
    assert ak.to_list(empty_result) == [[], [], []]


def test_sliced_jagged_content_preserves_cuda_backend():
    square = cuda.vectorize()(lambda x: x * x)
    content = cp.asarray([5.0, -4.0, 3.0, -2.0, 1.0])[::-1]
    sliced = ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(cp.asarray([0, 3, 3, 5], dtype=cp.int64)),
            ak.contents.NumpyArray(content),
        )
    )
    assert sliced.layout.content.data.strides == (-8,)
    result = square(sliced)
    assert ak.backend(result) == "cuda"
    assert ak.to_list(result) == [[1.0, 4.0, 9.0], [], [16.0, 25.0]]


def test_cpu_awkward_dense_leaves_are_not_host_staged():
    square = cuda.vectorize()(lambda x: x * x)
    with pytest.raises(TypeError):
        square(ak.Array([[1.0, 2.0], [], [3.0]]))


def test_awkward_cuda_slicing_with_cuda_compute():
    pytest.importorskip("cuda.compute")
    square = cuda.vectorize()(lambda x: x * x)
    add = cuda.vectorize()(lambda x, y: x + y)

    values = ak.to_backend(ak.Array([[1.0, -2.0, 3.0], [], [-4.0, 5.0]]), "cuda")
    sliced = values[:, ::-1]
    result = square(sliced)
    assert ak.backend(result) == "cuda"
    assert ak.to_list(result) == [[9.0, 4.0, 1.0], [], [25.0, 16.0]]

    empty = values[:, :0]
    empty_result = add(empty, empty)
    assert ak.backend(empty_result) == "cuda"
    assert ak.to_list(empty_result) == [[], [], []]
