# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from numba_cuda_mlir import cuda
from numba_cuda_mlir import compiler, testing
import numpy as np
import pytest


def test_numba_issue_9324():
    # https://github.com/numba/numba/issues/9324
    @cuda.jit(dump=True)
    def f_gpu(array):
        i = cuda.grid(1)

        array1 = array[:, 1]
        array0 = array[:, 0]

        if i < array.shape[0]:
            array1[i] += 1.0
            array1[i] = array0[i]

    array_cpu = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)

    f_gpu.forall(array_cpu.shape[0])(array_cpu)
    print(array_cpu)
    assert np.allclose(array_cpu, np.array([[1, 1, 3], [4, 4, 6]]))


INCOMPLETE_SLICE_CASES = (
    (
        [5, 2, 4],
        np.array(
            [
                [[1, 1, 1, 1], [1, 1, 1, 1]],
                [[1, 1, 1, 1], [1, 1, 1, 1]],
                [[1, 1, 1, 1], [1, 1, 1, 1]],
                [[5, 5, 5, 5], [5, 5, 5, 5]],
                [[1, 1, 1, 1], [1, 1, 1, 1]],
            ],
            dtype=np.int32,
        ),
    ),
    ([4, 1, 2], np.array([[[1, 1]], [[1, 1]], [[1, 1]], [[5, 5]]], dtype=np.int32)),
)


@pytest.mark.parametrize("shape,answer", INCOMPLETE_SLICE_CASES)
def test_incomplete_slice(shape, answer):
    shape = tuple(shape)

    @cuda.jit(dump=True, print_after_all=False)
    def k(array: cuda.DeviceNDArray):
        array[3] = 5

    h = np.ones(shape, dtype=np.int32)
    d = cuda.to_device(h)
    k[1, 1](d)
    assert np.allclose(d.copy_to_host(), answer), f"Expected {answer}, got {d.copy_to_host()}"

    # CHECK-LABEL: gpu.func
    # CHECK-SAME: (%[[ARG:.+]]: memref
    # CHECK-SAME: kernel
    # CHECK: scf.forall
    # CHECK: memref.store %{{.+}}, %[[ARG]]

    cres = compiler.compile_for(k, d)
    mlir = cres.mlir_module_str
    testing.filecheck_with_comments(mlir)


@pytest.mark.parametrize("start", [0, 1, 3])
def test_slice_axis0_offset_2d(start):
    rows, cols, window = 6, 4, 2

    @cuda.jit
    def k(src, dst, s):
        view = src[s:]
        for r in range(window):
            for c in range(cols):
                dst[r, c] = view[r, c]

    src = np.arange(rows * cols, dtype=np.float64).reshape(rows, cols)
    dst = cuda.to_device(np.zeros((window, cols), dtype=np.float64))
    k[1, 1](cuda.to_device(src), dst, start)
    np.testing.assert_array_equal(dst.copy_to_host(), src[start : start + window])


def test_slice_axis0_offset_3d_per_block():
    num_blocks, chunk, rows, cols = 4, 2, 3, 5

    @cuda.jit
    def k(src, dst):
        base = cuda.blockIdx.x * chunk
        view = src[base:]
        for m in range(chunk):
            for r in range(rows):
                for c in range(cols):
                    dst[base + m, r, c] = view[m, r, c]

    n = num_blocks * chunk
    src = np.arange(n * rows * cols, dtype=np.float64).reshape(n, rows, cols)
    dst = cuda.to_device(np.zeros_like(src))
    k[num_blocks, 1](cuda.to_device(src), dst)
    np.testing.assert_array_equal(dst.copy_to_host(), src)


def _run_1d_view_kernel(kernel, src, expected):
    assert expected.ndim == 1
    capacity = max(expected.shape[0] + 1, src.size, 8)
    out = cuda.to_device(np.full(capacity, -999, dtype=np.int64))
    shape = cuda.to_device(np.full(1, -1, dtype=np.int64))
    kernel[1, 1](cuda.to_device(src), out, shape)
    got_shape = int(shape.copy_to_host()[0])
    assert got_shape == expected.shape[0]
    got_out = out.copy_to_host()
    np.testing.assert_array_equal(got_out[:got_shape], expected)
    np.testing.assert_array_equal(got_out[got_shape:], -999)


def _run_2d_view_kernel(kernel, src, expected):
    assert expected.ndim == 2
    max_r = max(expected.shape[0] + 1, max(src.shape))
    max_c = max(expected.shape[1] + 1, max(src.shape))
    out = cuda.to_device(np.full((max_r, max_c), -999, dtype=np.int64))
    shape = cuda.to_device(np.full(2, -1, dtype=np.int64))
    kernel[1, 1](cuda.to_device(src), out, shape)
    got_shape = tuple(int(x) for x in shape.copy_to_host())
    assert got_shape == expected.shape
    got_out = out.copy_to_host()
    r, c = got_shape
    np.testing.assert_array_equal(got_out[:r, :c], expected)
    mask = np.ones_like(got_out, dtype=bool)
    mask[:r, :c] = False
    np.testing.assert_array_equal(got_out[mask], -999)


def _run_3d_view_kernel(kernel, src, expected):
    assert expected.ndim == 3
    out_shape = tuple(max(e + 1, s) for e, s in zip(expected.shape, src.shape))
    out = cuda.to_device(np.full(out_shape, -999, dtype=np.int64))
    shape = cuda.to_device(np.full(3, -1, dtype=np.int64))
    kernel[1, 1](cuda.to_device(src), out, shape)
    got_shape = tuple(int(x) for x in shape.copy_to_host())
    assert got_shape == expected.shape
    got_out = out.copy_to_host()
    d0, d1, d2 = got_shape
    np.testing.assert_array_equal(got_out[:d0, :d1, :d2], expected)
    mask = np.ones_like(got_out, dtype=bool)
    mask[:d0, :d1, :d2] = False
    np.testing.assert_array_equal(got_out[mask], -999)


def _make_nvbug_7233322_case(case_id):
    if case_id == "step_axis0":

        @cuda.jit
        def k(a, out, shape):
            v = a[0:6:2, 0]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(0, 6, 2), 0)
    if case_id == "step_axis1":

        @cuda.jit
        def k(a, out, shape):
            v = a[1, ::2]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (1, slice(None, None, 2))
    if case_id == "oversized_stop":

        @cuda.jit
        def k(a, out, shape):
            v = a[1:100, 0]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(1, 100), 0)
    if case_id == "negative_stop":

        @cuda.jit
        def k(a, out, shape):
            v = a[1:-1, 0]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(1, -1), 0)
    if case_id == "empty_inverted":

        @cuda.jit
        def k(a, out, shape):
            v = a[5:2, 0]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(5, 2), 0)
    if case_id == "negative_start":

        @cuda.jit
        def k(a, out, shape):
            v = a[-2:, 0]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(-2, None), 0)
    if case_id == "neg_step_axis0":

        @cuda.jit
        def k(a, out, shape):
            v = a[::-1, 0]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(None, None, -1), 0)
    if case_id == "neg_step_axis1":

        @cuda.jit
        def k(a, out, shape):
            v = a[3, ::-1]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (3, slice(None, None, -1))
    raise AssertionError(f"unknown case {case_id}")


@pytest.mark.parametrize(
    "case_id",
    [
        "step_axis0",
        "step_axis1",
        "oversized_stop",
        "negative_stop",
        "empty_inverted",
        "negative_start",
        "neg_step_axis0",
        "neg_step_axis1",
    ],
)
def test_nvbug_7233322_2d_tuple_slices(case_id):
    src = np.arange(24, dtype=np.int64).reshape(6, 4)
    kernel, idx = _make_nvbug_7233322_case(case_id)
    _run_1d_view_kernel(kernel, src, src[idx])


def _make_1d_tuple_slice_case(case_id):
    if case_id == "step":

        @cuda.jit
        def k(a, out, shape):
            v = a[0:6:2,]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(0, 6, 2),)
    if case_id == "negative_stop":

        @cuda.jit
        def k(a, out, shape):
            v = a[1:-1,]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(1, -1),)
    if case_id == "empty":

        @cuda.jit
        def k(a, out, shape):
            v = a[5:2,]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(5, 2),)
    if case_id == "neg_step":

        @cuda.jit
        def k(a, out, shape):
            v = a[::-2,]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(None, None, -2),)
    if case_id == "oversized":

        @cuda.jit
        def k(a, out, shape):
            v = a[2:100,]
            shape[0] = v.shape[0]
            for i in range(v.shape[0]):
                out[i] = v[i]

        return k, (slice(2, 100),)
    raise AssertionError(f"unknown case {case_id}")


@pytest.mark.parametrize("case_id", ["step", "negative_stop", "empty", "neg_step", "oversized"])
def test_1d_single_tuple_slices(case_id):
    src = np.arange(8, dtype=np.int64)
    kernel, idx = _make_1d_tuple_slice_case(case_id)
    _run_1d_view_kernel(kernel, src, src[idx])


def _make_2d_full_tuple_slice_case(case_id):
    if case_id == "both_steps":

        @cuda.jit
        def k(a, out, shape):
            v = a[0:6:2, 1:4:2]
            shape[0] = v.shape[0]
            shape[1] = v.shape[1]
            for r in range(v.shape[0]):
                for c in range(v.shape[1]):
                    out[r, c] = v[r, c]

        return k, (slice(0, 6, 2), slice(1, 4, 2))
    if case_id == "neg_and_oversized":

        @cuda.jit
        def k(a, out, shape):
            v = a[1:-1, -3:100]
            shape[0] = v.shape[0]
            shape[1] = v.shape[1]
            for r in range(v.shape[0]):
                for c in range(v.shape[1]):
                    out[r, c] = v[r, c]

        return k, (slice(1, -1), slice(-3, 100))
    if case_id == "empty_axis0":

        @cuda.jit
        def k(a, out, shape):
            v = a[5:2, :]
            shape[0] = v.shape[0]
            shape[1] = v.shape[1]
            for r in range(v.shape[0]):
                for c in range(v.shape[1]):
                    out[r, c] = v[r, c]

        return k, (slice(5, 2), slice(None))
    if case_id == "empty_axis1":

        @cuda.jit
        def k(a, out, shape):
            v = a[:, 3:1]
            shape[0] = v.shape[0]
            shape[1] = v.shape[1]
            for r in range(v.shape[0]):
                for c in range(v.shape[1]):
                    out[r, c] = v[r, c]

        return k, (slice(None), slice(3, 1))
    if case_id == "both_neg_step1":

        @cuda.jit
        def k(a, out, shape):
            v = a[::-1, ::-1]
            shape[0] = v.shape[0]
            shape[1] = v.shape[1]
            for r in range(v.shape[0]):
                for c in range(v.shape[1]):
                    out[r, c] = v[r, c]

        return k, (slice(None, None, -1), slice(None, None, -1))
    if case_id == "both_neg_step2":

        @cuda.jit
        def k(a, out, shape):
            v = a[::-2, 3:0:-2]
            shape[0] = v.shape[0]
            shape[1] = v.shape[1]
            for r in range(v.shape[0]):
                for c in range(v.shape[1]):
                    out[r, c] = v[r, c]

        return k, (slice(None, None, -2), slice(3, 0, -2))
    if case_id == "chained":

        @cuda.jit
        def k(a, out, shape):
            v = a[1:-1, ::-1]
            w = v[::-2, 1::2]
            shape[0] = w.shape[0]
            shape[1] = w.shape[1]
            for r in range(w.shape[0]):
                for c in range(w.shape[1]):
                    out[r, c] = w[r, c]

        return k, "chained"
    raise AssertionError(f"unknown case {case_id}")


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize(
    "case_id",
    [
        "both_steps",
        "neg_and_oversized",
        "empty_axis0",
        "empty_axis1",
        "both_neg_step1",
        "both_neg_step2",
        "chained",
    ],
)
def test_2d_full_tuple_slices(order, case_id):
    base = np.arange(24, dtype=np.int64).reshape(6, 4)
    src = np.asfortranarray(base) if order == "F" else base
    kernel, idx = _make_2d_full_tuple_slice_case(case_id)
    expected = src[1:-1, ::-1][::-2, 1::2] if idx == "chained" else src[idx]
    _run_2d_view_kernel(kernel, src, expected)


def test_2d_negative_int_with_slice():
    src = np.arange(24, dtype=np.int64).reshape(6, 4)

    @cuda.jit
    def neg_row(a, out, shape):
        v = a[-1, ::-1]
        shape[0] = v.shape[0]
        for i in range(v.shape[0]):
            out[i] = v[i]

    @cuda.jit
    def neg_col(a, out, shape):
        v = a[0:6:2, -1]
        shape[0] = v.shape[0]
        for i in range(v.shape[0]):
            out[i] = v[i]

    _run_1d_view_kernel(neg_row, src, src[-1, ::-1])
    _run_1d_view_kernel(neg_col, src, src[0:6:2, -1])


@pytest.mark.parametrize("order", ["C", "F"])
def test_3d_full_and_partial_tuple_slices(order):
    base = np.arange(4 * 5 * 6, dtype=np.int64).reshape(4, 5, 6)
    src = np.asfortranarray(base) if order == "F" else base

    @cuda.jit
    def full_3d(a, out, shape):
        v = a[0:4:2, 1:-1, ::-2]
        shape[0] = v.shape[0]
        shape[1] = v.shape[1]
        shape[2] = v.shape[2]
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                for m in range(v.shape[2]):
                    out[i, j, m] = v[i, j, m]

    @cuda.jit
    def partial_3d(a, out, shape):
        v = a[1:-1, ::2]
        shape[0] = v.shape[0]
        shape[1] = v.shape[1]
        shape[2] = v.shape[2]
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                for m in range(v.shape[2]):
                    out[i, j, m] = v[i, j, m]

    @cuda.jit
    def partial_empty_3d(a, out, shape):
        v = a[3:1, ::2]
        shape[0] = v.shape[0]
        shape[1] = v.shape[1]
        shape[2] = v.shape[2]
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                for m in range(v.shape[2]):
                    out[i, j, m] = v[i, j, m]

    @cuda.jit
    def partial_mixed_2d(a, out, shape):
        v = a[1, ::-2]
        shape[0] = v.shape[0]
        shape[1] = v.shape[1]
        for r in range(v.shape[0]):
            for c in range(v.shape[1]):
                out[r, c] = v[r, c]

    @cuda.jit
    def full_mixed_2d(a, out, shape):
        v = a[-1, 1:100:2, 4:0:-2]
        shape[0] = v.shape[0]
        shape[1] = v.shape[1]
        for r in range(v.shape[0]):
            for c in range(v.shape[1]):
                out[r, c] = v[r, c]

    _run_3d_view_kernel(full_3d, src, src[0:4:2, 1:-1, ::-2])
    _run_3d_view_kernel(partial_3d, src, src[1:-1, ::2])
    _run_3d_view_kernel(partial_empty_3d, src, src[3:1, ::2])
    _run_2d_view_kernel(partial_mixed_2d, src, src[1, ::-2])
    _run_2d_view_kernel(full_mixed_2d, src, src[-1, 1:100:2, 4:0:-2])


@pytest.mark.parametrize(
    "s0,e0,st0,s1,e1,st1",
    [
        (0, 6, 2, 0, 4, 2),
        (1, -1, 1, -3, 100, 1),
        (5, 2, 1, 0, 4, 1),
        (None, None, -1, None, None, -2),
        (-2, -6, -2, 100, -100, -1),
        (None, 0, -1, 3, None, -2),
    ],
)
def test_2d_dynamic_runtime_slice_bounds_and_steps(s0, e0, st0, s1, e1, st1):
    omit_s0, omit_e0 = s0 is None, e0 is None
    omit_s1, omit_e1 = s1 is None, e1 is None

    @cuda.jit
    def k(a, out, shape, rs0, re0, rst0, rs1, re1, rst1):
        a0 = None if omit_s0 else rs0
        b0 = None if omit_e0 else re0
        a1 = None if omit_s1 else rs1
        b1 = None if omit_e1 else re1
        v = a[a0:b0:rst0, a1:b1:rst1]
        shape[0] = v.shape[0]
        shape[1] = v.shape[1]
        for r in range(v.shape[0]):
            for c in range(v.shape[1]):
                out[r, c] = v[r, c]

    src = np.arange(24, dtype=np.int64).reshape(6, 4)
    expected = src[slice(s0, e0, st0), slice(s1, e1, st1)]
    out = cuda.to_device(np.full((6, 4), -999, dtype=np.int64))
    shape = cuda.to_device(np.full(2, -1, dtype=np.int64))
    k[1, 1](
        cuda.to_device(src),
        out,
        shape,
        0 if s0 is None else s0,
        0 if e0 is None else e0,
        st0,
        0 if s1 is None else s1,
        0 if e1 is None else e1,
        st1,
    )
    got_shape = tuple(int(x) for x in shape.copy_to_host())
    assert got_shape == expected.shape
    r, c = got_shape
    got_out = out.copy_to_host()
    np.testing.assert_array_equal(got_out[:r, :c], expected)


@pytest.mark.parametrize("storage", ["shared", "local"])
@pytest.mark.parametrize(
    "case_id",
    ["step_axis0", "step_axis1", "neg_bounds", "oversized", "empty", "neg_step", "both_neg_step2"],
)
def test_static_shape_2d_tuple_slices(storage, case_id):
    rows, cols = 6, 4
    source = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols)
    use_shared = storage == "shared"

    @cuda.jit(device=True, inline=True)
    def fill_2d(m):
        for r in range(rows):
            for c in range(cols):
                m[r, c] = r * cols + c

    if case_id == "both_neg_step2":

        @cuda.jit
        def k2d(out, shape):
            m = (
                cuda.shared.array((rows, cols), np.int64)
                if use_shared
                else cuda.local.array((rows, cols), np.int64)
            )
            fill_2d(m)
            v = m[::-2, ::-2]
            shape[0] = v.shape[0]
            shape[1] = v.shape[1]
            for r in range(v.shape[0]):
                for c in range(v.shape[1]):
                    out[r, c] = v[r, c]

        expected = source[::-2, ::-2]
        out = cuda.to_device(np.full((rows, cols), -999, dtype=np.int64))
        shape = cuda.to_device(np.full(2, -1, dtype=np.int64))
        k2d[1, 1](out, shape)
        got_shape = tuple(int(x) for x in shape.copy_to_host())
        assert got_shape == expected.shape
        r, c = got_shape
        np.testing.assert_array_equal(out.copy_to_host()[:r, :c], expected)
        return

    index_map = {
        "step_axis0": (slice(0, 6, 2), 0),
        "step_axis1": (1, slice(None, None, 2)),
        "neg_bounds": (slice(1, -1), 0),
        "oversized": (slice(1, 100), 0),
        "empty": (slice(5, 2), 0),
        "neg_step": (slice(None, None, -1), 0),
    }

    @cuda.jit
    def k1d(out, shape):
        m = (
            cuda.shared.array((rows, cols), np.int64)
            if use_shared
            else cuda.local.array((rows, cols), np.int64)
        )
        fill_2d(m)
        if case_id == "step_axis0":
            v = m[0:6:2, 0]
        elif case_id == "step_axis1":
            v = m[1, ::2]
        elif case_id == "neg_bounds":
            v = m[1:-1, 0]
        elif case_id == "oversized":
            v = m[1:100, 0]
        elif case_id == "empty":
            v = m[5:2, 0]
        else:
            v = m[::-1, 0]
        shape[0] = v.shape[0]
        for i in range(v.shape[0]):
            out[i] = v[i]

    expected = source[index_map[case_id]]
    out = cuda.to_device(np.full(rows, -999, dtype=np.int64))
    shape = cuda.to_device(np.full(1, -1, dtype=np.int64))
    k1d[1, 1](out, shape)
    got_shape = int(shape.copy_to_host()[0])
    assert got_shape == expected.shape[0]
    np.testing.assert_array_equal(out.copy_to_host()[:got_shape], expected)


@pytest.mark.parametrize("stop", [3, 0, -2, 100, None])
def test_one_arg_slice_builtin_1d(stop):
    omit = stop is None

    @cuda.jit
    def k(a, out, shape, runtime_stop):
        s = slice(None) if omit else slice(runtime_stop)
        v = a[s]
        shape[0] = v.shape[0]
        for i in range(v.shape[0]):
            out[i] = v[i]

    src = np.arange(8, dtype=np.int64)
    expected = src[slice(stop)]
    out = cuda.to_device(np.full(8, -999, dtype=np.int64))
    shape = cuda.to_device(np.full(1, -1, dtype=np.int64))
    k[1, 1](cuda.to_device(src), out, shape, 0 if stop is None else stop)
    got_shape = int(shape.copy_to_host()[0])
    assert got_shape == expected.shape[0]
    np.testing.assert_array_equal(out.copy_to_host()[:got_shape], expected)


def test_one_arg_slice_builtin_literal_and_2d():
    @cuda.jit
    def k1d(a, out, shape):
        v = a[slice(3)]
        shape[0] = v.shape[0]
        for i in range(v.shape[0]):
            out[i] = v[i]

    @cuda.jit
    def k2d(a, out, shape):
        v = a[slice(3), 0]
        shape[0] = v.shape[0]
        for i in range(v.shape[0]):
            out[i] = v[i]

    src1 = np.arange(8, dtype=np.int64)
    _run_1d_view_kernel(k1d, src1, src1[slice(3)])

    src2 = np.arange(24, dtype=np.int64).reshape(6, 4)
    _run_1d_view_kernel(k2d, src2, src2[slice(3), 0])


@pytest.mark.parametrize("literal", [True, False])
@pytest.mark.parametrize("axis", [0, 1])
def test_2d_tuple_slice_zero_step_raises_value_error(literal, axis):
    @cuda.jit(debug=True, opt=False)
    def k(a, step):
        s = 0 if literal else step
        v = a[::s, 0] if axis == 0 else a[1, ::s]
        for i in range(v.shape[0]):
            v[i] = 99

    host = np.arange(24, dtype=np.int64).reshape(6, 4)
    device = cuda.to_device(host)
    with pytest.raises(ValueError):
        k[1, 1](device, 0)
    np.testing.assert_array_equal(device.copy_to_host(), host)


@pytest.mark.parametrize(
    "case_id",
    ["step_col", "full_col", "2d_neg_step", "empty", "step_row", "1d_tuple"],
)
def test_tuple_slice_setitem(case_id):
    if case_id == "1d_tuple":

        @cuda.jit
        def k1d(a):
            a[0:6:2,] = 99

        host = np.arange(8, dtype=np.int64)
        expected = host.copy()
        expected[0:6:2,] = 99
        d = cuda.to_device(host)
        k1d[1, 1](d)
        np.testing.assert_array_equal(d.copy_to_host(), expected)
        return

    @cuda.jit
    def k2d(a):
        if case_id == "step_col":
            a[0:6:2, 0] = 99
        elif case_id == "full_col":
            a[:, 1] = 99
        elif case_id == "2d_neg_step":
            a[1:-1, ::-2] = 99
        elif case_id == "empty":
            a[5:2, 0] = 99
        else:
            a[1, ::2] = 99

    index_map = {
        "step_col": (slice(0, 6, 2), 0),
        "full_col": (slice(None), 1),
        "2d_neg_step": (slice(1, -1), slice(None, None, -2)),
        "empty": (slice(5, 2), 0),
        "step_row": (1, slice(None, None, 2)),
    }
    host = np.arange(24, dtype=np.int64).reshape(6, 4)
    expected = host.copy()
    expected[index_map[case_id]] = 99
    d = cuda.to_device(host)
    k2d[1, 1](d)
    np.testing.assert_array_equal(d.copy_to_host(), expected)


def test_tuple_slice_setitem_zero_step_raises_value_error():
    @cuda.jit(debug=True, opt=False)
    def k(a):
        a[::0, 0] = 99

    host = np.arange(24, dtype=np.int64).reshape(6, 4)
    device = cuda.to_device(host)
    with pytest.raises(ValueError):
        k[1, 1](device)
    np.testing.assert_array_equal(device.copy_to_host(), host)


@pytest.mark.parametrize("storage", ["shared", "local"])
def test_static_shape_2d_tuple_slice_setitem(storage):
    rows, cols = 6, 4
    use_shared = storage == "shared"

    @cuda.jit
    def k(out):
        m = (
            cuda.shared.array((rows, cols), np.int64)
            if use_shared
            else cuda.local.array((rows, cols), np.int64)
        )
        for r in range(rows):
            for c in range(cols):
                m[r, c] = r * cols + c
        m[0:6:2, 0] = 99
        m[1:-1, ::-2] = -7
        for r in range(rows):
            for c in range(cols):
                out[r, c] = m[r, c]

    expected = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols)
    expected[0:6:2, 0] = 99
    expected[1:-1, ::-2] = -7
    out = cuda.to_device(np.zeros((rows, cols), dtype=np.int64))
    k[1, 1](out)
    np.testing.assert_array_equal(out.copy_to_host(), expected)


def test_partial_int_tuple_setitem_3d():
    @cuda.jit
    def k(a):
        a[1, 2] = 99

    host = np.arange(2 * 3 * 4, dtype=np.int64).reshape(2, 3, 4)
    expected = host.copy()
    expected[1, 2] = 99
    d = cuda.to_device(host)
    k[1, 1](d)
    np.testing.assert_array_equal(d.copy_to_host(), expected)


def test_tuple_slice_setitem_array_rhs_raises():
    from numba_cuda_mlir.errors import UnsupportedLoweringError

    @cuda.jit
    def k(a, b):
        a[0:6:2, 0] = b

    a = cuda.to_device(np.zeros((6, 4), dtype=np.int64))
    b = cuda.to_device(np.ones(3, dtype=np.int64))
    with pytest.raises(UnsupportedLoweringError):
        k[1, 1](a, b)


def test_slice_preserves_zero_stop_and_step():
    from numba_cuda_mlir._mlir import ir
    from numba_cuda_mlir.lowering.numpy import Slice
    from numba_cuda_mlir.lowering_utilities import try_extract_constant

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            s_stop = Slice(4, 0, -1)
            assert s_stop.stop is not None
            assert try_extract_constant(s_stop.stop) == 0
            assert try_extract_constant(s_stop.step) == -1

            s_step = Slice(0, 6, 0)
            assert try_extract_constant(s_step.step) == 0


if __name__ == "__main__":
    test_incomplete_slice(*INCOMPLETE_SLICE_CASES[0])
    test_slice_axis0_offset_2d(3)
    test_slice_axis0_offset_3d_per_block()
