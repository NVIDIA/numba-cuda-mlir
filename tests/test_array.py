# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from numba_cuda_mlir import cuda
from numba_cuda_mlir.numba_cuda.core.errors import UnsupportedError
import pytest

ARRAY_LIKE_FUNCTIONS = (
    cuda.device_array_like,
    cuda.mapped_array_like,
    cuda.pinned_array_like,
)


def on_array_like(f):
    return pytest.mark.parametrize("like_func", ARRAY_LIKE_FUNCTIONS)(f)


def array_reshape1d(arr, newshape, got):
    y = arr.reshape(newshape)
    for i in range(y.shape[0]):
        got[i] = y[i]


def array_reshape2d(arr, newshape, got):
    y = arr.reshape(newshape)
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            got[i, j] = y[i, j]


def array_reshape3d(arr, newshape, got):
    y = arr.reshape(newshape)
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            for k in range(y.shape[2]):
                got[i, j, k] = y[i, j, k]


def array_reshape(arr, newshape):
    return arr.reshape(newshape)


def test_gpu_array_zero_length():
    x = np.arange(0)
    dx = cuda.to_device(x)
    hx = dx.copy_to_host()
    assert x.shape == dx.shape
    assert x.size == dx.size
    assert x.shape == hx.shape
    assert x.size == hx.size


def test_null_shape():
    null_shape = ()
    shape1 = cuda.device_array(()).shape
    shape2 = cuda.device_array_like(np.ndarray(())).shape
    assert shape1 == null_shape
    assert shape2 == null_shape


def test_gpu_array_strided():
    @cuda.jit("void(double[:])")
    def kernel(x):
        i = cuda.grid(1)
        if i < x.shape[0]:
            x[i] = i

    x = np.arange(10, dtype=np.double)
    y = np.ndarray(shape=10 * 8, buffer=x, dtype=np.byte)
    z = np.ndarray(9, buffer=y[4:-4], dtype=np.double)
    dev_z = cuda.to_device(z)
    kernel[10, 10](dev_z)
    z = dev_z.copy_to_host()
    assert np.allclose(z, list(range(9)))


def test_gpu_array_interleaved():
    @cuda.jit("void(double[:], double[:])")
    def copykernel(x, y):
        i = cuda.grid(1)
        if i < x.shape[0]:
            x[i] = i
            y[i] = i

    x = np.arange(10, dtype=np.double)
    y = x[:-1:2]
    # z = x[1::2]
    # n = y.size
    try:
        cuda.devicearray.auto_device(y)
    except ValueError:
        pass
    else:
        raise AssertionError("Should raise exception complaining the contiguous-ness of the array.")
        # Should we handle this use case?
        # assert z.size == y.size
        # copykernel[1, n](y, x)
        # print(y, z)
        # assert np.all(y == z)
        # assert np.all(y == list(range(n)))


def test_auto_device_const():
    d, _ = cuda.devicearray.auto_device(2)
    assert np.all(d.copy_to_host() == np.array(2))


def _test_array_like_same(like_func, array):
    """
    Tests of *_array_like where shape, strides, dtype, and flags should
    all be equal.
    """
    array_like = like_func(array)
    assert array.shape == array_like.shape
    assert array.strides == array_like.strides
    assert array.dtype == array_like.dtype
    assert array.flags["C_CONTIGUOUS"] == array_like.flags["C_CONTIGUOUS"]
    assert array.flags["F_CONTIGUOUS"] == array_like.flags["F_CONTIGUOUS"]


@on_array_like
def test_array_like_1d(like_func):
    d_a = cuda.device_array(10, order="C")
    _test_array_like_same(like_func, d_a)


@on_array_like
def test_array_like_2d(like_func):
    d_a = cuda.device_array((10, 12), order="C")
    _test_array_like_same(like_func, d_a)


@on_array_like
def test_array_like_2d_transpose(like_func):
    d_a = cuda.device_array((10, 12), order="C")
    _test_array_like_same(like_func, d_a)


@on_array_like
def test_array_like_3d(like_func):
    d_a = cuda.device_array((10, 12, 14), order="C")
    _test_array_like_same(like_func, d_a)


@on_array_like
def test_array_like_1d_f(like_func):
    d_a = cuda.device_array(10, order="F")
    _test_array_like_same(like_func, d_a)


@on_array_like
def test_array_like_2d_f(like_func):
    d_a = cuda.device_array((10, 12), order="F")
    _test_array_like_same(like_func, d_a)


@on_array_like
def test_array_like_2d_f_transpose(like_func):
    d_a = cuda.device_array((10, 12), order="F")
    _test_array_like_same(like_func, d_a)


@on_array_like
def test_array_like_3d_f(like_func):
    d_a = cuda.device_array((10, 12, 14), order="F")
    _test_array_like_same(like_func, d_a)


def _test_array_like_view(like_func, view, d_view):
    """
    Tests of device_array_like where the original array is a view - the
    strides should not be equal because a contiguous array is expected.
    """
    nb_like = like_func(d_view)
    assert d_view.shape == nb_like.shape
    assert d_view.dtype == nb_like.dtype

    # Use NumPy as a reference for the expected strides
    np_like = np.zeros_like(view)
    assert nb_like.strides == np_like.strides
    assert nb_like.flags["C_CONTIGUOUS"] == np_like.flags["C_CONTIGUOUS"]
    assert nb_like.flags["F_CONTIGUOUS"] == np_like.flags["F_CONTIGUOUS"]


@on_array_like
def test_array_like_1d_view(like_func):
    shape = 10
    view = np.zeros(shape)[::2]
    d_view = cuda.device_array(shape)[::2]
    _test_array_like_view(like_func, view, d_view)


@on_array_like
def test_array_like_1d_view_f(like_func):
    shape = 10
    view = np.zeros(shape, order="F")[::2]
    d_view = cuda.device_array(shape, order="F")[::2]
    _test_array_like_view(like_func, view, d_view)


@on_array_like
def test_array_like_2d_view(like_func):
    shape = (10, 12)
    view = np.zeros(shape)[::2, ::2]
    d_view = cuda.device_array(shape)[::2, ::2]
    _test_array_like_view(like_func, view, d_view)


@on_array_like
def test_array_like_2d_view_f(like_func):
    shape = (10, 12)
    view = np.zeros(shape, order="F")[::2, ::2]
    d_view = cuda.device_array(shape, order="F")[::2, ::2]
    _test_array_like_view(like_func, view, d_view)


@on_array_like
def test_array_like_2d_view_transpose_device(like_func):
    shape = (10, 12)
    d_view = cuda.device_array(shape)[::2, ::2].T
    # This is a special case (see issue #4974) because creating the
    # transpose creates a new contiguous allocation with different
    # strides.  In this case, rather than comparing against NumPy,
    # we can only compare against expected values.
    like = like_func(d_view)
    assert d_view.shape == like.shape
    assert d_view.dtype == like.dtype
    assert like.strides == (40, 8)
    assert like.flags["C_CONTIGUOUS"]
    assert not like.flags["F_CONTIGUOUS"]


@pytest.mark.skip("simulator not supported")
@on_array_like
def test_array_like_2d_view_transpose_simulator(like_func):
    shape = (10, 12)
    view = np.zeros(shape)[::2, ::2].T
    d_view = cuda.device_array(shape)[::2, ::2].T
    # On the simulator, the transpose has different strides to on a
    # CUDA device (See issue #4974). Here we can compare strides
    # against NumPy as a reference.
    np_like = np.zeros_like(view)
    _test_array_like_view(like_func, view, d_view)


@on_array_like
def test_array_like_2d_view_f_transpose(like_func):
    shape = (10, 12)
    view = np.zeros(shape, order="F")[::2, ::2].T
    d_view = cuda.device_array(shape, order="F")[::2, ::2].T
    _test_array_like_view(like_func, view, d_view)


@pytest.mark.skip("needs investigation")
@on_array_like
def test_issue_4628(like_func):
    # CUDA Device arrays were reported as always being typed with 'A' order
    # so launching the kernel with a host array and then a device array
    # resulted in two overloads being compiled - one for 'C' order from
    # the host array, and one for 'A' order from the device array. With the
    # resolution of this issue, the order of the device array is also 'C',
    # so after the kernel launches there should only be one overload of
    # the function.
    @cuda.jit
    def func(A, out):
        i = cuda.grid(1)
        out[i] = A[i] * 2

    n = 128
    a = np.ones((n,))
    d_a = cuda.to_device(a)
    result = np.zeros((n,))

    func[1, 128](a, result)
    func[1, 128](d_a, result)

    assert len(func.overloads) == 1


@pytest.mark.skip("NYI: dynamic reshape")
def test_array_reshape():
    def check(pyfunc, kernelfunc, arr, shape):
        shape = np.array(shape)
        kernel = cuda.jit(kernelfunc)
        expected = pyfunc(arr, shape)
        got = np.zeros(expected.shape, dtype=arr.dtype)
        dev_arr = cuda.to_device(arr)
        dev_shape = cuda.to_device(shape)
        dev_got = cuda.to_device(got)
        kernel[1, 1](dev_arr, dev_shape, dev_got)
        got = dev_got.copy_to_host()
        assert all(got == expected)

    def check_only_shape(kernelfunc, arr, shape, expected_shape):
        kernel = cuda.jit(kernelfunc)
        got = np.zeros(expected_shape, dtype=arr.dtype)
        kernel[1, 1](arr, shape, got)
        assert got.shape == expected_shape
        assert got.size == arr.size

    # 0-sized arrays
    def check_empty(arr):
        check(array_reshape, array_reshape1d, arr, 0)
        check(array_reshape, array_reshape1d, arr, (0,))
        check(array_reshape, array_reshape3d, arr, (1, 0, 2))

    # C-contiguous
    arr = np.arange(24)
    check(array_reshape, array_reshape1d, arr, (24,))
    check(array_reshape, array_reshape2d, arr, (4, 6))
    check(array_reshape, array_reshape2d, arr, (8, 3))
    check(array_reshape, array_reshape3d, arr, (8, 1, 3))

    arr = np.arange(24).reshape((1, 8, 1, 1, 3, 1))
    check(array_reshape, array_reshape1d, arr, (24,))
    check(array_reshape, array_reshape2d, arr, (4, 6))
    check(array_reshape, array_reshape2d, arr, (8, 3))
    check(array_reshape, array_reshape3d, arr, (8, 1, 3))

    # Test negative shape value
    arr = np.arange(25).reshape(5, 5)
    check(array_reshape, array_reshape1d, arr, -1)
    check(array_reshape, array_reshape1d, arr, (-1,))
    check(array_reshape, array_reshape2d, arr, (-1, 5))
    check(array_reshape, array_reshape3d, arr, (5, -1, 5))
    check(array_reshape, array_reshape3d, arr, (5, 5, -1))

    arr = np.array([])
    check_empty(arr)


class TestSliceSetitem:
    """Tests for slice setitem operations (arr[:] = value)."""

    def test_slice_setitem_1d(self):
        @cuda.jit
        def kernel(arr):
            arr[:] = 42

        arr = cuda.to_device(np.array([1, 2, 3, 4, 5], dtype=np.float64))
        kernel[1, 1](arr)
        result = arr.copy_to_host()
        np.testing.assert_array_equal(result, [42, 42, 42, 42, 42])

    def test_slice_setitem_2d(self):
        @cuda.jit
        def kernel(arr):
            arr[:] = 0

        arr = cuda.to_device(np.array([[1, 2], [3, 4]], dtype=np.float64))
        kernel[1, 1](arr)
        result = arr.copy_to_host()
        np.testing.assert_array_equal(result, [[0, 0], [0, 0]])

    def test_slice_setitem_local_array(self):
        """Test slice setitem on local arrays (as used in many_locals pattern)."""

        @cuda.jit
        def kernel(out):
            arr = cuda.local.array((2, 2), np.float64)
            arr[:] = 5
            out[0] = arr[0, 0]
            out[1] = arr[0, 1]
            out[2] = arr[1, 0]
            out[3] = arr[1, 1]

        out = cuda.to_device(np.zeros(4, dtype=np.float64))
        kernel[1, 1](out)
        result = out.copy_to_host()
        np.testing.assert_array_equal(result, [5, 5, 5, 5])


class TestSetitemDiagnostics:
    def test_unregistered_setitem_form_raises(self):
        """An unregistered setitem form must not compile to a silent no-op.

        There is no lowering for an array-valued element assignment, so this
        kernel cannot be compiled.  Before it raised, the store was dropped and
        the kernel left the array unmodified.
        """

        @cuda.jit
        def kernel(arr2d, row):
            arr2d[0] = row

        arr2d = cuda.to_device(np.zeros((2, 3), dtype=np.float64))
        row = cuda.to_device(np.array([1, 2, 3], dtype=np.float64))

        with pytest.raises(UnsupportedError, match="no registered setitem builder"):
            kernel[1, 1](arr2d, row)


class TestNegativeArrayIndices:
    def test_getitem_1d(self):
        @cuda.jit
        def kernel(arr, out, index):
            out[0] = arr[-1]
            out[1] = arr[index]

        arr = np.array([10, 20, 30, 40], dtype=np.int64)
        out = np.zeros(2, dtype=np.int64)
        kernel[1, 1](arr, out, -2)
        np.testing.assert_array_equal(out, [40, 30])

    def test_getitem_2d(self):
        @cuda.jit
        def column_kernel(arr, out, column):
            i = cuda.grid(1)
            if i < arr.shape[0]:
                out[i, 0] = arr[i, -1]
                out[i, 1] = arr[i, column]

        @cuda.jit
        def row_kernel(arr, out, row):
            out[0] = arr[-1, 0]
            out[1] = arr[row, 0]

        arr = np.arange(12, dtype=np.int64).reshape(3, 4)
        column_out = np.zeros((3, 2), dtype=np.int64)
        column_kernel[1, 32](arr, column_out, -2)
        np.testing.assert_array_equal(column_out, arr[:, [-1, -2]])

        row_out = np.zeros(2, dtype=np.int64)
        row_kernel[1, 1](arr, row_out, -2)
        np.testing.assert_array_equal(row_out, arr[[-1, -2], 0])

    def test_getitem_rank_reducing(self):
        @cuda.jit
        def kernel(arr, out, row):
            literal_row = arr[-1]
            dynamic_row = arr[row]
            out[0] = literal_row[0]
            out[1] = dynamic_row[0]

        arr = np.arange(12, dtype=np.int64).reshape(3, 4)
        out = np.zeros(2, dtype=np.int64)
        kernel[1, 1](arr, out, -2)
        np.testing.assert_array_equal(out, [8, 4])

    def test_setitem_1d_and_2d(self):
        @cuda.jit
        def kernel(arr1d, arr2d, index, row, column):
            arr1d[-1] = 40
            arr1d[index] = 30
            arr2d[-1] = 90
            arr2d[-1, -1] = 120
            arr2d[row, column] = 70

        arr1d = np.zeros(4, dtype=np.int64)
        arr2d = np.zeros((3, 4), dtype=np.int64)
        kernel[1, 1](arr1d, arr2d, -2, -2, -2)

        expected1d = np.zeros(4, dtype=np.int64)
        expected1d[-1] = 40
        expected1d[-2] = 30
        expected2d = np.zeros((3, 4), dtype=np.int64)
        expected2d[-1] = 90
        expected2d[-1, -1] = 120
        expected2d[-2, -2] = 70
        np.testing.assert_array_equal(arr1d, expected1d)
        np.testing.assert_array_equal(arr2d, expected2d)

    def test_unsigned_indices_skip_negative_wrap(self):
        # Numba's fix_integer_index wraps signed indices only; unsigned indices
        # cannot be negative, so the wrap is skipped entirely (#329).
        import re

        from numba_cuda_mlir.mlir_optimization import get_llvmir

        @cuda.jit
        def kernel(arr, n, out):
            i = np.uint64(0)
            while i < n:
                out[i] = arr[i]
                i = i + np.uint64(1)

        arr = np.arange(8, dtype=np.float32)
        out = np.zeros(8, dtype=np.float32)
        kernel[1, 1](arr, np.uint64(8), out)
        np.testing.assert_array_equal(out, arr)

        llvm_ir = get_llvmir(list(kernel.overloads.values())[0])
        assert not re.search(r"select i1", llvm_ir), (
            "unsigned index loop still contains negative-index wrap selects"
        )

    @pytest.mark.parametrize("row", [np.uint64(1), np.int64(-1)])
    def test_tuple_index_signedness(self, row):
        @cuda.jit
        def kernel(arr, row, column, out):
            out[0] = arr[row, column]
            arr[row, column] = 99
            out[1] = arr[row][column]

        arr = np.arange(12, dtype=np.int64).reshape(3, 4)
        expected = arr.copy()
        expected[int(row), 2] = 99
        out = np.zeros(2, dtype=np.int64)
        kernel[1, 1](arr, row, np.uint64(2), out)
        np.testing.assert_array_equal(out, [6 if row == 1 else 10, 99])
        np.testing.assert_array_equal(arr, expected)

    def test_signed_loop_index_wrap_optimized_away(self):
        # The wrap for signed indices is emitted, but nsw flags on the loop
        # arithmetic let NVVM's LLVM 7 optimizer remove the selects in loops
        # where the index cannot be negative (#329).
        import re

        @cuda.jit
        def kernel(arr, n, out):
            i = 0
            while i < n:
                out[i] = arr[i + 1]
                i += 1

        arr = np.arange(8, dtype=np.float32)
        out = np.zeros(8, dtype=np.float32)
        kernel[1, 1](arr, 4, out)
        np.testing.assert_array_equal(out[:4], arr[1:5])

        ptx = list(kernel.overloads.values())[0]._inspect_asm()
        assert not re.search(r"selp\.b\d+", ptx), (
            "negative-index wrap selects survived NVVM optimization in loop"
        )

    @pytest.mark.parametrize(
        "dtype,vals",
        [
            (np.uint8, [1, 127, 128, 200, 255]),
            (np.uint16, [1, 32767, 32768, 40000, 65535]),
        ],
    )
    def test_unsigned_narrow_array_indices_zero_extend(self, dtype, vals):
        @cuda.jit
        def kernel(idx, src, dst, out):
            i = cuda.grid(1)
            if i < idx.size:
                k = idx[i]
                out[i] = src[k]
                dst[k] = out[i]

        idx = np.array(vals, dtype=dtype)
        n = int(np.iinfo(dtype).max) + 10
        src = np.arange(n, dtype=np.float64)
        dst = np.zeros(n, dtype=np.float64)
        out = np.zeros(len(vals), dtype=np.float64)
        kernel[1, 32](idx, src, dst, out)

        expected = src[idx.astype(np.int64)]
        np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(dst[idx.astype(np.int64)], expected)

    def test_unsigned_narrow_2d_tuple_indices_zero_extend(self):
        @cuda.jit
        def kernel(rows, cols, src, dst, out):
            i = cuda.grid(1)
            if i < rows.size:
                r = rows[i]
                c = cols[i]
                val = src[r, c]
                out[i] = val
                dst[r, c] = val

        rows = np.array([1, 128, 200, 255], dtype=np.uint8)
        cols = np.array([0, 128, 199, 255], dtype=np.uint8)
        src = np.arange(300 * 300, dtype=np.int32).reshape(300, 300)
        dst = np.zeros_like(src)
        out = np.zeros(rows.size, dtype=np.int32)
        kernel[1, 32](rows, cols, src, dst, out)

        expected = src[rows.astype(np.int64), cols.astype(np.int64)]
        np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(dst[rows.astype(np.int64), cols.astype(np.int64)], expected)

    def test_uint32_index_zero_extends_in_ir_and_ptx(self):
        import re

        from numba_cuda_mlir import types
        from numba_cuda_mlir.mlir_optimization import get_llvmir

        @cuda.jit
        def gather(idx, src, out):
            out[0] = src[idx[0]]

        idx = np.array([2], dtype=np.uint32)
        src = np.arange(4, dtype=np.float64)
        out = np.zeros(1, dtype=np.float64)
        gather[1, 1](idx, src, out)
        np.testing.assert_array_equal(out, [2.0])

        llvm_ir = get_llvmir(list(gather.overloads.values())[0])
        assert re.search(r"zext i32 .* to i64", llvm_ir)
        assert not re.search(r"sext i32 .* to i64", llvm_ir)

        ptx, _ = cuda.compile_ptx(
            gather.py_func,
            (types.uint32[::1], types.float64[::1], types.float64[::1]),
            cc=(8, 0),
        )
        assert "ld.global.u32" in ptx
        assert "ld.global.s32" not in ptx

    def test_unsigned_narrow_record_slice_and_tuple_indices(self):
        rec_dtype = np.dtype([("x", np.int32), ("y", np.float32)], align=True)

        @cuda.jit
        def record_kernel(idx, src, dst, out):
            i = cuda.grid(1)
            if i < idx.size:
                k = idx[i]
                dst[k] = src[k]
                out[i] = src[k].x

        idx = np.array([1, 128, 200, 255], dtype=np.uint8)
        src = np.zeros(300, dtype=rec_dtype)
        src["x"] = np.arange(300, dtype=np.int32)
        src["y"] = np.arange(300, dtype=np.float32) * 0.5
        dst = np.zeros(300, dtype=rec_dtype)
        out = np.zeros(idx.size, dtype=np.int32)
        record_kernel[1, 32](idx, src, dst, out)
        np.testing.assert_array_equal(out, idx.astype(np.int32))
        np.testing.assert_array_equal(dst[idx.astype(np.int64)], src[idx.astype(np.int64)])

        @cuda.jit
        def slice_kernel(arr, bounds, out):
            s = arr[bounds[0] : bounds[1]]
            out[0] = s.size
            out[1] = s[0]

        arr = np.arange(300, dtype=np.int32)
        bounds = np.array([128, 200], dtype=np.uint8)
        slice_out = np.zeros(2, dtype=np.int32)
        slice_kernel[1, 1](arr, bounds, slice_out)
        np.testing.assert_array_equal(slice_out, [72, 128])

        tup_vals = tuple(range(130))

        @cuda.jit
        def tuple_kernel(idx, out):
            out[0] = tup_vals[idx[0]]

        tup_idx = np.array([128], dtype=np.uint8)
        tup_out = np.zeros(1, dtype=np.int64)
        tuple_kernel[1, 1](tup_idx, tup_out)
        np.testing.assert_array_equal(tup_out, [128])


class TestArrayStrides:
    @staticmethod
    def _kernel_strides(arr):
        @cuda.jit
        def kernel(a, out):
            s = a.strides
            for i in range(len(s)):
                out[i] = s[i]

        out = np.zeros(arr.ndim, dtype=np.int64)
        kernel[1, 1](arr, out)
        return tuple(out)

    def test_c_order(self):
        arr = np.zeros((3, 5), dtype=np.float32)
        assert self._kernel_strides(arr) == arr.strides

    def test_f_order(self):
        arr = np.asfortranarray(np.zeros((3, 5), dtype=np.float64))
        assert self._kernel_strides(arr) == arr.strides

    def test_strided_device_view(self):
        view = cuda.to_device(np.zeros((6, 8), dtype=np.int16))[::2, 1::3]
        assert self._kernel_strides(view) == view.strides

    def test_slice_in_kernel(self):
        @cuda.jit
        def kernel(a, out):
            s = a[::2, ::3].strides
            out[0] = s[0]
            out[1] = s[1]

        arr = np.zeros((6, 9), dtype=np.float64)
        out = np.zeros(2, dtype=np.int64)
        kernel[1, 1](arr, out)
        assert tuple(out) == arr[::2, ::3].strides

    @pytest.mark.parametrize(
        "dtype",
        [
            np.dtype([("x", np.float32), ("y", np.int64)], align=True),
            np.dtype([("x", np.float32), ("y", np.int64)]),
            np.dtype("S5"),
            np.dtype("U4"),
        ],
        ids=["record_aligned", "record_packed", "charseq", "unicode_charseq"],
    )
    def test_byte_sized_dtypes(self, dtype):
        arr = np.zeros(4, dtype=dtype)
        assert self._kernel_strides(arr) == arr.strides

    def test_record_array_2d(self):
        arr = np.zeros((3, 4), dtype=np.dtype([("x", np.int32)], align=True))
        assert self._kernel_strides(arr) == arr.strides


class TestArrayAttributes:
    @staticmethod
    def _kernel_scalar(arr, attr):
        src = f"def kernel(a, out):\n    out[0] = a.{attr}\n"
        ns = {}
        exec(src, ns)
        out = np.zeros(1, dtype=np.int64)
        cuda.jit(ns["kernel"])[1, 1](arr, out)
        return int(out[0])

    @pytest.mark.parametrize("attr", ["ndim", "itemsize", "nbytes", "size"])
    @pytest.mark.parametrize(
        "arr",
        [
            np.zeros(5, dtype=np.int8),
            np.zeros((3, 4), dtype=np.int32),
            np.asfortranarray(np.zeros((3, 4), dtype=np.float64)),
            np.zeros((2, 3, 4), dtype=np.float32),
            np.zeros(4, dtype=np.dtype([("x", np.float32), ("y", np.int64)], align=True)),
        ],
        ids=["1d_i1", "2d_c_i4", "2d_f_f8", "3d_f4", "record"],
    )
    def test_scalar_attributes(self, arr, attr):
        assert self._kernel_scalar(arr, attr) == getattr(arr, attr)

    def test_ndim_of_derived_array(self):
        # ``ndim`` on a kernel parameter is folded before lowering; a derived
        # array is the case that reaches the lowering.
        @cuda.jit
        def kernel(a, out):
            out[0] = a.T.ndim

        out = np.zeros(1, dtype=np.int64)
        kernel[1, 1](np.zeros((3, 4), dtype=np.int32), out)
        assert out[0] == 2

    @pytest.mark.parametrize(
        "arr",
        [
            np.arange(5, dtype=np.int32),
            np.arange(12, dtype=np.int32).reshape(3, 4),
            np.asfortranarray(np.arange(12, dtype=np.float64).reshape(3, 4)),
            np.arange(24, dtype=np.float32).reshape(2, 3, 4),
        ],
        ids=["1d", "2d_c", "2d_f", "3d"],
    )
    def test_transpose_shape_and_strides(self, arr):
        @cuda.jit
        def kernel(a, shape, strides):
            t = a.T
            for i in range(len(t.shape)):
                shape[i] = t.shape[i]
                strides[i] = t.strides[i]

        shape = np.zeros(arr.ndim, dtype=np.int64)
        strides = np.zeros(arr.ndim, dtype=np.int64)
        kernel[1, 1](arr, shape, strides)
        assert tuple(shape) == arr.T.shape
        assert tuple(strides) == arr.T.strides

    def test_transpose_reads_transposed_element(self):
        @cuda.jit
        def kernel(a, out):
            out[0] = a.T[2, 1]

        arr = np.arange(12, dtype=np.int32).reshape(3, 4)
        out = np.zeros(1, dtype=np.int32)
        kernel[1, 1](arr, out)
        assert out[0] == arr.T[2, 1]

    def test_transpose_round_trip_and_write_through(self):
        @cuda.jit
        def kernel(a, out):
            out[0] = a.T.T[0, 1]
            a.T[1, 0] = 99

        arr = np.arange(12, dtype=np.int32).reshape(3, 4)
        dev = cuda.to_device(arr)
        out = np.zeros(1, dtype=np.int32)
        kernel[1, 1](dev, out)

        expected = arr.copy()
        expected.T[1, 0] = 99
        assert out[0] == arr[0, 1]
        np.testing.assert_array_equal(dev.copy_to_host(), expected)


class TestTupleSliceGetitem:
    @pytest.mark.parametrize(
        "start,stop,step",
        [
            (None, None, 2),
            (1, 7, 3),
            (None, None, -1),
            (-2, -7, -2),
            (100, 200, 2),
            (5, 2, 1),
            (-6, -1, 2),
        ],
    )
    def test_mixed_tuple_slice_bounds_and_values(self, start, stop, step):
        omit_start, omit_stop = start is None, stop is None

        @cuda.jit
        def kernel(src, out, size, runtime_start, runtime_stop, runtime_step):
            s = None if omit_start else runtime_start
            e = None if omit_stop else runtime_stop
            view = src[1, s:e:runtime_step]
            size[0] = view.size
            for i in range(view.size):
                out[i] = view[i]

        src = np.arange(24, dtype=np.int32).reshape(3, 8)
        expected = src[1, slice(start, stop, step)]
        out = np.full(8, -1, dtype=np.int32)
        size = np.zeros(1, dtype=np.int64)
        kernel[1, 1](src, out, size, start or 0, stop or 0, step)
        assert int(size[0]) == expected.size
        np.testing.assert_array_equal(out[: expected.size], expected)

    def test_2d_strided_tuple_slice_shape_and_values(self):
        @cuda.jit
        def kernel(src, out, shape):
            view = src[1:6:2, 7:1:-2]
            shape[0] = view.shape[0]
            shape[1] = view.shape[1]
            for i in range(view.shape[0]):
                for j in range(view.shape[1]):
                    out[i, j] = view[i, j]

        src = np.arange(56, dtype=np.int32).reshape(7, 8)
        expected = src[1:6:2, 7:1:-2]
        out = np.zeros_like(expected)
        shape = np.zeros(2, dtype=np.int64)
        kernel[1, 1](src, out, shape)
        assert tuple(shape) == expected.shape
        np.testing.assert_array_equal(out, expected)

    def test_mixed_tuple_slice_unsigned_high_bit_step(self):
        @cuda.jit
        def kernel(src, params, out, size):
            view = src[1, params[0] : params[1] : params[2]]
            size[0] = view.size
            for i in range(view.size):
                out[i] = view[i]

        src = np.arange(600, dtype=np.int32).reshape(2, 300)
        params = np.array([10, 250, 200], dtype=np.uint8)
        expected = src[1, 10:250:200]
        out = np.full(4, -1, dtype=np.int32)
        size = np.zeros(1, dtype=np.int64)
        kernel[1, 1](src, params, out, size)
        assert int(size[0]) == expected.size
        np.testing.assert_array_equal(out[: expected.size], expected)

    @pytest.mark.parametrize("kind", ["mixed", "2d"])
    def test_tuple_slice_zero_step_rejected_without_writes(self, kind):
        @cuda.jit(debug=True, opt=False)
        def kernel(arr, step):
            if kind == "mixed":
                view = arr[0, ::step]
                for i in range(view.size):
                    view[i] = 99
            else:
                view = arr[:, ::step]
                for i in range(view.shape[0]):
                    for j in range(view.shape[1]):
                        view[i, j] = 99

        host = np.arange(12, dtype=np.int32).reshape(3, 4)
        dev = cuda.to_device(host)
        with pytest.raises(ValueError):
            kernel[1, 1](dev, 0)
        np.testing.assert_array_equal(dev.copy_to_host(), host)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.DEBUG)
    test_array_reshape()
