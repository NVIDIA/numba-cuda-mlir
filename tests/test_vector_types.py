# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from numba_cuda_mlir import cuda
from numba_cuda_mlir.testing import filecheck, filecheck_with_comments


def test_vector_load_store_1d():
    @cuda.jit
    def kernel(arr_in, arr_out):
        i = cuda.threadIdx.x * 4
        vec = cuda.vector.load(arr_in, i, 4)
        cuda.vector.store(arr_out, i, vec)

    arr_in = np.arange(32, dtype=np.float32)
    arr_out = np.zeros(32, dtype=np.float32)
    kernel[1, 8](arr_in, arr_out)
    np.testing.assert_array_equal(arr_in, arr_out)

    (mlir,) = kernel.inspect_mlir().values()
    # CHECK:             %{{.*}} = vector.transfer_read %{{.*}}{{\[}}%{{.*}}], %{{.*}} {in_bounds = [true]} : memref<?xf32, strided<[?], offset: ?>>, vector<4xf32>
    # CHECK:             vector.transfer_write %{{.*}}, %{{.*}}{{\[}}%{{.*}}] {in_bounds = [true]} : vector<4xf32>, memref<?xf32, strided<[?], offset: ?>>
    filecheck_with_comments(mlir)


def test_vector_load_store_1d_float16_unaligned():
    @cuda.jit
    def kernel(arr_in, arr_out):
        i = cuda.threadIdx.x * 4
        vec = cuda.vector.load(arr_in, i, 4)
        cuda.vector.store(arr_out, i, vec)

    arr_in = np.arange(32, dtype=np.float16)
    arr_out = np.zeros(32, dtype=np.float16)
    kernel[1, 8](arr_in, arr_out)
    np.testing.assert_array_equal(arr_in, arr_out)


def test_vector_load_store_1d_bool_unaligned():
    @cuda.jit
    def kernel(arr_in, arr_out):
        i = cuda.threadIdx.x * 4
        vec = cuda.vector.load(arr_in, i, 4)
        cuda.vector.store(arr_out, i, vec)

    arr_in = np.array(
        [True, False, True, True, False, False, True, False],
        dtype=np.bool_,
    )
    arr_out = np.zeros(8, dtype=np.bool_)
    kernel[1, 2](arr_in, arr_out)
    np.testing.assert_array_equal(arr_in, arr_out)


def test_vector_load_store_aligned():
    """Test aligned vector load/store generates vectorized PTX."""

    @cuda.jit(dump_ptx=True)
    def kernel(arr_in, arr_out):
        i = cuda.threadIdx.x
        if i < 8:
            idx = i * 4
            # 4 x fp16 = 8 bytes alignment
            alignment = 8
            vec = cuda.vector.load(arr_in, idx, 4, alignment=alignment)
            cuda.vector.store(arr_out, idx, vec, alignment)

    arr_in = np.arange(32, dtype=np.float16)
    arr_out = np.zeros(32, dtype=np.float16)
    kernel[1, 32](arr_in, arr_out)
    np.testing.assert_array_equal(arr_in, arr_out)

    # Check PTX contains vectorized load/store instructions
    (ptx,) = kernel.inspect_ptx().values()
    filecheck(
        r"""
        CHECK: ld.global.{{(v[24]\.([bf][0-9]+|u16|u32)|b32)}}
        CHECK: st.global.v{{[24]}}.{{([bf][0-9]+|u16|u32)}}
        """,
        ptx,
    )


def test_vector_load_store_2d_array():
    @cuda.jit
    def kernel(arr_in, arr_out):
        row = cuda.threadIdx.x
        vec = cuda.vector.load(arr_in, (row, 0), 4)
        cuda.vector.store(arr_out, (row, 0), vec)

    arr_in = np.arange(32, dtype=np.float32).reshape(8, 4)
    arr_out = np.zeros((8, 4), dtype=np.float32)
    kernel[1, 8](arr_in, arr_out)
    np.testing.assert_array_equal(arr_in, arr_out)


def test_vector_load_aligned_2d_slice_preserves_strides():
    @cuda.jit
    def kernel(arr_in, arr_out):
        row = cuda.threadIdx.x
        view = arr_in[1:, 2:]
        vec = cuda.vector.load(view, (row, 0), 2, alignment=8)
        cuda.vector.store(arr_out, (row, 0), vec, alignment=8)

    arr_in = np.arange(40, dtype=np.float32).reshape(5, 8)
    arr_out = np.zeros((4, 2), dtype=np.float32)
    kernel[1, 4](arr_in, arr_out)
    np.testing.assert_array_equal(arr_out, arr_in[1:, 2:4])


def test_vector_store_aligned_2d_slice_preserves_strides():
    @cuda.jit
    def kernel(arr_in, arr_out):
        row = cuda.threadIdx.x
        view = arr_out[1:, 2:]
        vec = cuda.vector.load(arr_in, row * 2, 2, alignment=8)
        cuda.vector.store(view, (row, 0), vec, alignment=8)

    arr_in = np.arange(8, dtype=np.float32)
    arr_out = np.zeros((5, 8), dtype=np.float32)
    kernel[1, 4](arr_in, arr_out)

    expected = np.zeros_like(arr_out)
    expected[1:, 2:4] = arr_in.reshape(4, 2)
    np.testing.assert_array_equal(arr_out, expected)


def test_vector_load_store_aligned_3d_slice_preserves_strides():
    @cuda.jit
    def kernel(arr_in, arr_out):
        plane = cuda.threadIdx.y
        row = cuda.threadIdx.x
        src_view = arr_in[1:, 2:, 2:]
        dst_view = arr_out[1:, 1:, 2:]
        vec = cuda.vector.load(src_view, (plane, row, 0), 2, alignment=8)
        cuda.vector.store(dst_view, (plane, row, 0), vec, alignment=8)

    arr_in = np.arange(160, dtype=np.float32).reshape(4, 5, 8)
    arr_out = np.zeros((4, 4, 6), dtype=np.float32)
    kernel[1, (3, 3)](arr_in, arr_out)

    expected = np.zeros_like(arr_out)
    expected[1:, 1:, 2:4] = arr_in[1:, 2:, 2:4]
    np.testing.assert_array_equal(arr_out, expected)


def test_vector_load_aligned_2d_scalar_index_is_linear():
    @cuda.jit
    def kernel(arr_in, arr_out):
        vec = cuda.vector.load(arr_in, 8, 2, alignment=8)
        cuda.vector.store(arr_out, 0, vec, alignment=8)

    arr_in = np.arange(35, dtype=np.float32).reshape(5, 7)
    arr_out = np.zeros(2, dtype=np.float32)
    kernel[1, 1](arr_in, arr_out)
    np.testing.assert_array_equal(arr_out, arr_in.ravel()[8:10])


@pytest.mark.parametrize("value_dtype", [np.float64, np.float16, np.int32, np.bool_])
@pytest.mark.parametrize("field_first", [False, True])
@pytest.mark.parametrize("step", [1, 3, -1])
def test_vector_packed_field_load_store(field_first, step, value_dtype):
    fields = [("value", value_dtype), ("guard", np.int32)]
    dtype = np.dtype(fields if field_first else fields[::-1])
    source = np.zeros(24, dtype=dtype)
    source["value"] = np.arange(24) % 3 == 0 if value_dtype == np.bool_ else np.arange(24) + 0.25
    source["guard"] = np.arange(24) + 100
    destination = np.zeros_like(source)
    destination["value"] = -9
    destination["guard"] = np.arange(24) + 200

    @cuda.jit
    def kernel(src, dst, out):
        source_field = src.value[::step]
        destination_field = dst.value[::step]
        vec = cuda.vector.load(source_field, 0, 4)
        cuda.vector.store(out, 0, vec)
        cuda.vector.store(destination_field, 0, vec)

    src = cuda.to_device(source)
    dst = cuda.to_device(destination)
    out = np.zeros(4, dtype=value_dtype)
    kernel[1, 1](src, dst, out)
    expected = destination.copy()
    expected["value"][::step][:4] = source["value"][::step][:4]
    np.testing.assert_array_equal(out, source["value"][::step][:4])
    np.testing.assert_array_equal(dst.copy_to_host(), expected)
    np.testing.assert_array_equal(src.copy_to_host(), source)


@pytest.mark.parametrize("source_dtype", [np.int8, np.uint8])
@pytest.mark.parametrize("ndim", [1, 2])
def test_vector_packed_field_integer_widening(source_dtype, ndim):
    @cuda.jit
    def kernel(source, destination):
        vec = cuda.vector.load(source, 0, 4)
        if ndim == 1:
            cuda.vector.store(destination.value, 0, vec)
        else:
            cuda.vector.store(destination.value, (0, 0), vec)

    values = [-1, -2, -3, -4] if source_dtype == np.int8 else [255, 254, 253, 252]
    source = np.array(values, dtype=source_dtype)
    shape = (4,) if ndim == 1 else (1, 4)
    host = np.zeros(shape, [("guard", np.int8), ("value", np.int32)])
    host["guard"] = 71
    destination = cuda.to_device(host)
    kernel[1, 1](cuda.to_device(source), destination)
    expected = host.copy()
    expected["value"] = source.astype(np.int32).reshape(shape)
    np.testing.assert_array_equal(destination.copy_to_host(), expected)


@pytest.mark.parametrize("vector_shape", [2, (2, 2)])
def test_vector_packed_field_multidimensional_load_store(vector_shape):
    dtype = np.dtype([("guard", np.int32), ("value", np.float64)])
    source = np.zeros((4, 5), dtype=dtype)
    source["value"] = np.arange(20).reshape(4, 5) + 0.5
    source["guard"] = 123
    destination = np.zeros_like(source)
    destination["value"] = -1
    destination["guard"] = 456
    output_indices = (0,) if isinstance(vector_shape, int) else (0, 0)

    @cuda.jit
    def kernel(src, dst, out):
        vec = cuda.vector.load(src.value, (1, 1), vector_shape)
        cuda.vector.store(dst.value, (0, 2), vec)
        cuda.vector.store(out, output_indices, vec)

    src = cuda.to_device(source)
    dst = cuda.to_device(destination)
    shape = (vector_shape,) if isinstance(vector_shape, int) else vector_shape
    out = np.zeros(shape, dtype=np.float64)
    kernel[1, 1](src, dst, out)
    expected = destination.copy()
    block = source["value"][1, 1:3] if len(shape) == 1 else source["value"][1:3, 1:3]
    if len(shape) == 1:
        expected["value"][0, 2:4] = block
    else:
        expected["value"][0:2, 2:4] = block
    np.testing.assert_array_equal(out, block)
    np.testing.assert_array_equal(dst.copy_to_host(), expected)


@pytest.mark.parametrize("operation", ["load", "store"])
@pytest.mark.parametrize("ndim", [1, 2])
def test_vector_packed_field_explicit_alignment_rejected(operation, ndim):
    @cuda.jit
    def load_1d(records, values):
        vec = cuda.vector.load(records.value, 0, 2, alignment=8)
        cuda.vector.store(values, 0, vec)

    @cuda.jit
    def store_1d(records, values):
        vec = cuda.vector.load(values, 0, 2)
        cuda.vector.store(records.value, 0, vec, alignment=8)

    @cuda.jit
    def load_2d(records, values):
        vec = cuda.vector.load(records.value, (0, 0), 2, alignment=8)
        cuda.vector.store(values, 0, vec)

    @cuda.jit
    def store_2d(records, values):
        vec = cuda.vector.load(values, 0, 2)
        cuda.vector.store(records.value, (0, 0), vec, alignment=8)

    kernel = {
        ("load", 1): load_1d,
        ("store", 1): store_1d,
        ("load", 2): load_2d,
        ("store", 2): store_2d,
    }[operation, ndim]
    dtype = np.dtype([("guard", np.int32), ("value", np.float64)])
    shape = (4,) if ndim == 1 else (2, 4)
    records = cuda.to_device(np.zeros(shape, dtype=dtype))
    values = cuda.to_device(np.arange(4, dtype=np.float64))
    with pytest.raises(
        TypeError, match="Explicitly aligned vector access requires aligned array storage"
    ):
        kernel[1, 1](records, values)


def test_vector_2d_shape():
    """Test multi-dimensional vector (4x4 = 16 elements)."""

    @cuda.jit
    def kernel(arr_in, arr_out):
        row = cuda.threadIdx.x
        vec = cuda.vector.load(arr_in, (row * 4, 0), (4, 4))
        cuda.vector.store(arr_out, (row * 4, 0), vec)

    arr_in = np.arange(64, dtype=np.float32).reshape(16, 4)
    arr_out = np.zeros((16, 4), dtype=np.float32)
    kernel[1, 4](arr_in, arr_out)
    np.testing.assert_array_equal(arr_in, arr_out)


def test_vector_int32():
    """Test vector with int32 elements."""

    @cuda.jit
    def kernel(arr_in, arr_out):
        i = cuda.threadIdx.x * 4
        vec = cuda.vector.load(arr_in, i, 4)
        cuda.vector.store(arr_out, i, vec)

    arr_in = np.arange(32, dtype=np.int32)
    arr_out = np.zeros(32, dtype=np.int32)
    kernel[1, 8](arr_in, arr_out)
    np.testing.assert_array_equal(arr_in, arr_out)


def test_vector_float64():
    """Test vector with float64 elements."""

    @cuda.jit
    def kernel(arr_in, arr_out):
        i = cuda.threadIdx.x * 4
        vec = cuda.vector.load(arr_in, i, 4)
        cuda.vector.store(arr_out, i, vec)

    arr_in = np.arange(32, dtype=np.float64)
    arr_out = np.zeros(32, dtype=np.float64)
    kernel[1, 8](arr_in, arr_out)
    np.testing.assert_array_equal(arr_in, arr_out)


def test_cuda_vector_float64x4_basic():
    """Test basic float64x4 construction and attribute access."""

    @cuda.jit
    def kernel(arr):
        v = cuda.float64x4(1.0, 3.0, 5.0, 7.0)
        arr[0] = v.x
        arr[1] = v.y
        arr[2] = v.z
        arr[3] = v.w

    arr = np.zeros(4, dtype=np.float64)
    kernel[1, 1](arr)
    np.testing.assert_allclose(arr, [1.0, 3.0, 5.0, 7.0])


def test_cuda_vector_float32x4_basic():
    """Test basic float32x4 construction and attribute access."""

    @cuda.jit
    def kernel(arr):
        v = cuda.float32x4(2.0, 4.0, 6.0, 8.0)
        arr[0] = v.x
        arr[1] = v.y
        arr[2] = v.z
        arr[3] = v.w

    arr = np.zeros(4, dtype=np.float32)
    kernel[1, 1](arr)
    np.testing.assert_allclose(arr, [2.0, 4.0, 6.0, 8.0])


def test_signed_integer_vector_to_float_vector_cast():
    @cuda.jit
    def kernel(out):
        integers = cuda.int8x2(-56, -1)
        floats = cuda.float64x2(integers)
        out[0] = floats.x
        out[1] = floats.y

    out = np.zeros(2, dtype=np.float64)
    kernel[1, 1](out)
    np.testing.assert_array_equal(out, [-56.0, -1.0])


VECTOR_CAST_CASES = [
    pytest.param(
        cuda.uint8x2, cuda.float64x2, (200, 255), np.float64, (200.0, 255.0), id="uint8-to-float64"
    ),
    pytest.param(
        cuda.uint16x2,
        cuda.float64x2,
        (60000, 65535),
        np.float64,
        (60000.0, 65535.0),
        id="uint16-to-float64",
    ),
    pytest.param(
        cuda.uint32x2,
        cuda.float64x2,
        (3_000_000_000, 4_000_000_000),
        np.float64,
        (3_000_000_000.0, 4_000_000_000.0),
        id="uint32-to-float64",
    ),
    pytest.param(
        cuda.uint32x2,
        cuda.float32x2,
        (3_000_000_000, 4_000_000_000),
        np.float32,
        (np.float32(3_000_000_000), np.float32(4_000_000_000)),
        id="uint32-to-float32",
    ),
    pytest.param(
        cuda.float64x2,
        cuda.uint32x2,
        (3_000_000_000.0, 4_000_000_000.0),
        np.uint32,
        (np.uint32(3_000_000_000), np.uint32(4_000_000_000)),
        id="float64-to-uint32",
    ),
    pytest.param(
        cuda.int8x2, cuda.float64x2, (-56, -1), np.float64, (-56.0, -1.0), id="int8-to-float64"
    ),
]


@pytest.mark.parametrize("source_type,target_type,values,dtype,expected", VECTOR_CAST_CASES)
def test_vector_cast_preserves_signedness(source_type, target_type, values, dtype, expected):
    first, second = values

    @cuda.jit
    def kernel(out):
        source = source_type(first, second)
        target = target_type(source)
        out[0] = target.x
        out[1] = target.y

    out = np.zeros(2, dtype=dtype)
    kernel[1, 1](out)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize(
    "narrow_type,wide_type,values,dtype,expected",
    [
        (cuda.uint8x2, cuda.uint16x2, (200, 255), np.uint16, (201, 257)),
        (cuda.int8x2, cuda.int16x2, (-56, -1), np.int16, (-55, 1)),
    ],
)
def test_mixed_width_integer_vector_addition(narrow_type, wide_type, values, dtype, expected):
    first, second = values

    @cuda.jit
    def kernel(out):
        narrow = narrow_type(first, second)
        wide = wide_type(1, 2)
        result = narrow + wide
        out[0] = result.x
        out[1] = result.y

    out = np.zeros(2, dtype=dtype)
    kernel[1, 1](out)
    np.testing.assert_array_equal(out, expected)


def test_cuda_vector_constructor_from_multidimensional_vector():
    @cuda.jit
    def kernel(arr_in, arr_out):
        vec = cuda.vector.load(arr_in, (0, 0), (2, 2))
        constructed = cuda.float32x4(vec)
        arr_out[0] = constructed.x
        arr_out[1] = constructed.y
        arr_out[2] = constructed.z
        arr_out[3] = constructed.w

    arr_in = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    arr_out = np.zeros(4, dtype=np.float32)
    kernel[1, 1](arr_in, arr_out)
    np.testing.assert_allclose(arr_out, [1.0, 2.0, 3.0, 4.0])


def test_cuda_vector_int32x4_basic():
    """Test basic int32x4 construction and attribute access."""

    @cuda.jit
    def kernel(arr):
        v = cuda.int32x4(10, 20, 30, 40)
        arr[0] = v.x
        arr[1] = v.y
        arr[2] = v.z
        arr[3] = v.w

    arr = np.zeros(4, dtype=np.int32)
    kernel[1, 1](arr)
    np.testing.assert_array_equal(arr, [10, 20, 30, 40])


def test_cuda_vector_float64x2():
    """Test float64x2 (2-element vector)."""

    @cuda.jit
    def kernel(arr):
        v = cuda.float64x2(1.5, 2.5)
        arr[0] = v.x
        arr[1] = v.y

    arr = np.zeros(2, dtype=np.float64)
    kernel[1, 1](arr)
    np.testing.assert_allclose(arr, [1.5, 2.5])


def test_cuda_vector_float32x3():
    """Test float32x3 (3-element vector)."""

    @cuda.jit
    def kernel(arr):
        v = cuda.float32x3(1.0, 2.0, 3.0)
        arr[0] = v.x
        arr[1] = v.y
        arr[2] = v.z

    arr = np.zeros(3, dtype=np.float32)
    kernel[1, 1](arr)
    np.testing.assert_allclose(arr, [1.0, 2.0, 3.0])


def test_cuda_vector_alias_double4():
    """Test C-style alias double4 -> float64x4."""

    @cuda.jit
    def kernel(arr):
        v = cuda.double4(1.0, 2.0, 3.0, 4.0)
        arr[0] = v.x
        arr[1] = v.y
        arr[2] = v.z
        arr[3] = v.w

    arr = np.zeros(4, dtype=np.float64)
    kernel[1, 1](arr)
    np.testing.assert_allclose(arr, [1.0, 2.0, 3.0, 4.0])


def test_cuda_vector_alias_float4():
    """Test C-style alias float4 -> float32x4."""

    @cuda.jit
    def kernel(arr):
        v = cuda.float4(5.0, 6.0, 7.0, 8.0)
        arr[0] = v.x
        arr[1] = v.y
        arr[2] = v.z
        arr[3] = v.w

    arr = np.zeros(4, dtype=np.float32)
    kernel[1, 1](arr)
    np.testing.assert_allclose(arr, [5.0, 6.0, 7.0, 8.0])


def test_cuda_vector_alias_half2():
    """Test C-style alias half2 -> float16x2."""

    @cuda.jit
    def kernel(arr):
        v = cuda.half2(1.5, 2.5)
        arr[0] = v.x
        arr[1] = v.y

    arr = np.zeros(2, dtype=np.float16)
    kernel[1, 1](arr)
    np.testing.assert_allclose(arr, [1.5, 2.5])


def test_cuda_vector_alias_int2():
    """Test C-style alias int2 -> int32x2."""

    @cuda.jit
    def kernel(arr):
        v = cuda.int2(100, 200)
        arr[0] = v.x
        arr[1] = v.y

    arr = np.zeros(2, dtype=np.int32)
    kernel[1, 1](arr)
    np.testing.assert_array_equal(arr, [100, 200])


def test_cuda_vector_alias_short2():
    """Test C-style alias short2 -> int16x2."""

    @cuda.jit
    def kernel(arr):
        v = cuda.short2(10, 11)
        arr[0] = v.x
        arr[1] = v.y

    arr = np.zeros(2, dtype=np.int16)
    kernel[1, 1](arr)
    np.testing.assert_array_equal(arr, [10, 11])


def test_cuda_vector_closure_capture():
    """Test vector type used as closure variable."""
    vobj = cuda.float64x4

    @cuda.jit
    def kernel(arr):
        v = vobj(1.0, 2.0, 3.0, 4.0)
        arr[0] = v.x
        arr[1] = v.y
        arr[2] = v.z
        arr[3] = v.w

    arr = np.zeros(4, dtype=np.float64)
    kernel[1, 1](arr)
    np.testing.assert_allclose(arr, [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    "vec_type,num_elements,dtype",
    [
        (cuda.float16x1, 1, np.float16),
        (cuda.float16x2, 2, np.float16),
        (cuda.float16x3, 3, np.float16),
        (cuda.float16x4, 4, np.float16),
        (cuda.float32x1, 1, np.float32),
        (cuda.float32x2, 2, np.float32),
        (cuda.float32x3, 3, np.float32),
        (cuda.float32x4, 4, np.float32),
        (cuda.float64x1, 1, np.float64),
        (cuda.float64x2, 2, np.float64),
        (cuda.float64x3, 3, np.float64),
        (cuda.float64x4, 4, np.float64),
        (cuda.int32x1, 1, np.int32),
        (cuda.int32x2, 2, np.int32),
        (cuda.int32x3, 3, np.int32),
        (cuda.int32x4, 4, np.int32),
    ],
)
def test_cuda_vector_type_variants(vec_type, num_elements, dtype):
    """Parametrized test for various vector type variants."""
    attrs = ["x", "y", "z", "w"][:num_elements]
    values = list(range(num_elements))

    # Dynamically build kernel based on num_elements
    if num_elements == 1:

        @cuda.jit
        def kernel(arr):
            v = vec_type(dtype(0))
            arr[0] = v.x

    elif num_elements == 2:

        @cuda.jit
        def kernel(arr):
            v = vec_type(dtype(0), dtype(1))
            arr[0] = v.x
            arr[1] = v.y

    elif num_elements == 3:

        @cuda.jit
        def kernel(arr):
            v = vec_type(dtype(0), dtype(1), dtype(2))
            arr[0] = v.x
            arr[1] = v.y
            arr[2] = v.z

    elif num_elements == 4:

        @cuda.jit
        def kernel(arr):
            v = vec_type(dtype(0), dtype(1), dtype(2), dtype(3))
            arr[0] = v.x
            arr[1] = v.y
            arr[2] = v.z
            arr[3] = v.w

    arr = np.zeros(num_elements, dtype=dtype)
    kernel[1, 1](arr)
    np.testing.assert_array_equal(arr, values)


def test_cuda_vector_fancy_creation():
    """Test fancy vector creation from combinations of scalars and vectors."""

    @cuda.jit
    def kernel(res):
        one = 1.0
        two = 2.0
        three = 3.0
        four = 4.0

        j = 0

        # 1-element vector from scalar
        f1_1 = cuda.float64x1(one)
        # 1-element vector from another 1-element vector (copy)
        f1_2 = cuda.float64x1(f1_1)

        res[j] = f1_1.x
        res[j + 1] = f1_2.x
        j += 2

        # 2-element vectors from various combinations
        f2_1 = cuda.float64x2(two, three)  # two scalars
        f2_2 = cuda.float64x2(f1_1, three)  # vec1 + scalar
        f2_3 = cuda.float64x2(two, f1_1)  # scalar + vec1
        f2_4 = cuda.float64x2(f1_1, f1_1)  # vec1 + vec1
        f2_5 = cuda.float64x2(f2_1)  # copy from vec2

        res[j] = f2_1.x
        res[j + 1] = f2_1.y
        j += 2
        res[j] = f2_2.x
        res[j + 1] = f2_2.y
        j += 2
        res[j] = f2_3.x
        res[j + 1] = f2_3.y
        j += 2
        res[j] = f2_4.x
        res[j + 1] = f2_4.y
        j += 2
        res[j] = f2_5.x
        res[j + 1] = f2_5.y
        j += 2

        # 3-element vectors from various combinations
        f3_1 = cuda.float64x3(one, two, three)  # three scalars
        f3_2 = cuda.float64x3(f2_1, one)  # vec2 + scalar
        f3_3 = cuda.float64x3(one, f2_1)  # scalar + vec2
        f3_4 = cuda.float64x3(f1_1, f1_1, f1_1)  # vec1 + vec1 + vec1

        res[j] = f3_1.x
        res[j + 1] = f3_1.y
        res[j + 2] = f3_1.z
        j += 3
        res[j] = f3_2.x
        res[j + 1] = f3_2.y
        res[j + 2] = f3_2.z
        j += 3
        res[j] = f3_3.x
        res[j + 1] = f3_3.y
        res[j + 2] = f3_3.z
        j += 3
        res[j] = f3_4.x
        res[j + 1] = f3_4.y
        res[j + 2] = f3_4.z
        j += 3

        # 4-element vectors from various combinations
        f4_1 = cuda.float64x4(one, two, three, four)  # four scalars
        f4_2 = cuda.float64x4(f2_1, f2_1)  # vec2 + vec2
        f4_3 = cuda.float64x4(f2_1, three, four)  # vec2 + scalar + scalar
        f4_4 = cuda.float64x4(one, f2_1, four)  # scalar + vec2 + scalar
        f4_5 = cuda.float64x4(one, two, f2_1)  # scalar + scalar + vec2
        f4_6 = cuda.float64x4(f1_1, f1_1, f1_1, f1_1)  # four vec1s

        res[j] = f4_1.x
        res[j + 1] = f4_1.y
        res[j + 2] = f4_1.z
        res[j + 3] = f4_1.w
        j += 4
        res[j] = f4_2.x
        res[j + 1] = f4_2.y
        res[j + 2] = f4_2.z
        res[j + 3] = f4_2.w
        j += 4
        res[j] = f4_3.x
        res[j + 1] = f4_3.y
        res[j + 2] = f4_3.z
        res[j + 3] = f4_3.w
        j += 4
        res[j] = f4_4.x
        res[j + 1] = f4_4.y
        res[j + 2] = f4_4.z
        res[j + 3] = f4_4.w
        j += 4
        res[j] = f4_5.x
        res[j + 1] = f4_5.y
        res[j + 2] = f4_5.z
        res[j + 3] = f4_5.w
        j += 4
        res[j] = f4_6.x
        res[j + 1] = f4_6.y
        res[j + 2] = f4_6.z
        res[j + 3] = f4_6.w

    # Total elements: 2 + 10 + 12 + 24 = 48
    res = np.zeros(48, dtype=np.float64)
    kernel[1, 1](res)

    expected = [
        # f1_1, f1_2
        1.0,
        1.0,
        # f2_1 through f2_5
        2.0,
        3.0,  # f2_1: (2, 3)
        1.0,
        3.0,  # f2_2: (f1_1=1, 3)
        2.0,
        1.0,  # f2_3: (2, f1_1=1)
        1.0,
        1.0,  # f2_4: (f1_1=1, f1_1=1)
        2.0,
        3.0,  # f2_5: copy of f2_1
        # f3_1 through f3_4
        1.0,
        2.0,
        3.0,  # f3_1: (1, 2, 3)
        2.0,
        3.0,
        1.0,  # f3_2: (f2_1=(2,3), 1)
        1.0,
        2.0,
        3.0,  # f3_3: (1, f2_1=(2,3))
        1.0,
        1.0,
        1.0,  # f3_4: (f1_1, f1_1, f1_1)
        # f4_1 through f4_6
        1.0,
        2.0,
        3.0,
        4.0,  # f4_1: (1, 2, 3, 4)
        2.0,
        3.0,
        2.0,
        3.0,  # f4_2: (f2_1, f2_1)
        2.0,
        3.0,
        3.0,
        4.0,  # f4_3: (f2_1, 3, 4)
        1.0,
        2.0,
        3.0,
        4.0,  # f4_4: (1, f2_1, 4)
        1.0,
        2.0,
        2.0,
        3.0,  # f4_5: (1, 2, f2_1)
        1.0,
        1.0,
        1.0,
        1.0,  # f4_6: (f1_1, f1_1, f1_1, f1_1)
    ]
    np.testing.assert_allclose(res, expected)


# ---------------------------------------------------------------------------
# Regression: compile-time-constant vector stores.
#
# Storing a compile-time-constant floating-point vector into a vector-typed
# array (the `dense<>` constant path) was miscompiled to an all-zero result on
# Windows. The bridge and the MLIR Python bindings embed distinct LLVM copies,
# and without ELF-style symbol interposition APFloat's fltSemantics singletons
# differ across the module boundary, so the dense float element iterator
# silently yielded zero. Integer constant vectors and runtime-built floating
# vectors were unaffected. See LLVM70Target.cpp::translateConstantOp.
# ---------------------------------------------------------------------------


def _store_constant_vector_kernel(vec_type, values):
    """Build a kernel that stores a constant `vec_type` into a vector view."""
    if len(values) == 1:
        (e0,) = values

        @cuda.jit
        def kernel(out):
            out.view(vec_type)[0] = vec_type(e0)

    elif len(values) == 2:
        e0, e1 = values

        @cuda.jit
        def kernel(out):
            out.view(vec_type)[0] = vec_type(e0, e1)

    elif len(values) == 3:
        e0, e1, e2 = values

        @cuda.jit
        def kernel(out):
            out.view(vec_type)[0] = vec_type(e0, e1, e2)

    else:
        e0, e1, e2, e3 = values

        @cuda.jit
        def kernel(out):
            out.view(vec_type)[0] = vec_type(e0, e1, e2, e3)

    return kernel


_CONSTANT_VECTOR_CASES = [
    (cuda.float16x2, np.float16, (1.0, 2.0)),
    (cuda.float16x4, np.float16, (1.0, 2.0, 3.0, 4.0)),
    (cuda.float32x2, np.float32, (1.0, 2.0)),
    (cuda.float32x3, np.float32, (1.0, 2.0, 3.0)),
    (cuda.float32x4, np.float32, (1.0, 2.0, 3.0, 4.0)),
    (cuda.float64x2, np.float64, (1.0, 2.0)),
    (cuda.float64x3, np.float64, (1.0, 2.0, 3.0)),
    (cuda.float64x4, np.float64, (1.0, 2.0, 3.0, 4.0)),
    # Integer constant vectors were never broken; kept as controls.
    (cuda.int32x2, np.int32, (5, 6)),
    (cuda.int32x4, np.int32, (5, 6, 7, 8)),
]


@pytest.mark.parametrize(
    "vec_type,dtype,values",
    _CONSTANT_VECTOR_CASES,
    ids=[case[0].name for case in _CONSTANT_VECTOR_CASES],
)
def test_constant_vector_store(vec_type, dtype, values):
    """A compile-time-constant vector must survive the store round-trip."""
    kernel = _store_constant_vector_kernel(vec_type, values)

    out = np.zeros(len(values), dtype=dtype)
    kernel[1, 1](out)
    cuda.synchronize()

    np.testing.assert_allclose(out.tolist(), values)


@pytest.mark.parametrize(
    "vec_type,dtype,values",
    [
        (cuda.float32x2, np.float32, (1.0, 2.0)),
        (cuda.float64x2, np.float64, (3.0, 4.0)),
    ],
    ids=["float32x2", "float64x2"],
)
def test_runtime_vector_store_matches_constant(vec_type, dtype, values):
    """Control: a runtime-built float vector store must also round-trip.

    This exercises the insertelement path (as opposed to the dense<> constant
    path) and guards against a regression in either construction route.
    """
    a, b = values

    @cuda.jit
    def kernel(out, x, y):
        out.view(vec_type)[0] = vec_type(x, y)

    out = np.zeros(len(values), dtype=dtype)
    kernel[1, 1](out, dtype(a), dtype(b))
    cuda.synchronize()

    np.testing.assert_allclose(out.tolist(), values)


def test_vector_load_store_unsigned_narrow_index():
    @cuda.jit
    def kernel(idx, src, dst_unaligned, dst_aligned):
        i = cuda.grid(1)
        if i < idx.size:
            k = idx[i]
            v = cuda.vector.load(src, k, 4)
            cuda.vector.store(dst_unaligned, k, v)
            va = cuda.vector.load(src, k, 4, 16)
            cuda.vector.store(dst_aligned, k, va, 16)

    idx = np.array([128, 200, 252], dtype=np.uint8)
    src = np.arange(256, dtype=np.float32)
    dst_unaligned = np.zeros(256, dtype=np.float32)
    dst_aligned = np.zeros(256, dtype=np.float32)
    kernel[1, 32](idx, src, dst_unaligned, dst_aligned)

    expected = np.zeros(256, dtype=np.float32)
    for k in idx.astype(np.int64):
        expected[k : k + 4] = src[k : k + 4]
    np.testing.assert_array_equal(dst_unaligned, expected)
    np.testing.assert_array_equal(dst_aligned, expected)
