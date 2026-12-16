# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import re

import numpy as np
import pytest
from gpu_utils import requires_nvvm_arch
from numba_cuda_mlir import compiler, cuda, tools, types
from numba_cuda_mlir.caching import MLIRCacheImpl
from numba_cuda_mlir.numba_cuda.core import config
from numba_cuda_mlir.types import float32


@pytest.mark.parametrize("in_device_function", [False, True])
def test_runtime_shared_requires_launch_budget(in_device_function):
    @cuda.jit(device=True, inline="never")
    def allocate(n):
        shared = cuda.shared.array(n[0], dtype=np.int32)
        return shared.size

    @cuda.jit
    def kernel(n, out):
        if in_device_function:
            out[0] = allocate(n)
        else:
            shared = cuda.shared.array(n[0], dtype=np.int32)
            out[0] = shared.size

    n = cuda.to_device(np.array([4], dtype=np.int64))
    out = cuda.device_array(1, dtype=np.int64)
    # Shape inspection keeps this regression safe even if the guard is absent.
    missing_budget = kernel[1, 1]
    with pytest.raises(ValueError, match="nonzero sharedmem"):
        missing_budget(n, out)

    with_budget = kernel[1, 1, 0, 16]
    for _ in range(2):
        with_budget(n, out)
        np.testing.assert_array_equal(out.copy_to_host(), [4])

    # Check the compiled native kernel and retained launch configurations too.
    with pytest.raises(ValueError, match="nonzero sharedmem"):
        kernel[1, 1, 0, 0](n, out)
    with pytest.raises(ValueError, match="nonzero sharedmem"):
        missing_budget(n, out)


def test_runtime_shared_allocation_checks_remaining_bytes(monkeypatch):
    from numba_cuda_mlir._mlir.dialects import llvm

    # Exit the single thread on the failure path so the GPU context stays usable.
    # The unmodified PTX is checked in test_explicit_alignment_reaches_ptx_and_optimized_ir.
    inline_asm = llvm.inline_asm

    def exit_on_trap(res, operands_, asm_string, constraints, **kwargs):
        return inline_asm(
            res, operands_, "exit;" if asm_string == "trap;" else asm_string, constraints, **kwargs
        )

    monkeypatch.setattr(llvm, "inline_asm", exit_on_trap)

    @cuda.jit
    def kernel(n, out):
        prefix = cuda.shared.array(n[0], dtype=np.uint8)
        values = cuda.shared.array((n[1], n[2]), dtype=np.int32, alignment=16)
        out[0] = prefix.size + values.size

    # The first three bytes are followed by thirteen bytes of padding.
    for shape, budget, expected in [
        ([3, 2, 2], 32, 7),
        ([3, 2, 2], 31, -1),
        ([3, 0, 1 << 62], 16, 3),
        ([3, 1 << 62, 4], 31, -1),
        ([3, -1, 0], 31, -1),
        (np.array([200, 1, 200], dtype=np.uint8), 1008, 400),
    ]:
        n = cuda.to_device(np.asarray(shape))
        out = cuda.to_device(np.array([-1], dtype=np.int64))
        kernel[1, 1, 0, budget](n, out)
        assert out.copy_to_host()[0] == expected


@pytest.mark.parametrize("dtype", [np.dtype("S0"), np.dtype("U0")])
def test_runtime_shared_zero_width_elements(dtype):
    @cuda.jit
    def kernel(n, out):
        values = cuda.shared.array(n[0], dtype=dtype)
        tail = cuda.shared.array(0, dtype=np.uint8)
        out[0] = values.size
        out[1] = values.nbytes
        out[2] = tail.size

    n = cuda.to_device(np.array([100], dtype=np.int64))
    out = cuda.to_device(np.full(3, -1, dtype=np.int64))
    kernel[1, 1, 0, 1](n, out)
    np.testing.assert_array_equal(out.copy_to_host(), [100, 0, 1])


@pytest.mark.parametrize("legacy_cache", [False, True])
def test_runtime_shared_requires_launch_budget_after_disk_cache(
    monkeypatch, tmp_path, legacy_cache
):
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))

    def kernel(n, out):
        shared = cuda.shared.array(n[0], dtype=np.int32)
        out[0] = shared.size

    n = cuda.to_device(np.array([4], dtype=np.int64))
    out = cuda.device_array(1, dtype=np.int64)
    original = cuda.jit(cache=True)(kernel)
    with monkeypatch.context() as patch:
        if legacy_cache:
            reduce = MLIRCacheImpl.reduce

            def without_budget_metadata(self, cres):
                payload = reduce(self, cres)
                payload["has_runtime_sized_shared_memory"] = payload.pop(
                    "uses_checked_runtime_shared_memory"
                )
                return payload

            patch.setattr(MLIRCacheImpl, "reduce", without_budget_metadata)
        original[1, 1, 0, 16](n, out)
    np.testing.assert_array_equal(out.copy_to_host(), [4])

    restored = cuda.jit(cache=True)(kernel)
    with pytest.raises(ValueError, match="nonzero sharedmem"):
        restored[1, 1](n, out)
    # Older entries must be recompiled because they cannot enforce the guard.
    assert sum(restored.stats.cache_hits.values()) == (0 if legacy_cache else 1)
    assert sum(restored.stats.cache_misses.values()) == (1 if legacy_cache else 0)
    restored[1, 1, 0, 16](n, out)
    np.testing.assert_array_equal(out.copy_to_host(), [4])


def test_static_shared_and_zero_sized_views_allow_zero_budget():
    @cuda.jit
    def kernel(out):
        fixed = cuda.shared.array(4, dtype=np.int32)
        view = cuda.shared.array(0, dtype=np.int32)
        fixed[0] = 17
        out[0] = fixed[0]
        out[1] = view.size

    out = cuda.device_array(2, dtype=np.int64)
    kernel[1, 1](out)
    np.testing.assert_array_equal(out.copy_to_host(), [17, 0])
    kernel[1, 1, 0, 0](out)
    np.testing.assert_array_equal(out.copy_to_host(), [17, 0])


def test_dynamic_shared_after_control_flow():
    """shared.array(0) lowers after a branch without a compiler crash."""

    @cuda.jit
    def k(inp, out):
        if cuda.threadIdx.x != 0 or cuda.blockIdx.x != 0:
            return
        shared = cuda.shared.array(0, dtype=float32)
        for i in range(inp.size):
            shared[i] = inp[i]
        for i in range(out.size):
            out[i] = shared[i]

    inp = np.array([7.0, 8.0], dtype=np.float32)
    out = cuda.to_device(np.zeros(2, dtype=np.float32))
    k[1, 1, 0, 8](cuda.to_device(inp), out)
    np.testing.assert_allclose(out.copy_to_host(), inp)


def test_runtime_shaped_shared_after_control_flow():
    """Runtime-shaped shared arrays lower after a branch without a
    compiler crash."""

    @cuda.jit
    def k(n_arr, inp, out):
        if cuda.threadIdx.x != 0 or cuda.blockIdx.x != 0:
            return
        n = n_arr[0]
        shared = cuda.shared.array(n, dtype=float32)
        for i in range(inp.size):
            shared[i] = inp[i]
        for i in range(out.size):
            out[i] = shared[i]

    n_arr = np.array([2], dtype=np.int32)
    inp = np.array([9.0, 10.0], dtype=np.float32)
    out = cuda.to_device(np.zeros(2, dtype=np.float32))
    k[1, 1, 0, 8](cuda.to_device(n_arr), cuda.to_device(inp), out)
    np.testing.assert_allclose(out.copy_to_host(), inp)


def test_dynamic_shared_after_conditional_runtime_shaped_shared():
    """Multiple shared arrays across control flow keep offset values valid."""

    @cuda.jit
    def k(flag, n_arr, out):
        if flag[0] != 0:
            n = n_arr[0]
            scratch = cuda.shared.array(n, dtype=float32)
            scratch[0] = 13.0

        shared = cuda.shared.array(0, dtype=float32)
        shared[0] = 21.0

        if flag[0] != 0:
            out[0] = scratch[0]
        out[1] = shared[0]

    flag = np.array([1], dtype=np.int32)
    n_arr = np.array([2], dtype=np.int32)
    out = cuda.to_device(np.zeros(2, dtype=np.float32))
    k[1, 1, 0, 16](cuda.to_device(flag), cuda.to_device(n_arr), out)
    np.testing.assert_allclose(out.copy_to_host(), np.array([13.0, 21.0], dtype=np.float32))


def _mixed_shared_kernel(dtype, static_first):
    @cuda.jit
    def kernel(out, extent):
        if static_first:
            fixed = cuda.shared.array(16, dtype=dtype)
            dynamic = cuda.shared.array(0, dtype=dtype)
        else:
            dynamic = cuda.shared.array(0, dtype=dtype)
            fixed = cuda.shared.array(16, dtype=dtype)
        t = cuda.threadIdx.x
        fixed[t] = 10 + t
        dynamic[t] = 100 + t
        cuda.syncthreads()
        out[t] = fixed[(t + 1) % 16] + dynamic[t]
        if t == 0:
            extent[0] = dynamic.size

    return kernel


@pytest.mark.parametrize("static_first", [True, False])
@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float64])
def test_static_and_dynamic_shared_are_disjoint(dtype, static_first):
    kernel = _mixed_shared_kernel(dtype, static_first)
    out = cuda.device_array(16, dtype=np.int64)
    extent = cuda.device_array(1, dtype=np.int64)
    kernel[1, 16, 0, 32 * np.dtype(dtype).itemsize](out, extent)
    t = np.arange(16)
    np.testing.assert_array_equal(out.copy_to_host(), 110 + (t + 1) % 16 + t)
    np.testing.assert_array_equal(extent.copy_to_host(), [32])


@pytest.mark.parametrize(
    "cc",
    [(9, 0), pytest.param((12, 0), marks=requires_nvvm_arch("120"))],
)
@pytest.mark.parametrize("static_first", [True, False])
def test_dynamic_shared_ptx_uses_external_region_and_launch_extent(monkeypatch, cc, static_first):
    # A target snapshot suffices for compilation; no CUDA context is needed.
    monkeypatch.setattr(
        tools,
        "get_gpu_compute_capability",
        lambda as_type=str: cc if as_type is tuple else f"sm_{cc[0]}{cc[1]}",
    )
    kernel = _mixed_shared_kernel(np.int32, static_first)
    ptx, _ = compiler.compile_ptx(kernel, types.void(types.int64[::1], types.int64[::1]), cc=cc)
    assert re.search(
        r"\.extern \.shared \.align 8 \.b8 __numba_cuda_mlir_dynamic_shared_\w+\[\];", ptx
    )
    assert re.search(r"\.shared \.align 8 \.b8 static_shared_memory_\d+\[64\];", ptx)
    assert "%dynamic_smem_size" in ptx
    assert "st.shared" in ptx
    assert "ld.shared" in ptx


@pytest.mark.parametrize(
    "cc",
    [(9, 0), pytest.param((12, 0), marks=requires_nvvm_arch("120a"))],
)
def test_explicit_alignment_reaches_ptx_and_optimized_ir(monkeypatch, cc):
    monkeypatch.setattr(
        tools,
        "get_gpu_compute_capability",
        lambda as_type=str: cc if as_type is tuple else f"sm_{cc[0]}{cc[1]}",
    )

    @cuda.jit
    def kernel(n, out):
        prefix = cuda.shared.array((n[0], n[1]), dtype=np.int32, alignment=16)
        tail = cuda.shared.array(0, dtype=np.float64)
        prefix[0, 0] = 7
        tail[0] = 21.0
        out[0] = prefix[0, 0]
        out[1] = tail[0]

    sig = types.void(types.int64[::1], types.int64[::1])
    # The strongest requested alignment is applied to the external symbol.
    ptx, _ = compiler.compile_ptx(kernel, sig, cc=cc)
    assert re.search(
        r"\.extern \.shared \.align 16 \.b8 __numba_cuda_mlir_dynamic_shared_\w+\[\];", ptx
    )
    assert "trap;" in ptx
    # The runtime-sized array's alignment assumption must survive optimization
    # instead of being erased as a dead op with an unused result.
    optimized = compiler.compile_mlir(kernel, sig, optimized=True)
    assert re.search(r'llvm\.intr\.assume .*\["align"\(', optimized)


def test_byte_view_after_runtime_allocation():
    @cuda.jit
    def kernel(prefix_size, out):
        prefix = cuda.shared.array(prefix_size, dtype=np.uint8)
        prefix[0] = 1
        rest = cuda.shared.array(0, dtype=np.uint8)
        aligned = cuda.shared.array(0, dtype=np.uint8, alignment=8)
        out[0] = rest.size
        out[1] = aligned.size

    out = cuda.device_array(2, dtype=np.int64)
    kernel[1, 1, 0, 19](3, out)
    np.testing.assert_array_equal(out.copy_to_host(), [16, 11])


def test_runtime_allocations_align_each_window():
    @cuda.jit
    def kernel(n, out):
        prefix = cuda.shared.array(n[0], dtype=np.uint8)
        middle = cuda.shared.array((n[0], n[1]), dtype=np.int32, alignment=16)
        tail = cuda.shared.array(0, dtype=np.float64, alignment=32)
        prefix[0] = 7
        middle[0, 0] = 13
        tail[0] = 21
        out[0] = prefix[0]
        out[1] = middle[0, 0]
        out[2] = tail[0]
        out[3] = tail.size

    out = cuda.device_array(4, dtype=np.int64)
    # [0,3), padding, [16,40), padding, [64,96): four float64s.
    kernel[1, 1, 0, 96](cuda.to_device(np.array([3, 2], dtype=np.int64)), out)
    np.testing.assert_array_equal(out.copy_to_host(), [7, 13, 21, 4])


@pytest.mark.parametrize("prefix_size,expected", [(3, 3), (24, 1), (31, 0), (32, 0)])
def test_remaining_extent_clamps_after_runtime_allocation(prefix_size, expected):
    @cuda.jit
    def kernel(n, out):
        prefix = cuda.shared.array(n[0], dtype=np.uint8)
        tail = cuda.shared.array(0, dtype=np.int64)
        again = cuda.shared.array(0, dtype=np.int64)
        out[0] = prefix.size
        out[1] = tail.size
        out[2] = again.size

    out = cuda.device_array(3, dtype=np.int64)
    kernel[1, 1, 0, 32](cuda.to_device(np.array([prefix_size], dtype=np.int64)), out)
    np.testing.assert_array_equal(out.copy_to_host(), [prefix_size, expected, expected])


@pytest.mark.parametrize("prefix_size", [0, 3])
def test_zero_sized_shared_views_alias(prefix_size):
    @cuda.jit
    def kernel(n, out, extents):
        if n[0]:
            prefix = cuda.shared.array(n[0], dtype=np.uint8)
            prefix[0] = 7
        # Numba-CUDA's documented mixed-dtype partitioning idiom. The same
        # views also work after a runtime allocation and its alignment padding.
        f32_arr = cuda.shared.array(0, dtype=np.float32)
        i32_arr = cuda.shared.array(0, dtype=np.int32)[1:]
        f32_arr[0] = 3.14
        i32_arr[0] = 1
        out[0] = f32_arr[0]
        out[1] = i32_arr[0]
        out[2] = prefix[0] if n[0] else 0
        extents[0] = f32_arr.size
        extents[1] = i32_arr.size

    out = cuda.device_array(3, dtype=np.float64)
    extents = cuda.device_array(2, dtype=np.int64)
    dynamic_bytes = 12 if prefix_size else 8
    kernel[1, 1, 0, dynamic_bytes](
        cuda.to_device(np.array([prefix_size], dtype=np.int64)), out, extents
    )
    np.testing.assert_allclose(out.copy_to_host(), [3.14, 1, 7 if prefix_size else 0])
    np.testing.assert_array_equal(extents.copy_to_host(), [2, 1])


def test_zero_sized_shared_view_does_not_reserve_runtime_allocation():
    @cuda.jit
    def kernel(n, out):
        whole = cuda.shared.array(0, dtype=np.int32)
        prefix = cuda.shared.array(n[0], dtype=np.int32)
        tail = cuda.shared.array(0, dtype=np.int32)
        prefix[0] = 7
        tail[0] = 13
        out[0] = whole[0]
        out[1] = whole[3]
        out[2] = tail.size

    out = cuda.device_array(3, dtype=np.int64)
    # The three-int prefix reserves [0,12); the int32 tail starts at byte 12.
    kernel[1, 1, 0, 32](cuda.to_device(np.array([3], dtype=np.int64)), out)
    np.testing.assert_array_equal(out.copy_to_host(), [7, 13, 5])


@pytest.mark.parametrize("take_branch", [0, 1])
def test_remaining_extent_after_conditional_allocation(take_branch):
    @cuda.jit
    def kernel(flag, n, out):
        if flag[0]:
            prefix = cuda.shared.array(n[0], dtype=np.uint8)
            prefix[0] = 13
        tail = cuda.shared.array(0, dtype=np.int32)
        tail[0] = 21
        out[0] = tail.size
        out[1] = tail[0]
        if flag[0]:
            out[2] = prefix[0]
        else:
            out[2] = 0

    out = cuda.device_array(3, dtype=np.int64)
    flag = cuda.to_device(np.array([take_branch], dtype=np.int64))
    n = cuda.to_device(np.array([3], dtype=np.int64))
    kernel[1, 1, 0, 32](flag, n, out)
    np.testing.assert_array_equal(
        out.copy_to_host(), [7 if take_branch else 8, 21, 13 * take_branch]
    )


@pytest.mark.parametrize(
    "cc",
    [(9, 0), pytest.param((12, 0), marks=requires_nvvm_arch("120"))],
)
@pytest.mark.parametrize("runtime_sized", [False, True])
@pytest.mark.parametrize(
    "dtype,alignment",
    [(cuda.int8x3, 8), (cuda.int16x3, 8), (cuda.float32x3, 16), (cuda.float64x3, 32)],
)
def test_x3_shared_ptx_alignment(monkeypatch, cc, runtime_sized, dtype, alignment):
    monkeypatch.setattr(
        tools,
        "get_gpu_compute_capability",
        lambda as_type=str: cc if as_type is tuple else f"sm_{cc[0]}{cc[1]}",
    )

    @cuda.jit
    def kernel(n, out):
        if runtime_sized:
            shared = cuda.shared.array(n[0], dtype=dtype)
        else:
            shared = cuda.shared.array(0, dtype=dtype)
        shared[cuda.threadIdx.x] = dtype(1, 2, 3)
        cuda.syncthreads()
        out[0] = shared.size
        out[1] = shared[0].x

    ptx, _ = compiler.compile_ptx(kernel, types.void(types.int64[::1], types.int64[::1]), cc=cc)
    assert re.search(
        rf"\.extern \.shared \.align {alignment} \.b8 __numba_cuda_mlir_dynamic_shared_\w+\[\];",
        ptx,
    )


@pytest.mark.parametrize("runtime_sized", [False, True])
@pytest.mark.parametrize("alignment", [None, 64])
@pytest.mark.parametrize(
    "dtype,element_bytes",
    [(cuda.int8x3, 4), (cuda.int16x3, 8), (cuda.float32x3, 16), (cuda.float64x3, 32)],
)
def test_x3_shared_allocation_stride(runtime_sized, alignment, dtype, element_bytes):
    @cuda.jit
    def kernel(n, out, extent):
        prefix = cuda.shared.array(n[1], dtype=np.uint8)
        prefix[0] = 99
        if runtime_sized:
            shared = cuda.shared.array(n[0], dtype=dtype, alignment=alignment)
        else:
            shared = cuda.shared.array(0, dtype=dtype, alignment=alignment)
        for i in range(n[0]):
            shared[i] = dtype(i + 1, i + 11, i + 21)
        if runtime_sized:
            tail = cuda.shared.array(n[1], dtype=np.uint8)
            tail[0] = 77
        cuda.syncthreads()
        for i in range(n[0]):
            out[3 * i] = shared[i].x
            out[3 * i + 1] = shared[i].y
            out[3 * i + 2] = shared[i].z
        out[3 * n[0]] = prefix[0]
        if runtime_sized:
            out[3 * n[0] + 1] = tail[0]
        extent[0] = shared.size

    count = 5
    # The three-byte prefix forces padding before the vector array. A stronger
    # requested alignment changes the base, but not the vector element stride.
    start = max(alignment or 1, element_bytes)
    shared_bytes = start + count * element_bytes
    if runtime_sized:
        shared_bytes += 3
    out = cuda.device_array(3 * count + 1 + runtime_sized, dtype=np.int64)
    extent = cuda.device_array(1, dtype=np.int64)
    n = cuda.to_device(np.array([count, 3], dtype=np.int64))
    kernel[1, 1, 0, shared_bytes](n, out, extent)
    expected = [value for i in range(count) for value in (i + 1, i + 11, i + 21)] + [99]
    if runtime_sized:
        expected.append(77)
    np.testing.assert_array_equal(out.copy_to_host(), expected)
    np.testing.assert_array_equal(extent.copy_to_host(), [count])


@pytest.mark.parametrize("allocation", ["runtime", "view", "static", "local"])
@pytest.mark.parametrize(
    "dtype,element_bytes",
    [
        (cuda.int8x3, 4),
        (cuda.int16x3, 8),
        (cuda.float32x3, 16),
        (cuda.float64x3, 32),
        (cuda.float32x2, 8),
        (cuda.float32x4, 16),
    ],
)
def test_vector_array_byte_metadata(allocation, dtype, element_bytes):
    @cuda.jit
    def kernel(n, out):
        if allocation == "runtime":
            shared = cuda.shared.array(n[0], dtype=dtype)
        elif allocation == "view":
            shared = cuda.shared.array(0, dtype=dtype)
        elif allocation == "static":
            shared = cuda.shared.array(2, dtype=dtype)
        else:
            shared = cuda.local.array(2, dtype=dtype)
        tail = cuda.shared.array(0, dtype=np.uint8)
        out[0] = shared.strides[0]
        out[1] = shared.itemsize
        out[2] = shared.nbytes
        out[3] = 64 - tail.size

    n = cuda.to_device(np.array([2], dtype=np.int64))
    out = cuda.device_array(4, dtype=np.int64)
    kernel[1, 1, 0, 64](n, out)
    count = 64 // element_bytes if allocation == "view" else 2
    reserved = count * element_bytes if allocation == "runtime" else 0
    np.testing.assert_array_equal(
        out.copy_to_host(),
        [
            element_bytes,
            element_bytes,
            count * element_bytes,
            reserved,
        ],
    )


def test_multidimensional_vector_array_byte_metadata():
    @cuda.jit
    def kernel(n, out):
        shared = cuda.shared.array((n[0], 2), dtype=cuda.float32x3)
        tail = cuda.shared.array(0, dtype=np.uint8)
        transposed = shared.T
        out[0] = shared.strides[0]
        out[1] = shared.strides[1]
        out[2] = shared.nbytes
        out[3] = 96 - tail.size
        out[4] = transposed.strides[0]
        out[5] = transposed.strides[1]
        out[6] = transposed.nbytes

    n = cuda.to_device(np.array([2], dtype=np.int64))
    out = cuda.device_array(7, dtype=np.int64)
    kernel[1, 1, 0, 96](n, out)
    np.testing.assert_array_equal(out.copy_to_host(), [32, 16, 64, 64, 16, 32, 64])


@pytest.mark.parametrize("strong_alignment_first", [False, True])
def test_extension_shared_base_access_preserves_region_and_alignment(strong_alignment_first):
    from numba_cuda_mlir import extending
    from numba_cuda_mlir._mlir.dialects import arith, llvm, memref
    from numba_cuda_mlir._mlir.extras import types as T
    from numba_cuda_mlir.lowering_utilities import index_of

    @extending.intrinsic
    def store_at_shared_base(typingctx, value):
        def codegen(builder, target, args, kwargs):
            if strong_alignment_first:
                builder._get_shared_memory_base(64)
            base = builder._get_shared_memory_base()
            if not strong_alignment_first:
                builder._get_shared_memory_base(64)
            pointer_index = memref.extract_aligned_pointer_as_index(base)
            pointer = llvm.inttoptr(
                llvm.PointerType.get(3), arith.index_cast(T.i64(), pointer_index)
            )
            pointer = llvm.addrspacecast(llvm.PointerType.get(), pointer)
            llvm.store(builder.load_var(args[0]), pointer, alignment=8)
            builder.store_var(target, memref.dim(base, index_of(0)))

        return types.int64(value), codegen

    extending.refresh_registries()

    @cuda.jit
    def kernel(out):
        out[0] = store_at_shared_base(np.int64(37))
        view = cuda.shared.array(0, dtype=np.int64)
        out[1] = view[0]
        out[2] = view.size

    out = cuda.device_array(3, dtype=np.int64)
    kernel[1, 1, 0, 128](out)
    np.testing.assert_array_equal(out.copy_to_host(), [128, 37, 16])
    ptx = next(iter(kernel.inspect_asm().values()))
    assert re.search(
        r"\.extern \.shared \.align 64 \.b8 __numba_cuda_mlir_dynamic_shared_\w+\[\];", ptx
    )
