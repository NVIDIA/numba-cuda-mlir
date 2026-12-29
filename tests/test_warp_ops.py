# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import numpy as np
from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda import (
    all_sync,
    any_sync,
    ballot_sync,
    eq_sync,
    match_all_sync,
    match_any_sync,
)
from numba_cuda_mlir.numba_cuda.core import errors
from numba_cuda_mlir.numba_cuda.testing import cc_X_or_above


def _safe_cc_check(cc):
    return cc_X_or_above(*cc)


# vote_sync kernels
def use_any_sync(ary_in, ary_out):
    i = cuda.grid(1)
    pred = cuda.any_sync(0xFFFFFFFF, ary_in[i])
    ary_out[i] = pred


def use_all_sync(ary_in, ary_out):
    i = cuda.grid(1)
    pred = cuda.all_sync(0xFFFFFFFF, ary_in[i])
    ary_out[i] = pred


def use_eq_sync(ary_in, ary_out):
    i = cuda.grid(1)
    pred = cuda.eq_sync(0xFFFFFFFF, ary_in[i])
    ary_out[i] = pred


def use_ballot_sync(ary_in, ary_out):
    i = cuda.grid(1)
    ballot = cuda.ballot_sync(0xFFFFFFFF, ary_in[i])
    ary_out[i] = ballot


# match_sync kernels
def use_match_any_sync(ary_in, ary_out):
    i = cuda.grid(1)
    mask = cuda.match_any_sync(0xFFFFFFFF, ary_in[i])
    ary_out[i] = mask


def use_match_all_sync(ary_in, ary_mask_out, ary_pred_out):
    i = cuda.grid(1)
    mask, pred = cuda.match_all_sync(0xFFFFFFFF, ary_in[i])
    ary_mask_out[i] = mask
    ary_pred_out[i] = pred


# activemask kernel
def use_activemask(ary_out):
    i = cuda.grid(1)
    mask = cuda.activemask()
    ary_out[i] = mask


@pytest.mark.skipif(not _safe_cc_check((7, 0)), reason="Vote sync requires CC 7.0 or greater")
class TestVoteSyncOperations:
    def test_any_sync_one_true(self):
        compiled = cuda.jit(use_any_sync)
        ary_in = np.zeros(32, dtype=np.int32)
        ary_in[5] = 1  # One thread has true predicate
        ary_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 1)

    def test_any_sync_all_false(self):
        compiled = cuda.jit(use_any_sync)
        ary_in = np.zeros(32, dtype=np.int32)
        ary_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 0)

    def test_all_sync_all_true(self):
        compiled = cuda.jit(use_all_sync)
        ary_in = np.ones(32, dtype=np.int32)
        ary_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 1)

    def test_all_sync_one_false(self):
        compiled = cuda.jit(use_all_sync)
        ary_in = np.ones(32, dtype=np.int32)
        ary_in[15] = 0  # One thread has false predicate
        ary_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 0)

    def test_eq_sync_all_same(self):
        compiled = cuda.jit(use_eq_sync)
        ary_in = np.ones(32, dtype=np.int32)
        ary_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 1)

    def test_eq_sync_all_same_zeros(self):
        compiled = cuda.jit(use_eq_sync)
        ary_in = np.zeros(32, dtype=np.int32)
        ary_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 1)

    def test_eq_sync_different(self):
        compiled = cuda.jit(use_eq_sync)
        ary_in = np.zeros(32, dtype=np.int32)
        ary_in[0] = 1  # First thread different
        ary_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 0)

    def test_ballot_sync(self):
        compiled = cuda.jit(use_ballot_sync)
        ary_in = np.zeros(32, dtype=np.int32)
        ary_in[0] = 1
        ary_in[5] = 1
        ary_in[31] = 1
        expected = (1 << 0) | (1 << 5) | (1 << 31)
        ary_out = np.zeros(32, dtype=np.uint32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == expected)

    def test_ballot_sync_all_true(self):
        compiled = cuda.jit(use_ballot_sync)
        ary_in = np.ones(32, dtype=np.int32)
        ary_out = np.zeros(32, dtype=np.uint32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 0xFFFFFFFF)

    def test_ballot_sync_none_true(self):
        compiled = cuda.jit(use_ballot_sync)
        ary_in = np.zeros(32, dtype=np.int32)
        ary_out = np.zeros(32, dtype=np.uint32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 0)


@pytest.mark.skipif(not _safe_cc_check((7, 0)), reason="Match sync requires CC 7.0 or greater")
class TestMatchSyncOperations:
    def test_match_any_sync_all_same(self):
        compiled = cuda.jit(use_match_any_sync)
        ary_in = np.full(32, 42, dtype=np.int32)
        ary_out = np.zeros(32, dtype=np.uint32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 0xFFFFFFFF)

    def test_match_any_sync_two_groups(self):
        compiled = cuda.jit(use_match_any_sync)
        ary_in = np.array([1 if i < 16 else 2 for i in range(32)], dtype=np.int32)
        ary_out = np.zeros(32, dtype=np.uint32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        # First 16 threads should match with mask 0x0000FFFF
        assert np.all(ary_out[:16] == 0x0000FFFF)
        # Last 16 threads should match with mask 0xFFFF0000
        assert np.all(ary_out[16:] == 0xFFFF0000)

    def test_match_all_sync_all_same(self):
        compiled = cuda.jit(use_match_all_sync)
        ary_in = np.full(32, 42, dtype=np.int32)
        ary_mask_out = np.zeros(32, dtype=np.uint32)
        ary_pred_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_mask_out_d = cuda.to_device(ary_mask_out)
        ary_pred_out_d = cuda.to_device(ary_pred_out)
        compiled[1, 32](ary_in_d, ary_mask_out_d, ary_pred_out_d)
        ary_mask_out = ary_mask_out_d.copy_to_host()
        ary_pred_out = ary_pred_out_d.copy_to_host()
        assert np.all(ary_mask_out == 0xFFFFFFFF)
        assert np.all(ary_pred_out == 1)

    def test_match_all_sync_not_all_same(self):
        compiled = cuda.jit(use_match_all_sync)
        ary_in = np.array([1 if i < 16 else 2 for i in range(32)], dtype=np.int32)
        ary_mask_out = np.zeros(32, dtype=np.uint32)
        ary_pred_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_mask_out_d = cuda.to_device(ary_mask_out)
        ary_pred_out_d = cuda.to_device(ary_pred_out)
        compiled[1, 32](ary_in_d, ary_mask_out_d, ary_pred_out_d)
        ary_pred_out = ary_pred_out_d.copy_to_host()
        # Predicate should be false since not all threads have same value
        assert np.all(ary_pred_out == 0)


@pytest.mark.skipif(not _safe_cc_check((7, 0)), reason="Activemask requires CC 7.0 or greater")
class TestActivemask:
    def test_activemask_full_warp(self):
        compiled = cuda.jit(use_activemask)
        ary_out = np.zeros(32, dtype=np.uint32)
        ary_out_d = cuda.to_device(ary_out)
        compiled[1, 32](ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out == 0xFFFFFFFF)


@pytest.mark.skipif(
    not _safe_cc_check((7, 0)), reason="Vote sync with partial mask requires CC 7.0+"
)
class TestVoteSyncPartialMask:
    def test_any_sync_partial_mask(self):
        @cuda.jit
        def use_any_sync_partial(ary_in, ary_out):
            i = cuda.grid(1)
            # Only first 16 threads participate
            if i < 16:
                pred = cuda.any_sync(0x0000FFFF, ary_in[i])
                ary_out[i] = pred

        ary_in = np.zeros(32, dtype=np.int32)
        ary_in[5] = 1  # Thread 5 has true
        ary_out = np.zeros(32, dtype=np.int32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        use_any_sync_partial[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        # First 16 threads should all see true
        assert np.all(ary_out[:16] == 1)

    def test_ballot_sync_partial_mask(self):
        @cuda.jit
        def use_ballot_sync_partial(ary_in, ary_out):
            i = cuda.grid(1)
            # Only first 16 threads participate
            if i < 16:
                ballot = cuda.ballot_sync(0x0000FFFF, ary_in[i])
                ary_out[i] = ballot

        ary_in = np.zeros(32, dtype=np.int32)
        ary_in[0] = 1
        ary_in[5] = 1
        ary_in[15] = 1
        expected = (1 << 0) | (1 << 5) | (1 << 15)
        ary_out = np.zeros(32, dtype=np.uint32)
        ary_in_d = cuda.to_device(ary_in)
        ary_out_d = cuda.to_device(ary_out)
        use_ballot_sync_partial[1, 32](ary_in_d, ary_out_d)
        ary_out = ary_out_d.copy_to_host()
        assert np.all(ary_out[:16] == expected)


ALL_MATCH_SYNC_DTYPES = [
    (np.bool_, False, True),
    (np.int8, np.int8(-5), np.int8(7)),
    (np.uint8, np.uint8(200), np.uint8(201)),
    (np.int16, np.int16(-1000), np.int16(1000)),
    (np.uint16, np.uint16(50000), np.uint16(50001)),
    (np.int32, np.int32(-100000), np.int32(100000)),
    (np.uint32, np.uint32(0x80000000), np.uint32(0x80000001)),
    (np.int64, np.int64(-1 << 40), np.int64(1 << 40)),
    (np.uint64, np.uint64(0x8000000000000000), np.uint64(0x8000000000000001)),
    (np.float16, np.float16(1.5), np.float16(-2.25)),
    (np.float32, np.float32(3.14), np.float32(-2.71)),
    (np.float64, np.float64(1e100), np.float64(-1e100)),
]

ALL_VOTE_PREDICATE_DTYPES = [
    (np.bool_, False, True),
    (np.int8, np.int8(0), np.int8(2)),
    (np.uint8, np.uint8(0), np.uint8(2)),
    (np.int16, np.int16(0), np.int16(2)),
    (np.uint16, np.uint16(0), np.uint16(2)),
    (np.int32, np.int32(0), np.int32(2)),
    (np.uint32, np.uint32(0), np.uint32(2)),
    (np.int64, np.int64(0), np.int64(2)),
    (np.uint64, np.uint64(0), np.uint64(2)),
]

INVALID_VOTE_PREDICATE_DTYPES = [
    np.complex64,
    np.complex128,
    np.float16,
    np.float32,
    np.float64,
]

INVALID_MASK_DTYPES = [
    np.float32,
    np.float64,
    np.complex64,
    np.complex128,
    np.bool_,
]

MASK_WIDTH_CASES = [
    ("int8_neg1", np.int8(-1), 32, 0xFFFFFFFF),
    ("int8_pos", np.int8(0x0F), 4, 0x0000000F),
    ("uint8", np.uint8(0xFF), 8, 0x000000FF),
    ("int16_neg1", np.int16(-1), 32, 0xFFFFFFFF),
    ("uint16", np.uint16(0xFFFF), 16, 0x0000FFFF),
    ("int32", np.int32(-1), 32, 0xFFFFFFFF),
    ("uint32", np.uint32(0xFFFFFFFF), 32, 0xFFFFFFFF),
    ("int64", np.int64(-1), 32, 0xFFFFFFFF),
    ("uint64", np.uint64(0xDEAD0000FFFFFFFF), 32, 0xFFFFFFFF),
]


@pytest.mark.skipif(not _safe_cc_check((7, 0)), reason="Match sync requires CC 7.0 or greater")
class TestMatchSyncDtypes:
    @pytest.mark.parametrize("dtype,val_a,val_b", ALL_MATCH_SYNC_DTYPES)
    def test_match_any_sync_all_dtypes(self, dtype, val_a, val_b):
        @cuda.jit
        def kernel(ary_in, ary_out):
            i = cuda.grid(1)
            ary_out[i] = cuda.match_any_sync(0xFFFFFFFF, ary_in[i])

        # All lanes equal -> full warp mask
        ary_same = np.full(32, val_a, dtype=dtype)
        out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        kernel[1, 32](cuda.to_device(ary_same), out_d)
        assert np.all(out_d.copy_to_host() == 0xFFFFFFFF)

        # Two groups of 16 lanes
        ary_split = np.array([val_a if i < 16 else val_b for i in range(32)], dtype=dtype)
        out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        kernel[1, 32](cuda.to_device(ary_split), out_d)
        out = out_d.copy_to_host()
        assert np.all(out[:16] == 0x0000FFFF)
        assert np.all(out[16:] == 0xFFFF0000)

    @pytest.mark.parametrize("dtype,val_a,val_b", ALL_MATCH_SYNC_DTYPES)
    def test_match_all_sync_all_dtypes(self, dtype, val_a, val_b):
        @cuda.jit
        def kernel(ary_in, mask_out, pred_out):
            i = cuda.grid(1)
            mask, pred = cuda.match_all_sync(0xFFFFFFFF, ary_in[i])
            mask_out[i] = mask
            pred_out[i] = pred

        # All lanes equal
        ary_same = np.full(32, val_a, dtype=dtype)
        mask_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        pred_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        kernel[1, 32](cuda.to_device(ary_same), mask_d, pred_d)
        assert np.all(mask_d.copy_to_host() == 0xFFFFFFFF)
        assert np.all(pred_d.copy_to_host() == 1)

        # Split values
        ary_split = np.array([val_a if i < 16 else val_b for i in range(32)], dtype=dtype)
        mask_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        pred_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        kernel[1, 32](cuda.to_device(ary_split), mask_d, pred_d)
        assert np.all(mask_d.copy_to_host() == 0)
        assert np.all(pred_d.copy_to_host() == 0)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_match_sync_float_signed_zero_distinct(self, dtype):
        @cuda.jit
        def kernel_any(ary_in, out):
            i = cuda.grid(1)
            out[i] = cuda.match_any_sync(0xFFFFFFFF, ary_in[i])

        @cuda.jit
        def kernel_all(ary_in, mask_out, pred_out):
            i = cuda.grid(1)
            mask, pred = cuda.match_all_sync(0xFFFFFFFF, ary_in[i])
            mask_out[i] = mask
            pred_out[i] = pred

        pos_zero = dtype(0.0)
        neg_zero = dtype(-0.0)
        ary = np.array([pos_zero if i < 16 else neg_zero for i in range(32)], dtype=dtype)
        ary_d = cuda.to_device(ary)

        out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        kernel_any[1, 32](ary_d, out_d)
        out = out_d.copy_to_host()
        assert np.all(out[:16] == 0x0000FFFF)
        assert np.all(out[16:] == 0xFFFF0000)

        mask_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        pred_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        kernel_all[1, 32](ary_d, mask_d, pred_d)
        assert np.all(mask_d.copy_to_host() == 0)
        assert np.all(pred_d.copy_to_host() == 0)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_match_sync_float_identical_nan_matches(self, dtype):
        @cuda.jit
        def kernel_any(ary_in, out):
            i = cuda.grid(1)
            out[i] = cuda.match_any_sync(0xFFFFFFFF, ary_in[i])

        @cuda.jit
        def kernel_all(ary_in, mask_out, pred_out):
            i = cuda.grid(1)
            mask, pred = cuda.match_all_sync(0xFFFFFFFF, ary_in[i])
            mask_out[i] = mask
            pred_out[i] = pred

        ary = np.full(32, dtype(np.nan), dtype=dtype)
        ary_d = cuda.to_device(ary)

        out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        kernel_any[1, 32](ary_d, out_d)
        assert np.all(out_d.copy_to_host() == 0xFFFFFFFF)

        mask_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        pred_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        kernel_all[1, 32](ary_d, mask_d, pred_d)
        assert np.all(mask_d.copy_to_host() == 0xFFFFFFFF)
        assert np.all(pred_d.copy_to_host() == 1)

    def test_match_sync_64bit_high_bits_preserved(self):
        @cuda.jit
        def kernel_any(ary_in, out):
            i = cuda.grid(1)
            out[i] = cuda.match_any_sync(0xFFFFFFFF, ary_in[i])

        @cuda.jit
        def kernel_all(ary_in, mask_out, pred_out):
            i = cuda.grid(1)
            mask, pred = cuda.match_all_sync(0xFFFFFFFF, ary_in[i])
            mask_out[i] = mask
            pred_out[i] = pred

        # Values with identical low 32 bits but distinct high 32 bits
        for dtype, v0, v1 in [
            (np.uint64, np.uint64(0x8000000000000000), np.uint64(0x8000000000000001)),
            (np.uint64, np.uint64(0x0000000100000007), np.uint64(0x0000000200000007)),
            (np.int64, np.int64((1 << 40) | 7), np.int64((2 << 40) | 7)),
        ]:
            ary = np.array([v0 if i < 16 else v1 for i in range(32)], dtype=dtype)
            ary_d = cuda.to_device(ary)

            out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
            kernel_any[1, 32](ary_d, out_d)
            out = out_d.copy_to_host()
            assert np.all(out[:16] == 0x0000FFFF)
            assert np.all(out[16:] == 0xFFFF0000)

            mask_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
            pred_d = cuda.to_device(np.zeros(32, dtype=np.int32))
            kernel_all[1, 32](ary_d, mask_d, pred_d)
            assert np.all(mask_d.copy_to_host() == 0)
            assert np.all(pred_d.copy_to_host() == 0)

    def test_match_sync_freevar_and_bool_literal(self):
        @cuda.jit
        def kernel(out_any, out_all_mask, out_all_pred):
            i = cuda.grid(1)
            out_any[i] = match_any_sync(0xFFFFFFFF, True)
            mask, pred = match_all_sync(0xFFFFFFFF, False)
            out_all_mask[i] = mask
            out_all_pred[i] = pred

        out_any_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        out_mask_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        out_pred_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        kernel[1, 32](out_any_d, out_mask_d, out_pred_d)
        assert np.all(out_any_d.copy_to_host() == 0xFFFFFFFF)
        assert np.all(out_mask_d.copy_to_host() == 0xFFFFFFFF)
        assert np.all(out_pred_d.copy_to_host() == 1)

    @pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
    @pytest.mark.parametrize("use_freevar", [False, True])
    def test_match_sync_rejects_complex(self, dtype, use_freevar):
        if use_freevar:

            @cuda.jit
            def k_any(ary_in, out):
                i = cuda.grid(1)
                out[i] = match_any_sync(0xFFFFFFFF, ary_in[i])

            @cuda.jit
            def k_all(ary_in, out):
                i = cuda.grid(1)
                mask, _ = match_all_sync(0xFFFFFFFF, ary_in[i])
                out[i] = mask
        else:

            @cuda.jit
            def k_any(ary_in, out):
                i = cuda.grid(1)
                out[i] = cuda.match_any_sync(0xFFFFFFFF, ary_in[i])

            @cuda.jit
            def k_all(ary_in, out):
                i = cuda.grid(1)
                mask, _ = cuda.match_all_sync(0xFFFFFFFF, ary_in[i])
                out[i] = mask

        ary_d = cuda.to_device(np.ones(32, dtype=dtype))
        out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        with pytest.raises(errors.TypingError):
            k_any[1, 32](ary_d, out_d)
        with pytest.raises(errors.TypingError):
            k_all[1, 32](ary_d, out_d)

    @pytest.mark.parametrize("mask_dtype", INVALID_MASK_DTYPES)
    def test_match_sync_rejects_invalid_mask(self, mask_dtype):
        @cuda.jit
        def k_any(mask_in, val_in, out):
            i = cuda.grid(1)
            out[i] = cuda.match_any_sync(mask_in[i], val_in[i])

        @cuda.jit
        def k_all(mask_in, val_in, out):
            i = cuda.grid(1)
            mask, _ = cuda.match_all_sync(mask_in[i], val_in[i])
            out[i] = mask

        mask_d = cuda.to_device(np.ones(32, dtype=mask_dtype))
        val_d = cuda.to_device(np.ones(32, dtype=np.int32))
        out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        with pytest.raises(errors.TypingError):
            k_any[1, 32](mask_d, val_d, out_d)
        with pytest.raises(errors.TypingError):
            k_all[1, 32](mask_d, val_d, out_d)


@pytest.mark.skipif(not _safe_cc_check((7, 0)), reason="Vote sync requires CC 7.0 or greater")
class TestVoteSyncTypesAndValidation:
    @pytest.mark.parametrize("op_name", ["all_sync", "any_sync", "eq_sync", "ballot_sync"])
    @pytest.mark.parametrize("pred_dtype", INVALID_VOTE_PREDICATE_DTYPES)
    @pytest.mark.parametrize("use_freevar", [False, True])
    def test_vote_sync_rejects_invalid_predicate(self, op_name, pred_dtype, use_freevar):
        freevar_ops = {
            "all_sync": all_sync,
            "any_sync": any_sync,
            "eq_sync": eq_sync,
            "ballot_sync": ballot_sync,
        }
        if use_freevar:
            fn = freevar_ops[op_name]

            @cuda.jit
            def kernel(pred_in, out):
                i = cuda.grid(1)
                out[i] = fn(0xFFFFFFFF, pred_in[i])
        elif op_name == "all_sync":

            @cuda.jit
            def kernel(pred_in, out):
                i = cuda.grid(1)
                out[i] = cuda.all_sync(0xFFFFFFFF, pred_in[i])
        elif op_name == "any_sync":

            @cuda.jit
            def kernel(pred_in, out):
                i = cuda.grid(1)
                out[i] = cuda.any_sync(0xFFFFFFFF, pred_in[i])
        elif op_name == "eq_sync":

            @cuda.jit
            def kernel(pred_in, out):
                i = cuda.grid(1)
                out[i] = cuda.eq_sync(0xFFFFFFFF, pred_in[i])
        else:

            @cuda.jit
            def kernel(pred_in, out):
                i = cuda.grid(1)
                out[i] = cuda.ballot_sync(0xFFFFFFFF, pred_in[i])

        pred_d = cuda.to_device(np.ones(32, dtype=pred_dtype))
        out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        with pytest.raises(errors.TypingError, match="Predicate must be an integer or boolean"):
            kernel[1, 32](pred_d, out_d)

    @pytest.mark.parametrize("op_name", ["all_sync", "any_sync", "eq_sync", "ballot_sync"])
    def test_vote_sync_rejects_array_and_tuple_predicate(self, op_name):
        op = getattr(cuda, op_name)

        @cuda.jit
        def k_array(pred_arr, out):
            i = cuda.grid(1)
            out[i] = op(0xFFFFFFFF, pred_arr)

        @cuda.jit
        def k_tuple(pred_arr, out):
            i = cuda.grid(1)
            out[i] = op(0xFFFFFFFF, (pred_arr[i], 1))

        pred_d = cuda.to_device(np.ones(32, dtype=np.int32))
        out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        with pytest.raises(errors.TypingError, match="Predicate must be an integer or boolean"):
            k_array[1, 32](pred_d, out_d)
        with pytest.raises(errors.TypingError, match="Predicate must be an integer or boolean"):
            k_tuple[1, 32](pred_d, out_d)

    @pytest.mark.parametrize("op_name", ["all_sync", "any_sync", "eq_sync", "ballot_sync"])
    @pytest.mark.parametrize("mask_dtype", INVALID_MASK_DTYPES)
    @pytest.mark.parametrize("use_freevar", [False, True])
    def test_vote_sync_rejects_invalid_mask(self, op_name, mask_dtype, use_freevar):
        freevar_ops = {
            "all_sync": all_sync,
            "any_sync": any_sync,
            "eq_sync": eq_sync,
            "ballot_sync": ballot_sync,
        }
        if use_freevar:
            fn = freevar_ops[op_name]

            @cuda.jit
            def kernel(mask_in, pred_in, out):
                i = cuda.grid(1)
                out[i] = fn(mask_in[i], pred_in[i])
        elif op_name == "all_sync":

            @cuda.jit
            def kernel(mask_in, pred_in, out):
                i = cuda.grid(1)
                out[i] = cuda.all_sync(mask_in[i], pred_in[i])
        elif op_name == "any_sync":

            @cuda.jit
            def kernel(mask_in, pred_in, out):
                i = cuda.grid(1)
                out[i] = cuda.any_sync(mask_in[i], pred_in[i])
        elif op_name == "eq_sync":

            @cuda.jit
            def kernel(mask_in, pred_in, out):
                i = cuda.grid(1)
                out[i] = cuda.eq_sync(mask_in[i], pred_in[i])
        else:

            @cuda.jit
            def kernel(mask_in, pred_in, out):
                i = cuda.grid(1)
                out[i] = cuda.ballot_sync(mask_in[i], pred_in[i])

        mask_d = cuda.to_device(np.ones(32, dtype=mask_dtype))
        pred_d = cuda.to_device(np.ones(32, dtype=np.int32))
        out_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        with pytest.raises(errors.TypingError, match="Mask type must be an integer"):
            kernel[1, 32](mask_d, pred_d, out_d)

    @pytest.mark.parametrize("dtype,false_val,true_val", ALL_VOTE_PREDICATE_DTYPES)
    def test_vote_sync_all_valid_predicate_dtypes(self, dtype, false_val, true_val):
        @cuda.jit
        def kernel(pred_in, out_all, out_any, out_eq, out_ballot):
            i = cuda.grid(1)
            p = pred_in[i]
            out_all[i] = cuda.all_sync(0xFFFFFFFF, p)
            out_any[i] = cuda.any_sync(0xFFFFFFFF, p)
            out_eq[i] = cuda.eq_sync(0xFFFFFFFF, p)
            out_ballot[i] = cuda.ballot_sync(0xFFFFFFFF, p)

        # All true (using non-1 nonzero integers to verify truthiness != LSB)
        ary_true = np.full(32, true_val, dtype=dtype)
        out_all_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        out_any_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        out_eq_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        out_ballot_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        kernel[1, 32](cuda.to_device(ary_true), out_all_d, out_any_d, out_eq_d, out_ballot_d)
        assert np.all(out_all_d.copy_to_host() == 1)
        assert np.all(out_any_d.copy_to_host() == 1)
        assert np.all(out_eq_d.copy_to_host() == 1)
        assert np.all(out_ballot_d.copy_to_host() == 0xFFFFFFFF)

        # Mixed: only lanes 0, 5, 31 are truthy
        ary_mixed = np.full(32, false_val, dtype=dtype)
        ary_mixed[0] = true_val
        ary_mixed[5] = true_val
        ary_mixed[31] = true_val
        kernel[1, 32](cuda.to_device(ary_mixed), out_all_d, out_any_d, out_eq_d, out_ballot_d)
        assert np.all(out_all_d.copy_to_host() == 0)
        assert np.all(out_any_d.copy_to_host() == 1)
        assert np.all(out_eq_d.copy_to_host() == 0)
        assert np.all(out_ballot_d.copy_to_host() == ((1 << 0) | (1 << 5) | (1 << 31)))


@pytest.mark.skipif(not _safe_cc_check((7, 0)), reason="Warp sync requires CC 7.0 or greater")
class TestWarpSyncMaskWidths:
    @pytest.mark.parametrize("case_id,mask_val,active_lanes,expected_mask", MASK_WIDTH_CASES)
    def test_vote_sync_mask_widths(self, case_id, mask_val, active_lanes, expected_mask):
        @cuda.jit
        def kernel(mask_arr, pred_arr, n_active, out_all, out_any, out_eq, out_ballot):
            i = cuda.grid(1)
            if i < n_active:
                m = mask_arr[i]
                p = pred_arr[i]
                out_all[i] = cuda.all_sync(m, p)
                out_any[i] = cuda.any_sync(m, p)
                out_eq[i] = cuda.eq_sync(m, p)
                out_ballot[i] = cuda.ballot_sync(m, p)

        mask_arr = np.full(32, mask_val, dtype=type(mask_val))
        pred_arr = np.ones(32, dtype=np.int32)
        out_all_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        out_any_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        out_eq_d = cuda.to_device(np.zeros(32, dtype=np.int32))
        out_ballot_d = cuda.to_device(np.zeros(32, dtype=np.uint32))

        kernel[1, 32](
            cuda.to_device(mask_arr),
            cuda.to_device(pred_arr),
            np.int32(active_lanes),
            out_all_d,
            out_any_d,
            out_eq_d,
            out_ballot_d,
        )

        assert np.all(out_all_d.copy_to_host()[:active_lanes] == 1)
        assert np.all(out_any_d.copy_to_host()[:active_lanes] == 1)
        assert np.all(out_eq_d.copy_to_host()[:active_lanes] == 1)
        assert np.all(out_ballot_d.copy_to_host()[:active_lanes] == expected_mask)

    @pytest.mark.parametrize("case_id,mask_val,active_lanes,expected_mask", MASK_WIDTH_CASES)
    def test_match_sync_mask_widths(self, case_id, mask_val, active_lanes, expected_mask):
        @cuda.jit
        def kernel(mask_arr, val_arr, n_active, out_any, out_all_mask, out_all_pred):
            i = cuda.grid(1)
            if i < n_active:
                m = mask_arr[i]
                v = val_arr[i]
                out_any[i] = cuda.match_any_sync(m, v)
                all_m, all_p = cuda.match_all_sync(m, v)
                out_all_mask[i] = all_m
                out_all_pred[i] = all_p

        mask_arr = np.full(32, mask_val, dtype=type(mask_val))
        val_arr = np.full(32, 42, dtype=np.int32)
        out_any_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        out_all_mask_d = cuda.to_device(np.zeros(32, dtype=np.uint32))
        out_all_pred_d = cuda.to_device(np.zeros(32, dtype=np.int32))

        kernel[1, 32](
            cuda.to_device(mask_arr),
            cuda.to_device(val_arr),
            np.int32(active_lanes),
            out_any_d,
            out_all_mask_d,
            out_all_pred_d,
        )

        assert np.all(out_any_d.copy_to_host()[:active_lanes] == expected_mask)
        assert np.all(out_all_mask_d.copy_to_host()[:active_lanes] == expected_mask)
        assert np.all(out_all_pred_d.copy_to_host()[:active_lanes] == 1)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.DEBUG)
    pytest.main([__file__, "-v"])
