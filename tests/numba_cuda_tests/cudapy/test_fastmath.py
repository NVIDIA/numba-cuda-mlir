# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause

import sys
from typing import List
from dataclasses import dataclass, field
import numba_cuda_mlir
from numba_cuda_mlir import cuda
from numba_cuda_mlir.numba_cuda.types import float32
from numba_cuda_mlir.compiler import compile_ptx
from math import cos, sin, tan, exp, log, log10, log2, pow, tanh, nextafter
from operator import truediv
import numpy as np
from numba_cuda_mlir.testing import NumbaCUDATestCase
import pytest


@dataclass
class FastMathCriterion:
    fast_expected: List[str] = field(default_factory=list)
    fast_unexpected: List[str] = field(default_factory=list)
    prec_expected: List[str] = field(default_factory=list)
    prec_unexpected: List[str] = field(default_factory=list)

    def check(self, test: NumbaCUDATestCase, fast: str, prec: str):
        for i in self.fast_expected:
            test.assertIn(i, fast)
        for i in self.fast_unexpected:
            test.assertNotIn(i, fast)
        for i in self.prec_expected:
            test.assertIn(i, prec)
        for i in self.prec_unexpected:
            test.assertNotIn(i, prec)


class TestFastMathOption(NumbaCUDATestCase):
    def _test_fast_math_common(self, pyfunc, sig, device, criterion):
        # Test jit code path
        fastver = numba_cuda_mlir.cuda.jit(sig, device=device, fastmath=True)(pyfunc)
        precver = numba_cuda_mlir.cuda.jit(sig, device=device)(pyfunc)

        criterion.check(self, fastver.inspect_asm(sig), precver.inspect_asm(sig))

        # Test compile_ptx code path
        fastptx, _ = compile_ptx(pyfunc, sig, device=device, fastmath=True)
        precptx, _ = compile_ptx(pyfunc, sig, device=device)

        criterion.check(self, fastptx, precptx)

    def _test_fast_math_unary(self, op, criterion: FastMathCriterion):
        def kernel(r, x):
            r[0] = op(x)

        def device_function(x):
            return op(x)

        self._test_fast_math_common(
            kernel, (float32[::1], float32), device=False, criterion=criterion
        )
        self._test_fast_math_common(device_function, (float32,), device=True, criterion=criterion)

    def _test_fast_math_binary(self, op, criterion: FastMathCriterion):
        def kernel(r, x, y):
            r[0] = op(x, y)

        def device(x, y):
            return op(x, y)

        self._test_fast_math_common(
            kernel,
            (float32[::1], float32, float32),
            device=False,
            criterion=criterion,
        )
        self._test_fast_math_common(device, (float32, float32), device=True, criterion=criterion)

    def test_cosf(self):
        self._test_fast_math_unary(
            cos,
            FastMathCriterion(
                fast_expected=["cos.approx.ftz.f32 "],
                prec_unexpected=["cos.approx.ftz.f32 "],
            ),
        )

    def test_sinf(self):
        self._test_fast_math_unary(
            sin,
            FastMathCriterion(
                fast_expected=["sin.approx.ftz.f32 "],
                prec_unexpected=["sin.approx.ftz.f32 "],
            ),
        )

    def test_tanf(self):
        self._test_fast_math_unary(
            tan,
            FastMathCriterion(
                fast_expected=[
                    "sin.approx.ftz.f32 ",
                    "cos.approx.ftz.f32 ",
                    "div.approx.ftz.f32 ",
                ],
                prec_unexpected=["sin.approx.ftz.f32 "],
            ),
        )

    def test_tanhf(self):
        self._test_fast_math_unary(
            tanh,
            FastMathCriterion(
                fast_expected=["tanh.approx.f32 "],
                prec_unexpected=["tanh.approx.f32 "],
            ),
        )

    def test_tanhf_compile_ptx(self):
        def tanh_kernel(r, x):
            r[0] = tanh(x)

        fastptx, _ = compile_ptx(tanh_kernel, (float32[::1], float32), fastmath=True)
        precptx, _ = compile_ptx(tanh_kernel, (float32[::1], float32))

        criterion = FastMathCriterion(
            fast_expected=["tanh.approx.f32 "],
            prec_unexpected=["tanh.approx.f32 "],
        )

        criterion.check(self, fastptx, precptx)

    def test_expf(self):
        self._test_fast_math_unary(
            exp,
            FastMathCriterion(fast_unexpected=["fma.rn.f32 "], prec_expected=["fma.rn.f32 "]),
        )

    @pytest.mark.skipif(sys.version_info < (3, 11), reason="Python 3.11+ required")
    def test_exp2f(self):
        from math import exp2

        self._test_fast_math_unary(
            exp2,
            FastMathCriterion(
                fast_expected=["ex2.approx.ftz.f32 "],
                prec_expected=["ex2.approx.f32 "],
                prec_unexpected=["ex2.approx.ftz.f32 "],
            ),
        )

    def test_logf(self):
        # Look for constant used to convert from log base 2 to log base e
        self._test_fast_math_unary(
            log,
            FastMathCriterion(
                fast_expected=["lg2.approx.ftz.f32 ", "0f3F317218"],
                prec_unexpected=["lg2.approx.ftz.f32 "],
            ),
        )

    def test_log10f(self):
        # Look for constant used to convert from log base 2 to log base 10
        self._test_fast_math_unary(
            log10,
            FastMathCriterion(
                fast_expected=["lg2.approx.ftz.f32 ", "0f3E9A209B"],
                prec_unexpected=["lg2.approx.ftz.f32 "],
            ),
        )

    def test_log2f(self):
        self._test_fast_math_unary(
            log2,
            FastMathCriterion(
                fast_expected=["lg2.approx.ftz.f32 "],
                prec_unexpected=["lg2.approx.ftz.f32 "],
            ),
        )

    def test_powf(self):
        self._test_fast_math_binary(
            pow,
            FastMathCriterion(
                fast_expected=["lg2.approx.ftz.f32 "],
                prec_unexpected=["lg2.approx.ftz.f32 "],
            ),
        )

    def test_nextafterf(self):
        self._test_fast_math_binary(
            nextafter,
            FastMathCriterion(
                fast_expected=[".ftz.f32 "],
                prec_unexpected=[".ftz.f32 "],
            ),
        )

    def test_divf(self):
        self._test_fast_math_binary(
            truediv,
            FastMathCriterion(
                fast_expected=["div.approx.ftz.f32 "],
                fast_unexpected=["div.rn.f32"],
                prec_expected=["div.rn.f32"],
                prec_unexpected=["div.approx.ftz.f32 "],
            ),
        )

    def test_divf_arcp_only(self):
        # Selective fastmath: arcp alone opts into approximate division.
        def kernel(r, x, y):
            r[0] = x / y

        sig = (float32[::1], float32, float32)
        arcpptx, _ = compile_ptx(kernel, sig, fastmath={"arcp"})
        self.assertIn("div.approx", arcpptx)
        self.assertNotIn("div.rn.f32", arcpptx)

    def test_divf_nsz_only_stays_precise_division(self):
        def kernel(r, x, y):
            r[0] = x / y

        sig = (float32[::1], float32, float32)
        nszptx, _ = compile_ptx(kernel, sig, fastmath={"nsz"})
        self.assertIn("div.rn.f32", nszptx)

    def test_sinf_afn_only(self):
        # afn opts into approximate functions without touching division.
        def kernel(r, x, y):
            r[0] = sin(x) / y

        sig = (float32[::1], float32, float32)
        afnptx, _ = compile_ptx(kernel, sig, fastmath={"afn"})
        self.assertIn("sin.approx", afnptx)
        self.assertNotIn("div.approx", afnptx)

    def test_fastmath_invalid_flag_rejected(self):
        def kernel(r, x, y):
            r[0] = x / y

        sig = (float32[::1], float32, float32)
        with self.assertRaisesRegex(ValueError, "bogus"):
            compile_ptx(kernel, sig, fastmath={"bogus"})

    @staticmethod
    def _debug_directives(ptx):
        """Count of each debug directive (.file/.loc totals; .section and
        .target by full text)."""
        counts = {}
        for line in ptx.splitlines():
            s = line.strip()
            for d in (".file", ".loc", ".section", ".target"):
                if s.startswith(d):
                    key = s if d in (".section", ".target") else d
                    counts[key] = counts.get(key, 0) + 1
        return counts

    def test_fastmath_with_lineinfo(self):
        # Add nsz to keep an instruction with flags in the module. The bridge sends the module to
        # libnvvm as text only when one exists, and arcp alone turns the division into a call.
        def kernel(r, x, y):
            r[0] = x / y + x

        sig = (float32[::1], float32, float32)
        ptx, _ = compile_ptx(kernel, sig, fastmath={"nsz", "arcp"}, lineinfo=True)
        self.assertIn("div.approx", ptx)
        self.assertIn(".file", ptx)
        precptx, _ = compile_ptx(kernel, sig, lineinfo=True)
        self.assertEqual(self._debug_directives(ptx), self._debug_directives(precptx))

    def test_fastmath_with_debug(self):
        # Check full debug info on the same text path as test_fastmath_with_lineinfo.
        def kernel(r, x, y):
            r[0] = x / y + x

        sig = (float32[::1], float32, float32)
        ptx, _ = compile_ptx(kernel, sig, fastmath={"nsz", "arcp"}, debug=True, opt=False)
        self.assertIn("div.approx", ptx)
        self.assertIn(".file", ptx)
        precptx, _ = compile_ptx(kernel, sig, debug=True, opt=False)
        self.assertEqual(self._debug_directives(ptx), self._debug_directives(precptx))

    def test_fastmath_with_lineinfo_lto(self):
        # The same combination through an LTO link: the LTOIR must not
        # carry full debug info either.
        def kernel(r, x, y):
            r[0] = x / y + x

        sig = (float32[::1], float32, float32)
        cuda.jit(sig, fastmath={"nsz", "arcp"}, lineinfo=True, lto=True)(kernel)

    def test_ftz_standalone_flag(self):
        def kernel(r, x, y):
            r[0] = x * y + x

        sig = (float32[::1], float32, float32)
        jitted = cuda.jit(sig, fastmath={"ftz"})(kernel)
        self.assertIn(".ftz", jitted.inspect_asm(sig))

    def test_ftz_flushes_denormals_with_lto(self):
        def kernel(r, x, y):
            r[0] = x * y

        r = cuda.device_array(1, dtype=np.float32)
        # The product 2.5e-39 is a denormal.
        cuda.jit(fastmath={"ftz"}, lto=True)(kernel)[1, 1](r, np.float32(1e-38), np.float32(0.25))
        self.assertEqual(r.copy_to_host()[0], 0.0)

    def test_nnan_folds_nan_check(self):
        def kernel(r, x):
            r[0] = 1.0 if x != x else 0.0

        r = cuda.device_array(1, dtype=np.float32)
        cuda.jit(fastmath={"nnan"})(kernel)[1, 1](r, np.float32(np.nan))
        self.assertEqual(r.copy_to_host()[0], 0.0)

    def test_nsz_folds_add_of_zero(self):
        def kernel(r, x):
            r[0] = x + 0.0

        r = cuda.device_array(1, dtype=np.float32)
        cuda.jit(fastmath={"nsz"})(kernel)[1, 1](r, np.float32(-0.0))
        self.assertTrue(np.signbit(r.copy_to_host()[0]))

    def test_divf_exception(self):
        def f10(r, x, y):
            r[0] = x / y

        sig = (float32[::1], float32, float32)
        fastver = numba_cuda_mlir.cuda.jit(sig, fastmath={"nnan"}, debug=True, opt=False)(f10)
        precver = numba_cuda_mlir.cuda.jit(sig, debug=True, opt=False)(f10)
        nelem = 10
        ary = np.empty(nelem, dtype=np.float32)
        with self.assertRaises(ZeroDivisionError):
            precver[1, nelem](ary, 10.0, 0.0)

        try:
            fastver[1, nelem](ary, 10.0, 0.0)
        except ZeroDivisionError:
            self.fail("Divide in fastmath should not throw ZeroDivisionError")

    def test_device_fastmath_propagation(self):
        @numba_cuda_mlir.cuda.jit("float32(float32, float32)", device=True)
        def foo(a, b):
            return a / b

        def bar(arr, val):
            i = cuda.grid(1)
            if i < arr.size:
                arr[i] = foo(float32(i), val)

        sig = (float32[::1], float32)
        fastver = numba_cuda_mlir.cuda.jit(sig, fastmath=True)(bar)
        precver = numba_cuda_mlir.cuda.jit(sig)(bar)

        # Variants of the div instruction are further documented at:
        # https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-div

        # The fast version should use the "fast, approximate divide" variant
        self.assertIn("div.approx", fastver.inspect_asm(sig))
        # The precise version should use the "IEEE 754 compliant rounding"
        # variant, and neither of the "approximate divide" variants.
        self.assertIn("div.rn.f32", precver.inspect_asm(sig))
        self.assertNotIn("div.approx.f32", precver.inspect_asm(sig))
        self.assertNotIn("div.full.f32", precver.inspect_asm(sig))

    def test_kernel_fastmath_overrides_device_function(self):
        @numba_cuda_mlir.cuda.jit("float32(float32, float32)", device=True, inline="never")
        def foo(a, b):
            return a / b

        def bar(arr, val):
            i = cuda.grid(1)
            if i < arr.size:
                arr[i] = foo(float32(i), val)

        sig = (float32[::1], float32)
        fastver = numba_cuda_mlir.cuda.jit(sig, fastmath=True)(bar)
        self.assertIn("div.approx", fastver.inspect_asm(sig))
