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


def _first_asm(dispatcher, sig):
    asm = dispatcher.inspect_asm(sig)
    if isinstance(asm, dict):
        return next(iter(asm.values()))
    return asm


class TestFastMathOption(NumbaCUDATestCase):
    def _test_fast_math_common(self, pyfunc, sig, device, criterion, fastmath=True):
        # Test jit code path
        fastver = numba_cuda_mlir.cuda.jit(sig, device=device, fastmath=fastmath)(pyfunc)
        precver = numba_cuda_mlir.cuda.jit(sig, device=device)(pyfunc)

        criterion.check(self, _first_asm(fastver, sig), _first_asm(precver, sig))

        # Test compile_ptx code path
        fastptx, _ = compile_ptx(pyfunc, sig, device=device, fastmath=fastmath)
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

    def test_divf_arcp_only_jit(self):
        # The selective form must also survive the dispatcher path, not
        # just compile_ptx.
        def kernel(r, x, y):
            r[0] = x / y

        sig = (float32[::1], float32, float32)
        fastver = cuda.jit(sig, fastmath={"arcp"})(kernel)
        self.assertIn("div.approx", _first_asm(fastver, sig))

    def test_divf_nsz_only_stays_precise_division(self):
        # Selective fastmath: a subset without arcp/fast must not use the
        # fastest approximate division.
        def kernel(r, x, y):
            r[0] = x / y

        sig = (float32[::1], float32, float32)
        nszptx, _ = compile_ptx(kernel, sig, fastmath={"nsz"})
        self.assertNotIn("div.approx", nszptx)

    def test_sinf_afn_only(self):
        # afn opts into approximate functions without touching division.
        def kernel(r, x, y):
            r[0] = sin(x) / y

        sig = (float32[::1], float32, float32)
        afnptx, _ = compile_ptx(kernel, sig, fastmath={"afn"})
        self.assertIn("sin.approx", afnptx)
        self.assertNotIn("div.approx", afnptx)

    def test_fastmath_flags_in_mlir(self):
        # Selective flags are stamped per-op as #arith.fastmath attributes.
        def kernel(r, x, y):
            r[0] = x / y

        sig = (float32[::1], float32, float32)

        def mlir(**options):
            return numba_cuda_mlir.cuda.jit(sig, **options)(kernel).inspect_mlir(sig)

        m = mlir(fastmath={"nnan", "arcp"})
        self.assertIn("fastmath<nnan,arcp>", m)
        m = mlir(fastmath=True)
        self.assertIn("fastmath<reassoc,nsz,arcp,contract,afn>", m)
        self.assertNotIn("fastmath<fast>", m)
        m = mlir()
        self.assertNotIn("fastmath<", m)

    def test_fastmath_invalid_flag_rejected(self):
        def kernel(r, x, y):
            r[0] = x / y

        sig = (float32[::1], float32, float32)
        with self.assertRaises(Exception) as cm:
            compile_ptx(kernel, sig, fastmath={"bogus"})
        self.assertIn("bogus", str(cm.exception))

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
        # nsz keeps a flagged instruction alive so the compile takes the
        # text path; arcp alone rewrites the division away.
        def kernel(r, x, y):
            r[0] = x / y + x

        sig = (float32[::1], float32, float32)
        ptx, _ = compile_ptx(kernel, sig, fastmath={"nsz", "arcp"}, lineinfo=True)
        self.assertIn("div.approx", ptx)
        self.assertIn(".file", ptx)
        precptx, _ = compile_ptx(kernel, sig, lineinfo=True)
        self.assertEqual(self._debug_directives(ptx), self._debug_directives(precptx))

    def test_fastmath_with_debug(self):
        # Full debug info takes the same flagged-instruction text path as
        # lineinfo; both fast-math and the debug output must survive it.
        def kernel(r, x, y):
            r[0] = x / y + x

        sig = (float32[::1], float32, float32)
        ptx, _ = compile_ptx(kernel, sig, fastmath={"nsz", "arcp"}, debug=True, opt=False)
        self.assertIn("div.approx", ptx)
        self.assertIn(".file", ptx)
        precptx, _ = compile_ptx(kernel, sig, debug=True, opt=False)
        self.assertEqual(self._debug_directives(ptx), self._debug_directives(precptx))

    def test_fastmath_with_lineinfo_jit(self):
        # The dispatcher links the PTX at full optimization, where ptxas
        # rejects any leftover DWARF.
        def kernel(r, x, y):
            r[0] = x / y + x

        sig = (float32[::1], float32, float32)
        jitted = cuda.jit(sig, fastmath={"nsz", "arcp"}, lineinfo=True)(kernel)
        self.assertIn("div.approx", _first_asm(jitted, sig))

    def test_fastmath_with_lineinfo_lto(self):
        # The same combination through an LTO link: the LTOIR must not
        # carry full debug info either.
        def kernel(r, x, y):
            r[0] = x / y + x

        sig = (float32[::1], float32, float32)
        cuda.jit(sig, fastmath={"nsz", "arcp"}, lineinfo=True, lto=True)(kernel)

    def test_nvvm_module_flags_follow_flags(self):
        # Module-level flags follow the per-op flags; ftz is its own flag.
        from numba_cuda_mlir.fastmath import nvvm_fastmath_options

        self.assertEqual(
            nvvm_fastmath_options(True),
            {"ftz": True, "fma": True, "prec_div": False, "prec_sqrt": False},
        )
        self.assertEqual(nvvm_fastmath_options(False), {})
        self.assertEqual(nvvm_fastmath_options({"arcp"}), {"prec_div": False})
        self.assertEqual(nvvm_fastmath_options({"afn"}), {"prec_sqrt": False})
        self.assertEqual(nvvm_fastmath_options({"contract"}), {"fma": True})
        self.assertEqual(nvvm_fastmath_options({"nnan", "nsz"}), {})
        self.assertEqual(nvvm_fastmath_options({"ftz"}), {"ftz": True})
        self.assertEqual(
            nvvm_fastmath_options({"ftz", "arcp"}),
            {"ftz": True, "prec_div": False},
        )

    def test_ftz_standalone_flag(self):
        # Standalone ftz skips per-op stamping and sets the module option.
        def kernel(r, x, y):
            r[0] = x * y + x

        sig = (float32[::1], float32, float32)
        jitted = cuda.jit(sig, fastmath={"ftz"})(kernel)
        self.assertIn(".ftz", _first_asm(jitted, sig))

    def test_lto_link_carries_fastmath_flags(self):
        # The runtime LTO link codegens under the fastmath flags.
        def kernel(r, x, y):
            r[0] = x / y + x

        sig = (float32[::1], float32, float32)
        cuda.jit(sig, fastmath=True, lto=True)(kernel)
        cuda.jit(sig, fastmath={"nsz", "contract"}, lto=True)(kernel)

    def test_nvjitlink_bool_options_rendered_numeric(self):
        # nvJitLink accepts only the numeric bool-option form (-ftz=1).
        from numba_cuda_mlir.numba_cuda.cudadrv.driver import (
            _NumericBoolLinkerOptions,
        )

        options = _NumericBoolLinkerOptions(
            arch="sm_89",
            link_time_optimization=True,
            ftz=True,
            prec_div=False,
            prec_sqrt=False,
            fma=True,
        )
        rendered = options._prepare_nvjitlink_options()
        self.assertIn("-ftz=1", rendered)
        self.assertIn("-prec-div=0", rendered)
        self.assertIn("-prec-sqrt=0", rendered)
        self.assertIn("-fma=1", rendered)

    @pytest.mark.xfail(
        True,
        reason="mlir backend does not yet raise ZeroDivisionError for float "
        "division under debug=True (python error model); unrelated to fastmath",
    )
    def test_divf_exception(self):
        def f10(r, x, y):
            r[0] = x / y

        sig = (float32[::1], float32, float32)
        fastver = numba_cuda_mlir.cuda.jit(sig, fastmath=True, debug=True, opt=False)(f10)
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

    def _non_inlined_division_ptx(self, kernel_fastmath, device_fastmath):
        @numba_cuda_mlir.cuda.jit(
            "float32(float32, float32)", device=True, fastmath=device_fastmath, inline="never"
        )
        def foo(a, b):
            return a / b

        def bar(arr, val):
            i = cuda.grid(1)
            if i < arr.size:
                arr[i] = foo(float32(i), val)

        sig = (float32[::1], float32)
        return _first_asm(numba_cuda_mlir.cuda.jit(sig, fastmath=kernel_fastmath)(bar), sig)

    def test_fast_kernel_non_inlined_precise_device_function(self):
        ptx = self._non_inlined_division_ptx(kernel_fastmath=True, device_fastmath=False)
        self.assertIn("div.approx", ptx)

    def test_precise_kernel_non_inlined_fast_device_function(self):
        ptx = self._non_inlined_division_ptx(kernel_fastmath=False, device_fastmath=True)
        self.assertIn("div.rn.f32", ptx)
        self.assertNotIn("div.approx.f32", ptx)
        self.assertNotIn("div.full.f32", ptx)
