# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for numba_cuda_mlir caching infrastructure."""

import tempfile
import os
import pytest
import numpy as np
from pathlib import Path

from numba_cuda_mlir import cuda
from numba_cuda_mlir.caching import MLIRCache, NullCache, CachedCompileResult
from numba_cuda_mlir.tools import get_gpu_compute_capability, get_cuda_runtime_version


class TestCachingUtilities:
    """Test caching utility functions."""

    def test_get_cuda_runtime_version(self):
        """Test that we can get the CUDA runtime version."""
        version = get_cuda_runtime_version()
        assert isinstance(version, tuple)
        assert len(version) == 2
        major, minor = version
        assert isinstance(major, int)
        assert isinstance(minor, int)
        assert major >= 11  # Minimum supported CUDA version

    def test_null_cache(self):
        """Test NullCache does nothing."""
        cache = NullCache()
        assert cache.cache_path is None
        assert cache.load_overload(None, None) is None
        cache.save_overload(None, None)  # Should not raise
        cache.flush()  # Should not raise


class TestCachingIntegration:
    """Integration tests for caching with actual kernels."""

    def test_cache_enabled_creates_files(self, tmp_path):
        """Test that cache=True creates cache files."""
        # Create a test module file in tmp_path
        test_file = tmp_path / "test_kernel.py"
        test_file.write_text(
            """
from numba_cuda_mlir import cuda

@cuda.jit(cache=True)
def add_kernel(a, b, out):
    idx = cuda.grid(1)
    if idx < out.shape[0]:
        out[idx] = a[idx] + b[idx]
"""
        )

        # Import and run the kernel
        import sys

        sys.path.insert(0, str(tmp_path))
        try:
            import test_kernel

            a = cuda.to_device(np.array([1, 2, 3], dtype=np.float32))
            b = cuda.to_device(np.array([4, 5, 6], dtype=np.float32))
            out = cuda.to_device(np.zeros(3, dtype=np.float32))

            test_kernel.add_kernel[1, 3](a, b, out)
            result = out.copy_to_host()

            np.testing.assert_array_equal(result, [5, 7, 9])

            # Check that cache files were created
            pycache = tmp_path / "__pycache__"
            if pycache.exists():
                cache_files = list(pycache.glob("*.nbi")) + list(pycache.glob("*.nbc"))
                assert len(cache_files) >= 2, f"Expected cache files, found: {cache_files}"
        finally:
            sys.path.remove(str(tmp_path))
            if "test_kernel" in sys.modules:
                del sys.modules["test_kernel"]

    def test_cache_disabled_no_files(self, tmp_path):
        """Test that cache=False does not create cache files."""
        test_file = tmp_path / "test_kernel_nocache.py"
        test_file.write_text(
            """
from numba_cuda_mlir import cuda

@cuda.jit(cache=False)
def add_kernel_nocache(a, b, out):
    idx = cuda.grid(1)
    if idx < out.shape[0]:
        out[idx] = a[idx] + b[idx]
"""
        )

        import sys

        sys.path.insert(0, str(tmp_path))
        try:
            import test_kernel_nocache

            a = cuda.to_device(np.array([1, 2, 3], dtype=np.float32))
            b = cuda.to_device(np.array([4, 5, 6], dtype=np.float32))
            out = cuda.to_device(np.zeros(3, dtype=np.float32))

            test_kernel_nocache.add_kernel_nocache[1, 3](a, b, out)
            result = out.copy_to_host()

            np.testing.assert_array_equal(result, [5, 7, 9])

            # Check that no cache files were created
            pycache = tmp_path / "__pycache__"
            if pycache.exists():
                cache_files = list(pycache.glob("*test_kernel_nocache*.nbi"))
                assert len(cache_files) == 0, f"Unexpected cache files: {cache_files}"
        finally:
            sys.path.remove(str(tmp_path))
            if "test_kernel_nocache" in sys.modules:
                del sys.modules["test_kernel_nocache"]

    def test_dispatcher_stats(self):
        """Test that dispatcher tracks cache hits/misses."""

        @cuda.jit
        def simple_kernel(arr):
            idx = cuda.grid(1)
            if idx < arr.shape[0]:
                arr[idx] = idx

        arr = cuda.to_device(np.zeros(10, dtype=np.int32))
        simple_kernel[1, 10](arr)

        # Check stats are available
        stats = simple_kernel.stats
        assert hasattr(stats, "cache_path")
        assert hasattr(stats, "cache_hits")
        assert hasattr(stats, "cache_misses")

    def test_enable_caching_method(self):
        """Test that enable_caching() method works."""

        @cuda.jit
        def another_kernel(arr):
            idx = cuda.grid(1)
            if idx < arr.shape[0]:
                arr[idx] = idx * 2

        # Initially uses NullCache
        assert another_kernel._cache.cache_path is None

        # Enable caching - this may fail if no source file, which is fine
        try:
            another_kernel.enable_caching()
            assert another_kernel._cache.cache_path is not None
        except RuntimeError as e:
            # Expected for functions defined in <string> or similar
            assert "no locator available" in str(e)

    def test_cannot_cache_global_device_array(self):
        """Test that kernels capturing global device arrays cannot be cached.

        This replicates numba-cuda's test_caching.py::CUDACachingTest::test_cannot_cache_global_device_array
        """
        from pickle import PicklingError

        host_data = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        global_device_array = cuda.to_device(host_data)

        with pytest.raises(PicklingError, match="global device arrays"):

            @cuda.jit(cache=True)
            def cached_kernel_global(output):
                i = cuda.grid(1)
                if i < output.size:
                    output[i] = global_device_array[i] * 2.0

            output = cuda.device_array(3, dtype=np.float32)
            cached_kernel_global[1, 3](output)

    def test_closure_caching(self):
        """Test that closures can be cached without warnings.

        This replicates numba-cuda's test_caching.py::CUDACachingTest::test_closure
        """
        import warnings
        from numba_cuda_mlir.numba_cuda.core.errors import (
            NumbaPerformanceWarning,
            NumbaWarning,
        )

        # Define closures with different captured values
        def make_closure(val):
            @cuda.jit(cache=True)
            def closure_kernel(arr):
                i = cuda.grid(1)
                if i < arr.shape[0]:
                    arr[i] = arr[i] + val

            return closure_kernel

        closure1 = make_closure(3)
        closure2 = make_closure(5)

        arr1 = cuda.to_device(np.array([3], dtype=np.int32))
        arr2 = cuda.to_device(np.array([3], dtype=np.int32))

        with warnings.catch_warnings():
            warnings.simplefilter("error", NumbaWarning)
            warnings.simplefilter("ignore", NumbaPerformanceWarning)
            closure1[1, 1](arr1)
            closure2[1, 1](arr2)

        result1 = arr1.copy_to_host()
        result2 = arr2.copy_to_host()

        assert result1[0] == 6  # 3 + 3
        assert result2[0] == 8  # 3 + 5

    def test_bfloat16_cache_reuse_in_fresh_process(self, tmp_path):
        import subprocess
        import sys
        import textwrap

        pytest.importorskip("ml_dtypes")
        module = tmp_path / "bfloat_cache_kernel.py"
        module.write_text(
            textwrap.dedent("""
            import sys
            import numpy as np
            import ml_dtypes
            from numba_cuda_mlir import cuda

            class View:
                def __init__(self, owner, dtype):
                    self.owner = owner
                    self.dtype = dtype
                    self.__cuda_array_interface__ = {
                        "version": 3, "shape": (2,), "strides": None,
                        "typestr": dtype.str,
                        "data": (owner.device_ctypes_pointer.value, False),
                    }

            @cuda.jit(cache=True)
            def copy(source, out):
                out[0], out[1] = source[0], source[1]

            host = np.array([1.5, 2.5], dtype=ml_dtypes.bfloat16)
            owner = cuda.to_device(host.view(np.uint8))
            out = cuda.device_array(2, np.float64)
            copy[1, 1](View(owner, host.dtype), out)
            np.testing.assert_array_equal(out.copy_to_host(), [1.5, 2.5])
            if sys.argv[1] == "load":
                assert sum(copy.stats.cache_hits.values()) == 1
                assert sum(copy.stats.cache_misses.values()) == 0
            else:
                assert sum(copy.stats.cache_misses.values()) == 1
        """)
        )
        for phase in ("save", "load"):
            result = subprocess.run(
                [sys.executable, str(module), phase],
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert result.returncode == 0, result.stdout + result.stderr

    def test_cache_reuse(self, tmp_path):
        """Test that cached kernels are reused on subsequent imports.

        This replicates numba-cuda's test_caching.py::CUDACachingTest::test_cache_reuse
        but without Record types.
        """
        import sys

        test_file = tmp_path / "cache_reuse_module.py"
        test_file.write_text(
            """
from numba_cuda_mlir import cuda
import numpy as np

Z = 1

@cuda.jit(cache=True)
def add_kernel(out, a, b):
    idx = cuda.grid(1)
    if idx < out.shape[0]:
        out[idx] = (a[idx] + b[idx]) * Z
"""
        )

        sys.path.insert(0, str(tmp_path))
        try:
            # First import - compiles and caches
            import cache_reuse_module as mod

            a = cuda.to_device(np.array([2, 3], dtype=np.int32))
            b = cuda.to_device(np.array([3, 4], dtype=np.int32))
            out = cuda.to_device(np.zeros(2, dtype=np.int32))
            mod.add_kernel[1, 2](out, a, b)
            result1 = out.copy_to_host()
            np.testing.assert_array_equal(result1, [5, 7])

            # Run with floats (second signature)
            a_f = cuda.to_device(np.array([2.5, 3.5], dtype=np.float32))
            b_f = cuda.to_device(np.array([3.0, 4.0], dtype=np.float32))
            out_f = cuda.to_device(np.zeros(2, dtype=np.float32))
            mod.add_kernel[1, 2](out_f, a_f, b_f)
            result2 = out_f.copy_to_host()
            np.testing.assert_array_equal(result2, [5.5, 7.5])

            # Check that cache files were created
            pycache = tmp_path / "__pycache__"
            assert pycache.exists(), "Cache directory should exist"
            cache_files = list(pycache.glob("*.nbi")) + list(pycache.glob("*.nbc"))
            assert len(cache_files) >= 2, f"Expected cache files, found: {cache_files}"

            # Check initial cache misses
            stats = mod.add_kernel.stats
            initial_misses = sum(stats.cache_misses.values())
            assert initial_misses == 2, f"Expected 2 cache misses, got {initial_misses}"

            # Remove module from cache to force reimport
            del sys.modules["cache_reuse_module"]

            # Second import - should load from cache
            import cache_reuse_module as mod2

            a2 = cuda.to_device(np.array([2, 3], dtype=np.int32))
            b2 = cuda.to_device(np.array([3, 4], dtype=np.int32))
            out2 = cuda.to_device(np.zeros(2, dtype=np.int32))
            mod2.add_kernel[1, 2](out2, a2, b2)
            result3 = out2.copy_to_host()
            np.testing.assert_array_equal(result3, [5, 7])

            # Check cache hit
            stats2 = mod2.add_kernel.stats
            hits = sum(stats2.cache_hits.values())
            assert hits >= 1, f"Expected at least 1 cache hit, got {hits}"

        finally:
            sys.path.remove(str(tmp_path))
            if "cache_reuse_module" in sys.modules:
                del sys.modules["cache_reuse_module"]

    def test_multiple_signatures_caching(self, tmp_path):
        """Test that multiple signatures are cached correctly.

        This tests the cache's ability to handle multiple overloads of the same function.
        """
        import sys

        test_file = tmp_path / "multi_sig_module.py"
        test_file.write_text(
            """
from numba_cuda_mlir import cuda

@cuda.jit(cache=True)
def typed_kernel(arr):
    idx = cuda.grid(1)
    if idx < arr.shape[0]:
        arr[idx] = arr[idx] * 2
"""
        )

        sys.path.insert(0, str(tmp_path))
        try:
            import multi_sig_module as mod

            # Run with int32
            arr_int = cuda.to_device(np.array([1, 2, 3], dtype=np.int32))
            mod.typed_kernel[1, 3](arr_int)
            result_int = arr_int.copy_to_host()
            np.testing.assert_array_equal(result_int, [2, 4, 6])

            # Run with float32
            arr_float = cuda.to_device(np.array([1.0, 2.0, 3.0], dtype=np.float32))
            mod.typed_kernel[1, 3](arr_float)
            result_float = arr_float.copy_to_host()
            np.testing.assert_array_equal(result_float, [2.0, 4.0, 6.0])

            # Run with float64
            arr_double = cuda.to_device(np.array([1.0, 2.0, 3.0], dtype=np.float64))
            mod.typed_kernel[1, 3](arr_double)
            result_double = arr_double.copy_to_host()
            np.testing.assert_array_equal(result_double, [2.0, 4.0, 6.0])

            # Check cache misses for all 3 signatures
            stats = mod.typed_kernel.stats
            misses = sum(stats.cache_misses.values())
            assert misses == 3, f"Expected 3 cache misses, got {misses}"

            # Check cache files were created
            pycache = tmp_path / "__pycache__"
            cache_files = list(pycache.glob("*.nbi")) + list(pycache.glob("*.nbc"))
            # Should have 1 nbi and at least 3 nbc files (one per signature)
            assert len(cache_files) >= 4, f"Expected at least 4 cache files, found: {cache_files}"

        finally:
            sys.path.remove(str(tmp_path))
            if "multi_sig_module" in sys.modules:
                del sys.modules["multi_sig_module"]

    def test_recompile(self, tmp_path):
        """Test that recompile() picks up updated global values.

        This replicates numba-cuda's test_caching.py::CUDACachingTest::test_recompile
        """
        import sys

        test_file = tmp_path / "recompile_module.py"
        test_file.write_text(
            """
from numba_cuda_mlir import cuda

Z = 1

@cuda.jit
def f(x, y, out):
    i = cuda.grid(1)
    if i < out.shape[0]:
        out[i] = x[i] + y[i] + Z
"""
        )

        sys.path.insert(0, str(tmp_path))
        try:
            import recompile_module as mod

            x = cuda.to_device(np.array([2], dtype=np.int32))
            y = cuda.to_device(np.array([3], dtype=np.int32))
            out = cuda.to_device(np.zeros(1, dtype=np.int32))

            # First call with Z=1: 2+3+1=6
            mod.f[1, 1](x, y, out)
            result1 = out.copy_to_host()
            assert result1[0] == 6, f"Expected 6, got {result1[0]}"

            # Change Z to 10
            mod.Z = 10

            # Call again - should still use cached version with Z=1
            out = cuda.to_device(np.zeros(1, dtype=np.int32))
            mod.f[1, 1](x, y, out)
            result2 = out.copy_to_host()
            assert result2[0] == 6, f"Expected 6 (cached), got {result2[0]}"

            # Recompile to pick up the new Z value
            mod.f.recompile()

            # Now should use Z=10: 2+3+10=15
            out = cuda.to_device(np.zeros(1, dtype=np.int32))
            mod.f[1, 1](x, y, out)
            result3 = out.copy_to_host()
            assert result3[0] == 15, f"Expected 15 (recompiled), got {result3[0]}"

        finally:
            sys.path.remove(str(tmp_path))
            if "recompile_module" in sys.modules:
                del sys.modules["recompile_module"]


def _option_key(targetoptions):
    """Return the target-option part of the cache key for *targetoptions*."""

    def kernel(x):
        x[0] = 1

    cache = MLIRCache(kernel, dict(targetoptions))
    return cache._option_key()


def test_key_follows_options_resolved_after_the_cache_exists():
    """The dispatcher resolves the target options after creating the cache."""

    def kernel(x):
        x[0] = 1

    targetoptions = {"chip": None, "cc": None}
    cache = MLIRCache(kernel, targetoptions)
    before = cache._option_key()
    targetoptions["chip"] = "sm_86"
    assert cache._option_key() != before


class TestCacheKeyTargetOptions:
    """Test that the cache key covers every option that changes the binary."""

    def test_link_options_change_key(self):
        """Options forwarded to the linker must produce distinct keys."""
        base = _option_key({})
        for options in (
            {"max_registers": 24},
            {"ptxas_options": "-O3"},
            {"lto": True},
            {"launch_bounds": (128, 2)},
        ):
            assert _option_key(options) != base, options

    def test_codegen_options_change_key(self):
        """Options that change the MLIR/NVVM pipeline must change the key."""
        base = _option_key({})
        for options in (
            {"opt_level": 0},
            {"fastmath": True},
            {"debug": True},
            {"lineinfo": True},
            {"features": "+ptx80"},
            {"capi": True},
            {"inline": "never"},
        ):
            assert _option_key(options) != base, options

    def test_diagnostic_options_keep_key(self):
        """Dump and signature options cannot change the binary."""
        base = _option_key({})
        for options in (
            {"dump": True},
            {"dump_mlir": True},
            {"dump_ptx": True},
            {"print_before_all": True},
        ):
            assert _option_key(options) == base, options

    def test_key_is_hashable(self):
        """The key is stored in a pickled index, so it must be hashable."""
        key = _option_key(
            {
                "max_registers": 24,
                "ptxas_options": "-O3",
                "inline": "never",
                "launch_bounds": [128, 2],
            }
        )
        assert isinstance(hash(key), int)


class TestCacheKeyMaxRegisters:
    """Regression tests for a build compiled with a different register cap."""

    def test_capped_build_not_reused_without_cap(self, tmp_path):
        """A capped build must not be served to a dispatcher without the cap.

        See https://github.com/NVIDIA/numba-cuda-mlir/issues/493
        """
        import os
        import subprocess
        import sys
        import textwrap

        module = tmp_path / "cache_max_registers.py"
        module.write_text(
            textwrap.dedent(
                """
                import sys

                from numba_cuda_mlir import cuda, types


                def body(x, out):
                    i = cuda.grid(1)
                    if i < out.size:
                        a = x[i]
                        b = a * 1.5
                        c = a + 2.0
                        d = a * a
                        e = abs(a) + 1.0
                        acc = 0.0
                        for _ in range(64):
                            a = a * b + c
                            b = b * c - d
                            c = c * d + e
                            d = d * e + a
                            e = e * a + b
                            acc += a + b + c + d + e
                        out[i] = acc


                sig = (types.float64[::1], types.float64[::1])
                opts = {"max_registers": 24} if sys.argv[1] == "capped" else {}
                k = cuda.jit(cache=True, **opts)(body)
                k.compile(sig)
                print(
                    "regs=%d hits=%d misses=%d"
                    % (
                        k.get_regs_per_thread(sig),
                        sum(k.stats.cache_hits.values()),
                        sum(k.stats.cache_misses.values()),
                    )
                )
                """
            )
        )

        def run(phase, cache_dir):
            env = dict(os.environ, NUMBA_CACHE_DIR=str(cache_dir))
            result = subprocess.run(
                [sys.executable, str(module), phase],
                capture_output=True,
                text=True,
                timeout=180,
                env=env,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            # NUMBA_DEBUG_CACHE=1 adds "[cache] ..." lines, so pick the record
            # the helper prints rather than every token on stdout.
            line = next(line for line in result.stdout.splitlines() if line.startswith("regs="))
            values = dict(
                (name, int(value)) for name, value in (item.split("=") for item in line.split())
            )
            return values

        # Reference build: an uncapped kernel compiled from scratch.
        reference = run("uncapped", tmp_path / "ref")
        assert reference["misses"] == 1

        # A capped build lands in its own cache directory.
        capped = run("capped", tmp_path / "mixed")
        assert capped["misses"] == 1
        assert capped["regs"] <= 24

        # The capped build is reusable as long as the cap is requested.
        reused = run("capped", tmp_path / "mixed")
        assert reused["hits"] == 1
        assert reused["regs"] == capped["regs"]

        # Without the cap the cached capped build must not be reused.
        uncapped = run("uncapped", tmp_path / "mixed")
        assert uncapped["hits"] == 0
        assert uncapped["misses"] == 1
        assert uncapped["regs"] == reference["regs"]

        # ... and the new entry is reused from then on.
        again = run("uncapped", tmp_path / "mixed")
        assert again["hits"] == 1
        assert again["regs"] == reference["regs"]


class _UnhashableInline:
    """A callable with ``__hash__ = None``, as an ``inline`` option could be."""

    __hash__ = None

    def __init__(self, aggressive=True):
        self.aggressive = aggressive

    def __repr__(self):
        return f"_UnhashableInline(aggressive={self.aggressive})"

    def __call__(self, *args):
        return self.aggressive


class TestCacheKeyUnhashableOptions:
    """The key is stored in a pickled index and looked up in a dict."""

    def test_unhashable_callable_keeps_the_key_usable(self):
        key = _option_key({"inline": _UnhashableInline()})
        assert isinstance(hash(key), int)
        assert key == _option_key({"inline": _UnhashableInline()})

    def test_unhashable_callable_content_changes_the_key(self):
        assert _option_key({"inline": _UnhashableInline()}) != _option_key(
            {"inline": _UnhashableInline(aggressive=False)}
        )

    def test_unhashable_callable_is_distinguished_by_type(self):
        class OtherUnhashable(_UnhashableInline):
            __hash__ = None

        assert _option_key({"inline": _UnhashableInline()}) != _option_key(
            {"inline": OtherUnhashable()}
        )
