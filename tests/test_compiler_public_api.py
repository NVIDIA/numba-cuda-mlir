# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import textwrap

import pytest

from gpu_utils import requires_nvvm_arch
from numba_cuda_mlir import compiler, cuda, types


class _CachedStyleCompileResult:
    def __init__(self, signature):
        self.signature = signature
        self.metadata = {
            "cubin": b"\x7fELF cached cubin",
            "ptx": "// cached ptx",
            "func_name": "cached_kernel",
            "mlir_module_optimized": "module {}",
            "targetoptions": {},
        }


class _FakeDispatcher(compiler.MLIRDispatcher):
    def __init__(self, py_func):
        self.py_func = py_func
        self.targetoptions = {}
        self.compile_calls = []

    def compile(self, sig, abi_info=None, output=None):
        self.compile_calls.append((sig, abi_info, output))
        return compiler.CompileResult(_CachedStyleCompileResult(sig))


def test_compile_cubin_does_not_optimize_dispatcher_result(monkeypatch):
    """Public compile helpers should trust MLIRDispatcher.compile() to optimize."""

    def kernel(x):
        return x

    dispatcher = _FakeDispatcher(kernel)

    def fake_jit(pyfunc, **targetoptions):
        dispatcher.targetoptions.update(targetoptions)
        return dispatcher

    def fail_if_called(cres):
        raise AssertionError("compiler._compile() should not re-run optimize()")

    monkeypatch.setattr(cuda, "jit", fake_jit)
    monkeypatch.setattr(compiler, "optimize", fail_if_called, raising=False)

    sig = types.void(types.int32[:])

    assert compiler.compile_cubin(kernel, sig) == b"\x7fELF cached cubin"
    assert dispatcher.compile_calls == [(sig, None, None)]


@pytest.mark.parametrize(
    "cc",
    [
        pytest.param((8, 0), id="sm_80"),
        pytest.param((12, 0), id="sm_120", marks=requires_nvvm_arch("120")),
    ],
)
def test_compile_ptx_is_not_nul_terminated(cc):
    """PTX comes back as text an assembler will accept.

    nvvmGetCompiledResultSize counts the NUL terminator, so returning the whole
    buffer leaves one on the end. ptxas 13 reports that as
    "Unexpected EOF encountered", and the string is what inspect_asm() hands
    users, so they hit it too.
    """

    def kernel(out):
        out[0] = 1.0

    ptx, _ = compiler.compile_ptx(kernel, types.void(types.float64[:]), cc=cc)

    assert "\x00" not in ptx
    assert ptx.endswith("\n"), repr(ptx[-40:])


@pytest.mark.parametrize("driver_mode", ["hidden-device", "disabled-driver"])
@pytest.mark.parametrize("default_cc", [None, "5.0", "8.6"])
def test_compile_ptx_target_without_cuda(driver_mode, default_cc):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["NUMBA_DISABLE_CUDA"] = "1" if driver_mode == "disabled-driver" else "0"
    if default_cc is None:
        env.pop("NUMBA_CUDA_DEFAULT_PTX_CC", None)
    else:
        env["NUMBA_CUDA_DEFAULT_PTX_CC"] = default_cc
    code = textwrap.dedent("""
        from cuda.bindings import nvrtc
        from numba_cuda_mlir import cuda, types
        from numba_cuda_mlir.extending import overload, typing_registry
        from numba_cuda_mlir.numba_cuda.cudadrv.driver import _have_nvjitlink, driver
        from numba_cuda_mlir.numba_cuda.cudadrv.nvvm import NVVM
        from numba_cuda_mlir.numba_cuda.core import config

        driver_state = (driver.is_initialized, driver.initialization_error)

        def kernel(x):
            i = cuda.grid(1)
            if i < x.size:
                x[i] = x[i] * 2.0

        @cuda.jit(device=True, inline="never")
        def leaf(x):
            return x * 2.0

        @cuda.jit(device=True, inline="never")
        def middle(x):
            return leaf(x) + 1.0

        leaf_options = leaf.targetoptions.copy()
        middle_options = middle.targetoptions.copy()

        def composed(x):
            x[0] = middle(x[0])

        def twice(x):
            return x * 2.0

        @overload(twice, typing_registry=typing_registry)
        def overload_twice(x):
            def impl(x):
                return x * 2.0
            return impl

        def overloaded(x):
            x[0] = twice(x[0])

        # Reuse the same callees across LLVM 7 and modern LLVM targets,
        # then return to the first target to exercise cached specializations.
        nvvm = NVVM()
        candidate_ccs = [
            cc for cc in ((8, 6), (10, 0), (12, 0))
            if nvvm.check_options([f"-arch=compute_{cc[0]}{cc[1]}".encode()])
        ]
        if len(candidate_ccs) == 1:
            candidate_ccs.append((9, 0))
        for cc in [*candidate_ccs, candidate_ccs[0]]:
            chip = f"sm_{cc[0]}{cc[1]}"
            for func in (kernel, composed, overloaded):
                ptx, resty = cuda.compile_ptx(func, (types.float32[::1],), cc=cc)
                assert f".target {chip}" in ptx, ptx
                assert ".entry" in ptx, ptx
                assert resty == types.none, resty
            for callee, original_options in (
                (leaf, leaf_options), (middle, middle_options)
            ):
                cres = next(iter(callee.overloads.values()))
                assert cres.metadata["targetoptions"]["chip"] == chip
                assert callee.targetoptions == original_options

        err, archs = nvrtc.nvrtcGetSupportedArchs()
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS
        lowest_cc = min((arch // 10, arch % 10) for arch in archs)
        default_cc = max((7, 0), config.CUDA_DEFAULT_PTX_CC, lowest_cc)
        default_chip = f"sm_{default_cc[0]}{default_cc[1]}"
        for func in (kernel, composed, overloaded):
            ptx, resty = cuda.compile_ptx(func, (types.float32[::1],))
            assert f".target {default_chip}" in ptx, ptx
            assert resty == types.none, resty
        for callee in (leaf, middle):
            cres = next(iter(callee.overloads.values()))
            assert cres.metadata["targetoptions"]["chip"] == default_chip

        def device_func(x):
            return leaf(x)

        ptx, resty = cuda.compile(device_func, (types.float32,))
        assert f".target {default_chip}" in ptx, ptx
        assert resty == types.float64, resty
        ltoir, resty = cuda.compile(device_func, (types.float32,), output="ltoir")
        assert ltoir[:4] == bytes.fromhex("ed434e7f")
        assert resty == types.float64, resty
        assert (driver.is_initialized, driver.initialization_error) == driver_state

        # CUDA_VISIBLE_DEVICES does not hide devices on every Windows driver.
        # Disabled driver access gives a deterministic no-host link check when
        # nvJitLink is available (driver-linker fallback requires a CUDA driver).
        if config.DISABLE_CUDA and _have_nvjitlink():
            dispatcher = cuda.jit(chip="sm_86")(kernel)
            cres = dispatcher.compile((types.float32[::1],))
            assert ".target sm_86" in cres.metadata["ptx"]
            assert cres.metadata["cubin"][:4] == b"\\x7fELF"
            assert cres.metadata["gpu_target"]["host_cc"] is None
            assert cres.metadata["gpu_target"]["linker_arch"] == "sm_86"
    """)
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_explicit_target_resolves_before_host_link_constraint(monkeypatch):
    from numba_cuda_mlir import tools
    from numba_cuda_mlir.numba_cuda.cudadrv.error import CudaSupportError

    def unavailable(as_type):
        raise CudaSupportError("No CUDA device")

    monkeypatch.setattr(tools, "get_gpu_compute_capability", unavailable)
    target = tools.resolve_gpu_target({"chip": "sm_75"})
    assert target["chip"] == target["linker_arch"] == "sm_75"
    target = tools.resolve_gpu_target({"chip": "sm_75"}, for_linking=True)
    assert target["host_cc"] is None
    assert target["linker_arch"] == "sm_75"
    with pytest.raises(CudaSupportError, match="No CUDA device"):
        tools.resolve_gpu_target({})

    monkeypatch.setattr(tools, "get_gpu_compute_capability", lambda as_type: (8, 0))
    target = tools.resolve_gpu_target({"chip": "sm_75"})
    assert target["linker_arch"] == "sm_75"
    target = tools.resolve_gpu_target({"chip": "sm_75"}, for_linking=True)
    assert target["chip"] == "sm_75"
    assert target["linker_arch"] == "sm_80"


def test_compile_output_does_not_leak_or_block_subsequent_launch():
    import numpy as np

    @cuda.jit(shared_memory_carveout="maxshared")
    def kernel(out):
        out[0] = 42.0

    sig = types.void(types.float32[::1])
    ptx, _ = compiler.compile_ptx(kernel, sig)
    assert ".entry" in ptx
    assert "_compile_output" not in kernel.targetoptions
    assert sig.args not in kernel.overloads

    ltoir_res = kernel.compile(sig, output="ltoir")
    assert ltoir_res.metadata["ltoir"][:4] == bytes.fromhex("ed434e7f")
    assert "_compile_output" not in kernel.targetoptions

    cubin = compiler.compile_cubin(kernel, sig)
    assert cubin is not None and cubin[:4] == b"\x7fELF"

    # A cached cubin/PTX overload must not be returned for output="ltoir".
    ltoir_after_cubin = kernel.compile(sig, output="ltoir")
    assert ltoir_after_cubin.metadata["ltoir"][:4] == bytes.fromhex("ed434e7f")

    out = cuda.to_device(np.zeros(1, dtype=np.float32))
    kernel[1, 1](out)
    assert out.copy_to_host()[0] == 42.0
