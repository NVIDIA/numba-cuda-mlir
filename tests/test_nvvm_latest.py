# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from cuda.bindings import nvjitlink

from numba_cuda_mlir import mlir_optimization
from numba_cuda_mlir.numba_cuda import config
from numba_cuda_mlir.numba_cuda.cudadrv import driver


@pytest.fixture(autouse=True)
def _clear_cache():
    mlir_optimization._probe_nvvm_latest.cache_clear()
    yield
    mlir_optimization._probe_nvvm_latest.cache_clear()


@pytest.mark.parametrize(
    ("ver", "nvvm_ok", "expected"),
    [((13, 4), True, False), ((13, 5), False, False), ((13, 5), True, True)],
)
def test_supports_nvvm_latest(monkeypatch, ver, nvvm_ok, expected):
    monkeypatch.setattr(nvjitlink, "version", lambda: ver)
    monkeypatch.setattr(
        "numba_cuda_mlir.numba_cuda.cudadrv.nvvm.NVVM",
        lambda: type("NVVM", (), {"check_options": lambda self, opts: nvvm_ok})(),
    )
    assert mlir_optimization._supports_nvvm_latest() is expected


def test_disable_nvvm_latest_env_override(monkeypatch):
    monkeypatch.setattr(mlir_optimization, "_probe_nvvm_latest", lambda: True)
    monkeypatch.setattr(config, "CUDA_DISABLE_NVVM_LATEST", 1)
    assert mlir_optimization._supports_nvvm_latest() is False
    assert mlir_optimization._needs_llvm70_path("80") is True


@pytest.mark.parametrize("supported", [False, True])
def test_nvvm_latest_routing_and_options(monkeypatch, supported):
    monkeypatch.setattr(mlir_optimization, "_supports_nvvm_latest", lambda: supported)

    assert mlir_optimization._needs_llvm70_path("80") is (not supported)
    assert mlir_optimization._needs_llvm70_path("100") is False
    assert ("nvvm-latest" in mlir_optimization._nvvm_options("80")) is supported
    assert "nvvm-latest" not in mlir_optimization._nvvm_options("100")

    for arch, has_ltoir, expect in [
        ("sm_80", True, supported),
        ("sm_80", False, False),
        ("sm_100", True, False),
    ]:
        lnk = driver._Linker(arch=arch, lto=has_ltoir)
        lnk._has_ltoir = has_ltoir
        opts = lnk._get_linker_options(ptx=False)
        assert (b"-nvvm-latest" in opts.as_bytes("nvjitlink")) is expect
