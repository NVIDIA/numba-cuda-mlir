# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Regression tests for #170. Subprocess-based because symbol isolation
# is a process-level property established at first-load time.
from __future__ import annotations

import os
import struct
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Symbol isolation is Linux-specific (RTLD_DEEPBIND, LD_PRELOAD).",
)

_SHT_DYNSYM = 11
_STB_LOCAL = 0
_STB_WEAK = 2
_STB_GNU_UNIQUE = 10
_STT_OBJECT = 1


def _parse_elf64_defined_dynsyms(path: Path) -> list[tuple[str, int, int]]:
    data = path.read_bytes()
    assert data[:4] == b"\x7fELF", f"not an ELF file: {path}"
    assert data[4] == 2, f"expected ELF64: {path}"
    endian = "<" if data[5] == 1 else ">"
    (e_shoff,) = struct.unpack_from(f"{endian}Q", data, 40)
    e_shentsize, e_shnum = struct.unpack_from(f"{endian}HH", data, 58)
    sections = [
        struct.unpack_from(f"{endian}IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    result = []
    for sec in sections:
        sh_type, sh_offset, sh_size, sh_link, sh_entsize = (
            sec[1],
            sec[4],
            sec[5],
            sec[6],
            sec[9],
        )
        if sh_type != _SHT_DYNSYM:
            continue
        str_off, str_size = sections[sh_link][4], sections[sh_link][5]
        strtab = data[str_off : str_off + str_size]
        for i in range(sh_size // sh_entsize):
            st_name, st_info, _, st_shndx, _, _ = struct.unpack_from(
                f"{endian}IBBHQQ", data, sh_offset + i * sh_entsize
            )
            if st_shndx == 0:
                continue
            bind = st_info >> 4
            if bind == _STB_LOCAL:
                continue
            end = strtab.index(b"\x00", st_name)
            name = strtab[st_name:end].decode("utf-8", errors="replace")
            result.append((name, bind, st_info & 0xF))
    return result


def _package_shared_libs() -> list[Path]:
    import numba_cuda_mlir

    pkg_dir = Path(numba_cuda_mlir.__file__).parent
    return sorted(p for p in pkg_dir.rglob("*.so*") if p.is_file() and ".so" in p.name)


def _run(code: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


# cc=(8, 0) forces the LLVM70 (sm<100) path; cc=(10, 0) forces the modern path.
# Both paths must keep bundled symbols out of RTLD_DEFAULT.
@pytest.mark.parametrize("cc", [(8, 0), (10, 0)], ids=["sm_80", "sm_100"])
def test_no_llvm_symbol_leak_to_global_scope(cc):
    code = textwrap.dedent(
        f"""
        import ctypes
        import numba_cuda_mlir  # noqa: F401
        from numba_cuda_mlir import cuda
        from numba_cuda_mlir.numba_cuda import types

        # Drive the lowering path so the launcher's dlopen runs.
        def add(x, y):
            return x + y

        ptx, _ = cuda.compile_ptx(
            add, types.int32(types.int32, types.int32),
            device=True, cc={cc},
        )
        assert ptx

        # dlsym(RTLD_DEFAULT, name) hits only globally-visible symbols.
        libdl = ctypes.CDLL("libdl.so.2", use_errno=True)
        libdl.dlsym.restype = ctypes.c_void_p
        libdl.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

        RTLD_DEFAULT = None  # NULL on glibc
        leaked = []
        for sym in (b"LLVMContextCreate", b"LLVMDisposeMessage",
                    b"mlirTranslateModuleToLLVMIR",
                    b"mlirModuleCreateEmpty"):
            if libdl.dlsym(RTLD_DEFAULT, sym):
                leaked.append(sym.decode())
        assert not leaked, f"symbols leaked into RTLD_DEFAULT: {{leaked}}"
        """
    )
    result = _run(code)
    assert result.returncode == 0, (
        f"exit={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def _find_test_lib(name: str = "fake_mlir_shim.so") -> Path | None:
    # CI ships the test libs next to the wheel in NUMBA_CUDA_MLIR_CUDA_ARTIFACTS_DIR;
    # locally, `make -C tests/data` drops them next to this test file.
    # NUMBA_CUDA_MLIR_TEST_BIN_DIR is an explicit override for either.
    for candidate in (
        os.environ.get("NUMBA_CUDA_MLIR_TEST_BIN_DIR"),
        os.environ.get("NUMBA_CUDA_MLIR_CUDA_ARTIFACTS_DIR"),
        str(Path(__file__).parent / "data"),
    ):
        if not candidate:
            continue
        p = Path(candidate) / name
        if p.is_file():
            return p
    return None


def test_poisoned_global_mlir_symbol_does_not_break_modern_path():
    shim_so = _find_test_lib()
    if shim_so is None:
        pytest.skip(
            "fake_mlir_shim.so not found; build with "
            "`make -C tests/data` or set NUMBA_CUDA_MLIR_TEST_BIN_DIR"
        )

    code = textwrap.dedent(
        """
        import numba_cuda_mlir  # noqa: F401
        from numba_cuda_mlir import cuda
        from numba_cuda_mlir._mlir import ir
        from numba_cuda_mlir.numba_cuda import types

        # cc=(10, 0) forces the modern path. Without DEEPBIND on Support and
        # _mlir.so, their PLT slots for mlirContextCreateWithThreading and
        # mlirAffineMapConstantGet would bind to the shim.
        with ir.Context():
            assert str(ir.AffineMap.get_constant(42)) == "() -> (42)"

        def add(x, y):
            return x + y

        ptx, resty = cuda.compile_ptx(
            add, types.int32(types.int32, types.int32),
            device=True, cc=(10, 0),
        )
        assert ptx, "empty PTX returned"
        """
    )

    env = {**os.environ, "LD_PRELOAD": str(shim_so)}
    result = _run(code, env=env)

    # Shim was called => process aborts => returncode == -SIGABRT.
    assert result.returncode == 0, (
        f"exit={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_same_named_capi_library_does_not_hijack_bindings():
    decoy_so = _find_test_lib("fake_mlir_capi.so")
    if decoy_so is None:
        pytest.skip(
            "fake_mlir_capi.so not found; build with "
            "`make -C tests/data fake_mlir_capi.so` or set NUMBA_CUDA_MLIR_TEST_BIN_DIR"
        )

    # Another MLIR-based package imported first may have loaded a library with
    # upstream's default CAPI soname. The loader reuses an already-loaded
    # library whose soname matches a dependency, so our bindings must not
    # depend on that name.
    code = textwrap.dedent(
        f"""
        import ctypes
        ctypes.CDLL({str(decoy_so)!r}, mode=ctypes.RTLD_LOCAL)

        import numba_cuda_mlir  # noqa: F401
        from numba_cuda_mlir import cuda
        from numba_cuda_mlir.numba_cuda import types

        def add(x, y):
            return x + y

        ptx, resty = cuda.compile_ptx(
            add, types.int32(types.int32, types.int32),
            device=True, cc=(10, 0),
        )
        assert ptx, "empty PTX returned"
        """
    )
    result = _run(code)
    assert result.returncode == 0, (
        f"exit={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_no_stb_gnu_unique_symbols_in_bundled_libraries():
    leaks = {}
    for so in _package_shared_libs():
        unique = [
            name for name, bind, _ in _parse_elf64_defined_dynsyms(so) if bind == _STB_GNU_UNIQUE
        ]
        if unique:
            leaks[so.name] = f"{len(unique)} symbols (e.g. {unique[:3]})"
    assert not leaks, f"STB_GNU_UNIQUE symbols bypass RTLD_LOCAL: {leaks}"


def test_mlir_to_llvm70_exports_only_c_api():
    libs = {p.name: p for p in _package_shared_libs()}
    l70 = libs.get("libMLIRToLLVM70.so")
    if l70 is None:
        pytest.skip("libMLIRToLLVM70.so not present")
    exported = {name for name, _, _ in _parse_elf64_defined_dynsyms(l70)}
    assert exported == {"llvm70_free", "llvm70_translate_gpu_module_from_op"}


def test_no_overlapping_weak_llvm_mlir_data_between_capi_and_bridge():
    libs = {p.name: p for p in _package_shared_libs()}
    capi = libs.get("libMLIRPythonCAPI-numba_cuda_mlir.so")
    l70 = libs.get("libMLIRToLLVM70.so")
    if capi is None or l70 is None:
        pytest.skip("CAPI or MLIRToLLVM70 library not present")

    def weak_data(path: Path) -> set[str]:
        return {
            name
            for name, bind, stype in _parse_elf64_defined_dynsyms(path)
            if bind == _STB_WEAK and stype == _STT_OBJECT and ("4llvm" in name or "4mlir" in name)
        }

    overlap = sorted(weak_data(capi) & weak_data(l70))
    assert not overlap, (
        f"Overlapping WEAK LLVM/MLIR data between CAPI and bridge (split under DEEPBIND): {overlap}"
    )


@pytest.mark.parametrize(
    "order", ["ncm_first", "external_first"], ids=["ncm_first", "external_first"]
)
def test_no_gnu_unique_hijack_across_rtld_local(order):
    fake_so = _find_test_lib("fake_gnu_unique.so")
    if fake_so is None:
        pytest.skip(
            "fake_gnu_unique.so not found; build with "
            "`make -C tests/data fake_gnu_unique.so` or set NUMBA_CUDA_MLIR_TEST_BIN_DIR"
        )

    code = textwrap.dedent(
        f"""
        import ctypes
        import os

        if {order!r} == "external_first":
            fake = ctypes.CDLL({str(fake_so)!r}, mode=os.RTLD_NOW | os.RTLD_LOCAL)
            import numba_cuda_mlir  # noqa: F401
        else:
            import numba_cuda_mlir  # noqa: F401
            fake = ctypes.CDLL({str(fake_so)!r}, mode=os.RTLD_NOW | os.RTLD_LOCAL)

        from numba_cuda_mlir.lowering_utilities.llvm_utils import MLIR_CAPI_LIB_PATH

        capi = ctypes.CDLL(MLIR_CAPI_LIB_PATH, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        fake.fake_get_ieee_single.restype = ctypes.c_void_p
        fake_addr = fake.fake_get_ieee_single()
        capi_sym = getattr(capi, "_ZN4llvm11APFloatBase13semIEEEsingleE", None)
        if capi_sym is not None:
            capi_addr = ctypes.cast(capi_sym, ctypes.c_void_p).value
            assert fake_addr != capi_addr, (
                f"STB_GNU_UNIQUE collision across RTLD_LOCAL: "
                f"fake={{fake_addr:#x}} == capi={{capi_addr:#x}}"
            )
        """
    )
    result = _run(code)
    assert result.returncode == 0, (
        f"exit={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
