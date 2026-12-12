# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# DEEPBIND-preload bundled LLVM/MLIR libs before any MLIR binding is
# imported, so their symbols cannot be preempted by another in-process
# LLVM. See #170.
_mlir_deepbind_handles = []


def _preload_mlir_libs_with_deepbind():
    import sys

    if not sys.platform.startswith("linux"):
        return  # RTLD_DEEPBIND is Linux-only

    import ctypes
    import os
    from pathlib import Path

    mode = (
        os.RTLD_NOW | os.RTLD_LOCAL | getattr(os, "RTLD_DEEPBIND", 0)  # missing on musl / uclibc
    )
    libs_dir = Path(__file__).parent / "_mlir" / "_mlir_libs"

    # Preload every bundled shared library and Python extension under
    # _mlir_libs (lib*.so before _*.so) so DEEPBIND applies at first load
    # and direct PLT calls from extensions cannot be preempted by an
    # RTLD_GLOBAL LLVM/MLIR.
    if libs_dir.is_dir():
        _mlir_deepbind_handles.extend(
            ctypes.CDLL(str(lib), mode=mode)
            for lib in sorted(
                libs_dir.glob("*.so"),
                key=lambda p: (not p.name.startswith("lib"), p.name),
            )
        )


_preload_mlir_libs_with_deepbind()
del _preload_mlir_libs_with_deepbind

from numba_cuda_mlir._version import __version__
from numba_cuda_mlir.mlir import make_nanobind_metaclass_inheritable
from numba_cuda_mlir.numba_cuda.np.numpy_support import carray, farray  # noqa: F401

make_nanobind_metaclass_inheritable()

__all__ = ["cuda", "carray", "farray", "__version__"]


def __getattr__(name):
    # `from numba_cuda_mlir import cuda` already works, because that spelling
    # falls back to importing the submodule. Plain attribute access does not,
    # so `cuda` was exported in __all__ without ever being bound. Import it on
    # demand rather than at module scope: binding it eagerly adds ~100ms to a
    # ~420ms import, which every user pays whether or not they touch it.
    if name == "cuda":
        import importlib

        return importlib.import_module("numba_cuda_mlir.cuda")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
