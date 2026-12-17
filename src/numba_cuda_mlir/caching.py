# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Caching support for numba_cuda_mlir.

This module provides cache implementations for MLIRDispatcher, allowing
compiled CUDA kernels to be cached to disk and reloaded in subsequent runs.
"""

import hashlib

from numba_cuda_mlir.numba_cuda import typing
from numba_cuda_mlir.numba_cuda.core.caching import Cache, CacheImpl, NullCache

# Target options that cannot change the emitted binary: they only control
# diagnostics or describe the signature being compiled. Every other option
# takes part in the cache key (see MLIRCache._index_key), so adding a new
# code-generation option cannot silently reintroduce a stale cache hit.
_NON_CODEGEN_OPTIONS = frozenset(
    {
        "cache",
        "dump",
        "dump_ast",
        "dump_ast_after_all",
        "dump_cubin",
        "dump_llvmir",
        "dump_mlir",
        "dump_numba_ir",
        "dump_ptx",
        "print_after_all",
        "print_before_all",
        "signature",
    }
)


def _cache_key_value(value):
    """Return a stable, hashable and pickleable representation of *value*.

    Target options may hold containers and callables (for example the
    ``inline`` strategy). Containers are converted to sorted tuples and
    callables are identified by their module, qualified name and bytecode, so
    the resulting value is identical across processes and can be used as part
    of the on-disk cache key.
    """
    if isinstance(value, dict):
        return tuple(sorted((_cache_key_value(k), _cache_key_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_cache_key_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(_cache_key_value(v) for v in value))
    code = getattr(value, "__code__", None)
    if code is not None:
        return (
            getattr(value, "__module__", None),
            getattr(value, "__qualname__", None),
            hashlib.sha256(code.co_code).hexdigest(),
        )
    try:
        hash(value)
    except TypeError:
        # An unhashable value (a callable instance with ``__hash__ = None``, for
        # example) would break the pickled index, which looks the key up in a
        # dict. Fall back to a content-level fingerprint: ``repr`` is content
        # based for value types, and if it embeds an address the key changes per
        # process, which costs a cache miss but never serves a stale build.
        return (
            type(value).__module__,
            type(value).__qualname__,
            repr(value),
        )
    return value


class CachedCompileResult:
    """
    A minimal compile result reconstructed from cached data.

    This provides just enough interface to be used by MLIRDispatcher
    without requiring the full compilation infrastructure.
    """

    def __init__(self, signature, metadata):
        self.signature = signature
        self.metadata = metadata
        # Provide a codegen attribute for cache key computation
        self.codegen = _CachedCodegen()
        # entry_point is needed for recompile() to work
        self.entry_point = metadata.get("func_name")


class _CachedCodegen:
    """Minimal codegen for cache key computation."""

    def magic_tuple(self):
        # Return a consistent tuple for MLIR-compiled code
        from numba_cuda_mlir.tools import (
            get_gpu_compute_capability,
            get_cuda_runtime_version,
        )

        cc = get_gpu_compute_capability(tuple)
        return (get_cuda_runtime_version(), cc)


class MLIRCacheImpl(CacheImpl):
    """
    Cache implementation for MLIR-compiled CUDA kernels.

    Handles serialization and deserialization of compile results.
    """

    def reduce(self, cres):
        """Serialize a compile result for caching."""
        return {
            "signature_args": cres.signature.args,
            "signature_return_type": cres.signature.return_type,
            "cubin": cres.metadata.get("cubin"),
            "ptx": cres.metadata.get("ptx"),
            "ltoir": cres.metadata.get("ltoir"),
            "func_name": cres.metadata.get("func_name"),
            "mlir_module_optimized": cres.metadata.get("mlir_module_optimized"),
            "needs_nrt": cres.metadata.get("needs_nrt"),
            "nrt_inline": cres.metadata.get("nrt_inline"),
            "uses_checked_runtime_shared_memory": cres.metadata.get(
                "has_runtime_sized_shared_memory", False
            ),
            "targetoptions": cres.metadata.get("targetoptions", {}),
            "gpu_target": cres.metadata.get("gpu_target"),
        }

    def rebuild(self, target_context, payload):
        """Deserialize a compile result from cache."""
        if "uses_checked_runtime_shared_memory" not in payload:
            # Older binaries lack the device-side allocation budget check.
            return None
        signature_args = payload["signature_args"]
        signature_return_type = payload["signature_return_type"]
        cubin = payload["cubin"]
        ptx = payload["ptx"]
        ltoir = payload.get("ltoir")
        func_name = payload["func_name"]
        mlir_module_optimized = payload.get("mlir_module_optimized")
        needs_nrt = payload.get("needs_nrt")
        nrt_inline = payload.get("nrt_inline")
        targetoptions = payload.get("targetoptions", {})
        gpu_target = payload.get("gpu_target")

        signature = typing.signature(signature_return_type, *signature_args)

        return CachedCompileResult(
            signature=signature,
            metadata={
                "cubin": cubin,
                "ptx": ptx,
                "ltoir": ltoir,
                "func_name": func_name,
                "mlir_module_optimized": mlir_module_optimized,
                "needs_nrt": needs_nrt,
                "nrt_inline": nrt_inline,
                "has_runtime_sized_shared_memory": payload["uses_checked_runtime_shared_memory"],
                "targetoptions": targetoptions,
                "gpu_target": gpu_target,
            },
        )

    def check_cachable(self, cres):
        """Check if a compile result can be cached."""
        targetoptions = cres.metadata.get("targetoptions", {})
        link = targetoptions.get("link", [])
        if link:
            raise RuntimeError("Cannot pickle CUDACodeLibrary with linking files")
        return True


class MLIRCache(Cache):
    """
    Cache for MLIR-compiled CUDA kernels.

    Uses the standard numba caching infrastructure with MLIR-specific
    serialization.
    """

    _impl_class = MLIRCacheImpl

    def __init__(self, py_func, targetoptions=None):
        self._targetoptions = targetoptions if targetoptions is not None else {}
        super().__init__(py_func)

    def _option_key(self):
        """Key for the target options that can change the emitted binary."""
        targetoptions = self._targetoptions
        # The dispatcher resolves the target options after the cache is created,
        # so the key is built here, once per lookup and save, from the resolved
        # options. ``chip`` is set by then; resolving it would query the device.
        chip = targetoptions.get("chip")
        if chip is None:
            from numba_cuda_mlir.tools import resolve_gpu_target

            chip = resolve_gpu_target(targetoptions)["chip"]
        return tuple(
            (name, _cache_key_value(value))
            for name, value in sorted(targetoptions.items())
            if name not in _NON_CODEGEN_OPTIONS
        ) + (("chip", chip),)

    def _index_key(self, sig, codegen):
        key = super()._index_key(sig, codegen)
        return (*key, self._option_key())


# Re-export NullCache for convenience
__all__ = ["MLIRCache", "MLIRCacheImpl", "NullCache", "CachedCompileResult"]
