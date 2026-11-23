# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.passmanager import PassManager
from numba_cuda_mlir.lowering_utilities import context as mlir_context
from numba_cuda_mlir.lowering_utilities.module_assembly import ModuleAssembly
from numba_cuda_mlir.mlir_lowering import get_mlir_module_str


TO_LLVM_DIALECT_PIPELINE = [
    "reconcile-unrealized-casts",
    "inline",
    "convert-scf-to-cf",
    "convert-math-to-llvm",
    "finalize-memref-to-llvm{index-bitwidth=64}",
    "convert-arith-to-llvm{index-bitwidth=0}",
    "convert-index-to-llvm{index-bitwidth=64}",
    "convert-cf-to-llvm{index-bitwidth=0}",
    "convert-func-to-llvm{index-bitwidth=0}",
    "canonicalize",
    "cse",
    "reconcile-unrealized-casts",
]


def _host_module(cres):
    metadata = cres.metadata
    recursive_callees = metadata.get("forward_callees")
    if not recursive_callees:
        host_mlir = get_mlir_module_str(metadata)
        return ir.Module.parse(host_mlir), host_mlir

    # Recursive declarations can only be filled once all linked bodies exist.
    root = metadata["mlir_entry"]
    module = ir.Module.create(ir.Location.unknown())
    for name in root.unit.module.operation.attributes.keys():
        module.operation.attributes[name] = root.unit.module.operation.attributes[name]
    assembly = ModuleAssembly(module, module.body, private=True)
    assembly.declare(root.unit, root.symbol)
    visited = {id(root.unit)}
    backlog = list(recursive_callees)
    while backlog:
        callee, _ = backlog.pop()
        callee_metadata = callee.result.metadata
        entry = callee_metadata["mlir_entry"]
        if id(entry.unit) not in visited:
            visited.add(id(entry.unit))
            assembly.declare(entry.unit, entry.symbol)
            backlog.extend(callee_metadata.get("forward_callees", ()))
    assembly.finish()
    del ir.SymbolTable(module.operation)[root.symbol].attributes["sym_visibility"]
    return module, str(module)


def lower_to_llvm_dialect(cres):
    with mlir_context.get_context():
        module, host_mlir = _host_module(cres)
        options = cres.metadata["targetoptions"]
        if options.get("dump_mlir") or options.get("dump"):
            print(f"=============== Host MLIR ===============\n\n{module}\n")
        pass_manager = PassManager("builtin.module")
        for pass_spec in TO_LLVM_DIALECT_PIPELINE:
            pass_manager.add(pass_spec)
        pass_manager.run(module.operation)
        if options.get("dump_llvm_dialect") or options.get("dump"):
            print(f"=============== Host LLVM-Dialect MLIR ===============\n\n{module}\n")
        return module, host_mlir
