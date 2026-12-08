# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import func, gpu


_FUNCTIONS = frozenset({"func.func", "gpu.func", "llvm.func"})
_LINKABLE_OPS = _FUNCTIONS | frozenset({"llvm.mlir.global"})
_FUNCTION_ABI_ATTRIBUTES = ("arg_attrs", "res_attrs")
_COALESCING_LINKAGES = frozenset(
    {
        "#llvm.linkage<common>",
        "#llvm.linkage<linkonce>",
        "#llvm.linkage<linkonce_odr>",
    }
)


def _iter_scope_symbols(scope: ir.Block):
    for view in scope:
        op = view.operation
        if op.name in _LINKABLE_OPS:
            yield ir.StringAttr(op.attributes["sym_name"]).value, op


def _collect_scope_symbols(scope: ir.Block) -> dict[str, ir.Operation]:
    symbols = {}
    for name, op in _iter_scope_symbols(scope):
        if name in symbols:
            raise ValueError(f"Duplicate symbol {name!r} in source scope")
        symbols[name] = op
    return symbols


def _find_symbol(scope: ir.Block, symbol: str) -> ir.Operation | None:
    for name, op in _iter_scope_symbols(scope):
        if name == symbol:
            return op
    return None


def _op_attributes(op: ir.Operation, excluded=()):
    return {name: op.attributes[name] for name in op.attributes.keys() if name not in excluded}


@dataclass(frozen=True)
class SymbolEntry:
    """A linkable MLIR symbol and its provenance identity."""

    name: str
    op: ir.Operation
    origin: object

    @property
    def is_function(self) -> bool:
        return self.op.name in _FUNCTIONS

    @property
    def is_definition(self) -> bool:
        if self.op.name == "llvm.mlir.global" and "value" in self.op.attributes:
            return True
        return any(len(region.blocks) for region in self.op.regions)


def _check_compatible(name: str, left: ir.Operation, right: ir.Operation):
    if left.name != right.name:
        raise ValueError(f"Incompatible symbol kinds for {name!r}: {left.name} and {right.name}")
    if left.name in _FUNCTIONS:
        if left.attributes["function_type"] != right.attributes["function_type"]:
            raise ValueError(f"Incompatible function types for {name!r}")
        for attr in _FUNCTION_ABI_ATTRIBUTES:
            if attr in left.attributes and attr in right.attributes:
                if left.attributes[attr] != right.attributes[attr]:
                    raise ValueError(f"Incompatible function attribute {attr!r} for {name!r}")
    else:
        excluded = {"sym_visibility", "value", "linkage"}
        if _op_attributes(left, excluded) != _op_attributes(right, excluded):
            raise ValueError(f"Incompatible global types or attributes for {name!r}")


def _can_coalesce_global(left: ir.Operation, right: ir.Operation) -> bool:
    if left.name != "llvm.mlir.global":
        return False
    if str(left.attributes["linkage"]) not in _COALESCING_LINKAGES:
        return False
    if _op_attributes(left, {"sym_visibility"}) != _op_attributes(right, {"sym_visibility"}):
        return False
    if not any(len(region.blocks) for op in (left, right) for region in op.regions):
        return True
    return left.get_asm(use_local_scope=True) == right.get_asm(use_local_scope=True)


def _reconcile_symbol(existing: SymbolEntry, incoming: SymbolEntry) -> SymbolEntry:
    _check_compatible(existing.name, existing.op, incoming.op)
    if not incoming.is_definition:
        return existing
    if not existing.is_definition:
        return incoming
    if (
        existing.origin == incoming.origin
        or existing.op == incoming.op
        or _can_coalesce_global(existing.op, incoming.op)
    ):
        return existing
    raise ValueError(f"Conflicting definitions for symbol {existing.name!r}")


@dataclass(frozen=True)
class CalleeRef:
    """The native symbol and function type needed to emit a call."""

    symbol: str
    function_type: ir.FunctionType


@dataclass(frozen=True)
class FunctionRef(CalleeRef):
    """A typed symbol reference retaining its compiled body."""

    unit: "AssemblyUnit" = field(repr=False, compare=False)


class AssemblyUnit:
    """A retained MLIR module and its explicit exported symbol scopes."""

    def __init__(
        self,
        module: ir.Module,
        scope: ir.Block | tuple[ir.Block, ...],
        *,
        default_origin=None,
        origins: dict[str, object] | None = None,
    ):
        self.module = module
        self.scopes = scope if isinstance(scope, tuple) else (scope,)
        self._default_origin = object() if default_origin is None else default_origin
        self._origins = dict(origins) if origins is not None else {}
        self._symbols_cache: dict[str, SymbolEntry] | None = None

    @property
    def scope(self) -> ir.Block:
        if len(self.scopes) != 1:
            raise ValueError("AssemblyUnit has multiple scopes; use .scopes")
        return self.scopes[0]

    @classmethod
    def from_mlir_source(cls, source: str, context: ir.Context) -> "AssemblyUnit":
        module = ir.Module.parse(source, context=context)
        scopes = (
            module.body,
            *(op.bodyRegion.blocks[0] for op in module.body if isinstance(op, gpu.GPUModuleOp)),
        )
        return cls(module, scopes, default_origin=("mlir-source", source))

    def symbols(self) -> dict[str, SymbolEntry]:
        if self._symbols_cache is None:
            resolved: dict[str, SymbolEntry] = {}
            for scope_index, scope in enumerate(self.scopes):
                scope_origin = (
                    (self._default_origin, scope_index)
                    if len(self.scopes) > 1
                    else self._default_origin
                )
                for name, op in _collect_scope_symbols(scope).items():
                    entry = SymbolEntry(name, op, self._origins.get(name, scope_origin))
                    resolved[name] = (
                        _reconcile_symbol(resolved[name], entry) if name in resolved else entry
                    )
            self._symbols_cache = resolved
        return self._symbols_cache

    def lookup(self, symbol: str) -> SymbolEntry | None:
        return self.symbols().get(symbol)

    def record_generated_symbols(self, symbols, *, origin):
        """Attach a shared provenance token to runtime symbols emitted post-finish."""
        symbols = tuple(symbols)
        self._symbols_cache = None
        available = self.symbols()
        for symbol in symbols:
            if symbol not in available:
                raise ValueError(f"Generated symbol {symbol!r} is absent from its source scope")
        for symbol in symbols:
            self._origins[symbol] = origin
        self._symbols_cache = None


class ModuleAssembly:
    """Declare dependencies during lowering and import their definitions once."""

    def __init__(self, module: ir.Module, target: ir.Block, *, private: bool = False):
        self.module = module
        self.target = target
        self.private = private
        self._origin = object()
        self._dependencies: dict[int, AssemblyUnit] = {}
        self._libraries: dict[str, AssemblyUnit] = {}
        self._placeholders: dict[str, ir.Operation] = {}
        self._unit: AssemblyUnit | None = None

    def _require_open(self):
        if self._unit is not None:
            raise RuntimeError("Module assembly is already finished")

    def _add_dependency(self, unit: AssemblyUnit):
        if unit.module is self.module and self.target in unit.scopes:
            raise ValueError("A module assembly cannot import itself")
        self._dependencies[id(unit)] = unit

    def add_library(self, library) -> AssemblyUnit:
        self._require_open()
        source = library.source
        unit = self._libraries.get(source)
        if unit is None:
            unit = AssemblyUnit.from_mlir_source(source, self.module.context)
            self._libraries[source] = unit
        self._add_dependency(unit)
        return unit

    def declare(self, unit: AssemblyUnit, symbol: str) -> FunctionRef:
        self._require_open()
        entry = unit.lookup(symbol)
        if entry is None:
            raise ValueError(f"Function {symbol!r} is absent from its source scope")
        if entry.op.name != "func.func":
            raise ValueError(f"Symbol {symbol!r} is not a func.func function")
        function_type = ir.FunctionType(ir.TypeAttr(entry.op.attributes["function_type"]).value)
        existing = _find_symbol(self.target, symbol)
        if existing is not None:
            _check_compatible(symbol, existing, entry.op)
        else:
            with (
                ir.InsertionPoint(self.target),
                ir.Location.unknown(self.module.context),
            ):
                declaration = func.FuncOp(symbol, function_type, visibility="private")
            for attr in _FUNCTION_ABI_ATTRIBUTES:
                if attr in entry.op.attributes:
                    declaration.attributes[attr] = entry.op.attributes[attr]
            self._placeholders[symbol] = declaration.operation
        self._add_dependency(unit)
        return FunctionRef(symbol, function_type, unit)

    def finish(self) -> AssemblyUnit:
        if self._unit is not None:
            return self._unit
        local = _collect_scope_symbols(self.target)
        resolved = {
            name: SymbolEntry(name, op, self._origin)
            for name, op in local.items()
            if name not in self._placeholders or op != self._placeholders[name]
        }
        for unit in self._dependencies.values():
            for name, incoming in unit.symbols().items():
                resolved[name] = (
                    _reconcile_symbol(resolved[name], incoming) if name in resolved else incoming
                )
        origins: dict[str, object] = {}
        for name, entry in resolved.items():
            if name in local and entry.op == local[name]:
                continue
            clone = entry.op.clone(ip=ir.InsertionPoint(self.target))
            if self.private and entry.is_function:
                clone.attributes["sym_visibility"] = ir.StringAttr.get(
                    "private", context=self.module.context
                )
            if name in local:
                local[name].erase()
            origins[name] = entry.origin
        self._unit = AssemblyUnit(
            self.module, (self.target,), default_origin=self._origin, origins=origins
        )
        return self._unit
