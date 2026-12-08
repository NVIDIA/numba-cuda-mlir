# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from numba_cuda_mlir.descriptor import MLIRDispatcherType, is_vendored_codegen
from functools import partial
from io import StringIO
import inspect
import logging
import operator
import warnings
from typing import Any, Callable, Sequence
import numpy as np
from numba_cuda_mlir.numba_cuda import typing, utils
from numba_cuda_mlir.numba_cuda import types as numba_types
from numba_cuda_mlir.numba_cuda.core import targetconfig, errors
from numba_cuda_mlir.numba_cuda.core import ir as numba_ir
from numba_cuda_mlir.numba_cuda import dispatcher
from numba_cuda_mlir.numba_cuda.core import analysis
from numba_cuda_mlir.numba_cuda.extending import _Intrinsic

from numba_cuda_mlir.numba_cuda.core.environment import Environment
from numba_cuda_mlir import types
from numba_cuda_mlir.numba_cuda.datamodel.models import ArrayModel
from numba_cuda_mlir.annotations import LegacyBuilder, SignatureBuilder, AnyCallable, PS
from numba_cuda_mlir.errors import InternalCompilerError, ensure_verifies
from numba_cuda_mlir.lowering_registry import RetrievedBuilder, is_signature_lowering
from numba_cuda_mlir.runtime_errors import ErrorCode
from numba_cuda_mlir.lowering_utilities.type_conversions import (
    to_mlir_type,
    to_numba_type,
)
from numba_cuda_mlir.lowering_utilities import (
    context as numba_cuda_mlir_context,
    constant,
)
from numba_cuda_mlir.lowering_utilities import (
    DeferredLowering,
    DeferredMethodCall,
    convert,
    equal,
    index_of,
    int_of,
    i64_of,
    RangeObject,
    ArrayIterObject,
    UniTupleIterObject,
    NdIterIterObject,
    IterResult,
    get_or_insert_function,
    user_signature_to_external_abi_signature,
    lookup_callee_in_module,
    get_func_type,
    get_type_size_bytes,
    get_type_storage_layout,
    get_conversion_signedness,
    llvm_ptr_add_bytes,
    memref_data_pointer,
    memref_descriptor_type,
    storage_itemsize_bytes,
)
from numba_cuda_mlir.compiler import (
    ExternFunction,
    ExternMLIRLibrary,
    ExternMLIRLibraryFunction,
)

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.ir import MemRefType, StringAttr, UnitAttr, TypeAttr, Block
from numba_cuda_mlir._mlir.extras import types as T
from numba_cuda_mlir._mlir.dialects import (
    llvm,
    arith,
    builtin,
    cf,
    func,
    math,
    memref,
    scf,
    nvvm,
    gpu,
    complex as complex_dialect,
    vector as vector_dialect,
)

from numba_cuda_mlir.logging import trace
from numba_cuda_mlir import mlir_debuginfo
from numba_cuda_mlir.tools import (
    generate_mangled_name,
    get_max_ptx_version,
    resolve_gpu_target,
)
from numba_cuda_mlir.linker import Linker, resolve_link_plan
from numba_cuda_mlir.memory_management.nrt_mlir import emit_nrt_functions
from numba_cuda_mlir.nrt_context import MLIRNRTContext
from numba_cuda_mlir.type_defs.aggregate_types import AggregateType, UnionType
from numba_cuda_mlir.types import Record

ERROR_CODE_GLOBAL_NAME = "__numba_cuda_mlir_error_code"
KERNEL_ERROR_CODES = {
    AssertionError: ErrorCode.ASSERTION,
    IndexError: ErrorCode.INDEX,
    ValueError: ErrorCode.VALUE,
    RuntimeError: ErrorCode.RUNTIME,
    ZeroDivisionError: ErrorCode.ZERO_DIVISION,
}
# MLIR LLVM dialect dynamic GEP sentinel, LLVM::GEPOp::kDynamicIndex / INT32_MIN.
_GEP_DYNAMIC_INDEX = -2147483648
constant_array_id = 0


def get_mlir_module_str(metadata):
    """Lazily serialize the MLIR module to string, caching the result."""
    if "mlir_module_str" not in metadata:
        module = metadata["mlir_module"]
        if metadata.get("_mlir_has_debug_info"):
            with StringIO() as sb:
                module.operation.print(enable_debug_info=True, file=sb)
                metadata["mlir_module_str"] = sb.getvalue()
        else:
            metadata["mlir_module_str"] = str(module)
    return metadata["mlir_module_str"]


def _is_omitted_arg(argty):
    return isinstance(argty, (types.Omitted, types.NoneType))


def _is_valid_memref_element_type(mlir_type: ir.Type) -> bool:
    """
    MemRef element types must be builtin/tensor scalars etc.; LLVM dialect
    types (structs, pointers, llvm.array, ...) are invalid and must use
    llvm.alloca + llvm.load/store instead.
    """
    return not str(mlir_type).startswith("!llvm.")


def get_gpu_module_name():
    return ir.StringAttr.get("numba_cuda_mlir_gpu_module")


# Whether to report use of the legacy lowering contract. cuDF 26.12 reaches its
# lowerings through this contract and places no upper bound on numba-cuda-mlir,
# so any release that reports it fails the warnings-as-errors suites of cuDF and
# everything downstream of it, with nothing they are able to change. Turn this on
# once the cuDF releases that bound their numba-cuda-mlir dependency are the only
# ones still supported.
REPORT_LEGACY_LOWERING_CONTRACT = False

# Reported legacy-contract sites, so each is reported once for the process
# rather than once per compilation. Values keep the callback alive, since the
# keys identify it by id.
_WARNED_LEGACY_CONTRACTS: dict = {}


def _claim_legacy_contract_warning(callback, kind) -> bool:
    """Whether this is the first report of ``kind`` for ``callback``."""
    key = (id(callback), kind)
    if key in _WARNED_LEGACY_CONTRACTS:
        return False
    _WARNED_LEGACY_CONTRACTS[key] = callback
    return True


def unwrap_lowering_callback(callback):
    """The definition a registered lowering ultimately reaches.

    Registration wraps the callback, deferred lowerings hold theirs as an
    attribute, and registrants bind arguments with ``functools.partial`` or
    register bound methods, so peel each of those off to reach the function the
    callback contract applies to.
    """
    seen = set()
    while id(callback) not in seen:
        seen.add(id(callback))
        if isinstance(callback, DeferredLowering):
            callback = callback.callback
        elif isinstance(callback, partial):
            callback = callback.func
        else:
            unwrapped = inspect.unwrap(callback)
            unwrapped = getattr(unwrapped, "__func__", unwrapped)
            if unwrapped is callback:
                break
            callback = unwrapped
    return callback


def lowering_callback_name(callback) -> str:
    return getattr(callback, "__qualname__", type(callback).__qualname__)


def lowering_definition_site(callback):
    """``(filename, lineno, module)`` of where ``callback`` is defined.

    A callable that is not a function carries no code object, so report where
    its type is defined instead.
    """
    defined = callback if hasattr(callback, "__code__") else type(callback)
    module = getattr(defined, "__module__", None)
    try:
        filename = inspect.getsourcefile(defined) or inspect.getfile(defined)
    except TypeError:
        filename = None
    code = getattr(defined, "__code__", None)
    if code is not None:
        lineno = code.co_firstlineno
    else:
        try:
            lineno = inspect.getsourcelines(defined)[1]
        except (OSError, TypeError):
            lineno = 0
    return filename or f"<{module or 'unknown'}>", lineno, module


class MLIRLower(object):
    """
    Lower Numba IR to MLIR.
    """

    def __init__(self, context, fndesc, func_ir, metadata):
        trace("%s(%s) -> %s", fndesc.qualname, fndesc.argtypes, fndesc.restype)
        self.fndesc = fndesc
        self.blocks = utils.SortedMap(func_ir.blocks.items())
        self.func_ir = func_ir
        self.metadata = metadata
        self.flags = targetconfig.ConfigStack.top_or_none()
        self.targetoptions = self.metadata["targetoptions"]
        self._debug_full = self.targetoptions.get("debug", False)
        self._line_only = self.targetoptions.get("lineinfo", False)
        link_files = self._initialize_target_and_linker()

        self._seen_mlir_libraries = set()
        self._cloned_device_funcs: set[str] = set()
        self._constant_array_globals = {}
        self._linked_external_items = set()
        self._linked_external_link_items = []
        self._linked_ltoirs = []

        # Collect module callbacks from LinkableCode objects (e.g. CUSource)
        # for invocation after the CUlibrary is loaded by C++.
        self._setup_callbacks = []
        self._teardown_callbacks = []
        for link_file in link_files:
            self.link_external_item(link_file)

        self._capi_sym_name = None
        if capi := self.targetoptions.get("capi", False):
            if isinstance(capi, str):
                self._capi_sym_name = capi
            else:
                self._capi_sym_name = func_ir.func_id.func_name
            trace("capi sym name: %s", self._capi_sym_name)

        # Initialize MLIR
        loc = self.get_loc(func_ir.loc)
        self.mlir_loc = ir.Location.file(
            filename=loc.filename,
            line=loc.line,
            col=loc.col,
            context=numba_cuda_mlir_context.get_context(),
        )
        self._di_subprogram = None
        self._di_builder = None
        self._poly_dbg_types = self._collect_poly_dbg_types() if self._debug_full else {}
        if self._debug_full or self._line_only:
            ctx = numba_cuda_mlir_context.get_context()
            opt_level = int(self.targetoptions.get("opt_level", 3))
            self._di_builder = mlir_debuginfo.DIBuilder(
                loc,
                func_ir.func_id.func_name,
                line_only=self._line_only,
                opt=(opt_level > 0),
                context=ctx,
            )
            if self._di_builder.valid:
                if self._debug_full:
                    # Variable-level debug info only for full debug, not lineinfo-only
                    self._collect_debug_variables()
                self._di_subprogram = self._di_builder.build()
                self.mlir_loc = ir.Location.fused(
                    [self.mlir_loc], metadata=self._di_subprogram, context=ctx
                )

        # Python execution environment (will be available to the compiled
        # function).
        self.env = Environment.from_fndesc(self.fndesc)

        # Internal states
        self.blkmap = {}
        self.varmap = {}
        self.var_assign_count = {}  # {'var': count}
        self.user_defined_functions = {}
        self.firstblk = min(self.blocks.keys())
        self.loc = -1
        self.mlir_funcOp: gpu.GPUFuncOp | func.FuncOp | None = None
        self._mlir_module: ir.Module | None = None
        self._mlir_gpu_module: gpu.GPUModuleOp | None = None
        self._shared_memory_base: ir.Value | None = None
        self._shared_memory_global: llvm.GlobalOp | None = None
        self._total_shared_memory_bytes: ir.Value | None = None
        self._dynamic_shared_memory_values: list[ir.Value] = []
        self._deferred_dbg_declare_vars: set[str] = set()
        self._debug_forced_alloca: set[str] = set()
        self._poly_dbg_alloca: dict[str, ir.Value] = {}
        self._dbg_decl_slots: dict[str, tuple[ir.Value, ir.Type]] = {}

        self.nrt = MLIRNRTContext(context.data_model_manager)

        # Specializes the target context as seen inside the Lowerer
        # This adds:
        #  - environment: the python execution environment
        self.context = context.subtarget(environment=self.env, fndesc=self.fndesc)

    def _initialize_target_and_linker(self):
        """Default to no target-specific initialization or link inputs."""
        return ()

    def _create_linker(self, link_plan):
        return Linker(
            **self._linker_config,
            lto=link_plan.compile_new_inputs_as_ltoir,
            optimize_unused_variables=True,
        )

    def _create_resolved_linker(self):
        link_plan = resolve_link_plan(
            self.targetoptions,
            self._linked_external_link_items,
            self._linked_ltoirs,
        )
        linker = self._create_linker(link_plan)
        for link_item in self._linked_external_link_items:
            linker.add_file_guess_ext(
                link_item, compile_cu_as_ltoir=link_plan.compile_new_inputs_as_ltoir
            )
        for ltoir in self._linked_ltoirs:
            linker.add_ltoir(ltoir)
        self.metadata["link_plan"] = link_plan
        self.metadata["linked_external_link_items"] = tuple(self._linked_external_link_items)
        return linker

    def _record_ltoirs_from_linker(self, linker):
        self._linked_ltoirs.extend(linker._ltoirs.values())

    def _collect_poly_dbg_types(self):
        """Scan function body to collect polymorphic debug types."""
        poly_map = {}
        for block in self.blocks.values():
            for inst in block.body:
                if not isinstance(inst, numba_ir.Assign) or inst.target.name.startswith("$"):
                    continue
                base_name = self._canonical_dbg_var_name(inst.target.name)
                if base_name in poly_map:
                    continue
                names = inst.target.all_names
                if len(names) <= 1:
                    continue
                for name in names:
                    numba_type = self.get_numba_type(name)
                    if isinstance(numba_type, types.NoneType):
                        continue
                    poly_map.setdefault(base_name, set()).add(
                        mlir_debuginfo._strip_literal_type(numba_type)
                    )

        poly_types = {}
        for name, type_set in poly_map.items():
            if len(type_set) <= 1:
                continue
            if not all(self._is_poly_dbg_variant_type(t) for t in type_set):
                continue
            # UnionType is used here as a DI/tag container only;
            # the lowered value is stored in a shared canonical slot.
            poly_types[name] = numba_types.UnionType(type_set)
        return poly_types

    @staticmethod
    def _is_poly_dbg_variant_type(numba_type):
        numba_type = mlir_debuginfo._strip_literal_type(numba_type)
        if not isinstance(numba_type, (types.Boolean, types.Integer, types.Float)):
            return False
        return True

    def _collect_debug_variables(self):
        """Scan fndesc.args and fndesc.typemap to add debug variables to the DIBuilder."""
        typemap = self.fndesc.typemap
        func_line = getattr(self.func_ir.loc, "line", 0) or 0

        for arg_idx, arg_name in enumerate(self.fndesc.args):
            if arg_name in typemap:
                numba_type = typemap[arg_name]
                self._di_builder.add_local_variable(
                    arg_name,
                    func_line,
                    numba_type,
                    arg_index=arg_idx + 1,  # DWARF arg indices are 1-based
                )

        seen = set(self.fndesc.args)
        for var_name, numba_type in typemap.items():
            if var_name in seen or var_name.startswith("$") or "." in var_name:
                continue
            seen.add(var_name)
            var_loc = self._find_var_def_line(var_name)
            numba_type = self._poly_dbg_types.get(var_name, numba_type)
            self._di_builder.add_local_variable(var_name, var_loc, numba_type)

    def _return_loc(self):
        """Locate the first return statement, for diagnostics about the return type."""
        for block in self.blocks.values():
            terminator = block.terminator
            if isinstance(terminator, numba_ir.Return):
                return terminator.loc
        return self.func_ir.loc

    def _find_var_def_line(self, var_name):
        """Find the first assignment line for a variable."""
        for block in self.blocks.values():
            for inst in block.body:
                if isinstance(inst, numba_ir.Assign) and inst.target.name == var_name:
                    line = getattr(inst.loc, "line", 0)
                    if line:
                        return line
        return getattr(self.func_ir.loc, "line", 0) or 0

    def lower_to_mlir(self):
        token = numba_cuda_mlir_context.set_compilation_options(self.targetoptions)
        try:
            with numba_cuda_mlir_context.get_context(), self.mlir_loc:
                self._mlir_module = ir.Module.create()
                self.setup_func_op()
                self.lower_function_body()
                self.lower_capi_thunks()
                needs_nrt = self._function_needs_nrt()
                if needs_nrt:
                    self._emit_nrt_function_bodies()
                self._materialize_deferred_dbg_declare_attrs()
                assert self.metadata
                self.metadata["mlir_module"] = self.mlir_module
                self.metadata["_mlir_has_debug_info"] = self._di_subprogram is not None
                if self._mlir_gpu_module is not None:
                    self.metadata["linker"] = self._create_resolved_linker()
                self.metadata["needs_nrt"] = needs_nrt
                self.metadata["nrt_inline"] = needs_nrt
                if self._setup_callbacks or self._teardown_callbacks:
                    self.metadata["setup_callbacks"] = self._setup_callbacks
                    self.metadata["teardown_callbacks"] = self._teardown_callbacks
        finally:
            numba_cuda_mlir_context._compilation_options.reset(token)

    @property
    def mlir_module(self) -> ir.Module:
        assert self._mlir_module is not None
        return self._mlir_module

    @property
    def mlir_gpu_module(self) -> gpu.GPUModuleOp:
        assert self._mlir_gpu_module is not None
        return self._mlir_gpu_module

    @property
    def _is_kernel(self) -> bool:
        return isinstance(self.mlir_funcOp, gpu.GPUFuncOp)

    def _ensure_error_global(self):
        """Ensure the ``__numba_cuda_mlir_error_code`` global exists in the GPU module.

        Every compilation unit (kernel or device function) gets a real
        definition so that standalone PTX linking succeeds.  When device
        function MLIR is later linked into a kernel module, duplicate
        globals are skipped by the linker.

        This is called unconditionally during ``lower_function_body`` so
        the C++ launcher's ``check_kernel_error_code`` always finds the
        symbol (avoiding ``cuModuleGetGlobal`` NOT_FOUND errors under
        compute-sanitizer).
        """
        if not hasattr(self, "_error_global_created"):
            gpu_block = self.mlir_gpu_module.bodyRegion.blocks[0]
            already_exists = any(
                isinstance(op, llvm.GlobalOp) and op.sym_name.value == ERROR_CODE_GLOBAL_NAME
                for op in gpu_block
            )
            if not already_exists:
                with ir.InsertionPoint.at_block_begin(gpu_block):
                    linkage = ir.Attribute.parse("#llvm.linkage<common>")
                    llvm.GlobalOp(
                        T.i32(),
                        ERROR_CODE_GLOBAL_NAME,
                        linkage,
                        value=ir.IntegerAttr.get(T.i32(), 0),
                        addr_space=0,
                    )
            self._error_global_created = True

    def _get_or_create_error_global(self) -> ir.Value:
        """Get/create the error code global. Returns LLVM pointer to error code."""
        self._ensure_error_global()
        return llvm.mlir_addressof(llvm.PointerType.get(), ERROR_CODE_GLOBAL_NAME)

    def checked_range_step_context(self, step):
        """Validate the range step and return the continuation insertion context."""
        from numba_cuda_mlir.mlir.dialect_exts.scf import if_ctx_manager

        with if_ctx_manager(arith.cmpi(arith.CmpIPredicate.eq, step, arith.constant(step.type, 0))):
            self.set_error_code(KERNEL_ERROR_CODES[ZeroDivisionError])
            scf.yield_([])
        return nullcontext()

    def scalar_conversion_context(self):
        """Continue consuming a cast after target-specific checks split a block."""
        return nullcontext()

    def checked_division_context(self, operation, typ, left, right):
        """Device division retains its existing unchecked arithmetic policy."""
        return nullcontext()

    def lower_float_remainder(self, x: ir.Value, y: ir.Value) -> ir.Value:
        """Emit the device's exact floating-point remainder."""
        from numba_cuda_mlir.lowering.math import _call_libdevice_binary

        return convert(
            _call_libdevice_binary(self, x, y, "__nv_fmod", "__nv_fmodf"),
            x.type,
        )

    def set_error_code(self, error_code: int | ir.Value):
        """Atomically set the error code global (first error wins).

        Emits a compare-and-swap on __numba_cuda_mlir_error_code. Works in both
        kernels and device functions.
        """
        error_ptr = self._get_or_create_error_global()
        from numba_cuda_mlir.lowering_utilities import convert

        if isinstance(error_code, ir.Value):
            error_code = convert(error_code, T.i32())
        else:
            error_code = llvm.ConstantOp(T.i32(), ir.IntegerAttr.get(T.i32(), error_code)).result
        zero = llvm.ConstantOp(T.i32(), ir.IntegerAttr.get(T.i32(), 0)).result
        llvm.cmpxchg(
            error_ptr,
            zero,
            error_code,
            llvm.AtomicOrdering.monotonic,
            llvm.AtomicOrdering.monotonic,
        )

    def lower_capi_thunks(self):
        trace()
        if not self._capi_sym_name:
            return

        with ir.InsertionPoint(self.mlir_gpu_module.regions[0].blocks[-1]) as ip:
            clone = self.mlir_funcOp.clone()
            clone.attributes["sym_name"] = clone.attributes["numba_cuda_mlir.capi_name"]
            from numba_cuda_mlir.lowering_utilities.type_conversions import (
                to_numba_type,
            )

            capi_type = to_numba_type(clone.function_type)
            from textwrap import dedent

            names = self.func_ir.arg_names
            capi_args = ",\n    ".join(
                [f"{argtype} {name}" for argtype, name in zip(capi_type.args, names)]
            )
            self.metadata["capi"] = dedent(
                f"""
extern "C" __global__ void
{self._capi_sym_name}(
    {capi_args}
)
""".replace("none*", "void*")
            )

    def _function_needs_nrt(self):
        """Check whether any variable in the function uses an NRT-managed type."""
        return any(self.nrt.type_has_nrt_meminfo(typ) for typ in self.fndesc.typemap.values())

    def _emit_nrt_function_bodies(self):
        """Emit NRT device function bodies directly into the GPU module.

        This replaces the nrt.cu NVRTC compilation + link step.  All NRT
        functions (incref, decref, allocate, free, etc.) are defined as
        MLIR LLVM dialect ops so they appear in the PTX output and can
        be resolved by the linker when shim.cu references them.

        Stats instrumentation is always emitted; the runtime check via
        TheMSys (NULL when stats are disabled) gates actual collection.
        """
        emit_nrt_functions(
            self.mlir_gpu_module,
            stats_enabled=True,
        )

    def setup_func_op(self):
        # Setup MLIR funcOp
        logging.info(f"Setting up funcOp for {self.fndesc.qualname}")
        assert self.mlir_module is not None
        with ir.InsertionPoint(self.mlir_module.body) as ip:
            # Derive target attributes from user-provided targetoptions, with sensible defaults
            chip = 'chip = "' + self.targetoptions["chip"] + '"'
            opt_level = int(self.targetoptions.get("opt_level", 2))
            flags = []
            if self.targetoptions.get("fastmath", False):
                flags.extend(["fast"])
            features = self.targetoptions.get("features", "")
            if not features or "+ptx" not in features:
                ptx_ver = get_max_ptx_version()
                if ptx_ver is not None:
                    ptx_feat = f"+ptx{ptx_ver}"
                    features = f"{features},{ptx_feat}" if features else ptx_feat
            features = ', features = "' + features + '"' if features else ""
            flags_clause = f", flags = {{{', '.join(flags)}}}" if flags else ""
            target_attr = (
                "#nvvm.target<" + chip + flags_clause + ", O = " + str(opt_level) + features + ">"
            )
            targets = ir.ArrayAttr.get([ir.Attribute.parse(target_attr)])
            self._mlir_gpu_module = gpu.GPUModuleOp(targets=targets, sym_name=get_gpu_module_name())
            self._mlir_gpu_module.attributes["numba_cuda_mlir.link_target"] = ir.UnitAttr.get()

        with ir.InsertionPoint(self.mlir_gpu_module.bodyRegion.blocks.append()):
            # arguments with default values are represented as Omitted type in Numba,
            # these arguments are ignored when construct the MLIR function signatures
            # ommited arguments will be initialized at the beginning of the MLIR function.
            #
            # Note: this approach is different from clang and other compilers, which
            # embedded default values at function callsite instead of initializing them
            # at the beginning of the callee function. The reason is simply because this
            # lowering class does not have a global view of the invoked user-defined function
            # due to the nature of jit compilation.
            non_omitted_argtypes = [
                argty for argty in self.fndesc.argtypes if not _is_omitted_arg(argty)
            ]
            # Flatten tuple types for MLIR function signature
            flat_argtypes = []
            for argty in non_omitted_argtypes:
                flat_argtypes.extend(self._flatten_type(argty))
            argtypes = [self.get_argument_type(argtype) for argtype in flat_argtypes]
            flat_restypes = self._flatten_type(self.fndesc.restype)
            restypes = [self.get_return_type(rt) for rt in flat_restypes]
            # Opaque types (DType, Function, Module, ...) lower to MLIR NoneType
            # and have no runtime representation, so the function returns void.
            restypes = [rt for rt in restypes if not isinstance(rt, ir.NoneType)]
            if not restypes:
                mlir_funcOp_type = ir.FunctionType.get(argtypes, [])
            else:
                mlir_funcOp_type = ir.FunctionType.get(argtypes, restypes)

            # A function is a kernel when device=True is not set AND it returns
            # void.  Non-void functions are always device functions (kernels
            # cannot return values).
            if (
                not self.targetoptions.get("device", False)
                and restypes
                # compile()/compile_ptx() raise their own TypeError
                and self.targetoptions.get("_compile_output") is None
            ):
                raise errors.TypingError(
                    "CUDA kernel must have void return type but got %s." % (self.fndesc.restype,),
                    loc=self._return_loc(),
                )
            kernel = not self.targetoptions.get("device", False) and not restypes

            abi_info = self.targetoptions.get("abi_info") or {}
            if abi_name := abi_info.get("abi_name"):
                sym_name = abi_name
            else:
                sym_name = generate_mangled_name(
                    self.fndesc.qualname,
                    [argtype for argtype in self.fndesc.argtypes if not _is_omitted_arg(argtype)],
                )

            if kernel:
                self.mlir_funcOp = gpu.GPUFuncOp(
                    function_type=mlir_funcOp_type,
                    sym_name=sym_name,
                    loc=self.mlir_loc,
                )
                self.mlir_funcOp.kernel = True

                # Set launch bounds if specified
                launch_bounds = self.targetoptions.get("launch_bounds")
                if launch_bounds is not None:
                    if isinstance(launch_bounds, int):
                        max_threads = launch_bounds
                        min_blocks = None
                        max_cluster_rank = None
                    else:
                        max_threads = launch_bounds[0]
                        min_blocks = launch_bounds[1] if len(launch_bounds) > 1 else None
                        max_cluster_rank = launch_bounds[2] if len(launch_bounds) > 2 else None

                    # nvvm.maxntid specifies maximum threads per block (x, y, z)
                    self.mlir_funcOp.attributes["nvvm.maxntid"] = ir.DenseI32ArrayAttr.get(
                        [max_threads, 1, 1]
                    )

                    # nvvm.minctasm specifies minimum CTAs per SM (optional)
                    if min_blocks is not None:
                        self.mlir_funcOp.attributes["nvvm.minctasm"] = ir.IntegerAttr.get(
                            T.i32(), min_blocks
                        )

                    if max_cluster_rank is not None:
                        self.mlir_funcOp.attributes["nvvm.cluster_max_blocks"] = ir.IntegerAttr.get(
                            T.i32(), max_cluster_rank
                        )

                self.mlir_funcOp.add_entry_block()
            else:
                self.mlir_funcOp = func.FuncOp(
                    name=sym_name,
                    type=mlir_funcOp_type,
                    loc=self.mlir_loc,
                )
                self.mlir_funcOp.add_entry_block()

            if kernel:
                self.mlir_funcOp.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()

            inline_strategy = self.targetoptions.get("inline", "always")
            if not kernel:
                if inline_strategy == "always":
                    self.mlir_funcOp.attributes["always_inline"] = ir.UnitAttr.get()
                elif inline_strategy == "never":
                    self.mlir_funcOp.attributes["no_inline"] = ir.UnitAttr.get()

            # TODO: this does not work how I expect. can't set byval or align on non-llvm-ptrs.
            arg_attrs = [dict() for i in range(len(mlir_funcOp_type.inputs))]
            for i, arg in enumerate(self.fndesc.argtypes):
                if attrs := getattr(arg, "__numba_cuda_mlir_attributes__", None):
                    for key, value in attrs.items():
                        match value:
                            case bool():
                                if value:
                                    arg_attrs[i][key] = ir.UnitAttr.get()
                            case int():
                                arg_attrs[i][key] = ir.IntegerAttr.get(T.i64(), value)
                            case types.Type():
                                arg_attrs[i][key] = ir.TypeAttr.get(to_mlir_type(value))
                            case _:
                                raise NotImplementedError(f"Not implemented for type {type(value)}")
            self.mlir_funcOp.attributes["numba_cuda_mlir.orig_arg_types"] = ir.ArrayAttr.get(
                [ir.TypeAttr.get(i) for i in self.mlir_funcOp.function_type.value.inputs]
            )
            self.mlir_funcOp.attributes["numba_cuda_mlir.arg_attrs"] = ir.ArrayAttr.get(
                [ir.DictAttr.get(arg_attr) for arg_attr in arg_attrs]
            )
            if self._capi_sym_name:
                self.mlir_funcOp.attributes["numba_cuda_mlir.capi_name"] = ir.StringAttr.get(
                    self._capi_sym_name
                )

    def alloca(self, ty: ir.Type, count: int = 1) -> ir.Value:
        with self.alloca_insertion_point():
            count_value = i64_of(count)
            return ir.Value(llvm.alloca(llvm.PointerType.get(), count_value, ty))

    def alloca_insertion_point(self):
        assert self.mlir_funcOp is not None
        try:
            ip = ir.InsertionPoint.at_block_terminator(self.mlir_funcOp.entry_block)
        except ValueError as e:
            # block does not have a termiator yet... I don't see a better way to put an operation
            # at the end of the block if it has no terminator, or before the terminator if it has one.
            # :(
            ip = ir.InsertionPoint(self.mlir_funcOp.entry_block)
        return ip

    def func_op_insertion_point(self):
        return ir.InsertionPoint(self.mlir_module.body)

    def lower_function_body(self):
        """
        Lower the function body into MLIR.
        """
        trace()
        assert self.mlir_funcOp is not None

        if self._mlir_gpu_module is not None:
            self._ensure_error_global()

        # Create a one-on-one mapping from numba block to mlir block
        for offset in self.blocks:
            if offset == self.firstblk:
                self.blkmap[offset] = self.mlir_funcOp.entry_block
            else:
                self.blkmap[offset] = self.mlir_funcOp.body.blocks.append()

        # analysis to collect the number of times a variable gets assigned
        # variable gets assigned more than once will be spilled on stack
        # this is to deal with the issue that numba IR is not in SSA form
        local_var_assign_count = {}
        self.collect_var_assign_count(self.func_ir.blocks.values(), local_var_assign_count)

        for var_name, count in local_var_assign_count.items():
            assert var_name not in self.var_assign_count, f"{var_name} already in var_assign_count"
            self.var_assign_count[var_name] = count

        with ir.InsertionPoint(self.blkmap[self.firstblk]):
            self.allocate_stack_space_for_vars_with_multiple_assigns(local_var_assign_count)

        self.cfg = analysis.compute_cfg_from_blocks(self.blocks)
        self.usedefs = analysis.compute_use_defs(self.blocks)
        self.live_map = analysis.compute_live_map(
            self.cfg, self.blocks, self.usedefs.usemap, self.usedefs.defmap
        )
        self.dead_map = analysis.compute_dead_maps(
            self.cfg, self.blocks, self.live_map, self.usedefs.defmap
        )

        # Lower all blocks
        for offset, block in sorted(self.blocks.items()):
            self.current_offset = offset
            self.lower_block(offset, block)

    def collect_var_assign_count(self, blocks, var_assign_count):
        trace()
        for block in blocks:
            for inst in block.body:

                def collect_var_assign_count_from_inst(inst):
                    if isinstance(inst, numba_ir.Assign):
                        var = inst.target
                        if var.name in var_assign_count:
                            var_assign_count[var.name] += 1
                        else:
                            var_assign_count[var.name] = 1
                    elif isinstance(inst, numba_ir.SetAttr):
                        # SetAttr on structs counts as a reassignment of the target variable
                        var = inst.target
                        if var.name in var_assign_count:
                            var_assign_count[var.name] += 1
                        else:
                            var_assign_count[var.name] = 1
                    else:
                        pass

                collect_var_assign_count_from_inst(inst)

    def _allocate_stack_slot_for_type(self, var_type):
        if isinstance(var_type, types.BaseTuple):
            return tuple(
                self._allocate_stack_slot_for_type(elem_type)
                for elem_type in self._tuple_element_types(var_type)
            )

        mlir_type = self.get_storage_type(var_type)
        if not _is_valid_memref_element_type(mlir_type):
            return self.alloca(mlir_type, count=1)

        memref_type = ir.MemRefType.get(shape=[1], element_type=mlir_type)
        return memref.alloca(memref=memref_type, dynamic_sizes=[], symbol_operands=[])

    def allocate_stack_space_for_vars_with_multiple_assigns(self, var_assign_count):
        trace()
        for var_name, count in var_assign_count.items():
            if count > 1:
                var_type = self.get_numba_type(var_name)
                if isinstance(var_type, types.NoneType):
                    continue
                if isinstance(var_type, types.UniTuple):
                    elem_mlir_type = self.get_storage_type(var_type.dtype)
                    memref_type = ir.MemRefType.get(
                        shape=[var_type.count], element_type=elem_mlir_type
                    )
                    self.varmap[var_name] = memref.alloca(
                        memref=memref_type, dynamic_sizes=[], symbol_operands=[]
                    )
                    continue
                if isinstance(var_type, types.BaseTuple):
                    self.varmap[var_name] = self._allocate_stack_slot_for_type(var_type)
                    continue
                mlir_type = self.get_storage_type(var_type)

                if not _is_valid_memref_element_type(mlir_type):
                    self.varmap[var_name] = self.alloca(mlir_type, count=1)
                    trace(
                        f"Allocated LLVM stack space for {type(var_type).__name__} "
                        f"variable {var_name} (mlir type {mlir_type})"
                    )
                else:
                    memref_type = ir.MemRefType.get(shape=[1], element_type=mlir_type)
                    self.varmap[var_name] = memref.alloca(
                        memref=memref_type, dynamic_sizes=[], symbol_operands=[]
                    )
                    self._tag_alloca_for_deferred_dbg_declare(var_name, self.varmap[var_name])
        if self._debug_full and self._di_builder is not None and self._di_builder.valid:
            self._allocate_poly_dbg_slots()

    def _poly_dbg_data_bits(self, union_type):
        variant_sizes = [mlir_debuginfo._type_size_bits(t) for t in union_type.types]
        if not variant_sizes or any(size is None for size in variant_sizes):
            return None
        return max(variant_sizes)

    def _poly_dbg_storage_type(self, union_type):
        data_bits = self._poly_dbg_data_bits(union_type)
        if data_bits is None:
            return None
        data_type = ir.IntegerType.get_signless(data_bits)
        # Element 0 holds the i8 discriminator; element 1 holds the active payload.
        return ir.Type.parse(f"!llvm.array<2 x {data_type}>")

    def _allocate_poly_dbg_slots(self):
        """Allocate canonical storage for polymorphic variables."""
        for base_name, union_type in self._poly_dbg_types.items():
            var_attr = self._di_builder.di_local_vars.get(base_name)
            storage_type = self._poly_dbg_storage_type(union_type)
            if var_attr is None or storage_type is None:
                continue
            alloca_ptr = self.alloca(storage_type, count=1)
            self._poly_dbg_alloca[base_name] = alloca_ptr
            llvm.intr_dbg_declare(
                alloca_ptr,
                var_attr,
                location_expr=self._di_builder.di_expression,
            )

    @staticmethod
    def _canonical_dbg_var_name(var_name: str) -> str:
        """Normalize Numba SSA names (foo.1 -> foo) for debug metadata lookup."""
        return var_name.split(".")[0] if "." in var_name else var_name

    def _get_numba_type_for_dbg_var(self, var_name: str):
        """Resolve typemap entries for SSA-renamed variable names."""
        base_name = self._canonical_dbg_var_name(var_name)
        return self.fndesc.typemap.get(var_name) or self.fndesc.typemap.get(base_name)

    def _tag_alloca_for_deferred_dbg_declare(self, var_name, alloca_op):
        """Attach debug metadata to allocas for deferred dbg.declare emission.

        Tag the memref.alloca with a NameLoc: ``dbg_var:<name>``. A deferred pass in
        ``mlir_optimization.py`` consumes this tag after base_pipeline.
        """
        if (
            not self._debug_full
            or self._di_builder is None
            or not self._di_builder.valid
            or var_name.startswith("$")
        ):
            return

        base_name = self._canonical_dbg_var_name(var_name)
        numba_type = self._get_numba_type_for_dbg_var(var_name)
        if not isinstance(numba_type, types.Complex):
            return

        var_attr = self._di_builder.di_local_vars.get(base_name)
        if var_attr is None:
            return

        # Remember this variable so lower_to_mlir() can serialize module-local attrs.
        self._deferred_dbg_declare_vars.add(base_name)
        name_loc = ir.Location.name(f"dbg_var:{base_name}")
        op = alloca_op if isinstance(alloca_op, ir.Operation) else alloca_op.owner
        op.location = ir.Location.fused([op.location, name_loc])

    def _materialize_deferred_dbg_declare_attrs(self):
        """Persist deferred DI attrs into the serialized MLIR module.

        optimize() reparses ``mlir_module_str`` and runs deferred dbg.declare
        emission in that parsed module, so these attrs are intentionally retained
        for the lowering->optimize handoff and consumed/stripped in
        ``mlir_optimization._emit_deferred_dbg_declares`` after emission.
        """
        if (
            not self._deferred_dbg_declare_vars
            or not self._debug_full
            or self._di_builder is None
            or not self._di_builder.valid
        ):
            return

        attrs = self.mlir_module.operation.attributes
        attrs["metadata.dbg_declare_expr"] = self._di_builder.di_expression
        for base_name in sorted(self._deferred_dbg_declare_vars):
            var_attr = self._di_builder.di_local_vars.get(base_name)
            if var_attr is None:
                continue
            attrs[f"metadata.dbg_declare_var_{base_name}"] = var_attr

    def lower_block(self, offset, block):
        """
        Lower the given numba block into MLIR.
        """
        trace("offset=%s, block=%s", offset, block)
        with ir.InsertionPoint(self.blkmap[offset]):
            for inst in block.body:
                self.loc = self.get_loc(inst.loc)
                if self._di_subprogram is not None:
                    # Propagate location info into MLIR per instruction.
                    inst_loc = ir.Location.file(
                        filename=self.loc.filename,
                        line=self.loc.line,
                        col=self.loc.col,
                    )
                    with inst_loc:
                        self.lower_inst(inst)
                else:
                    self.lower_inst(inst)

    def lower_inst(self, inst):
        trace(inst)
        if isinstance(inst, numba_ir.Assign):
            self.lower_assign(inst)
        elif isinstance(inst, (numba_ir.SetItem, numba_ir.StaticSetItem)):
            self.lower_setitem(inst)
        elif isinstance(inst, numba_ir.SetAttr):
            self.lower_setattr(inst)
        elif isinstance(inst, numba_ir.Branch):
            self.lower_branch(inst)
        elif isinstance(inst, numba_ir.Jump):
            self.lower_jump(inst)
        elif isinstance(inst, numba_ir.Del):
            self.lower_del(inst)
        elif isinstance(inst, numba_ir.Return):
            self.lower_return(inst)
        elif isinstance(inst, numba_ir.StaticRaise):
            self.lower_static_raise(inst)
        elif isinstance(inst, numba_ir.Print):
            self.lower_print(inst.args)
        else:
            raise NotImplementedError(f"NotImplemented lowering {inst} of type {type(inst)}.")

    def lower_print(self, args):
        trace()

        arg_types = tuple(self.get_numba_type(arg) for arg in args)
        signature = types.none(
            numba_types.StarArgTuple(arg_types), types.StringLiteral(" "), types.StringLiteral("\n")
        )
        builder = self.get_registered_builder(print, signature)
        if builder is None:
            raise InternalCompilerError("Print lowering is not implemented!")
        if self._is_signature_builder(builder):
            builder(self, signature, (tuple(self.load_vars(args)), " ", "\n"))
        else:
            self._warn_legacy_lowering(builder)
            builder(self, None, args, ())

    def lower_static_raise(self, static_raise_inst):
        trace(static_raise_inst)

        exc_class = static_raise_inst.exc_class
        error_code = KERNEL_ERROR_CODES.get(exc_class, ErrorCode.RUNTIME)
        self.set_error_code(error_code)

        # Return here rather than branch to a Return block: that block can hold
        # user code that must not run after the raise, and values it uses need
        # not dominate the raise site.
        return_ctor = gpu.ReturnOp if isinstance(self.mlir_funcOp, gpu.GPUFuncOp) else func.ReturnOp
        result_types = self.mlir_funcOp.function_type.value.results
        return_ctor([self._zero_value_for_type(result_type) for result_type in result_types])

    def lower_assign(self, assign_inst):
        """
        target = value
        """
        target = assign_inst.target
        value = assign_inst.value
        trace("target: %s, value: %s", target, value)
        if isinstance(value, numba_ir.Arg):
            self.lower_arg_assign(target, value)
        elif isinstance(value, numba_ir.Const):
            self.lower_const_assign(target, value)
        elif isinstance(value, numba_ir.Global):
            self.lower_global_assign(target, value)
        elif isinstance(value, numba_ir.Var):
            self.lower_var_assign(target, value)
        elif isinstance(value, numba_ir.Expr):
            self.lower_expr_assign(target, value)
        elif isinstance(value, numba_ir.FreeVar):
            self.lower_free_var_assign(target, value)
        else:
            raise NotImplementedError(
                f"NotImplemented lowering assign value {value} of type {type(value)}"
            )

    def _store_complex_constant(self, target, value):
        self.store_var(
            target, self.lower_literal_if_needed(complex(value), self.get_numba_type(target))
        )

    def lower_free_var_assign(self, target, free_var):
        trace("target: %s, free_var: %s", target, free_var)
        if free_var.value is None:
            target_type = self.get_numba_type(target.name)
            if isinstance(target_type, types.Optional):
                none_val = self._cast_to_optional(types.NoneType("none"), target_type, None)
                self.store_var(target, none_val)
            else:
                self.store_var(target, self.get_mlir_type(target_type))
        elif isinstance(free_var.value, (complex, np.complexfloating)):
            self._store_complex_constant(target, free_var.value)
        elif hasattr(free_var.value, "__cuda_array_interface__"):
            self.lower_captured_array_to_memref(target, free_var.value)
        else:
            target_type = self.get_numba_type(target.name)
            if isinstance(target_type, types.DTypeSpec):
                self.store_var(target, self._materialize_type_token(target_type))
            else:
                self.store_var(target, free_var.value)

    def _build_memref_descriptor(self, ptr, shape, strides):
        struct_type = memref_descriptor_type(len(shape))
        i64c = lambda v: arith.constant(T.i64(), v)
        ins = lambda d, v, *p: llvm.insertvalue(
            container=d, value=v, position=ir.DenseI64ArrayAttr.get(list(p))
        )

        desc = llvm.UndefOp(struct_type).result
        desc = ins(desc, ptr, 0)
        desc = ins(desc, ptr, 1)
        desc = ins(desc, i64c(0), 2)
        for i, s in enumerate(shape):
            desc = ins(desc, i64c(s), 3, i)
        for i, s in enumerate(strides):
            desc = ins(desc, i64c(s), 4, i)

        return desc

    def lower_captured_array_to_memref(self, target, pyval):
        """Build an MLIR memref value from __cuda_array_interface__ metadata.

        Bakes the captured device array's pointer, shape, and strides as constants
        into a memref descriptor struct, then casts to the target memref type.
        Registers ``pyval`` on the active code library to keep the underlying
        GPU memory alive while the compiled kernel exists.
        """
        self.context.active_code_library.referenced_objects[id(pyval)] = pyval
        array = pyval.__cuda_array_interface__
        memref_type = self.get_mlir_type(self.get_numba_type(target.name))
        shape = array["shape"]
        from numba_cuda_mlir.array_storage import ArrayStorageLayout

        layout = ArrayStorageLayout(self.get_numba_type(target.name))
        itemsize = layout.itemsize

        byte_strides = array.get("strides")
        if byte_strides:
            if any(s % layout.unit_bytes for s in byte_strides):
                raise TypeError("Captured array strides cannot be represented by its storage type")
            strides = [s // layout.unit_bytes for s in byte_strides]
        else:
            strides, s = [], itemsize // layout.unit_bytes
            for d in reversed(shape):
                strides.insert(0, s)
                s *= d

        ptr = llvm.inttoptr(llvm.PointerType.get(), arith.constant(T.i64(), array["data"][0]))
        desc = self._build_memref_descriptor(ptr, shape, strides)

        self.store_var(target, builtin.unrealized_conversion_cast([memref_type], [desc]))

    def lower_arg_assign(self, target, arg):
        trace()
        # the arg is a default argument, which is of Omitted numba type
        # create a MLIR constantOp to store the default value.
        # The Numba type info can be retrieved from the typemap
        #
        # For example, if we have a Numba IR instruction:
        #       x = arg(0, name=x)
        # and arg is a default argument, then there is no argument found
        # in the MLIR function argument list. However, the typemap contains
        #       {'arg.x': omitted(default=1.0), 'x': float64}
        # which can be used to construct a MLIR constant operation.
        if _is_omitted_arg(self.get_numba_type("arg." + target.name)):
            arg_type = self.get_numba_type("arg." + target.name)
            target_type = self.get_numba_type(target.name)
            if isinstance(arg_type, types.NoneType):
                self.store_var(target, self.get_mlir_type(target_type))
            elif isinstance(target_type, types.NumberClass):
                # This is the case for passing in argument representing numpy data types
                # For example np.int32
                # The default value constructed is 0 of MLIR type int32
                dtype = target_type.dtype
                dtype_default_const = arith.constant(
                    result=self.get_mlir_type(dtype),
                    value=0.0 if isinstance(dtype, types.Float) else 0,
                )
                self.store_var(target, dtype_default_const)
            else:
                self.store_var(target, arg_type.value)
        # the arg is not a default argument, which is an MLIR function argument
        else:
            arg_type = self.fndesc.argtypes[arg.index]

            if isinstance(arg_type, (types.IntegerLiteral, types.BooleanLiteral)):
                # Specialization fixes this value even though the argument keeps
                # its ABI slot. Materialize it so ordinary arithmetic and loop
                # bounds retain the constant information from typing.
                self.lower_const_assign(target, numba_ir.Const(arg_type.literal_value, arg.loc))
            elif isinstance(arg_type, types.NoneType):
                # NoneType args are excluded from the MLIR function signature;
                # store the MLIR NoneType as a placeholder
                self.store_var(target, ir.NoneType.get())
            elif isinstance(arg_type, types.BaseTuple):
                flat_start_idx = self._get_flat_arg_start_index(arg.index)
                # Reassemble tuple from flattened block arguments
                arg_value = self._reassemble_tuple_from_block_args(arg_type, flat_start_idx)
                value = self.from_argument(arg_type, arg_value)
                target_type = self.get_numba_type(target.name)
                self.incref(target_type, value)
                self.store_var(target, value)
            else:
                flat_start_idx = self._get_flat_arg_start_index(arg.index)
                # Single argument - get the block argument at the flat index
                block_arg = self.mlir_funcOp.entry_block.arguments[flat_start_idx]
                target_type = self.get_numba_type(target.name)
                value = self.from_argument(target_type, block_arg)
                self.incref(target_type, value)
                self.store_var(target, value)

    def lower_const_assign(self, target, const):
        trace()
        target_type = self.get_numba_type(target.name)
        if const.value is None:
            if isinstance(target_type, types.Optional):
                none_val = self._cast_to_optional(types.NoneType("none"), target_type, None)
                self.store_var(target, none_val)
            else:
                # for NoneType const, there is no 1-on-1 mapping between
                # numba instruction and MLIR op. Therefore, we register the
                # MLIR type in the varmap to unblock lowering of other
                # numba instruction (i.e, assign this NoneType variable to other variables)
                self.store_var(target, self.get_mlir_type(target_type))
        elif isinstance(const.value, (bool, int, float, np.number, np.bool_)):
            value = const.value
            mlir_type = self.get_mlir_type(target_type)

            # Check if the MLIR type supports constants (arith.constant)
            # Only integer and float types can have constants - not pointers, memrefs, etc.
            if not isinstance(
                mlir_type,
                (ir.IntegerType, ir.IndexType, ir.FloatType, ir.F16Type, ir.BF16Type),
            ):
                raise TypeError(
                    f"Cannot create constant of type {mlir_type} for target {target.name} "
                    f"(Numba type: {target_type}). Constants are only supported for "
                    f"integer and float types."
                )

            # Convert numpy scalars to Python primitives for MLIR
            if isinstance(value, np.integer):
                value = int(value)
            elif isinstance(value, np.floating):
                value = float(value)
            elif isinstance(value, np.bool_):
                value = bool(value)

            # For large unsigned integers, convert to signed representation for MLIR
            # MLIR integers are signless, but IntegerAttr expects values in signed range
            if isinstance(value, int) and isinstance(target_type, types.Integer):
                if not target_type.signed and value >= (1 << (target_type.bitwidth - 1)):
                    # Convert unsigned to signed two's complement representation
                    value = value - (1 << target_type.bitwidth)

            self.store_var(
                target,
                arith.constant(mlir_type, value),
            )
        elif isinstance(const.value, complex):
            self._store_complex_constant(target, const.value)
        elif isinstance(const.value, tuple):
            if isinstance(target_type, types.BaseTuple):
                elem_types = (
                    [target_type.dtype] * target_type.count
                    if isinstance(target_type, types.UniTuple)
                    else list(target_type.types)
                )
                values = tuple(
                    arith.constant(result=self.get_mlir_type(et), value=v)
                    for v, et in zip(const.value, elem_types)
                )
                self.store_var(target, values)
            else:
                memref_allocaOp = memref.alloca(
                    memref=self.get_mlir_type(target_type),
                    dynamic_sizes=[],
                    symbol_operands=[],
                )
                for i in range(len(const.value)):
                    memref_index = arith.constant(result=ir.IndexType.get(), value=i)
                    value = arith.constant(
                        result=self.get_mlir_type(target_type.dtype), value=const.value[i]
                    )
                    memref.store(
                        value=value,
                        memref=memref_allocaOp,
                        indices=[memref_index],
                    )
                self.store_var(target, memref_allocaOp)
        elif isinstance(const.value, (str, bytes)):
            self.store_var(target, const.value)
        else:
            raise NotImplementedError(f"NotImplemented lowering const assignment {const}")

    def lower_global_assign(self, target, glob):
        trace()
        target_type = self.get_numba_type(target.name)
        if glob.value is None:
            if isinstance(target_type, types.Optional):
                none_val = self._cast_to_optional(types.NoneType("none"), target_type, None)
                self.store_var(target, none_val)
            else:
                self.store_var(target, self.get_mlir_type(target_type))
            return
        if isinstance(glob.value, (complex, np.complexfloating)):
            self._store_complex_constant(target, glob.value)
        elif isinstance(glob.value, (bool, int, float, np.number, np.bool_)):
            mlir_type = self.get_mlir_type(target_type)
            if isinstance(target_type, types.Integer):
                self.lower_const_assign(target, numba_ir.Const(glob.value, glob.loc))
                return
            # Check if the MLIR type supports constants
            if not isinstance(
                mlir_type,
                (ir.IntegerType, ir.IndexType, ir.FloatType, ir.F16Type, ir.BF16Type),
            ):
                raise TypeError(
                    f"Cannot create constant of type {mlir_type} for global {target.name} "
                    f"(Numba type: {target_type}, value: {glob.value}). "
                    f"Constants are only supported for integer and float types."
                )
            # Convert numpy scalars to Python primitives for MLIR
            value = glob.value
            if isinstance(value, np.integer):
                value = int(value)
            elif isinstance(value, np.floating):
                value = float(value)
            elif isinstance(value, np.bool_):
                value = bool(value)
            self.store_var(
                target,
                arith.constant(mlir_type, value),
            )
        elif hasattr(glob.value, "__cuda_array_interface__"):
            self.lower_captured_array_to_memref(target, glob.value)
        elif isinstance(target_type, types.DTypeSpec):
            self.store_var(target, self._materialize_type_token(target_type))
        else:
            self.store_var(target, glob.value)

    def lower_var_assign(self, target, var):
        trace()
        assert self.var_lowered(var), f"Var {var.name} not found in varmap."
        var_value = self.load_var(var)

        match var_value:
            case (
                RangeObject()
                | ArrayIterObject()
                | UniTupleIterObject()
                | NdIterIterObject()
                | IterResult()
            ):
                self.store_var(target, var_value)
            case tuple():
                target_type = self.get_numba_type(target.name)
                self.incref_tuple_elements(target_type, var_value)
                self.store_var(target, var_value)
            case ir.NoneType():
                self.store_var(target, var_value)
            case str() | bytes():
                self.store_var(target, var_value)
            case _ if isinstance(self.get_numba_type(target.name), types.DTypeSpec):
                target_type = self.get_numba_type(target.name)
                self.store_var(target, self._materialize_type_token(target_type))
            case None:
                target_type = self.get_numba_type(target.name)
                self.store_var(target, self.get_mlir_type(target_type))
            case _:
                source_type = self.get_numba_type(var.name)
                target_type = self.get_numba_type(target.name)
                if source_type == target_type:
                    if isinstance(var_value, ir.Value):
                        value_op = self.mlir_convert(var_value, self.get_mlir_type(target_type))
                        self.incref(target_type, value_op)
                        self.store_var(target, value_op)
                    else:
                        self.store_var(target, var_value)
                else:
                    value_op = self.lower_cast(source_type, target_type, var_value)
                    with self.scalar_conversion_context():
                        self.incref(target_type, value_op)
                        self.store_var(target, value_op)

    def lower_array_literal(self, value: np.ndarray, numba_type) -> ir.Value:
        global constant_array_id

        array = np.ascontiguousarray(value)
        dtype_numba = to_numba_type(array.dtype)
        from numba_cuda_mlir.array_storage import ArrayStorageLayout

        array_numba_type = numba_type or types.Array(dtype_numba, array.ndim, "C", readonly=True)
        layout = ArrayStorageLayout(array_numba_type)
        dtype = layout.element_type
        name = self._constant_array_globals.get(id(value))
        if name is None:
            name = f"constant_array_{constant_array_id}"
            constant_array_id += 1
            self._constant_array_globals[id(value)] = name
            array_type = ir.Type.parse(f"!llvm.array<{array.nbytes} x i8>")
            data = "".join(f"\\{byte:02X}" for byte in array.tobytes())
            with ir.InsertionPoint.at_block_begin(self.mlir_gpu_module.bodyRegion.blocks[0]):
                llvm.GlobalOp(
                    array_type,
                    name,
                    ir.Attribute.parse("#llvm.linkage<internal>"),
                    addr_space=4,
                    constant=True,
                    alignment=array.dtype.alignment,
                    value=ir.Attribute.parse(f'"{data}"'),
                )
        ptr = llvm.mlir_addressof(llvm.PointerType.get(4), name)
        ptr = llvm.addrspacecast(llvm.PointerType.get(), ptr)
        strides = [stride // layout.unit_bytes for stride in array.strides]
        desc = self._build_memref_descriptor(ptr, array.shape, strides)
        if numba_type is not None:
            dynamic_size = ir.ShapedType.get_dynamic_size()
            mr_type = (
                T.memref(*([dynamic_size] * array.ndim), element_type=dtype)
                if not layout.byte_addressed
                else layout.memref_type()
            )
        else:
            mr_type = T.memref(*array.shape, element_type=dtype)
        return builtin.unrealized_conversion_cast([mr_type], [desc])

    def lower_literal_if_needed(self, value: ir.Value | np.ndarray, numba_type=None) -> ir.Value:
        match value:
            case types.Type() if isinstance(numba_type, types.DTypeSpec):
                return self._materialize_type_token(numba_type)
            case tuple() if isinstance(numba_type, types.BaseTuple):
                return tuple(
                    self.lower_literal_if_needed(element, element_type)
                    for element, element_type in zip(value, numba_type.types)
                )
            case tuple():
                return tuple(map(self.lower_literal_if_needed, value))
            case np.ndarray():
                return self.lower_array_literal(value, numba_type)
            case complex() if numba_type is not None:
                return constant(value, self.get_mlir_type(numba_type))
            case np.number() | np.bool_():
                # np.bool_ is not an np.number but lowers the same way.
                mlir_type = to_mlir_type(value.dtype)
                cst = constant(value.item(), mlir_type)
                return cst
            case bool():
                # Python bool literal - convert to MLIR i1
                return arith.constant(result=T.bool(), value=value)
            case int():
                # Python int literal - convert to MLIR i64
                return arith.constant(result=T.i64(), value=value)
            case float():
                # Python float literal - convert to MLIR f64
                return arith.constant(result=T.f64(), value=value)
            case str():
                from numba_cuda_mlir.lowering_utilities.string import (
                    materialize_string_constant,
                )

                return materialize_string_constant(self.mlir_gpu_module, value)
            case _:
                return value

    def lower_expr_assign(self, target, expr):
        trace("target=%s", target)
        trace("expr=%s", expr)
        match expr.op:
            case "binop" | "inplace_binop":
                self.lower_binop_expr_assign(
                    target, expr.fn, expr.lhs, expr.rhs, self.fndesc.calltypes.get(expr)
                )
            case "unary":
                self.lower_unary_expr_assign(
                    target, expr.fn, expr.value, self.fndesc.calltypes.get(expr)
                )
            case "cast":
                self.lower_cast_expr_assign(target, expr.value)
            case "getitem" | "typed_getitem":
                self.lower_getitem_expr_assign(
                    target, expr.value, expr.index, self.fndesc.calltypes.get(expr)
                )
            case "static_getitem":
                value_type = self.get_numba_type(expr.value.name)
                index = expr.index
                if not isinstance(value_type, types.BaseTuple) and expr.index_var is not None:
                    index = expr.index_var
                self.lower_getitem_expr_assign(
                    target, expr.value, index, self.fndesc.calltypes.get(expr)
                )
            case "call":
                self.lower_call_expr_assign(target, expr.func, list(expr.args), expr.kws, expr)
            case "arrayexpr":
                self.lower_arrayexpr_assign(target, expr.expr[0], expr.expr[1])
            case "build_tuple":
                self.lower_build_tuple_expr_assign(target, expr.items)
            case "getattr":
                self.lower_getattr_assign(target, expr.value, expr.attr)
            case "getiter":
                self.lower_getiter_expr_assign(target, expr.value)
            case "iternext":
                self.lower_iternext_expr_assign(target, expr.value)
            case "pair_first":
                self.lower_pair_first_expr_assign(target, expr.value)
            case "pair_second":
                self.lower_pair_second_expr_assign(target, expr.value)
            case "exhaust_iter":
                self.lower_exhaust_iter_expr_assign(target, expr.value, expr.count)
            case "null":
                # null() represents None - store a dummy value for none-typed targets
                self.lower_null_expr_assign(target)
            case _:
                raise NotImplementedError(f"NotImplemented lowering expression assignment {expr}.")

    def lower_exhaust_iter_expr_assign(self, target, value, count):
        """
        Lower exhaust_iter expression used for tuple unpacking.
        The value should already be a tuple (memref), so we just forward it.
        The actual unpacking happens with subsequent static_getitem operations.

        Since the forwarded Python tuple shares the same ir.Value references
        as the original, del of both the original and the exhausted copy will
        each decref the elements.  We must incref each NRT-managed element
        here to keep the balance.
        """
        trace()
        assert self.var_lowered(value), f"Value {value.name} not found in varmap."
        forwarded = self.load_var(value)
        target_type = self.get_numba_type(target.name)
        self.incref_tuple_elements(target_type, forwarded)
        self.store_var(target, forwarded)

    def lower_null_expr_assign(self, target):
        """
        Lower null() expression which represents None or uninitialized values.
        For stack-allocated variables, we store a zero/default value.
        For register variables, we store the MLIR type as a placeholder.
        """
        trace()
        target_type = self.get_numba_type(target.name)
        mlir_type = self.get_mlir_type(target_type)

        if self.var_lowered(target):
            # Stack-allocated variable needs an actual value
            # Create a default/zero value of the appropriate type
            match mlir_type:
                case ir.IntegerType() | ir.IndexType():
                    default_value = arith.constant(mlir_type, 0)
                    self.store_var(target, default_value)
                case ir.FloatType() | ir.F16Type() | ir.BF16Type():
                    default_value = arith.constant(mlir_type, 0.0)
                    self.store_var(target, default_value)
                case _:
                    # For other types (e.g., arrays, structs, Records/llvm.ptr), skip initialization
                    # The variable will be assigned a proper value later
                    pass
        else:
            # Register variable - store type as placeholder
            self.store_var(target, mlir_type)

    def lower_pair_second_expr_assign(self, target, value):
        """
        Extract the loop condition (is_valid) from the (value, is_valid) tuple returned by iternext.
        """
        trace()
        iter_result = self.load_var(value)
        if isinstance(iter_result, IterResult):
            elem1 = self.mlir_convert(iter_result.is_valid, T.bool())
            self.store_var(target, elem1)
        else:
            elem1 = memref.load(memref=iter_result, indices=[index_of(1)])
            elem1 = self.mlir_convert(elem1, T.bool())
            self.store_var(target, elem1)

    def mlir_convert(self, value: ir.Value, target_type: ir.Type) -> ir.Value:
        trace("value=%s target_type=%s", value, target_type)
        return convert(value, target_type)

    def lower_pair_first_expr_assign(self, target, value):
        """
        Extract the yielded value from the (value, is_valid) tuple returned by iternext.

        The loop variable is a fresh alias to the element, so incref any
        NRT-managed value to keep refcounts balanced against the del that
        Numba's dead-code analysis will insert at end-of-iteration.
        """
        trace()
        target_type = self.get_numba_type(target.name)
        iter_result = self.load_var(value)
        if isinstance(iter_result, IterResult):
            self.store_var(target, iter_result.value)
            if isinstance(iter_result.value, ir.Value) and self.nrt.type_has_nrt_meminfo(
                target_type
            ):
                self.incref(target_type, iter_result.value)
        else:
            elem0 = memref.load(memref=iter_result, indices=[index_of(0)])
            self.store_var(target, elem0)

    def lower_iternext_expr_assign(self, target, value):
        trace()
        iter_obj = self.load_var(value)
        if isinstance(iter_obj, RangeObject):
            iternext = iter_obj.next()
            self.store_var(target, iternext)
        elif isinstance(iter_obj, (ArrayIterObject, UniTupleIterObject, NdIterIterObject)):
            iternext = iter_obj.next()
            self.store_var(target, iternext)
        else:
            raise InternalCompilerError(
                f"Unsupported iterator object for value {value.name}: {type(iter_obj)}"
            )

    def lower_getiter_expr_assign(self, target, value):
        trace()
        value_type = self.get_numba_type(value.name)

        if isinstance(value_type, types.RangeType):
            ro = self.load_var(value)
            if not isinstance(ro, RangeObject):
                raise InternalCompilerError(f"Range object not found for value {value.name}")
            self.store_var(target, ro.get_iterator(self))
        elif isinstance(value_type, (types.NumpyNdIterType, numba_types.NumpyFlatType)):
            iter_obj = self.load_var(value)
            if not isinstance(iter_obj, NdIterIterObject):
                raise InternalCompilerError(
                    f"NdIter object not found for value {value.name}: got {type(iter_obj)}"
                )
            self.store_var(target, iter_obj)
        elif isinstance(value_type, types.Array) and value_type.ndim == 1:
            array = self.load_var(value)
            element_type = self.get_mlir_type(value_type.dtype)
            length = memref.dim(array, index_of(0))
            aio = ArrayIterObject(self, array, element_type, length, value_type)
            self.store_var(target, aio)
        elif isinstance(value_type, types.UniTuple):
            tup = self.load_var(value)
            storage, uses_llvm = self.concretize_tuple_ex(tup)
            element_type = self.get_mlir_type(value_type.dtype)
            utio = UniTupleIterObject(
                self,
                storage,
                value_type.count,
                element_type,
                uses_llvm_storage=uses_llvm,
            )
            self.store_var(target, utio)
        elif isinstance(value_type, types.Tuple):
            # Handle Tuple with IntegerLiteral elements (e.g., for stride in (64, 32, 16, ...))
            all_literals = all(
                isinstance(t, (types.Literal, types.IntegerLiteral)) for t in value_type.types
            )
            if all_literals:
                # Extract literal values from the type
                literal_values = [t.literal_value for t in value_type.types]
                # Use i32 if all values fit, otherwise i64
                max_val = max(abs(v) for v in literal_values)
                if max_val <= 2**31 - 1:
                    element_type = T.i32()
                else:
                    element_type = T.i64()
                # Create memref AND store constants at entry block
                with self.alloca_insertion_point():
                    mr_type = T.memref(value_type.count, element_type=element_type)
                    mr = memref.alloca(memref=mr_type, dynamic_sizes=[], symbol_operands=[])
                    for i, lit_val in enumerate(literal_values):
                        const = arith.constant(result=element_type, value=lit_val)
                        memref.store(value=const, memref=mr, indices=[index_of(i)])
                # Create iterator object
                utio = UniTupleIterObject(self, mr, value_type.count, element_type)
                self.store_var(target, utio)
            else:
                raise InternalCompilerError(
                    f"Unsupported iterator type: {value_type} (non-literal tuple elements)"
                )
        else:
            raise InternalCompilerError(f"Unsupported iterator type: {value_type}")

    def lower_binop_expr_assign(self, target, fn, lhs, rhs, signature=None):
        trace("target=%s fn=%s", target, fn)
        trace("lhs=%s rhs=%s", lhs, rhs)
        assert self.var_lowered(lhs), f"LHS var {lhs.name} not found in varmap."
        assert self.var_lowered(rhs), f"RHS var {rhs.name} not found in varmap."

        target_type = self.get_numba_type(target.name)
        lhs_type = self.get_numba_type(lhs.name)
        rhs_type = self.get_numba_type(rhs.name)
        signature = signature or target_type(lhs_type, rhs_type)
        if builder := self.get_registered_builder(fn, signature):
            self._invoke_registered_builder(builder, target, signature, (lhs, rhs))
            return
        raise NotImplementedError(f"NotImplemented lowering binop {fn=}")

    def lower_unary_expr_assign(self, target, fn, operand, signature=None):
        trace("target: %s, fn: %s, operand: %s", target, fn, operand)
        assert self.var_lowered(operand), f"Operand {operand} not found in varmap."

        target_type = self.get_numba_type(target.name)
        operand_type = self.get_numba_type(operand.name)
        signature = signature or target_type(operand_type)
        if builder := self.get_registered_builder(fn, signature):
            self._invoke_registered_builder(builder, target, signature, (operand,))
            return

        raise NotImplementedError(f"NotImplemented lowering unary {fn=}")

    def lower_cast_expr_assign(self, target, value):
        trace("target: %s, value: %s", target, value)
        assert self.var_lowered(value), f"Cast var {value.name} not found in varmap."
        target_type = self.get_numba_type(target)
        value_type = self.get_numba_type(value)
        mlir_value = self.load_var(value)
        if target_type != value_type:
            mlir_value = self.lower_cast(value_type, target_type, mlir_value)
        with self.scalar_conversion_context():
            self.incref(target_type, mlir_value)
            self.store_var(target, mlir_value)

    def lower_getitem_expr_assign(self, target, value, index, signature=None):
        """
        target = getitem(value=.., index=..)
        index can be either a variable or an integer constant
        """
        trace("target: %s, value: %s, index: %s", target, value, index)

        target_type = self.get_numba_type(target.name)
        value_type = self.get_numba_type(value.name)
        match index:
            case int():
                index_type = types.IntegerLiteral(index)
            case slice():
                index_type = numba_types.SliceLiteral(index)
            case str():
                index_type = types.StringLiteral(index)
            case numba_ir.Var():
                index_type = self.get_numba_type(index.name)
            case _:
                raise NotImplementedError(f"lowering getitem {target} = {value}[{index}]")

        if (
            isinstance(value_type, types.Array)
            and isinstance(value_type.dtype, types.Record)
            and isinstance(index, str)
        ):
            self._lower_record_array_field_view(target, value, index)
            return

        if isinstance(value_type, types.BaseNamedTuple) and isinstance(index, int):
            result = self.load_var(value)[index]
            self.incref(target_type, result)
            self.store_var(target, result)
            return

        signature = signature or target_type(value_type, index_type)
        if isinstance(value_type, types.BaseTuple) and isinstance(index, int):
            signature = signature.replace(args=(signature.args[0], index_type))
        builder = self.get_registered_builder(operator.getitem, signature)
        if builder is None:
            builder = self.get_registered_builder("static_getitem", signature)
        if builder is not None:
            self._invoke_registered_builder(builder, target, signature, (value, index))
            return

        raise NotImplementedError(f"lowering getitem {target} = {value}[{index}]")

    def build_user_defined_function_call_values(self, fn, signature, args):
        """Emit a device call from formal lowered values and selected types."""

        from numba_cuda_mlir.descriptor import MLIRDispatcher

        # Numba CPU @jit dispatchers (e.g. xoroshiro128p random functions) can appear
        # as device function calls inside CUDA kernels. Re-wrap through
        # numba_cuda_mlir's pipeline so we get a proper MLIR compile result.
        if not isinstance(fn, MLIRDispatcher):
            from numba_cuda_mlir import cuda

            if not hasattr(fn, "_numba_cuda_mlir_device_dispatcher"):
                fn._numba_cuda_mlir_device_dispatcher = cuda.jit(device=True)(fn.py_func)
            fn = fn._numba_cuda_mlir_device_dispatcher
        elif not fn.targetoptions.get("device", False):
            # Ensure non-device dispatchers are recompiled as device functions.
            if not hasattr(fn, "_device_dispatcher"):
                opts = fn.targetoptions.copy()
                opts["device"] = True
                fn._device_dispatcher = MLIRDispatcher(fn.py_func, targetoptions=opts)
            fn = fn._device_dispatcher

        folded_argtypes = signature.args
        call_argtypes = tuple(ty for ty in folded_argtypes if not _is_omitted_arg(ty))
        call_values = tuple(
            value for value, ty in zip(args, folded_argtypes) if not _is_omitted_arg(ty)
        )
        func_name = generate_mangled_name(f"{fn.py_func.__qualname__}_{id(fn)}", call_argtypes)
        cres = fn._compile_as_device_callee(folded_argtypes, abi_name=func_name)
        if cres.metadata.get("has_runtime_sized_shared_memory", False):
            self.metadata["has_runtime_sized_shared_memory"] = True

        if callee_linker := cres.metadata.get("linker"):
            self._record_ltoirs_from_linker(callee_linker)

        module: ir.Module = ir.Module.parse(get_mlir_module_str(cres.metadata))
        gpu_module: gpu.GPUModuleOp = list(module.body)[0]
        gpu_module_ops = list(gpu_module.regions[0].blocks[0].operations)
        linkable_ops = [
            op
            for op in gpu_module_ops
            if isinstance(op, (gpu.GPUFuncOp, func.FuncOp, llvm.GlobalOp))
        ]
        assert self.mlir_gpu_module
        insertion_block: ir.Block = self.mlir_gpu_module.regions[0].blocks[0]

        # Collect names already in the target block (from prior compilations
        # or from _get_or_create_error_global).
        from numba_cuda_mlir.lowering_utilities.link import _get_op_sym_name

        existing_names = set(self._cloned_device_funcs)
        for existing_op in insertion_block:
            if n := _get_op_sym_name(existing_op):
                existing_names.add(n)

        callee: gpu.GPUFuncOp | None = None
        with ir.InsertionPoint(insertion_block):
            for op in linkable_ops:
                sym_name = _get_op_sym_name(op)
                if isinstance(op, (gpu.GPUFuncOp, func.FuncOp)):
                    if op.name.value == func_name:
                        callee = op
                if sym_name and sym_name not in existing_names:
                    insertion_block.append(op.clone())
                    existing_names.add(sym_name)
                    self._cloned_device_funcs.add(sym_name)

        assert callee, f"Could not find callee function {func_name} in the module."

        callee_function_type = callee.function_type.value.results
        call_results = self._call_results_tuple(
            func.call(
                result=callee_function_type,
                callee=callee.name.value,
                operands_=self._call_operands_from_values(call_values, call_argtypes),
            )
        )

        target_type = signature.return_type
        if isinstance(target_type, types.BaseTuple):
            raw_result = self._unflatten_abi_value(target_type, iter(call_results))
        elif len(callee_function_type) == 0:
            return None
        else:
            raw_result = call_results[0] if len(callee_function_type) == 1 else tuple(call_results)
        return self.from_return(target_type, raw_result)

    def build_recursive_call_values(self, fn_type, signature, args):
        """Emit a call to the recursive specialization selected by typing."""
        dispatcher = fn_type.dispatcher_type.dispatcher
        if signature.args != self.fndesc.argtypes:
            # A literal entry argument can become runtime-valued on recursion,
            # e.g. fib(10) calls fib(n - 1). Do not recurse into the literal body.
            return self.build_user_defined_function_call_values(dispatcher, signature, args)
        assert self.mlir_funcOp is not None
        callee_function_type = self.mlir_funcOp.function_type.value.results
        callee_name = self.mlir_funcOp.name.value
        call_results = self._call_results_tuple(
            func.call(
                result=callee_function_type,
                callee=callee_name,
                operands_=self._call_operands_from_values(args, signature.args),
            )
        )
        target_type = signature.return_type
        if isinstance(target_type, types.BaseTuple):
            raw_result = self._unflatten_abi_value(target_type, iter(call_results))
        elif len(callee_function_type) == 0:
            return None
        else:
            raw_result = call_results[0] if len(callee_function_type) == 1 else tuple(call_results)
        return self.from_return(target_type, raw_result)

    def _get_struct_field_index(self, value_type, attr) -> int | None:
        """Get the struct field index for a make_attribute_wrapper attribute.

        Looks up the data model for value_type and checks if the attribute
        (or without leading underscore) matches a field name.
        """
        try:
            model = self.context.data_model_manager.lookup(value_type)
        except KeyError:
            return None
        if not hasattr(model, "_fields") or not hasattr(model, "get_field_position"):
            return None

        for candidate in (attr, attr.lstrip("_")):
            if candidate in model._fields:
                return model.get_field_position(candidate)
        return None

    def _lower_record_array_field_view(self, target, value, attr):
        """
        Lower record array field access: arr.field_name -> strided array view.

        Creates a memref view into the record array by building an LLVM struct
        descriptor with the field's offset and record-sized strides.
        """
        from numba_cuda_mlir.lowering_utilities import convert

        value_type = self.get_numba_type(value.name)
        target_type = self.get_numba_type(target.name)
        record_type = value_type.dtype
        field_info = record_type.fields[attr]
        field_offset = field_info.offset
        record_size = record_type.size
        rank = target_type.ndim
        source_rank = value_type.ndim

        array_val = self.load_var(value)
        target_mlir_type = self.get_mlir_type(target_type)

        ptr = memref_data_pointer(array_val)
        if field_offset > 0:
            ptr = llvm_ptr_add_bytes(ptr, arith.constant(T.i64(), field_offset))

        md = memref.extract_strided_metadata(array_val)

        from numba_cuda_mlir.array_storage import ArrayStorageLayout

        source_layout = ArrayStorageLayout(value_type)
        target_layout = ArrayStorageLayout(target_type)
        sizes_i64 = []
        strides_i64 = []
        for i in range(source_rank):
            sizes_i64.append(convert(md[2 + i], T.i64()))
            stride_i64 = convert(md[2 + source_rank + i], T.i64())
            byte_stride = arith.muli(stride_i64, arith.constant(T.i64(), source_layout.unit_bytes))
            strides_i64.append(
                arith.divsi(byte_stride, arith.constant(T.i64(), target_layout.unit_bytes))
            )
        if isinstance(field_info.type, types.NestedArray):
            for size, stride in zip(field_info.type.shape, field_info.type.strides):
                sizes_i64.append(arith.constant(T.i64(), size))
                strides_i64.append(arith.constant(T.i64(), stride // target_layout.unit_bytes))

        i64c = lambda v: arith.constant(T.i64(), v)
        ins = lambda d, v, *p: llvm.insertvalue(
            container=d, value=v, position=ir.DenseI64ArrayAttr.get(list(p))
        )

        desc = llvm.UndefOp(memref_descriptor_type(rank)).result
        desc = ins(desc, ptr, 0)
        desc = ins(desc, ptr, 1)
        desc = ins(desc, i64c(0), 2)
        for i, s in enumerate(sizes_i64):
            desc = ins(desc, s, 3, i)
        for i, s in enumerate(strides_i64):
            desc = ins(desc, s, 4, i)

        result = builtin.unrealized_conversion_cast([target_mlir_type], [desc])
        self.store_var(target, result)
        trace("Record array field view: %s.%s stored to %s", value.name, attr, target.name)

    def _fold_overload_call_values(
        self, overload_disp, signature, args, kws, vararg=None, receiver=None
    ):
        """Bind values using the selected implementation's dispatcher contract."""
        supplied = [(self.get_numba_type(arg), self.load_var(arg)) for arg in args]
        if vararg is not None:
            vararg_type = self.get_numba_type(vararg)
            if not isinstance(vararg_type, types.BaseTuple):
                raise InternalCompilerError(f"Cannot expand non-tuple argument {vararg_type}.")
            supplied.extend(zip(self._tuple_element_types(vararg_type), self.load_var(vararg)))
        if receiver is not None:
            supplied.insert(0, receiver)
        keywords = {name: (self.get_numba_type(value), self.load_var(value)) for name, value in kws}
        pysig, folded_argtypes = overload_disp._compiler.fold_argument_types(
            tuple(argty for argty, _ in supplied),
            {name: argty for name, (argty, _) in keywords.items()},
        )

        def normal_handler(index, param, supplied_value):
            source_type, value = supplied_value
            return self._cast_call_value(source_type, folded_argtypes[index], value)

        def default_handler(index, param, default):
            return self._materialize_call_default(default, folded_argtypes[index])

        def stararg_handler(index, param, values):
            element_types = self._tuple_element_types(folded_argtypes[index])
            return tuple(
                self._cast_call_value(source_type, target_type, value)
                for (source_type, value), target_type in zip(values, element_types)
            )

        def starkwarg_handler(index, param, values):
            return stararg_handler(index, param, tuple(values.values()))

        values = typing.fold_arguments(
            pysig,
            tuple(supplied),
            keywords,
            normal_handler,
            default_handler,
            stararg_handler,
            starkwarg_handler,
        )
        return signature.replace(args=tuple(folded_argtypes), pysig=pysig), tuple(values)

    def lower_overload_call_values(self, overload_disp, signature, args):
        """Link the selected overload implementation and call it with lowered values."""
        from numba_cuda_mlir import cuda
        from numba_cuda_mlir.lowering_utilities import link

        py_func = overload_disp.py_func
        cuda_func = cuda.jit(device=True)(py_func)
        folded_argtypes = signature.args
        call_argtypes = tuple(ty for ty in folded_argtypes if not _is_omitted_arg(ty))
        call_values = tuple(
            value for value, ty in zip(args, folded_argtypes) if not _is_omitted_arg(ty)
        )
        unique_qualname = f"{py_func.__qualname__}_{id(overload_disp)}"
        func_name = generate_mangled_name(unique_qualname, call_argtypes)
        cres = cuda_func.compile(folded_argtypes, abi_info={"abi_name": func_name})
        if cres.metadata.get("has_runtime_sized_shared_memory", False):
            self.metadata["has_runtime_sized_shared_memory"] = True

        if callee_linker := cres.metadata.get("linker"):
            self._record_ltoirs_from_linker(callee_linker)

        link.link_inplace(self.mlir_module, get_mlir_module_str(cres.metadata))

        name_attr = ir.StringAttr.get(func_name)
        body = self.mlir_gpu_module.regions[0].blocks[0]
        callee = next(
            (
                op
                for op in body
                if isinstance(op, (func.FuncOp, gpu.GPUFuncOp)) and op.name == name_attr
            ),
            None,
        )
        if callee is None:
            raise InternalCompilerError(
                f"Could not find function {func_name} after linking overload MLIR."
            )

        callee_type = get_func_type(callee)
        # Flatten by type so tuple leaves without ABI slots are dropped exactly
        # as they are in the callee signature.
        flat_values = []
        for value, argty in zip(call_values, call_argtypes):
            value = self._coerce_value_to_numba_type(argty, value)
            flat_values.extend(self._flatten_abi_operands(argty, value))
        if len(flat_values) != len(callee_type.inputs):
            raise InternalCompilerError(
                f"Overload call to {func_name} produced {len(flat_values)} operands for a "
                f"callee with {len(callee_type.inputs)} inputs."
            )
        call_args = [convert(val, ty) for val, ty in zip(flat_values, callee_type.inputs)]
        call_result = func.call(
            result=callee_type.results,
            callee=callee.name.value,
            operands_=call_args,
        )

        target_type = signature.return_type
        if isinstance(target_type, types.BaseTuple):
            # Rebuild from the type so ``None`` leaves, which the callee returns
            # no value for, get their placeholder back in place.  The tuple is
            # driven by the type rather than the result count, so a bundle whose
            # represented leaves number none or one still rebuilds as a tuple
            # instead of collapsing to ``None`` or to its sole element.
            result = self.from_return(
                target_type,
                self._unflatten_abi_value(target_type, iter(self._call_results_tuple(call_result))),
            )
        elif len(callee_type.results) == 0:
            result = None
        else:
            result = self.from_return(target_type, call_result)
        return result

    def get_registered_builder(
        self,
        fn: numba_ir.Var | _Intrinsic | AnyCallable[PS],
        signature: typing.Signature | tuple[types.Type, ...],
    ) -> LegacyBuilder | SignatureBuilder | None:
        """
        Return the registered code generator for the function and signature
        if one exists.
        """
        trace("fn: %s, signature: %s", fn, signature)
        if builder := self._get_registered_builder(fn, signature):
            if isinstance(builder, DeferredLowering) or not self._is_signature_builder(builder):
                return builder
            return RetrievedBuilder(builder, signature)
        return None

    def _lookup_actual_function(self, fn, signature) -> LegacyBuilder | SignatureBuilder | None:
        """
        Ensure we have a real function and it exists in the context's registry
        of code generators, and return it if we can find one that matches
        the signature.
        """
        #        if callable(fn) and fn in self.context._defns:
        if fn in self.context._defns:
            try:
                impl = self.context.get_function(fn, signature)
                builder = impl._callable.func
                return builder
            except NotImplementedError:
                return None
        return None

    def _extract_callable_from_var(self, var) -> Callable[..., Any] | None:
        """
        This is ugly. There are a few ways callables might be stored in
        numba variables. The best case is that we have stored a function
        or module attribute (also a function) directly to the variable,
        in which case we pull that out directly.

        Otherwise, the typing system may have resolved it to an intrinsic
        via a direct call or overload. In this case, we fall back on the
        _type_ of the variable to get the callable.
        """
        ty = self.get_numba_type(var.name)
        if isinstance(ty, types.NumberClass):
            return types.NumberClass

        if isinstance(ty, types.VectorTypeClass):
            return ty.instance_type
        if isinstance(ty, types.Function):
            if self.var_lowered(var):
                fn = self.load_var(var)
                if isinstance(fn, DeferredLowering):
                    return fn
                if isinstance(fn, types.Function):
                    return fn.typing_key
            return ty.typing_key
        if self.var_lowered(var):
            fn = self.load_var(var)
            if isinstance(fn, DeferredLowering):
                return fn
            if isinstance(fn, types.Function):
                return fn.typing_key
            # BoundFunction vars hold the bound receiver value at runtime,
            # so callable resolution must come from the type/template key.
            if fn is not None and not isinstance(ty, types.BoundFunction):
                return fn
        if isinstance(ty, types.BoundFunction):
            return ty.typing_key
        return None

    def _get_registered_builder(self, fn, signature) -> LegacyBuilder | SignatureBuilder | None:
        """
        Look up a code generator for the given function and signature.

        Explicit native registrations take precedence over intrinsic implementations
        cached by typing. Deferred objects explicitly select their lowering API.
        """
        fn_type = self.get_numba_type(fn) if isinstance(fn, numba_ir.Var) else None
        if isinstance(fn, numba_ir.Var):
            fn = self._extract_callable_from_var(fn)
            if fn is None:
                return None

        if builder := self._lookup_actual_function(fn, signature):
            return builder

        if isinstance(fn, _Intrinsic):
            if fn_type is None:
                fn_type = self.context.typing_context.resolve_value_type(fn)
            implementation = fn_type.get_impl_key(signature)
            if is_vendored_codegen(implementation):
                raise InternalCompilerError(
                    f"{fn!r} has no MLIR lowering for {signature}; its vendored "
                    "codegen cannot run on the MLIR path."
                )
            return implementation

        if isinstance(fn, DeferredLowering):
            return fn

        return None

    def _link_external_function(self, fn_value: ExternFunction):
        if fn_value.use_cooperative:
            self.metadata["use_cooperative"] = True

        if not isinstance(fn_value.link, (tuple, list, set)):
            raise ValueError(
                f"Invalid link attribute for external function {fn_value.name}: expected tuple, list, or set, got {fn_value.link}"
            )

        for link_item in fn_value.link:
            self.link_external_item(link_item)

    def link_external_item(self, link_item):
        """Register an external code object to link after lowering."""
        key = self._external_link_item_key(link_item)
        if key in self._linked_external_items:
            return
        self._linked_external_items.add(key)

        has_setup_callback = hasattr(link_item, "setup_callback") and link_item.setup_callback
        has_teardown_callback = (
            hasattr(link_item, "teardown_callback") and link_item.teardown_callback
        )
        if has_setup_callback:
            self._setup_callbacks.append(link_item.setup_callback)
        if has_teardown_callback:
            self._teardown_callbacks.append(link_item.teardown_callback)
        self._linked_external_link_items.append(link_item)

    @staticmethod
    def _external_link_item_key(link_item):
        try:
            hash(link_item)
        except TypeError:
            return id(link_item)
        return link_item

    def _link_external_mlir_library(self, other: ExternMLIRLibrary):
        trace("linking %s", other)
        from numba_cuda_mlir.lowering_utilities import link

        if other in self._seen_mlir_libraries:
            trace("already seen %s, skipping", other)
            return
        self._seen_mlir_libraries.add(other)
        link.link_inplace(self.mlir_module, other.source)

    def lower_call_external_mlir_library_function_values(self, fn, signature, args):
        trace("lowering call to external MLIR library function %s", fn.name)
        self._link_external_mlir_library(fn.library)
        func_ty = to_mlir_type(fn.sig)
        callee = lookup_callee_in_module(fn.name, func_ty, self.mlir_gpu_module)
        if callee is None:
            logging.error(fn.library.source)
            raise RuntimeError(
                f"Could not find function {fn.name} in MLIR module."
                f" Expected to find function after linking in {fn}."
            )
        callee_type = get_func_type(callee)
        # MLIR integers are signless; retain source Numba types for conversion.
        args = [
            convert(
                value,
                arg_type,
                signed=get_conversion_signedness(source_type, numba_type),
            )
            for value, source_type, arg_type, numba_type in zip(
                args, signature.args, callee_type.inputs, fn.sig.args
            )
        ]
        # Use callee's actual type to preserve layout information
        call_result = func.call(
            result=callee_type.results,
            callee=callee.name.value,
            operands_=args,
        )
        if signature.return_type in (types.none, types.void):
            return None
        if isinstance(signature.return_type, types.BaseTuple):
            return self._unflatten_abi_value(
                signature.return_type, iter(self._call_results_tuple(call_result))
            )
        return call_result

    def lower_call_external_function_values(self, fn_value, args):
        self._link_external_function(fn_value)
        if fn_value.abi == "c":
            return self._lower_call_external_c_abi(fn_value, args)
        return self._lower_call_external_numba_abi(fn_value, args)

    def _external_abi_function_type(self, sig: typing.Signature, *, numba_abi=False):
        if sig.return_type in (types.none, types.void):
            results = [] if not numba_abi else [self.get_return_type(types.int32)]
        else:
            results = [self.get_return_type(sig.return_type)]
        inputs = [self.get_argument_type(arg_type) for arg_type in sig.args]
        return ir.FunctionType.get(inputs=inputs, results=results)

    def _lower_call_external_numba_abi(self, fn_value: ExternFunction, args):
        external_abi_signature = user_signature_to_external_abi_signature(fn_value.sig)
        external_abi_mlir_type = self._external_abi_function_type(
            external_abi_signature, numba_abi=True
        )
        return_type = external_abi_mlir_type.results
        user_return_actual_type = fn_value.sig.return_type

        ptr = llvm.PointerType.get()
        if user_return_actual_type != types.void:
            return_mlir_type = self.get_storage_type(user_return_actual_type)
        else:
            return_mlir_type = T.i8()
        c1 = arith.constant(result=T.i32(), value=1)
        return_ptr = llvm.alloca(res=ptr, array_size=c1, elem_type=return_mlir_type)
        operands = [return_ptr] + self._call_operands_from_values(args, fn_value.sig.args)

        callee = get_or_insert_function(fn_value.name, external_abi_mlir_type, self.mlir_gpu_module)
        func.call(result=return_type, callee=callee.name.value, operands_=operands)
        if user_return_actual_type != types.void:
            stored = llvm.load(res=return_mlir_type, addr=return_ptr)
            return self.from_storage(user_return_actual_type, stored)
        return None

    def _lower_call_external_c_abi(self, fn_value: ExternFunction, args):
        user_sig = fn_value.sig
        c_mlir_type = self._external_abi_function_type(user_sig)
        result_types = list(c_mlir_type.results)
        operands = self._call_operands_from_values(args, user_sig.args)

        callee = get_or_insert_function(fn_value.name, c_mlir_type, self.mlir_gpu_module)
        if user_sig.return_type != types.void:
            raw = func.call(result=result_types, callee=callee.name.value, operands_=operands)
            return self.from_return(user_sig.return_type, self._call_results_tuple(raw)[0])
        func.call(result=[], callee=callee.name.value, operands_=operands)
        return None

    def _cast_call_value(self, source_type, target_type, value):
        """Cast an operand without changing its source variable or literal metadata."""
        if isinstance(source_type, types.Omitted):
            source_type = self.context.typing_context.resolve_value_type(source_type.value)
        if isinstance(target_type, types.Omitted):
            target_type = self.context.typing_context.resolve_value_type(target_type.value)
        if isinstance(target_type, types.StringLiteral):
            return target_type.literal_value
        if isinstance(source_type, types.StringLiteral) and isinstance(value, str):
            value = self.lower_literal_if_needed(value, source_type)
        if source_type == target_type or numba_types.unliteral(
            source_type
        ) == numba_types.unliteral(target_type):
            return value
        return self.lower_cast(source_type, target_type, value)

    def _cast_call_result(self, return_type, target, result):
        """Convert a call result to the type its destination was inferred as.

        The implementation produces the signature's return type, which need not
        be the type the assignment target holds. Only scalar results convert:
        aggregates and compile-time values reach their destination unchanged
        because no conversion is defined for them.
        """
        if not isinstance(result, ir.Value):
            return result
        if return_type in (types.none, types.void):
            return result
        destination_type = self.get_numba_type(target.name)
        if destination_type is None:
            return result
        return self._cast_call_value(return_type, destination_type, result)

    def _materialize_call_default(self, value, target_type):
        if isinstance(target_type, types.Omitted):
            target_type = self.context.typing_context.resolve_value_type(target_type.value)
        if isinstance(target_type, types.StringLiteral):
            return target_type.literal_value
        if isinstance(target_type, types.BaseTuple):
            return tuple(
                self._materialize_call_default(element, element_type)
                for element, element_type in zip(value, self._tuple_element_types(target_type))
            )
        if isinstance(target_type, types.Optional):
            source_type = self.context.typing_context.resolve_value_type(value)
            lowered = self._materialize_call_default(value, source_type)
            return self.lower_cast(source_type, target_type, lowered)
        if value is None:
            return ir.NoneType.get()
        if isinstance(target_type, types.DTypeSpec):
            return self._materialize_type_token(target_type)
        if isinstance(value, (bool, int, float, complex, np.number, np.bool_)):
            if isinstance(value, (np.number, np.bool_)):
                value = value.item()
            mlir_type = self.get_mlir_type(target_type)
            if isinstance(value, int) and isinstance(target_type, types.Integer):
                if not target_type.signed and value >= (1 << (target_type.bitwidth - 1)):
                    value -= 1 << target_type.bitwidth
            return constant(value, mlir_type)
        return self.lower_literal_if_needed(value, target_type)

    def _fold_call_arguments(self, signature, supplied, keywords, cast, default):
        """Bind source operands once, projecting them into either lowering API."""
        formal_types = signature.args
        position = 0

        def next_type():
            nonlocal position
            if position >= len(formal_types):
                raise InternalCompilerError(
                    f"Too many arguments for selected signature {signature}."
                )
            formal_type = formal_types[position]
            position += 1
            return formal_type

        def normal_handler(index, param, supplied_value):
            return cast(supplied_value, next_type())

        def default_handler(index, param, value):
            return default(value, next_type())

        expanded_stars = set()

        def stararg_handler(index, param, supplied_values):
            if position < len(formal_types) and isinstance(
                formal_types[position], (numba_types.StarArgTuple, numba_types.StarArgUniTuple)
            ):
                formal_type = next_type()
                element_types = self._tuple_element_types(formal_type)
                if len(supplied_values) != len(element_types):
                    raise InternalCompilerError(
                        f"Star argument arity does not match selected signature {signature}."
                    )
                return tuple(
                    cast(value, element_type)
                    for value, element_type in zip(supplied_values, element_types)
                )
            expanded_stars.add(index)
            return tuple(normal_handler(index, param, value) for value in supplied_values)

        def starkwarg_handler(index, param, supplied_values):
            return stararg_handler(index, param, tuple(supplied_values.values()))

        if signature.pysig is not None:
            folded = typing.fold_arguments(
                signature.pysig,
                tuple(supplied),
                keywords,
                normal_handler,
                default_handler,
                stararg_handler,
                starkwarg_handler,
            )
            values = tuple(
                value
                for index, operand in enumerate(folded)
                for value in (operand if index in expanded_stars else (operand,))
            )
        else:
            if keywords:
                raise errors.TypingError(
                    "Cannot lower keyword arguments without a Python signature."
                )
            values = []
            supplied_position = 0
            while position < len(formal_types):
                formal_type = formal_types[position]
                # Without a Python *parameter*, a StarArgTuple is an ordinary
                # tuple operand (for example getitem(args, 0) inside f(*args)).
                if supplied_position < len(supplied):
                    values.append(normal_handler(position, None, supplied[supplied_position]))
                    supplied_position += 1
                elif isinstance(formal_type, types.Omitted):
                    values.append(default_handler(position, None, formal_type.value))
                else:
                    raise InternalCompilerError(
                        f"Missing argument for selected signature {signature}."
                    )
            if supplied_position != len(supplied):
                raise InternalCompilerError(
                    f"Too many arguments for selected signature {signature}."
                )
            values = tuple(values)
        if position != len(formal_types):
            raise InternalCompilerError(f"Arguments do not match selected signature {signature}.")
        return values

    def _call_argument_type(self, arg):
        if isinstance(arg, numba_ir.Var):
            return self.get_numba_type(arg)
        if isinstance(arg, slice):
            return numba_types.SliceLiteral(arg)
        return numba_types.literal(arg)

    def fold_call_args(self, signature, args, kws, vararg=None):
        """Load, bind and cast a call into the selected signature's formal operands."""

        def load_argument(arg):
            arg_type = self._call_argument_type(arg)
            if isinstance(arg_type, types.StringLiteral):
                value = arg_type.literal_value
            elif isinstance(arg, numba_ir.Var):
                value = self.load_var(arg)
            else:
                value = self.lower_literal_if_needed(arg, arg_type)
            return arg_type, value

        supplied = [load_argument(arg) for arg in args]
        if vararg is not None:
            vararg_type = self.get_numba_type(vararg)
            if not isinstance(vararg_type, types.BaseTuple):
                raise InternalCompilerError(f"Cannot expand non-tuple argument {vararg_type}.")
            supplied.extend(zip(self._tuple_element_types(vararg_type), self.load_var(vararg)))
        keywords = {name: load_argument(value) for name, value in kws}
        return self._fold_call_arguments(
            signature,
            supplied,
            keywords,
            lambda operand, target_type: self._cast_call_value(operand[0], target_type, operand[1]),
            self._materialize_call_default,
        )

    def _new_call_temp(self, source, numba_type):
        counter = getattr(self, "_call_temp_counter", 0)
        while True:
            name = f"$registered_call_temp_{counter}"
            counter += 1
            if name not in self.fndesc.typemap:
                break
        self._call_temp_counter = counter
        var = numba_ir.Var(scope=source.scope, name=name, loc=source.loc)
        self.fndesc.typemap[name] = numba_type
        return var

    def _coerce_registered_call_operand(self, operand, selected_type, source):
        source_type = self._call_argument_type(operand)
        if isinstance(selected_type, types.Omitted):
            selected_type = self.context.typing_context.resolve_value_type(selected_type.value)
        if numba_types.unliteral(source_type) == numba_types.unliteral(selected_type):
            # Preserve literal metadata and the legacy source operand representation.
            return operand
        value = (
            self.load_var(operand)
            if isinstance(operand, numba_ir.Var)
            else self.lower_literal_if_needed(operand, source_type)
        )
        converted = self._new_call_temp(source, selected_type)
        self.store_var(converted, self._cast_call_value(source_type, selected_type, value))
        return converted

    def _legacy_call_args(self, signature, args, kws, vararg, source):
        positional = list(args)
        if vararg is not None:
            vararg_type = self.get_numba_type(vararg)
            if not isinstance(vararg_type, types.BaseTuple):
                raise InternalCompilerError(f"Cannot expand non-tuple argument {vararg_type}.")
            for element_type, value in zip(
                self._tuple_element_types(vararg_type), self.load_var(vararg)
            ):
                operand = self._new_call_temp(vararg, element_type)
                self.store_var(operand, value)
                positional.append(operand)
        keywords = dict(kws)

        def cast(token, target_type):
            # Keys identify occurrences, not Vars: f(x, x) can select two types.
            key, operand = token
            converted = self._coerce_registered_call_operand(operand, target_type, source)
            if isinstance(key, int):
                positional[key] = converted
            else:
                keywords[key] = converted
            return converted

        self._fold_call_arguments(
            signature,
            list(enumerate(positional)),
            {name: (name, value) for name, value in kws},
            cast,
            lambda value, target_type: None,
        )
        return positional, [(name, keywords[name]) for name, _ in kws]

    def _is_signature_builder(self, callback):
        marker = getattr(callback, "_numba_cuda_mlir_signature_api", None)
        if marker is not None:
            return marker
        cache = getattr(self, "_lowering_api_cache", None)
        if cache is None:
            cache = self._lowering_api_cache = {}
        key = id(callback)
        if key not in cache:
            cache[key] = (callback, is_signature_lowering(callback))
        return cache[key][1]

    def _warn_legacy_lowering(self, callback):
        """Report a callback that takes ``(lowerer, target, args, kwargs)``.

        Attributed to where the callback is defined, which is the signature
        that has to change. Registration itself is often a loop over a family
        of operations, and the compiling kernel belongs to a user who cannot
        act on it, so neither is reported.
        """
        if not REPORT_LEGACY_LOWERING_CONTRACT:
            return
        callback = unwrap_lowering_callback(callback)
        if not _claim_legacy_contract_warning(callback, "registration"):
            return
        filename, lineno, module = lowering_definition_site(callback)
        warnings.warn_explicit(
            f"Legacy lowering {lowering_callback_name(callback)} uses "
            "(lowerer, target, args, kwargs), which is deprecated; use "
            "(lowerer, signature, args) and return the lowered result.",
            errors.NumbaDeprecationWarning,
            filename,
            lineno,
            module=module,
        )

    def _warn_legacy_invocation(self, callback, caller):
        """Report a call that passes ``(lowerer, target, args, kwargs)``.

        Here the callback is already migrated and the call is what has to
        change, so this is attributed to ``caller``, the frame that invoked the
        retrieved lowering, and reported once per call site.
        """
        if not REPORT_LEGACY_LOWERING_CONTRACT:
            return
        callback = unwrap_lowering_callback(callback)
        filename = caller.f_code.co_filename if caller is not None else "<unknown>"
        lineno = caller.f_lineno if caller is not None else 0
        module = caller.f_globals.get("__name__") if caller is not None else None
        if not _claim_legacy_contract_warning(callback, ("invocation", filename, lineno)):
            return
        warnings.warn_explicit(
            f"Legacy lowering {lowering_callback_name(callback)} was invoked as "
            "(lowerer, target, args, kwargs), which is deprecated; invoke it as "
            "(lowerer, signature, args) and use the returned result.",
            errors.NumbaDeprecationWarning,
            filename,
            lineno,
            module=module,
        )

    def _invoke_registered_builder(
        self, builder, target, signature, args, kws=(), vararg=None, receiver=None, *, store=True
    ):
        implementation_signature = signature.as_function() if receiver is not None else signature
        if self._is_signature_builder(builder):
            values = self.fold_call_args(signature, args, kws, vararg)
            if receiver is not None:
                source, source_type, value = receiver
                values = (self._cast_call_value(source_type, signature.recvr, value), *values)
            if isinstance(builder, DeferredMethodCall):
                result = builder.lower_signature(self, signature, values)
            else:
                result = builder(self, implementation_signature, values)
            if store and target is not None:
                self.store_var(
                    target, self._cast_call_result(signature.return_type, target, result)
                )
            return
        deferred_receiver = None
        self._warn_legacy_lowering(builder)
        if isinstance(builder, DeferredMethodCall):
            receiver_var = builder._self
            deferred_receiver = receiver_var
            receiver_type = self.get_numba_type(receiver_var)
            selected_receiver_type = signature.recvr or receiver_type
            receiver = (receiver_var, receiver_type, self.load_var(receiver_var))
            signature = signature.replace(recvr=selected_receiver_type)
            builder = builder.lowering_function
        source = receiver[0] if receiver is not None else target
        if source is None:
            source = next((arg for arg in args if isinstance(arg, numba_ir.Var)), vararg)
            if source is None:
                source = next((value for _, value in kws if isinstance(value, numba_ir.Var)), None)
        positional, keywords = self._legacy_call_args(signature, args, kws, vararg, source)
        if receiver is not None:
            source, source_type, value = receiver
            if deferred_receiver is not None:
                operand = self._coerce_registered_call_operand(
                    deferred_receiver, signature.recvr, deferred_receiver
                )
            else:
                operand = self._new_call_temp(source, signature.recvr)
                self.store_var(operand, self._cast_call_value(source_type, signature.recvr, value))
            positional.insert(0, operand)
        builder(self, target if store else None, positional, keywords)

    def lower_call_expr_assign(self, target, fn, args, kws, expr=None):
        trace("target: %s, fn: %s, args: %s, kws: %s", target, fn, args, kws)
        for arg in args:
            assert self.var_lowered(arg), f"Arg {arg} not found in varmap."
        for name, value in kws:
            assert self.var_lowered(value), f"Named arg {name}={value} not found in varmap."

        target_type = self.get_numba_type(target.name)
        kw_types = {name: self.get_numba_type(value.name) for (name, value) in kws}
        arg_types = [self.get_numba_type(arg.name) for arg in args]
        signature = target_type(*arg_types, *kw_types.values())

        if expr is not None:
            signature = self.fndesc.calltypes[expr]

        fn_value = self.load_var(fn)
        fn_type = self.get_numba_type(fn)
        vararg = expr.vararg if expr is not None else None
        if vararg is not None:
            arg_types.extend(self._tuple_element_types(self.get_numba_type(vararg)))
        implementation_signature = (
            signature.as_function()
            if signature.recvr and not isinstance(fn_value, DeferredLowering)
            else signature
        )

        def device_call(callee):
            selected = signature
            if selected.pysig is None:
                selected = selected.replace(pysig=utils.pysignature(callee.py_func))
            values = self.fold_call_args(selected, args, kws, vararg)
            return self.build_user_defined_function_call_values(callee, selected, values)

        # Handle literal_unroll specially - it just passes through its argument
        from numba_cuda_mlir.numba_cuda.misc.special import literal_unroll

        if fn_value is literal_unroll:
            if len(args) == 1:
                arg_value = self.load_var(args[0])
                self.store_var(target, arg_value)
                return
            else:
                raise InternalCompilerError("literal_unroll expects exactly 1 argument")

        # An ``exc = SomeException("msg")`` assignment is left behind when
        # ``raise SomeException("msg")`` gets rewritten into a ``StaticRaise``
        # by ``RewriteConstRaises``: the original ``Raise`` instruction is
        # replaced but the exception-constructor call site is preserved. There
        # is no MLIR-level work to do here (the actual error is signalled by
        # the subsequent ``StaticRaise`` lowering writing the error-code
        # global), so just record a placeholder so future lookups treat the
        # variable as lowered.
        if isinstance(fn_value, type) and issubclass(fn_value, BaseException):
            self.store_var(target, fn_value)
            return

        # Handle ``next(it)`` on a recognised iterator object by advancing the
        # iterator and yielding its value, mirroring CPython's ``it.__next__()``
        # semantics. We skip the StopIteration check here: callers in nopython
        # mode are expected to have already guarded against empty iterators.
        if fn_value is next and len(args) == 1:
            iter_obj = self.load_var(args[0])
            if isinstance(
                iter_obj, (RangeObject, ArrayIterObject, UniTupleIterObject, NdIterIterObject)
            ):
                iternext = iter_obj.next()
                self.store_var(target, iternext.value)
                return

        if builder := self.get_registered_builder(fn, implementation_signature):
            receiver = (
                (fn, fn_type.this, fn_value)
                if signature.recvr and not isinstance(fn_value, DeferredLowering)
                else None
            )
            self._invoke_registered_builder(builder, target, signature, args, kws, vararg, receiver)
            return

        if isinstance(fn_type, types.RecursiveCall):
            selected = signature
            if selected.pysig is None:
                selected = selected.replace(
                    pysig=utils.pysignature(fn_type.dispatcher_type.dispatcher.py_func)
                )
            values = self.fold_call_args(selected, args, kws, vararg)
            call = self.build_recursive_call_values(fn_type, selected, values)
            self.store_var(target, call)
            return

        if isinstance(fn_value, dispatcher.Dispatcher):
            call = device_call(fn_value)
            self.store_var(target, call)
        elif isinstance(fn_value, ExternFunction):
            values = self.fold_call_args(fn_value.sig, args, kws, vararg)
            self.store_var(target, self.lower_call_external_function_values(fn_value, values))
        elif isinstance(fn_value, ExternMLIRLibraryFunction):
            values = self.fold_call_args(signature, args, kws, vararg)
            result = self.lower_call_external_mlir_library_function_values(
                fn_value, signature, values
            )
            self.store_var(target, result)
        elif fn.name in self.user_defined_functions:
            callee = self.user_defined_functions[fn.name]
            callOp = device_call(callee)
            self.store_var(target, callOp)
        elif overload_disp := self.context.get_overload_dispatcher(
            fn_type, signature, arg_types, kw_types
        ):
            receiver = None
            if signature.recvr and not isinstance(fn_value, DeferredLowering):
                receiver = (fn_type.this, fn_value)
            selected, values = self._fold_overload_call_values(
                overload_disp,
                implementation_signature,
                args,
                kws,
                vararg,
                receiver,
            )
            result = self.lower_overload_call_values(overload_disp, selected, values)
            self.store_var(target, result)
        elif getattr(fn_value, "__numba_cuda_mlir_jitable__", False):
            # Function marked by numba_cuda_mlir's @register_jitable.
            # Cache the dispatcher on the function to avoid recompilation.
            if not hasattr(fn_value, "_numba_cuda_mlir_device_dispatcher"):
                from numba_cuda_mlir import cuda

                fn_value._numba_cuda_mlir_device_dispatcher = cuda.jit(device=True)(fn_value)
            call = device_call(fn_value._numba_cuda_mlir_device_dispatcher)
            self.store_var(target, call)
        else:
            fn_module = getattr(fn_value, "__module__", "<unknown module>")
            fn_qualname = getattr(fn_value, "__qualname__", repr(fn_value))
            raise NotImplementedError(
                f"NotImplemented lowering call to {fn_value}\n"
                f"  function: {fn_qualname}\n"
                f"  module:   {fn_module}\n"
                f"  type(fn_value): {type(fn_value)}\n"
                f"  fn_type:  {fn_type}\n"
                f"  signature: {signature}"
            )

    def lower_arrayexpr_assign(self, target, func, args):
        """
        Lower NumPy universal function (ufunc) calls on arrays.

        When NumPy ufuncs like np.abs(array) or np.sqrt(array) are called,
        Numba routes them through this arrayexpr path instead of direct
        function calls. We look up the ufunc in our database and delegate
        to the appropriate MLIR lowering function.
        """
        trace("target: %s, func: %s, args: %s", target, func, args)

        # Import the ufunc database
        from numba_cuda_mlir.ufunc_db import (
            get_ufunc_lowering,
            is_supported_ufunc,
            get_supported_ufuncs,
        )

        # Check if this is a supported ufunc
        if not is_supported_ufunc(func):
            supported = get_supported_ufuncs()
            raise NotImplementedError(
                f"Ufunc {func.__name__ if hasattr(func, '__name__') else func} is not supported. "
                f"Supported ufuncs: {[f.__name__ for f in supported if hasattr(f, '__name__')]}"
            )

        # Get the lowering function and call it
        lowering_fn = get_ufunc_lowering(func)
        if lowering_fn is None:
            name = func.__name__ if hasattr(func, "__name__") else func
            raise NotImplementedError(f"Ufunc {name} is not supported.")
        signature = self.get_numba_type(target)(*(self.get_numba_type(arg) for arg in args))
        self._invoke_registered_builder(lowering_fn, target, signature, args)

    def _get_shared_address_space(self):
        return ir.Attribute.parse("#gpu.address_space<workgroup>")

    def _get_shared_memory_base(self, alignment=8):
        # Keep the base aligned even when individual byte arrays pack tightly.
        alignment = max(8, alignment)
        if self._shared_memory_base is None:
            mr_type = memref.MemRefType.get(
                shape=[ir.ShapedType.get_dynamic_size()],
                element_type=T.i8(),
                memory_space=self._get_shared_address_space(),
            )
            assert self.mlir_funcOp
            func_name = self.mlir_funcOp.operation.attributes["sym_name"].value
            name = f"__numba_cuda_mlir_dynamic_shared_{func_name}"
            with ir.InsertionPoint.at_block_begin(self.mlir_gpu_module.bodyRegion.blocks[0]):
                self._shared_memory_global = llvm.GlobalOp(
                    ir.Type.parse("!llvm.array<0 x i8>"),
                    name,
                    ir.Attribute.parse("#llvm.linkage<external>"),
                    addr_space=3,
                    alignment=alignment,
                )
            with ir.InsertionPoint.at_block_begin(self.mlir_funcOp.entry_block):
                ptr = llvm.mlir_addressof(llvm.PointerType.get(3), name)
                # Use inline PTX for both NVVM translation paths: the LLVM 7
                # bridge does not support the NVVM dynamic-smem-size op.
                size = llvm.inline_asm(
                    T.i32(), [], "mov.u32 $0, %dynamic_smem_size;", "=r", has_side_effects=True
                )
                size = arith.extui(T.i64(), size)
                desc = llvm.UndefOp(
                    ir.Type.parse(
                        "!llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>"
                    )
                ).result
                for position, value in (
                    ([0], ptr),
                    ([1], ptr),
                    ([2], arith.constant(T.i64(), 0)),
                    ([3, 0], size),
                    ([4, 0], arith.constant(T.i64(), 1)),
                ):
                    desc = llvm.insertvalue(desc, value, position)
                self._shared_memory_base = builtin.unrealized_conversion_cast([mr_type], [desc])
        elif alignment > self._shared_memory_global.alignment.value:
            self._shared_memory_global.alignment = ir.IntegerAttr.get(T.i64(), alignment)
        return self._shared_memory_base

    def _load_total_shared_memory_bytes(self):
        if self._total_shared_memory_bytes is None:
            mr_type = memref.MemRefType.get(shape=[1], element_type=T.index())
            assert self.mlir_funcOp
            with ir.InsertionPoint.at_block_begin(self.mlir_funcOp.entry_block):
                self._total_shared_memory_bytes = memref.alloca(
                    memref=mr_type, dynamic_sizes=[], symbol_operands=[]
                )
                zero = arith.constant(result=T.index(), value=0)
                memref.store(
                    value=zero,
                    memref=self._total_shared_memory_bytes,
                    indices=[index_of(0)],
                )

        return memref.load(memref=self._total_shared_memory_bytes, indices=[index_of(0)])

    def _store_total_shared_memory_bytes(self, value: ir.Value):
        self._load_total_shared_memory_bytes()
        memref.store(
            value=value,
            memref=self._total_shared_memory_bytes,
            indices=[index_of(0)],
        )

    def _aligned_shared_memory_offset(self, alignment):
        offset = self._load_total_shared_memory_bytes()
        alignment = index_of(alignment)
        return arith.muli(arith.ceildivui(offset, alignment), alignment)

    def _request_dynamic_shared_memory(self, mr_type: ir.MemRefType, alignment):
        bytes, element_alignment = get_type_storage_layout(mr_type.element_type)
        assert self.mlir_funcOp
        # Emit at the current insertion point: the entry block may
        # already have a terminator once the request appears after
        # control flow. The shared-memory base itself is still created
        # at the entry block's start by _get_shared_memory_base.
        bytes_op = arith.constant(result=T.index(), value=bytes)
        alignment = max(alignment, element_alignment)
        shm_base = self._get_shared_memory_base(alignment)
        total_shared_memory_bytes = self._aligned_shared_memory_offset(alignment)
        dynamic_shared_bytes = memref.dim(shm_base, index_of(0))
        # A preceding runtime allocation may exhaust the launch's window.
        # Clamp before subtracting so the unsigned extent cannot wrap.
        used_bytes = arith.minui(total_shared_memory_bytes, dynamic_shared_bytes)
        remaining_bytes = arith.subi(lhs=dynamic_shared_bytes, rhs=used_bytes)
        size = arith.divui(lhs=remaining_bytes, rhs=bytes_op)
        view = memref.view(
            result=mr_type,
            source=shm_base,
            byte_shift=total_shared_memory_bytes,
            sizes=[size],
        )
        # A zero-sized declaration views the remaining region without reserving
        # it. Repeated views alias; only runtime-sized allocations move the cursor.
        self._dynamic_shared_memory_values.append(view)
        return view

    def _is_dynamic_shared_memory(self, value: ir.Value) -> bool:
        return any(value == dynamic for dynamic in self._dynamic_shared_memory_values)

    def _request_runtime_sized_shared_memory(
        self, sizes: tuple[ir.Value, ...], mr_type: ir.MemRefType, alignment, *, byte_itemsize=None
    ):
        self.metadata["has_runtime_sized_shared_memory"] = True
        itemsize, element_alignment = get_type_storage_layout(mr_type.element_type)
        if byte_itemsize is not None:
            itemsize = byte_itemsize
        alignment = max(alignment, element_alignment)
        shm_base = self._get_shared_memory_base(alignment)
        start = self._aligned_shared_memory_offset(alignment)
        budget = memref.dim(shm_base, index_of(0))
        smallest_dim = sizes[0]
        for dim in sizes[1:]:
            smallest_dim = arith.minsi(smallest_dim, dim)
        negative = arith.cmpi(arith.CmpIPredicate.slt, smallest_dim, index_of(0))

        if itemsize == 0:
            # Zero-width strings retain their logical shape and consume no payload.
            too_large = negative
        else:
            # Divide capacity by each dimension before comparing. Multiplying
            # the device-provided dimensions first can wrap an index.
            remaining = arith.subi(budget, start)
            capacity = arith.divui(remaining, index_of(itemsize))
            for dim in sizes[1:]:
                capacity = arith.divui(capacity, arith.maxui(dim, index_of(1)))
            too_large = arith.cmpi(arith.CmpIPredicate.ugt, sizes[0], capacity)
            if len(sizes) > 1:
                nonempty = arith.cmpi(arith.CmpIPredicate.ne, smallest_dim, index_of(0))
                too_large = arith.ori(negative, arith.andi(nonempty, too_large))
        past_end = arith.cmpi(arith.CmpIPredicate.ugt, start, budget)
        on_failure = scf.IfOp(arith.ori(past_end, too_large))
        with ir.InsertionPoint(on_failure.then_block):
            llvm.inline_asm(None, [], "trap;", "~{memory}", has_side_effects=True)
            scf.yield_([])

        nbytes = index_of(itemsize)
        for dim in sizes:
            nbytes = arith.muli(nbytes, dim)
        view = memref.view(
            result=mr_type,
            source=shm_base,
            byte_shift=start,
            sizes=[nbytes] if byte_itemsize is not None else sizes,
        )
        self._store_total_shared_memory_bytes(arith.addi(start, nbytes))
        return view

    def _get_tuple_element_type(self, target_type):
        """Determine common element type for tuple, using int64 for integer index tuples."""
        if isinstance(target_type, types.Tuple):
            all_integer = all(
                isinstance(target_type.types[i], (types.Integer, types.IntegerLiteral))
                for i in range(target_type.count)
            )
            if all_integer:
                return types.int64, self.get_mlir_type(types.int64)

            mlir_element_type = self.get_mlir_type(target_type.types[0])
            all_same = all(
                self.get_mlir_type(target_type.types[i]) == mlir_element_type
                for i in range(1, target_type.count)
            )
            if not all_same:
                return types.int64, self.get_mlir_type(types.int64)
            return target_type.types[0], mlir_element_type
        else:
            assert isinstance(target_type, types.UniTuple), (
                f"Does not support building Memref type from Numba's tuple type {target_type}"
            )
            if isinstance(target_type.dtype, (types.Integer, types.IntegerLiteral)):
                return types.int64, self.get_mlir_type(types.int64)
            return target_type.dtype, self.get_mlir_type(target_type.dtype)

    def _coerce_tuple_item(self, item, common_numba_type, mlir_element_type):
        """Convert tuple item to common type, handling index variables specially."""
        item_value = self.load_var(item)
        return self.mlir_convert(item_value, self.get_mlir_type(common_numba_type))

    def lower_build_tuple_expr_assign(self, target, items):
        trace("target: %s, items: %s", target, items)
        for item in items:
            assert self.var_lowered(item), f"Item {item} not found in varmap."

        target_type = self.get_numba_type(target.name)
        if target_type.count != len(items):
            raise InternalCompilerError(
                f"Target type {target_type} has {target_type.count} elements, but {len(items)} items were provided."
            )

        values = [self.load_var(item) for item in items]
        for val, elem_type in zip(values, target_type):
            self.incref(elem_type, val)
        self.store_var(target, tuple(values))

    def _is_extension_cast(self, cast_impl):
        """True only for third-party extension casts (e.g. cuDF).

        Casts from numba.* use llvmlite APIs and are incompatible.
        Native casts are handled by their own lowering paths. Only extension
        casts (neither numba nor numba_cuda_mlir) follow the distinct
        (context, builder, fromty, toty, val) convention called here.
        """
        module = getattr(cast_impl, "__module__", "")
        return not (module.startswith("numba.") or module.startswith("numba_cuda_mlir."))

    def lower_cast(self, source_type, target_type, value):
        """Dispatch a type cast through the extension registry or fall back to MLIR conversion.

        Checks the cast registry for a third-party extension cast (registered
        via ``numba_cuda_mlir.extending.lower_cast``).  If one is found, it is invoked
        with the standard (context, builder, fromty, toty, val) convention.
        Otherwise, falls back to ``mlir_convert`` for built-in MLIR type
        conversions (e.g. int widening, float promotion).
        """
        # Optional type casts handled directly with LLVM struct ops.
        if isinstance(target_type, types.Optional):
            return self._cast_to_optional(source_type, target_type, value)
        if isinstance(source_type, types.Optional):
            return self._cast_from_optional(source_type, target_type, value)

        try:
            cast_impl = self.context._casts.find((source_type, target_type))
        except errors.NumbaNotImplementedError:
            cast_impl = None
        if cast_impl is not None and self._is_extension_cast(cast_impl):
            return cast_impl(self.context, self, source_type, target_type, value)
        if isinstance(source_type, types.BaseTuple) and isinstance(target_type, types.BaseTuple):
            return self._lower_tuple_cast(source_type, target_type, value)
        if isinstance(source_type, types.Array) and isinstance(target_type, types.Array):
            from numba_cuda_mlir.lowering_utilities import convert_array_storage

            return convert_array_storage(value, self.get_mlir_type(target_type), target_type.dtype)
        signed = get_conversion_signedness(source_type, target_type)
        return convert(value, self.get_mlir_type(target_type), signed=signed)

    def _tuple_element_types(self, tuple_type):
        if isinstance(tuple_type, types.UniTuple):
            return (tuple_type.dtype,) * tuple_type.count
        return tuple_type.types

    def _lower_tuple_cast(self, source_type, target_type, value):
        if not isinstance(value, tuple):
            raise InternalCompilerError(
                f"Cannot cast tuple value stored as {type(value)} from {source_type} "
                f"to {target_type}."
            )
        source_types = self._tuple_element_types(source_type)
        target_types = self._tuple_element_types(target_type)
        if len(source_types) != len(target_types) or len(value) != len(target_types):
            raise InternalCompilerError(
                f"Cannot cast tuple with mismatched arity from {source_type} to {target_type}."
            )
        result = []
        for source_elem_type, target_elem_type, elem in zip(source_types, target_types, value):
            if source_elem_type == target_elem_type:
                result.append(elem)
            else:
                result.append(self.lower_cast(source_elem_type, target_elem_type, elem))
        return tuple(result)

    def _materialize_type_token(self, target_type):
        if isinstance(target_type, types.DTypeSpec):
            return self._zero_value_for_type(self.get_mlir_type(target_type.dtype))
        raise InternalCompilerError(f"Cannot materialize type token for {target_type}.")

    def _materialize_static_dtype_attribute(self, target_type):
        if isinstance(target_type, types.DTypeSpec):
            return self._materialize_type_token(target_type)
        if isinstance(target_type, types.NoneType):
            return ir.NoneType.get()
        if isinstance(target_type, types.BaseTuple):
            return tuple(
                self._materialize_static_dtype_attribute(element_type)
                for element_type in self._tuple_element_types(target_type)
            )
        if isinstance(target_type, types.Literal):
            return self.lower_literal_if_needed(target_type.literal_value, target_type)
        raise InternalCompilerError(f"Cannot materialize static dtype attribute {target_type}.")

    def _zero_value_for_type(self, mlir_type):
        if isinstance(mlir_type, (ir.IntegerType, ir.IndexType)):
            return arith.constant(result=mlir_type, value=0)
        if isinstance(mlir_type, (ir.FloatType, ir.F16Type, ir.BF16Type)):
            return arith.constant(result=mlir_type, value=0.0)
        if isinstance(mlir_type, ir.ComplexType):
            zero = self._zero_value_for_type(mlir_type.element_type)
            return complex_dialect.create_(complex=mlir_type, real=zero, imaginary=zero)
        if isinstance(mlir_type, ir.VectorType):
            zero = self._zero_value_for_type(mlir_type.element_type)
            return vector_dialect.broadcast(mlir_type, zero)
        if isinstance(mlir_type, ir.MemRefType) and mlir_type.memory_space is None:
            desc = llvm.mlir_zero(res=memref_descriptor_type(mlir_type.rank))
            return builtin.unrealized_conversion_cast([mlir_type], [desc])
        if str(mlir_type).startswith("!llvm."):
            return llvm.mlir_undef(res=mlir_type)
        raise InternalCompilerError(f"Cannot materialize zero value for {mlir_type}.")

    def _cast_to_optional(self, source_type, target_type, value):
        """Cast T or NoneType to Optional(T)."""
        opt_mlir_type = self.get_mlir_type(target_type)
        i1 = ir.IntegerType.get_signless(1)
        if isinstance(source_type, types.NoneType):
            desc = llvm.UndefOp(opt_mlir_type).result
            desc = llvm.insertvalue(
                container=desc,
                value=arith.constant(i1, 0),
                position=ir.DenseI64ArrayAttr.get([1]),
            )
            return desc
        inner_value = value
        if source_type != target_type.type:
            inner_value = self.mlir_convert(value, self.get_mlir_type(target_type.type))
        desc = llvm.UndefOp(opt_mlir_type).result
        desc = llvm.insertvalue(
            container=desc,
            value=inner_value,
            position=ir.DenseI64ArrayAttr.get([0]),
        )
        desc = llvm.insertvalue(
            container=desc,
            value=arith.constant(i1, 1),
            position=ir.DenseI64ArrayAttr.get([1]),
        )
        return desc

    def _cast_from_optional(self, source_type, target_type, value):
        """Cast Optional(T) to T (unwrap, assuming valid)."""
        inner_mlir_type = self.get_mlir_type(source_type.type)
        data = llvm.extractvalue(inner_mlir_type, value, [0])
        if source_type.type != target_type:
            data = self.mlir_convert(data, self.get_mlir_type(target_type))
        return data

    def get_getattr_builder(self, target, value, attr):
        target_type = self.get_numba_type(target.name)
        value_type = self.get_numba_type(value.name)
        trace("target_type=%s, value_type=%s, attr=%s", target_type, value_type, attr)
        try:
            if builder := self.context.get_getattr(value_type, attr):
                return builder
        except NotImplementedError:
            # No registered builder - will be handled by explicit lowering in lower_getattr_assign
            pass
        return None

    def lower_getattr_assign(self, target, value, attr):
        target_type = self.get_numba_type(target.name)
        value_type = self.get_numba_type(value.name)
        trace("target_type=%s, value_type=%s, attr=%s", target_type, value_type, attr)

        if builder := self.get_getattr_builder(target, value, attr):
            builder(self.context, self, target, value, attr)
            return

        if isinstance(target_type, types.BoundFunction):
            self.store_var(target, self.load_var(value))
            return

        if isinstance(value_type, types.Module):
            pymod = value_type.pymod
            real_attr = getattr(pymod, attr)
            self.store_var(target, real_attr)
            trace(
                "getattr stored %s = %s (%s, %s)",
                target.name,
                real_attr,
                pymod.__name__,
                attr,
            )
            return

        # Handle array.ctypes - returns an ArrayCTypes wrapper
        if isinstance(value_type, types.Array) and attr == "ctypes":
            # In MLIR, we just pass through the memref - the ArrayCTypes is a
            # wrapper type that we handle specially when accessing .data
            array_value = self.load_var(value)
            self.store_var(target, array_value)
            return

        # Handle ArrayCTypes.data - extract data pointer as integer
        if isinstance(value_type, types.ArrayCTypes) and attr == "data":
            # Get the underlying array/memref
            array_value = self.load_var(value)
            result = llvm.ptrtoint(T.i64(), memref_data_pointer(array_value))
            self.store_var(target, result)
            return

        # Handle EnumClass.member - return the constant value of the enum member
        if isinstance(value_type, types.EnumClass):
            member = getattr(value_type.instance_class, attr)
            dtype = value_type.dtype
            mlir_type = to_mlir_type(dtype)
            const = arith.constant(mlir_type, member.value)
            self.store_var(target, const)
            return

        if isinstance(value_type, types.DType) and attr == "type":
            self.store_var(target, self._materialize_type_token(target_type))
            return

        if isinstance(value_type, types.DType) and attr in {
            "alignment",
            "base",
            "byteorder",
            "char",
            "hasobject",
            "isalignedstruct",
            "isbuiltin",
            "isnative",
            "itemsize",
            "kind",
            "name",
            "names",
            "num",
            "shape",
            "str",
        }:
            self.store_var(target, self._materialize_static_dtype_attribute(target_type))
            return

        if (field_idx := self._get_struct_field_index(value_type, attr)) is not None:
            struct_val = self.load_var(value)
            result = llvm.extractvalue(
                res=self.get_mlir_type(target_type),
                container=struct_val,
                position=ir.DenseI64ArrayAttr.get([field_idx]),
            )
            self.incref(target_type, result)
            self.store_var(target, result)
            return

        if isinstance(value_type, types.BaseNamedTuple) and attr in value_type.fields:
            index = value_type.fields.index(attr)
            result = self.load_var(value)[index]
            self.incref(target_type, result)
            self.store_var(target, result)
            return

        # Handle record array field access: arr.field -> strided array view
        if isinstance(value_type, types.Array) and isinstance(value_type.dtype, types.Record):
            record_type = value_type.dtype
            if attr in record_type.fields:
                self._lower_record_array_field_view(target, value, attr)
                return

        raise NotImplementedError(f"getattr({value_type}, {attr=})")

    def lower_setattr(self, setattr_inst):
        """
        target.attr = value

        This handles struct field modification using LLVM insertvalue
        and union variant modification using bitcast.
        """
        trace("setattr_inst: %s", setattr_inst)
        target = setattr_inst.target
        attr = setattr_inst.attr
        value = setattr_inst.value

        target_type = self.get_numba_type(target.name)
        value_type = self.get_numba_type(value.name)
        trace(
            "lower_setattr: %s.%s = %s, target_type=%s",
            target.name,
            attr,
            value.name,
            target_type,
        )

        # Check registry for setattr implementation (e.g., Record types)
        try:
            # get_setattr expects (attr, sig) where sig has (target_type, value_type)
            setattr_sig = types.void(target_type, value_type)
            if builder := self.context.get_setattr(attr, setattr_sig):
                builder(self, [target, value])
                return
        except NotImplementedError:
            pass

        # Handle AggregateType (struct) setattr
        if isinstance(target_type, AggregateType):
            # Check if this is a bitfield
            if attr in target_type.field_layout and target_type.field_layout[attr].get(
                "is_bitfield", False
            ):
                # This is a bitfield - use shift/mask operations
                field_info = target_type.field_layout[attr]
                bit_offset = field_info["bit_offset"]
                bit_width = field_info["bit_width"]

                trace(f"Bitfield setattr: {attr} at bit_offset={bit_offset}, bit_width={bit_width}")

                # Load the current struct value
                struct_value = self.load_var(target)

                # Get the storage type for this bitfield struct
                storage_type = target_type.get_bitfield_storage_type()

                # Extract the storage field at position 0
                storage_mlir_type = self.get_mlir_type(storage_type)
                storage_value = llvm.extractvalue(
                    res=storage_mlir_type,
                    container=struct_value,
                    position=ir.DenseI64ArrayAttr.get([0]),
                )

                # Load the new value
                new_value = self.load_var(value)

                # Convert to storage type if needed
                new_value = convert(new_value, storage_mlir_type)

                # Create clear mask using MLIR operations to avoid Python integer overflow
                # clear_mask = ~(((1 << bit_width) - 1) << bit_offset)

                # Create field mask: (1 << bit_width) - 1
                one = arith.constant(result=storage_mlir_type, value=1)
                bit_width_const = arith.constant(result=storage_mlir_type, value=bit_width)
                field_mask = arith.shli(one, bit_width_const)
                field_mask = arith.subi(field_mask, one)

                # Compute bit_offset_const once if needed (reused for both mask and value shifting)
                bit_offset_const = (
                    arith.constant(result=storage_mlir_type, value=bit_offset)
                    if bit_offset > 0
                    else None
                )

                # Shift the mask to the correct position
                if bit_offset_const:
                    shifted_mask = arith.shli(field_mask, bit_offset_const)
                else:
                    shifted_mask = field_mask

                # Invert to get clear mask (NOT operation)
                all_ones = arith.constant(result=storage_mlir_type, value=-1)
                clear_mask_mlir = arith.xori(shifted_mask, all_ones)

                # Clear the bits
                cleared_storage = arith.andi(storage_value, clear_mask_mlir)

                # Shift new value to correct position
                if bit_offset_const:
                    shifted_value = arith.shli(new_value, bit_offset_const)
                else:
                    shifted_value = new_value

                # OR with cleared storage
                updated_storage = arith.ori(cleared_storage, shifted_value)

                # Insert back into struct
                updated_struct = llvm.insertvalue(
                    container=struct_value,
                    value=updated_storage,
                    position=ir.DenseI64ArrayAttr.get([0]),
                )

                self.store_var(target, updated_struct)
                trace("Stored bitfield '%s' back to %s", attr, target.name)
                return

            # Regular field (not a bitfield) - use field_layout
            if attr not in target_type.field_layout:
                available_fields = list(target_type.field_layout.keys())
                raise AttributeError(
                    f"Struct type '{target_type.name}' has no field '{attr}'. "
                    f"Available fields: {available_fields}"
                )

            # Get field info from field_layout (single source of truth)
            field_info = target_type.field_layout[attr]
            field_index = field_info["field_index"]
            field_type = field_info["underlying_type"]

            # Load the current struct value
            struct_value = self.load_var(target)
            # Load the new field value
            new_field_value = self.load_var(value)

            # Get the expected field type and convert the value to match
            field_mlir_type = self.get_mlir_type(field_type)

            # Convert the value to the correct type if needed
            new_field_value = self.mlir_convert(new_field_value, field_mlir_type)

            # Use LLVM insertvalue to create a new struct with the modified field
            updated_struct = llvm.insertvalue(
                container=struct_value,
                value=new_field_value,
                position=ir.DenseI64ArrayAttr.get([field_index]),
            )

            # Store the updated struct back to the target variable
            self.store_var(target, updated_struct)
            trace(
                "Stored updated struct with field '%s' (index %s) back to %s",
                attr,
                field_index,
                target.name,
            )
            return

        # Handle UnionType (union) setattr
        if isinstance(target_type, UnionType):
            # Find the variant type
            variant_type = target_type.get_variant_type(attr)
            if variant_type is None:
                raise AttributeError(
                    f"Union type '{target_type.name}' has no variant '{attr}'. "
                    f"Available variants: {[v[0] for v in target_type.variants]}"
                )

            # Load the new value
            new_value = self.load_var(value)

            # Get the union storage type
            union_mlir_type = self.get_mlir_type(target_type)

            # Check if variant is a struct
            if isinstance(variant_type, AggregateType):
                # For structs, extract each field and pack into integer
                union_value = arith.constant(result=union_mlir_type, value=0)

                # Check if this is a bitfield struct
                if variant_type.is_bitfield_struct:
                    # Bitfield struct: struct has a single storage field at position 0
                    # Just extract the storage field and use it as the union value

                    # Get the storage type for this bitfield struct
                    storage_type = variant_type.get_bitfield_storage_type()

                    storage_mlir_type = self.get_mlir_type(storage_type)

                    # Extract storage field from struct (position 0 - the only field)
                    storage_value = llvm.extractvalue(
                        res=storage_mlir_type,
                        container=new_value,
                        position=ir.DenseI64ArrayAttr.get([0]),
                    )

                    # Extend/truncate to union storage size if needed
                    union_value = convert(storage_value, union_mlir_type)
                else:
                    # Regular (non-bitfield) struct: use field_layout for everything
                    for field_info in variant_type.field_layout.values():
                        # Get field info from field_layout (single source of truth)
                        field_index = field_info["field_index"]
                        field_type = field_info["underlying_type"]
                        bit_offset = field_info["bit_offset"]

                        # Extract field from struct
                        field_value = llvm.extractvalue(
                            res=self.get_mlir_type(field_type),
                            container=new_value,
                            position=ir.DenseI64ArrayAttr.get([field_index]),
                        )

                        # Extend to union storage size if needed
                        field_mlir_type = self.get_mlir_type(field_type)
                        extended = convert(field_value, union_mlir_type)

                        # Shift to correct position
                        if bit_offset > 0:
                            shift_amount = arith.constant(result=union_mlir_type, value=bit_offset)
                            shifted = arith.shli(extended, shift_amount)
                        else:
                            shifted = extended

                        # OR into union value
                        union_value = arith.ori(union_value, shifted)
            else:
                # For primitive types, bitcast works
                union_value = convert(new_value, union_mlir_type)

            # Store the casted value back to the union
            self.store_var(target, union_value)
            trace("Packed value into union storage and stored in %s.%s", target.name, attr)
            return

        raise NotImplementedError(
            f"NotImplemented lowering setattr for {target.name}.{attr} = {value.name} (type: {target_type})"
        )

    def lower_setitem(self, setitem_inst):
        """
        target[index] = value
        """
        trace("setitem_inst: %s", setitem_inst)
        target = setitem_inst.target
        index = getattr(setitem_inst, "index_var", None)
        if index is None:
            index = setitem_inst.index
        value = setitem_inst.value
        index_type = self._call_argument_type(index)
        arg_types = (self.get_numba_type(target), index_type, self.get_numba_type(value))
        signature = self.fndesc.calltypes.get(setitem_inst, types.none(*arg_types))
        if builder := self.get_registered_builder(operator.setitem, signature):
            self._invoke_registered_builder(
                builder, target, signature, (target, index, value), store=False
            )
            return
        # If value is Optional, unwrap it and retry with the inner type.
        value_type = arg_types[-1]
        if isinstance(value_type, types.Optional):
            sig2 = signature.replace(args=(*signature.args[:-1], value_type.type))
            if builder := self.get_registered_builder(operator.setitem, sig2):
                self._invoke_registered_builder(
                    builder, target, sig2, (target, index, value), store=False
                )
                return
        raise NotImplementedError(
            f"lowering setitem {setitem_inst} with types {arg_types}: no registered setitem builder"
        )

    def lower_branch(self, branch_inst):
        """
        branch cond, truebr, falsebr
        """
        trace("branch_inst: %s", branch_inst)
        cond = branch_inst.cond
        truebr = branch_inst.truebr
        falsebr = branch_inst.falsebr

        assert self.var_lowered(cond), f"Condition {cond} not found in varmap."
        assert truebr in self.blkmap, f"truebr {truebr} not found in blkmap"
        assert falsebr in self.blkmap, f"falsebr {falsebr} not found in blkmap"

        cf.cond_br(
            condition=self.load_var(cond),
            true_dest_operands=[],
            false_dest_operands=[],
            true_dest=self.blkmap[truebr],
            false_dest=self.blkmap[falsebr],
        )

    def lower_jump(self, jump_inst):
        """
        jump target
        """
        trace("jump_inst=%s", jump_inst)
        target = jump_inst.target

        assert target in self.blkmap, f"target {target} not found in self.blkmap"

        cf.br(dest_operands=[], dest=self.blkmap[target])

    def _decref_if_assigned_multi(self, name, var_type):
        """Decref a multi-assign variable by loading from its stack slot,
        then zero-filling the slot to prevent double-free on subsequent dels."""
        slot = self.varmap[name]
        self._decref_stack_slot(var_type, slot)

    def _decref_stack_slot(self, var_type, slot):
        if isinstance(var_type, types.BaseTuple):
            assert isinstance(slot, tuple)
            for elem_type, elem_slot in zip(self._tuple_element_types(var_type), slot):
                if self.nrt.type_has_nrt_meminfo(elem_type):
                    self._decref_stack_slot(elem_type, elem_slot)
            return

        mlir_type = self.get_mlir_type(var_type)
        if isinstance(slot.type, MemRefType):
            old = memref.load(memref=slot, indices=[index_of(0)])
        else:
            old = llvm.load(res=mlir_type, addr=slot)
        self.decref(var_type, old)
        null = llvm.mlir_zero(res=mlir_type)
        if isinstance(slot.type, MemRefType):
            memref.store(value=null, memref=slot, indices=[index_of(0)])
        else:
            llvm.store(null, slot)

    def _decref_if_assigned_once(self, name, var_type):
        """Decref a single-assign variable directly from the varmap value."""
        value = self.varmap[name]
        if isinstance(value, ir.Value):
            self.decref(var_type, value)
        elif isinstance(value, tuple) and isinstance(var_type, types.BaseTuple):
            for elem_val, elem_type in zip(value, var_type):
                if isinstance(elem_val, ir.Value):
                    self.decref(elem_type, elem_val)

    def lower_del(self, del_inst):
        """
        del value -- decref the variable if it has NRT meminfo.
        """
        name = del_inst.value
        if name not in self.fndesc.typemap:
            return
        var_type = self.fndesc.typemap[name]
        if not self.nrt.type_has_nrt_meminfo(var_type):
            return
        if name not in self.varmap:
            return

        if name in self.var_assign_count and self.var_assign_count[name] > 1:
            self._decref_if_assigned_multi(name, var_type)
        else:
            self._decref_if_assigned_once(name, var_type)

    def concretize_tuple(self, value: tuple[ir.Value, ...] | ir.Value) -> ir.Value:
        """
        We try to delay concretization of Python types as long as possible; this
        concretizes tuples whos element types are already values.

        Returns (storage, uses_llvm) when called via concretize_tuple_ex,
        or just storage for backward compat.
        """
        if isinstance(value, ir.Value):
            return value
        if not all(isinstance(x, ir.Value) for x in value):
            raise InternalCompilerError(f"Tuple {value} contains non-MLIR values: {value=}.")
        dtype = value[0].type
        if _is_valid_memref_element_type(dtype):
            with self.alloca_insertion_point():
                mr_type = T.memref(len(value), element_type=dtype)
                mr = memref.alloca(memref=mr_type, dynamic_sizes=[], symbol_operands=[])
            for i, v in enumerate(value):
                memref.store(value=ir.Value(v), memref=ir.Value(mr), indices=[index_of(i)])
            return mr
        else:
            GEP_DYNAMIC = -2147483648
            arr_ty = llvm.ArrayType.get(dtype, len(value))
            with self.alloca_insertion_point():
                ptr = self.alloca(arr_ty, count=1)
            for i, v in enumerate(value):
                elem_ptr = llvm.getelementptr(
                    llvm.PointerType.get(),
                    ptr,
                    [i64_of(i)],
                    [GEP_DYNAMIC],
                    dtype,
                    None,
                )
                llvm.store(value=v, addr=elem_ptr)
            return ptr

    def concretize_tuple_ex(self, value: tuple[ir.Value, ...] | ir.Value):
        """Like concretize_tuple but also returns whether LLVM storage was used."""
        if isinstance(value, ir.Value):
            return value, False
        if not all(isinstance(x, ir.Value) for x in value):
            raise InternalCompilerError(f"Tuple {value} contains non-MLIR values: {value=}.")
        dtype = value[0].type
        uses_llvm = not _is_valid_memref_element_type(dtype)
        storage = self.concretize_tuple(value)
        return storage, uses_llvm

    def lower_return(self, return_inst):
        """
        return value
        """
        trace("return_inst=%s", return_inst)
        value = return_inst.value
        value_type = self.get_numba_type(value.name)
        return_ctor = gpu.ReturnOp if isinstance(self.mlir_funcOp, gpu.GPUFuncOp) else func.ReturnOp
        if isinstance(value_type, types.NoneType) or isinstance(
            self.get_return_type(value_type), ir.NoneType
        ):
            return_ctor([])
        else:
            value = self.load_var(value)
            if isinstance(value_type, types.DTypeSpec) and isinstance(value, types.Type):
                value = self._materialize_type_token(value_type)
            value = self.as_return(value_type, value)
            if isinstance(value, tuple):
                # A ``None`` leaf has no result slot; see ``_flatten_type``.
                return_ctor(self._flatten_abi_operands(value_type, value))
            else:
                return_ctor([value])

    def _unwrap_mlir_value(self, value):
        if isinstance(value, ir.OpView):
            return value.result
        if isinstance(value, ir.Value):
            return value
        return None

    def _need_deferred_debug_emission(self, value_type):
        return isinstance(
            value_type,
            (types.Complex, ir.ComplexType, ir.MemRefType),
        )

    def _array_itemsize_bytes(self, numba_type):
        return storage_itemsize_bytes(numba_type)

    def _build_array_debug_descriptor(self, array_value, numba_type):
        if not isinstance(array_value.type, MemRefType):
            return None

        ndim = numba_type.ndim
        itemsize = self._array_itemsize_bytes(numba_type)
        i64 = T.i64()
        ptr_type = llvm.PointerType.get()
        array_fields = ArrayModel.get_members(numba_type)

        def descriptor_field_type(field_type):
            if isinstance(field_type, (types.MemInfoPointer, types.PyObject, types.CPointer)):
                return "ptr"
            if isinstance(field_type, types.Integer):
                return "i64"
            if isinstance(field_type, types.UniTuple):
                return f"array<{field_type.count} x i64>"
            return None

        struct_members = [descriptor_field_type(field_type) for _, field_type in array_fields]
        if any(field_type is None for field_type in struct_members):
            return None
        struct_members = ", ".join(struct_members)
        struct_type = ir.Type.parse(f"!llvm.struct<({struct_members})>")
        array_type = ir.Type.parse(f"!llvm.array<{ndim} x i64>")

        i64c = lambda value: arith.constant(i64, value)
        ins = lambda container, value, *position: llvm.insertvalue(
            container=container,
            value=value,
            position=ir.DenseI64ArrayAttr.get(list(position)),
        )

        md = memref.extract_strided_metadata(array_value)
        data_ptr = memref_data_pointer(array_value)

        nitems = i64c(1)
        shape = llvm.UndefOp(array_type).result
        strides = llvm.UndefOp(array_type).result
        from numba_cuda_mlir.array_storage import ArrayStorageLayout

        unit_bytes = ArrayStorageLayout(numba_type).unit_bytes
        for i in range(ndim):
            extent = convert(md[2 + i], i64)
            stride = convert(md[2 + ndim + i], i64)
            byte_stride = arith.muli(stride, i64c(unit_bytes))
            nitems = arith.muli(nitems, extent)
            shape = ins(shape, extent, i)
            strides = ins(strides, byte_stride, i)

        null_ptr = llvm.mlir_zero(res=ptr_type)
        desc = llvm.UndefOp(struct_type).result
        field_values = {
            "meminfo": null_ptr,
            "parent": null_ptr,
            "nitems": nitems,
            "itemsize": i64c(itemsize),
            "data": data_ptr,
            "shape": shape,
            "strides": strides,
        }
        for i, (field_name, _) in enumerate(array_fields):
            field_value = field_values.get(field_name)
            if field_value is None:
                return None
            desc = ins(desc, field_value, i)
        return desc

    def _llvm_struct_type(self, elem_types):
        return ir.Type.parse(f"!llvm.struct<({', '.join(str(t) for t in elem_types)})>")

    def _build_llvm_aggregate_value(self, aggregate_type, elems, elem_types):
        if len(elems) != len(elem_types):
            return None

        aggregate = llvm.UndefOp(aggregate_type).result
        for i, (elem, elem_type) in enumerate(zip(elems, elem_types, strict=True)):
            elem = self.mlir_convert(elem, elem_type)
            aggregate = llvm.insertvalue(
                container=aggregate,
                value=elem,
                position=ir.DenseI64ArrayAttr.get([i]),
            )
        return aggregate

    def _materialize_tuple_value(self, value, numba_type):
        if len(value) != numba_type.count:
            return None

        elems = []
        for elem in value:
            elem = self._unwrap_mlir_value(elem)
            if elem is None:
                return None
            elems.append(elem)

        if isinstance(numba_type, types.UniTuple):
            elem_types = [self.get_mlir_type(numba_type.dtype)] * numba_type.count
            if any(self._need_deferred_debug_emission(t) for t in elem_types):
                return None
            aggregate_type = ir.Type.parse(f"!llvm.array<{numba_type.count} x {elem_types[0]}>")
        else:
            elem_types = [self.get_mlir_type(t) for t in numba_type.types]
            if any(self._need_deferred_debug_emission(t) for t in elem_types):
                return None
            aggregate_type = self._llvm_struct_type(elem_types)

        return self._build_llvm_aggregate_value(aggregate_type, elems, elem_types)

    def _emit_dbg_value(self, var_name, value):
        """Emit llvm.intr.dbg.value for a local scalar variable if full debug is on.

        Scalar function arguments (except booleans) and supported aggregate locals
        are described via dbg.declare on stack storage for a stable debug location,
        while scalar locals use dbg.value.
        """
        if (
            not self._debug_full
            or self._di_builder is None
            or not self._di_builder.valid
            or var_name.startswith("$")
        ):
            return
        # Numba SSA renames: foo.1, foo.2, etc. Map back to the user name.
        base_name = self._canonical_dbg_var_name(var_name)
        if base_name in self._poly_dbg_types:
            return
        var_attr = self._di_builder.di_local_vars.get(base_name)
        if var_attr is None:
            return
        numba_type = self._get_numba_type_for_dbg_var(var_name)
        if self._need_deferred_debug_emission(numba_type):
            return
        if isinstance(numba_type, types.BaseTuple) and isinstance(value, tuple):
            aggregate = self._materialize_tuple_value(value, numba_type)
            if aggregate is not None:
                self._emit_dbg_declare(base_name, aggregate, var_attr, volatile=True)
            return
        mlir_value = self._unwrap_mlir_value(value)
        if mlir_value is None:
            return
        if isinstance(numba_type, types.Record):
            llvm.intr_dbg_declare(
                mlir_value,
                var_attr,
                location_expr=self._di_builder.di_expression,
            )
            return
        if isinstance(numba_type, types.Array):
            match mlir_value.type:
                case llvm.PointerType():
                    llvm.intr_dbg_declare(
                        mlir_value,
                        var_attr,
                        location_expr=self._di_builder.di_expression,
                    )
                case MemRefType():
                    descriptor = self._build_array_debug_descriptor(mlir_value, numba_type)
                    if descriptor is not None:
                        self._emit_dbg_declare(base_name, descriptor, var_attr, volatile=True)
            return
        # Index-typed, such as memref.dim yields for `arr.shape[k]` and `arr.size`, needs to
        # cast to the integer width the DI variable was declared with.
        if isinstance(mlir_value.type, ir.IndexType):
            if not isinstance(numba_type, types.Integer):
                return
            mlir_value = arith.index_cast(out=self.get_mlir_type(numba_type), in_=mlir_value)
        is_boolean = isinstance(numba_type, types.Boolean)
        if not is_boolean:
            # Use dbg.declare on a volatile slot, except for booleans which use
            # dbg.value to avoid a known NVVM crash.  dbg.value describes a
            # value at a point, which NVVM lowers to a range-limited
            # .debug_loc entry that does not cover the kernel entry
            # breakpoint, so the debugger reports the variable as optimized
            # out even at opt=False.
            self._emit_dbg_declare(base_name, mlir_value, var_attr, volatile=True)
        else:
            llvm.intr_dbg_value(
                mlir_value,
                var_attr,
                location_expr=self._di_builder.di_expression,
            )

    def _emit_dbg_declare(self, var_name, value, var_attr, volatile=False):
        """Emit llvm.intr.dbg.declare for a value materialized in stack storage.

        Pass volatile to keep the slot: a promotable one leaves the variable
        with a register location that the debugger may not be able to resolve.

        A source variable gets one slot, reused by later assignments. Numba's
        SSA versions (``c``, ``c.1``) collapse to a single DILocalVariable, and
        dbg.declare names an address for the whole scope rather than for a PC
        range, so a second declare at a second address is not an update -- a
        consumer keeps one location and the debugger then reads a stale slot.
        Variables whose versions differ in type are filtered earlier by
        ``_poly_dbg_types``; the type guard below is a backstop.
        """
        slot, slot_type = self._dbg_decl_slots.get(var_name, (None, None))
        if slot is not None:
            if slot_type == value.type:
                llvm.store(value, slot, volatile_=volatile)
            return
        alloca_ptr = self.alloca(value.type)
        llvm.store(value, alloca_ptr, volatile_=volatile)
        self._dbg_decl_slots[var_name] = (alloca_ptr, value.type)
        llvm.intr_dbg_declare(
            alloca_ptr,
            var_attr,
            location_expr=self._di_builder.di_expression,
        )

    def get_loc(self, loc):
        lineinfo = loc
        if not lineinfo.col:
            lineinfo.col = 0
        return lineinfo

    def load_vars(self, vars: Sequence[numba_ir.Var]) -> list[ir.Value]:
        """
        Load the values from the given numba variables.
        """
        return [self.load_var(v) for v in vars]

    def load_var(self, var: numba_ir.Var):
        result = self._load_var(var)
        numba_type = self.get_numba_type(var.name)
        result = self.lower_literal_if_needed(result, numba_type)
        return result

    def _load_stack_slot(self, var_type, slot):
        if isinstance(var_type, types.BaseTuple):
            assert isinstance(slot, tuple)
            return tuple(
                self._load_stack_slot(elem_type, elem_slot)
                for elem_type, elem_slot in zip(self._tuple_element_types(var_type), slot)
            )

        if isinstance(slot.type, MemRefType):
            trace("")
            index = index_of(0)
            trace("index=%s", index)
            loadOp = memref.load(memref=slot, indices=[index])
            trace("loadOp=%s", loadOp)
            return self.from_storage(var_type, loadOp)

        trace("Loading %s from LLVM stack slot", type(var_type).__name__)
        stored = llvm.load(res=self.get_storage_type(var_type), addr=slot)
        return self.from_storage(var_type, stored)

    def _load_var(self, var: numba_ir.Var) -> Any:
        """
        Load the value from the given numba variable.
        """
        trace("var=%s", var)
        if isinstance(var, (list, tuple)):
            return [self.load_var(v) for v in var]

        assert self.var_lowered(var), f"Var {var.name} not found in varmap."

        if self._is_poly_debug_var(var.name):
            return self._load_poly_debug_var(var.name)

        if var.name in self.var_assign_count and self.var_assign_count[var.name] > 1:
            # if variable is stack allocated (multiple assigned),
            # load the variable from stack
            var_type = self.get_numba_type(var.name)
            slot = self.varmap[var.name]

            # UniTuple multi-assign uses a packed memref; heterogeneous
            # BaseTuple multi-assign uses per-element stack slots.
            if isinstance(var_type, types.UniTuple) and not isinstance(slot, tuple):
                return tuple(
                    self.from_storage(
                        var_type.dtype, memref.load(memref=slot, indices=[index_of(i)])
                    )
                    for i in range(var_type.count)
                )

            return self._load_stack_slot(var_type, slot)
        elif var.name in self._debug_forced_alloca:
            # variable forced to memref.alloca for debug info.
            return memref.load(memref=self.varmap[var.name], indices=[index_of(0)])
        else:
            trace("")
            # the variable is promoted to register,
            # load the value from varmap
            return self.varmap[var.name]

    def _is_poly_debug_var(self, var_name):
        base_name = self._canonical_dbg_var_name(var_name)
        return base_name in self._poly_dbg_alloca

    def _poly_dbg_byte_ptr(self, slot, offset_bytes):
        """Return a byte pointer at a dynamic offset within a polymorphic slot."""
        return llvm.getelementptr(
            llvm.PointerType.get(),
            slot,
            [i64_of(offset_bytes)],
            [_GEP_DYNAMIC_INDEX],
            T.i8(),
            None,
        )

    def _poly_dbg_payload_offset_bytes(self, numba_type):
        size_bits = mlir_debuginfo._type_size_bits(numba_type)
        return size_bits // mlir_debuginfo._BYTE_SIZE_BITS

    def _load_poly_debug_var(self, var_name):
        base_name = self._canonical_dbg_var_name(var_name)
        slot = self._poly_dbg_alloca[base_name]
        numba_type = self._get_numba_type_for_dbg_var(var_name)
        offset_bytes = self._poly_dbg_payload_offset_bytes(numba_type)
        return llvm.load(
            res=self.get_mlir_type(numba_type),
            addr=self._poly_dbg_byte_ptr(slot, offset_bytes),
        )

    def _store_poly_dbg_var(self, var_name, value):
        base_name = self._canonical_dbg_var_name(var_name)
        union_type = self._poly_dbg_types[base_name]
        slot = self._poly_dbg_alloca[base_name]
        numba_type = mlir_debuginfo._strip_literal_type(self._get_numba_type_for_dbg_var(var_name))
        tag = union_type.get_type_tag(numba_type)
        offset_bytes = self._poly_dbg_payload_offset_bytes(numba_type)
        mlir_value = self._unwrap_mlir_value(value)
        target_type = self.get_mlir_type(numba_type)
        if mlir_value.type != target_type:
            mlir_value = self.mlir_convert(mlir_value, target_type)
        # Store the active variant tag first, then the variant's value at its
        # size-based payload offset in the shared canonical slot.
        llvm.store(value=arith.constant(T.i8(), tag), addr=self._poly_dbg_byte_ptr(slot, 0))
        llvm.store(value=mlir_value, addr=self._poly_dbg_byte_ptr(slot, offset_bytes))

    def _store_stack_slot(self, var_type, slot, value):
        if isinstance(var_type, types.BaseTuple):
            assert isinstance(slot, tuple)
            assert isinstance(value, (tuple, list))
            for elem_type, elem_slot, elem_value in zip(
                self._tuple_element_types(var_type), slot, value
            ):
                self._store_stack_slot(elem_type, elem_slot, elem_value)
            return

        if isinstance(var_type, types.Optional) and not isinstance(value, (ir.Value, ir.OpView)):
            value = self._cast_to_optional(types.NoneType("none"), var_type, None)

        if self.nrt.type_has_nrt_meminfo(var_type) and isinstance(value, ir.Value):
            if isinstance(slot.type, MemRefType):
                old = self.from_storage(var_type, memref.load(memref=slot, indices=[index_of(0)]))
            else:
                old_stored = llvm.load(res=self.get_storage_type(var_type), addr=slot)
                old = self.from_storage(var_type, old_stored)
            self.decref(var_type, old)

        stored_value = (
            self.as_storage(var_type, value)
            if isinstance(value, (ir.Value, RangeObject))
            else value
        )
        if isinstance(slot.type, MemRefType):
            memref.store(value=stored_value, memref=slot, indices=[index_of(0)])
        else:
            trace("Storing %s to LLVM stack slot", type(var_type).__name__)
            llvm.store(value=stored_value, addr=slot)

    def store_var(self, var, value):
        """
        Store the value (MLIR Op) into the given variable.
        """
        trace("var=%s value=%s", var, value)
        if self._debug_full:
            base_name = self._canonical_dbg_var_name(var.name)
            if self._poly_dbg_alloca.get(base_name) is not None:
                self._store_poly_dbg_var(var.name, value)
                return
        if var.name in self.var_assign_count and self.var_assign_count[var.name] > 1:
            # if variable is stack allocated (multiple assigned),
            # store the value to stack
            assert self.var_lowered(var), f"Stack allocated var {var.name} not found in varmap."

            slot = self.varmap[var.name]
            var_type = self.get_numba_type(var.name)

            # UniTuple multi-assign uses a packed memref; heterogeneous
            # BaseTuple multi-assign uses per-element stack slots.
            if isinstance(var_type, types.UniTuple) and not isinstance(slot, tuple):
                assert isinstance(value, (tuple, list))
                for i, elem in enumerate(value):
                    stored = self.as_storage(var_type.dtype, elem)
                    memref.store(value=stored, memref=slot, indices=[index_of(i)])
                return

            self._store_stack_slot(var_type, slot, value)
        else:
            # the value can be safely stored in register,
            # register the value in varmap
            assert not self.var_lowered(var) or isinstance(
                self.get_numba_type(var.name), types.BaseTuple
            ), f"Var {var.name} already defined in varmap."
            numba_type = self._get_numba_type_for_dbg_var(var.name)
            if (
                self._debug_full
                and isinstance(numba_type, types.Complex)
                and isinstance(value, (ir.Value, ir.OpView))
            ):
                # Force single-assign complex vars onto stack so deferred dbg.declare
                # has a stable pointer location after memref->LLVM lowering.
                mlir_value = value.result if isinstance(value, ir.OpView) else value
                memref_type = ir.MemRefType.get(shape=[1], element_type=mlir_value.type)
                alloca_op = memref.alloca(memref=memref_type, dynamic_sizes=[], symbol_operands=[])
                memref.store(value=mlir_value, memref=alloca_op, indices=[index_of(0)])
                self.varmap[var.name] = alloca_op
                self._debug_forced_alloca.add(var.name)
                self._tag_alloca_for_deferred_dbg_declare(var.name, alloca_op)
            else:
                self.varmap[var.name] = value

        self._emit_dbg_value(var.name, value)

    def incref(self, typ, value):
        """Emit NRT_incref for *value* if its type carries a MemInfo."""
        if not isinstance(value, ir.Value) or not self.nrt.type_has_nrt_meminfo(typ):
            return
        self.nrt.incref(self.mlir_gpu_module, typ, value)

    def decref(self, typ, value):
        """Emit NRT_decref for *value* if its type carries a MemInfo."""
        if not isinstance(value, ir.Value) or not self.nrt.type_has_nrt_meminfo(typ):
            return
        self.nrt.decref(self.mlir_gpu_module, typ, value)

    def incref_tuple_elements(self, tuple_type, tuple_val):
        """Incref each NRT-managed element in a Python tuple stored in the varmap."""
        if not isinstance(tuple_val, tuple) or not isinstance(tuple_type, types.BaseTuple):
            return
        for elem_val, elem_type in zip(tuple_val, tuple_type):
            if isinstance(elem_val, ir.Value) and self.nrt.type_has_nrt_meminfo(elem_type):
                self.incref(elem_type, elem_val)

    def get_numba_type(self, var):
        """
        Get the numba type of a Numba variable.
        """
        match var:
            case numba_ir.Var():
                return self.fndesc.typemap[var.name]
            case str():
                return self.fndesc.typemap[var]
            case _:
                raise TypeError(f"Cannot get numba type from {type(var)=}")

    def _lookup_model(self, ty):
        return self.context.data_model_manager.lookup(ty)

    def get_value_type(self, ty):
        return self._lookup_model(ty).get_value_type()

    def get_storage_type(self, ty):
        return self._lookup_model(ty).get_data_type()

    def get_argument_type(self, ty):
        return self._lookup_model(ty).get_argument_type()

    def get_return_type(self, ty):
        if isinstance(ty, types.DTypeSpec):
            return ir.NoneType.get()
        return self._lookup_model(ty).get_return_type()

    def as_storage(self, ty, value):
        return self._lookup_model(ty).as_data(self, value)

    def from_storage(self, ty, value):
        return self._lookup_model(ty).from_data(self, value)

    def as_argument(self, ty, value):
        return self._lookup_model(ty).as_argument(self, value)

    def from_argument(self, ty, value):
        return self._lookup_model(ty).from_argument(self, value)

    def as_return(self, ty, value):
        return self._lookup_model(ty).as_return(self, value)

    def from_return(self, ty, value):
        return self._lookup_model(ty).from_return(self, value)

    def _call_results_tuple(self, results):
        if results is None:
            return ()
        if isinstance(results, ir.Value):
            return (results,)
        if hasattr(results, "results"):
            return tuple(results.results)
        if isinstance(results, (tuple, list)):
            return tuple(results)
        try:
            return tuple(results)
        except TypeError:
            return (results,)

    def _flatten_abi_operands(self, numba_type, value) -> list:
        """Flatten ``value`` to the operands its type occupies in the ABI.

        Mirrors ``_flatten_type``: a ``NoneType`` leaf has no MLIR operand, so
        it must be dropped here too, or every operand after it shifts by one.
        """
        if isinstance(numba_type, types.NoneType):
            return []
        if isinstance(numba_type, types.BaseTuple):
            return [
                operand
                for elem_type, elem in zip(self._tuple_element_types(numba_type), value)
                for operand in self._flatten_abi_operands(elem_type, elem)
            ]
        return [value]

    def _flatten_abi_value(self, value):
        if isinstance(value, (tuple, list)):
            out = []
            for item in value:
                out.extend(self._flatten_abi_value(item))
            return out
        return [value]

    def _unflatten_abi_value(self, numba_type, values_iter):
        if isinstance(numba_type, types.NoneType):
            return ir.NoneType.get()
        if isinstance(numba_type, types.UniTuple):
            return tuple(
                self._unflatten_abi_value(numba_type.dtype, values_iter)
                for _ in range(numba_type.count)
            )
        if isinstance(numba_type, types.BaseTuple):
            return tuple(self._unflatten_abi_value(t, values_iter) for t in numba_type.types)
        return next(values_iter)

    def _coerce_value_to_numba_type(self, numba_type, value):
        if isinstance(numba_type, types.UniTuple):
            return tuple(self._coerce_value_to_numba_type(numba_type.dtype, v) for v in value)
        if isinstance(numba_type, types.BaseTuple):
            return tuple(
                self._coerce_value_to_numba_type(t, v) for t, v in zip(numba_type.types, value)
            )
        if isinstance(value, ir.Value):
            if isinstance(numba_type, types.Array):
                from numba_cuda_mlir.lowering_utilities import convert_array_storage

                return convert_array_storage(
                    value, self.get_value_type(numba_type), numba_type.dtype
                )
            return self.mlir_convert(value, self.get_value_type(numba_type))
        return value

    def _call_operands_from_values(self, args, expected_types):
        operands = []
        for value, arg_type in zip(args, expected_types):
            if isinstance(arg_type, types.BaseTuple):
                for element, element_type in zip(value, self._tuple_element_types(arg_type)):
                    operands.extend(self._call_operands_from_values((element,), (element_type,)))
            elif not _is_omitted_arg(arg_type):
                value = self._coerce_value_to_numba_type(arg_type, value)
                operands.extend(self._flatten_abi_value(self.as_argument(arg_type, value)))
        return operands

    def get_mlir_type(self, ty):
        """
        Get the MLIR type from a Numba type.
        """
        match ty:
            case typing.Signature() as sig:
                if sig.return_type in (types.none, types.void):
                    ret_ty = tuple()
                else:
                    ret_ty = [self.get_mlir_type(sig.return_type)]
                return ir.FunctionType.get(
                    list(map(self.get_mlir_type, sig.args)),
                    ret_ty,
                )
            case numba_ir.Var():
                return self.get_mlir_type(self.get_numba_type(ty))
            case MLIRDispatcherType():
                return ir.NoneType.get()
            case types.StringLiteral():
                return self.context.get_value_type(types.unicode_type)
            case types.CharSeq():
                return ir.Type.parse(f"!llvm.array<{ty.count} x i8>")
            case types.UnicodeCharSeq():
                char_bits = np.dtype("U1").itemsize * 8
                return ir.Type.parse(f"!llvm.array<{ty.count} x i{char_bits}>")
            case _:
                if isinstance(ty, types.DTypeSpec):
                    return self.get_mlir_type(ty.dtype)
                try:
                    return self.context.get_value_type(ty)
                except KeyError as e:
                    raise TypeError(f"Cannot convert type {str(ty)} to MLIR type.") from e

    def var_lowered(self, var):
        # Polymorphic var is considered lowered if a canonical shared slot is allocated.
        return var.name in self.varmap or self._is_poly_debug_var(var.name)

    def _count_flat_elements(self, numba_type) -> int:
        """Count how many flat MLIR arguments a type expands to."""
        if isinstance(numba_type, types.NoneType):
            return 0
        if isinstance(numba_type, types.BaseTuple):
            if isinstance(numba_type, types.UniTuple):
                return numba_type.count * self._count_flat_elements(numba_type.dtype)
            else:
                return sum(self._count_flat_elements(t) for t in numba_type.types)
        else:
            return 1

    def _flatten_type(self, numba_type) -> list:
        """Recursively flatten a Numba type to a list of scalar/array types."""
        if isinstance(numba_type, types.NoneType):
            return []
        if isinstance(numba_type, types.BaseTuple):
            if isinstance(numba_type, types.UniTuple):
                elem_flat = self._flatten_type(numba_type.dtype)
                return elem_flat * numba_type.count
            else:
                result = []
                for t in numba_type.types:
                    result.extend(self._flatten_type(t))
                return result
        else:
            return [numba_type]

    def _get_flat_arg_start_index(self, arg_index: int) -> int:
        """Get the starting index in flattened block arguments for a given original arg index."""
        flat_idx = 0
        for i in range(arg_index):
            if not _is_omitted_arg(self.fndesc.argtypes[i]):
                flat_idx += self._count_flat_elements(self.fndesc.argtypes[i])
        return flat_idx

    def _reassemble_tuple_from_block_args(self, numba_type, start_idx: int) -> tuple:
        """Reassemble a tuple from flattened block arguments. Returns Python tuple of ir.Values."""
        if not isinstance(numba_type, types.BaseTuple):
            return self.mlir_funcOp.entry_block.arguments[start_idx]
        elements = []
        idx = start_idx
        for elem_type in self._tuple_element_types(numba_type):
            if isinstance(elem_type, types.NoneType):
                # ``_flatten_type`` gives a None leaf no block argument, so do
                # not consume one; use the same placeholder as a top-level
                # None argument in ``lower_arg_assign``.
                elem = ir.NoneType.get()
            elif isinstance(elem_type, types.BaseTuple):
                elem = self._reassemble_tuple_from_block_args(elem_type, idx)
                idx += self._count_flat_elements(elem_type)
            else:
                elem = self.mlir_funcOp.entry_block.arguments[idx]
                idx += 1
            elements.append(elem)
        return tuple(elements)

    def verify_mlir_module(self):
        trace("Verifying MLIR module:\n%s", str(self.mlir_module))
        try:
            self.mlir_module.operation.verify()
        except Exception as e:
            print(self.mlir_module.operation.get_asm())
            raise InternalCompilerError(f"Invalid MLIR module: {e}") from e


class GPULower(MLIRLower):
    """Lower Numba IR with GPU target and linker configuration."""

    def _initialize_target_and_linker(self):
        """Resolve the GPU target, configure its deferred linker, and return link inputs."""
        gpu_target = self.metadata.get("gpu_target") or resolve_gpu_target(self.targetoptions)
        self.metadata["gpu_target"] = gpu_target
        self.targetoptions["chip"] = gpu_target["chip"]
        cc = gpu_target["cc"]
        assert isinstance(cc, tuple)
        self._linker_config = dict(
            cc=gpu_target["linker_cc"],
            arch=gpu_target["linker_arch"],
            verbose=self.targetoptions.get("dump", False),
            optimization_level=int(self.targetoptions.get("opt_level", 3)),
            debug=self._debug_full,
            lineinfo=self._line_only,
            ptxas_options=self.targetoptions.get("ptxas_options", None),
            max_registers=self.targetoptions.get("max_registers", None),
        )
        return list(self.targetoptions.get("link", []))
