# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from numba_cuda_mlir.errors import InternalCompilerError
import math as builtin_math
import operator
from numba_cuda_mlir.lowering_utilities import (
    DeferredMethodCall,
    type_conversions,
    convert,
    constant,
    numpy_implicit_type_promotion,
    memref_to_tensor,
    dynamic_tensor_copy,
    memref_to_value_tensor,
    value_tensor_to_storage_memref,
    broadcast_shapes_for_binary_op,
    index_of,
    tensor_to_memref,
    simple_scalar_conversion_op,
    expensive_coerce_tensor_type,
    get_conversion_signedness,
    try_extract_constant,
)
from numba_cuda_mlir.logging import trace
from numba_cuda_mlir.mlir_lowering import MLIRLower
from numba_cuda_mlir import types
from numba_cuda_mlir.numba_cuda.core.errors import TypingError
from numba_cuda_mlir.numba_cuda.extending import intrinsic
from numba_cuda_mlir._mlir.extras import types as T
from numba_cuda_mlir._mlir.dialects import (
    arith,
    math,
    nvvm,
)
from numba_cuda_mlir.mlir.dialect_exts.math import ipowi
from numba_cuda_mlir.lowering_registry import LoweringRegistry

registry = LoweringRegistry()
lower = registry.lower
lower_getattr = registry.lower_getattr
from numba_cuda_mlir.lowering_utilities import (
    RangeObject,
    int_of,
)
from numba_cuda_mlir._mlir import ir
from .ufunc_registry import UFuncRegistry

ufunc_registry = UFuncRegistry("builtins")


def _get_range_object(builder, args: list[ir.Value]) -> tuple[ir.Value, ir.Value, ir.Value]:
    match args:
        case [stop]:
            stop_type = builder.get_mlir_type(stop)
            return (
                int_of(0, ty=stop_type),
                int_of(builder.load_var(stop), ty=stop_type, signed=True),
                int_of(1, ty=stop_type),
            )
        case [start, stop]:
            start_type = builder.get_mlir_type(start)
            stop_type = builder.get_mlir_type(stop)
            return (
                int_of(builder.load_var(start), ty=start_type, signed=True),
                int_of(builder.load_var(stop), ty=stop_type, signed=True),
                int_of(1, ty=stop_type),
            )
        case [start, stop, step]:
            return (
                int_of(
                    builder.load_var(start),
                    ty=builder.get_mlir_type(start),
                    signed=True,
                ),
                int_of(builder.load_var(stop), ty=builder.get_mlir_type(stop), signed=True),
                int_of(builder.load_var(step), ty=builder.get_mlir_type(step), signed=True),
            )
        case _:
            raise ValueError(f"Invalid arguments for range: {args}")


@lower(operator.mul, types.UniTuple, types.Literal)
@lower(operator.mul, types.Tuple, types.Literal)
@lower(operator.mul, types.Literal, types.UniTuple)
def lower_tuple_multiply(builder, target, args, kwargs):
    trace()
    assert not kwargs and len(args) == 2, "tuple multiply expects 2 arguments"
    tup, how_many = builder.load_vars(args)
    assert isinstance(tup, tuple), f"Expected tuple, got {type(tup)}"
    match tup, how_many:
        case tuple(), (int() | ir.Value()):
            pass
        case ((int() | ir.Value()), tuple()):
            tup, how_many = how_many, tup
        case _:
            raise TypeError(f"Invalid arguments for tuple multiply: {tup=} {how_many=}")

    if how_many := try_extract_constant(how_many):
        builder.store_var(target, tup * how_many)
        return

    raise InternalCompilerError(f"Expected literal integer, got {type(how_many)}")


@lower(tuple, types.UniTuple)
@lower(tuple, types.Tuple)
def lower_tuple_builtin(builder, target, args, kwargs):
    trace()
    assert not kwargs and len(args) == 1, "tuple() expects 1 argument"
    value = builder.load_var(args[0])
    if not isinstance(value, tuple):
        value = (value,)
    builder.store_var(target, value)


@lower(operator.add, types.UniTuple, types.UniTuple)
@lower(operator.add, types.Tuple, types.Tuple)
@lower(operator.add, types.UniTuple, types.Tuple)
@lower(operator.add, types.Tuple, types.UniTuple)
def lower_tuple_concat(builder, target, args, kwargs):
    trace()
    assert not kwargs and len(args) == 2, "tuple concat expects 2 arguments"
    lhs, rhs = builder.load_vars(args)
    if not isinstance(lhs, tuple):
        lhs = (lhs,)
    if not isinstance(rhs, tuple):
        rhs = (rhs,)
    builder.store_var(target, lhs + rhs)


def _tuple_equal_value(builder, target, args, kwargs):
    from numba_cuda_mlir import cuda
    from numba_cuda_mlir.cuda.experimental import consteval

    lhs_type, rhs_type = (builder.get_numba_type(arg.name) for arg in args)
    if len(lhs_type) != len(rhs_type):
        return arith.constant(T.bool(), False)

    # Unroll by field so heterogeneous and nested tuples use their own
    # element comparison lowerings, including the usual numeric promotions.
    indices = tuple(range(len(lhs_type)))

    @cuda.jit(device=True)
    def impl(lhs, rhs):
        result = True
        for i in consteval(indices):
            result = result & (lhs[i] == rhs[i])
        return result

    return builder.build_user_defined_function_call(target, impl, args, kwargs)


@lower(operator.eq, types.BaseTuple, types.BaseTuple)
def lower_tuple_eq(builder, target, args, kwargs):
    builder.store_var(target, _tuple_equal_value(builder, target, args, kwargs))


@lower(operator.ne, types.BaseTuple, types.BaseTuple)
def lower_tuple_ne(builder, target, args, kwargs):
    result = _tuple_equal_value(builder, target, args, kwargs)
    builder.store_var(target, arith.xori(result, arith.constant(T.bool(), True)))


@lower(range, types.Number)
@lower(range, types.Number, types.Number)
@lower(range, types.Number, types.Number, types.Number)
def lower_range(builder: MLIRLower, target, args, kwargs):
    start, stop, step = _get_range_object(builder, args)
    dtype = builder.get_numba_type(target.name).dtype
    element_type = builder.get_mlir_type(dtype)
    source_types = [builder.get_numba_type(arg.name) for arg in args]
    if len(args) == 1:
        source_types = [dtype, source_types[0], dtype]
    elif len(args) == 2:
        source_types.append(dtype)
    start, stop, step = (
        convert(value, element_type, signed=get_conversion_signedness(source_type, dtype))
        for value, source_type in zip((start, stop, step), source_types, strict=True)
    )
    with builder.checked_range_step_context(step):
        ro = RangeObject(builder, start, stop, step, signed=dtype.signed)
        builder.store_var(target, ro)


@lower(operator.contains, types.Tuple, types.Number)
def tuple_contains_cg(builder, target, args, kwargs):
    tup = builder.load_var(args[0])
    item = builder.load_var(args[1])
    from numba_cuda_mlir.lowering_utilities import bool_of

    # Extract constant values from the tuple elements
    constant_values = []
    for x in tup:
        const_val = try_extract_constant(x)
        if const_val is None:
            raise NotImplementedError(
                f"Tuple contains is not implemented for non-constant values: {x}"
            )
        constant_values.append(const_val)

    # Check if item is a constant and can be checked at compile time
    item_const = try_extract_constant(item)
    if item_const is not None:
        builder.store_var(target, bool_of(item_const in constant_values))
    else:
        # Runtime check - item is not a constant
        from numba_cuda_mlir.lowering_utilities import false, equal

        result = false()
        for const_val in constant_values:
            result = arith.ori(result, equal(item, int_of(const_val, item.type)))
        builder.store_var(target, result)


@lower(operator.contains, types.UniTuple, types.Number)
def unituple_contains_cg(builder, target, args, kwargs):
    trace("args=%s", args)
    from numba_cuda_mlir._mlir.dialects import linalg, tensor
    from numba_cuda_mlir.lowering_utilities import (
        false,
        equal,
        bool_of,
        concretize_tuple_to_tensor,
    )

    tup: tuple = builder.load_var(args[0])
    assert isinstance(tup, tuple), f"Expected Python tuple, got {type(tup)}"
    tup = concretize_tuple_to_tensor(tup)

    item: ir.Value = builder.load_var(args[1])

    mr_type = tup.type
    rank = mr_type.rank
    if not mr_type.has_rank:
        raise NotImplementedError("NYI: unranked memrefs")
    if mr_type.rank != 1:
        raise TypeError(f"Expected a 1-dimensional memref, got a {rank}-dimensional memref")

    def body(op: linalg.ReduceOp, element: ir.Value, accumulator: ir.Value):
        found = equal(element, item)
        found = arith.ori(found, accumulator)
        linalg.yield_([found])

    result_type = ir.RankedTensorType.get((), T.bool())
    init = tensor.splat(result_type, false(), [])
    dims_attr = ir.DenseI64ArrayAttr.get([0])
    op = linalg.ReduceOp(
        result=[result_type],
        inputs=[tup],
        inits=[init],
        dimensions=dims_attr,
    )
    block = op.combiner.blocks.append(tup.type.element_type, result_type.element_type)
    with ir.InsertionPoint(block):
        body(op, *block.arguments)
    result = tensor.extract(op.results[0], [])
    builder.store_var(target, bool_of(result))


for exc_type in (
    ArithmeticError,
    AssertionError,
    AttributeError,
    BufferError,
    EOFError,
    ImportError,
    LookupError,
    MemoryError,
    NameError,
    OSError,
    ReferenceError,
    RuntimeError,
    SystemError,
    TypeError,
    ValueError,
):

    @lower(exc_type, types.StringLiteral)
    def lower_exc_type(builder, target, args, kwargs, exc_type=exc_type):
        message = builder.load_var(args[0])
        builder.store_var(target, exc_type(message))


@lower(operator.eq, types.StringLiteral, types.StringLiteral)
def operator_eq_string_literal_lower(builder, target, args, kwargs):
    """Lower str == str for string literals (constant-fold at compile time)."""
    left_type = builder.get_numba_type(args[0].name)
    right_type = builder.get_numba_type(args[1].name)
    result = arith.constant(
        result=T.bool(),
        value=(left_type.literal_value == right_type.literal_value),
    )
    builder.store_var(target, result)


@lower(operator.not_, types.Number)
@lower(operator.not_, types.Boolean)
def lower_not(builder, target, args, kwargs):
    """Boolean negation: not x == (x == 0)."""
    import numba_cuda_mlir.lowering_utilities

    operand = builder.load_var(args[0])
    c0 = numba_cuda_mlir.lowering_utilities.constant(0, operand.type)
    res = numba_cuda_mlir.lowering_utilities.equal(operand, c0)
    builder.store_var(target, res)


def lower_broadcasted_binary(builder, target, args, kwargs):
    from numba_cuda_mlir._mlir.dialects import linalg, shape, tensor
    from numba_cuda_mlir.lowering_utilities import index_of, tensor_to_memref

    arg_vars = args
    op = builder.load_var(arg_vars[0])
    lhs = builder.load_var(arg_vars[1])
    rhs = builder.load_var(arg_vars[2])
    lhs_type = builder.get_numba_type(arg_vars[1].name)
    rhs_type = builder.get_numba_type(arg_vars[2].name)
    target_type = builder.get_numba_type(target.name)
    result_element_type = builder.get_value_type(target_type.dtype)

    if isinstance(lhs_type, types.Array):
        lhs = dynamic_tensor_copy(memref_to_value_tensor(lhs_type, lhs))
    if isinstance(rhs_type, types.Array):
        rhs = dynamic_tensor_copy(memref_to_value_tensor(rhs_type, rhs))

    lhs, rhs = broadcast_shapes_for_binary_op(lhs, rhs, builder)
    lhs = expensive_coerce_tensor_type(lhs, result_element_type)
    rhs = expensive_coerce_tensor_type(rhs, result_element_type)

    sh = shape.shape_of(lhs)
    dims = [shape.get_extent(sh, index_of(i)) for i in range(lhs.type.rank)]
    dtype = T.tensor(*lhs.type.shape, result_element_type)
    empty = tensor.empty(sizes=dims, element_type=result_element_type)

    lhs_conv, rhs_conv = (
        simple_scalar_conversion_op(lhs.type.element_type, result_element_type),
        simple_scalar_conversion_op(rhs.type.element_type, result_element_type),
    )
    lhs_etype, rhs_etype = lhs.type.element_type, rhs.type.element_type

    @linalg.map(
        result=[dtype],
        inputs=[lhs, rhs],
        init=empty,
    )
    def binop(lhs: lhs_etype, rhs: rhs_etype, init: result_element_type):
        lhs, rhs = lhs_conv(lhs), rhs_conv(rhs)
        match op:
            case operator.sub:
                return (
                    arith.subi(lhs, rhs)
                    if isinstance(result_element_type, ir.IntegerType)
                    else arith.subf(lhs, rhs)
                )
            case operator.add:
                return (
                    arith.addi(lhs, rhs)
                    if isinstance(result_element_type, ir.IntegerType)
                    else arith.addf(lhs, rhs)
                )
            case operator.mul:
                return (
                    arith.muli(lhs, rhs)
                    if isinstance(result_element_type, ir.IntegerType)
                    else arith.mulf(lhs, rhs)
                )
            case operator.truediv | operator.itruediv:
                return arith.divf(lhs, rhs)
            case operator.floordiv | operator.ifloordiv:
                return arith.divsi(lhs, rhs)
            case operator.pow | builtin_math.pow:
                match lhs.type, rhs.type:
                    case ir.FloatType(), ir.FloatType():
                        return math.powf(lhs, rhs)
                    case ir.FloatType(), ir.IntegerType():
                        return math.fpowi(lhs, rhs)
                    case ir.IntegerType(), ir.FloatType():
                        raise InternalCompilerError("NYI: integer power of float, unreachable")
                    case ir.IntegerType(), ir.IntegerType():
                        rhs = convert(rhs, lhs.type)
                        return ipowi(lhs, rhs)
            case _:
                raise NotImplementedError(f"Not implemented for operator {op}")

    result = value_tensor_to_storage_memref(target_type, binop)
    builder.store_var(target, result)


def _array_int_floordiv(signed: bool, x: ir.Value, y: ir.Value) -> ir.Value:
    """NumPy's integer floor_divide: x // 0 is 0, and MIN // -1 wraps around to MIN."""
    zero = constant(0, x.type)
    one = constant(1, x.type)
    y_zero = arith.cmpi(arith.CmpIPredicate.eq, y, zero)
    divisor = arith.select(y_zero, one, y)
    if signed:
        int_min = constant(-(1 << (x.type.width - 1)), x.type)
        overflow = arith.andi(
            arith.cmpi(arith.CmpIPredicate.eq, x, int_min),
            arith.cmpi(arith.CmpIPredicate.eq, y, constant(-1, x.type)),
        )
        quotient = arith.floordivsi(x, arith.select(overflow, one, divisor))
    else:
        quotient = arith.divui(x, divisor)
    return arith.select(y_zero, zero, quotient)


@ufunc_registry.register(operator.floordiv)
@lower(operator.floordiv, types.Array, types.Array)
def lower_broadcasted_floor_division(builder, target, args, kwargs):
    from numba_cuda_mlir._mlir.dialects import linalg, shape, tensor
    from numba_cuda_mlir.lowering.math import _float_divmod

    trace()

    target_type = builder.get_numba_type(target.name)
    result_value_type = builder.get_value_type(target_type.dtype)

    lhs_arg, rhs_arg = args
    lhs_type = builder.get_numba_type(lhs_arg.name)
    rhs_type = builder.get_numba_type(rhs_arg.name)
    lhs = builder.load_var(lhs_arg)
    rhs = builder.load_var(rhs_arg)
    if isinstance(lhs_type, types.Array):
        lhs = dynamic_tensor_copy(memref_to_value_tensor(lhs_type, lhs))
    if isinstance(rhs_type, types.Array):
        rhs = dynamic_tensor_copy(memref_to_value_tensor(rhs_type, rhs))

    lhs, rhs = broadcast_shapes_for_binary_op(lhs, rhs, builder)
    lhs = expensive_coerce_tensor_type(lhs, result_value_type)
    rhs = expensive_coerce_tensor_type(rhs, result_value_type)
    sh = shape.shape_of(lhs)
    dims = [shape.get_extent(sh, index_of(i)) for i in range(lhs.type.rank)]
    result_type = T.tensor(*lhs.type.shape, result_value_type)
    empty = tensor.empty(sizes=dims, element_type=result_value_type)

    @linalg.map(
        result=[result_type],
        inputs=[lhs, rhs],
        init=empty,
    )
    def floor_div(lhs: result_value_type, rhs: result_value_type, init: result_value_type):
        if isinstance(result_value_type, ir.FloatType):
            return _float_divmod(builder, lhs, rhs)[0]
        return _array_int_floordiv(target_type.dtype.signed, lhs, rhs)

    result = value_tensor_to_storage_memref(target_type, floor_div)
    builder.store_var(target, result)


@ufunc_registry.register(operator.truediv)
@lower(operator.truediv, types.Array, types.Array)
def lower_broadcasted_div(builder, target, args, kwargs):
    from numba_cuda_mlir._mlir.dialects import linalg, shape, tensor

    trace()

    target_type = builder.get_numba_type(target.name)
    result_value_type = builder.get_value_type(target_type.dtype)
    assert isinstance(result_value_type, ir.FloatType)

    lhs_arg, rhs_arg = args
    lhs_type = builder.get_numba_type(lhs_arg.name)
    rhs_type = builder.get_numba_type(rhs_arg.name)
    lhs = builder.load_var(lhs_arg)
    rhs = builder.load_var(rhs_arg)
    if isinstance(lhs_type, types.Array):
        lhs = dynamic_tensor_copy(memref_to_value_tensor(lhs_type, lhs))
    if isinstance(rhs_type, types.Array):
        rhs = dynamic_tensor_copy(memref_to_value_tensor(rhs_type, rhs))

    lhs, rhs = broadcast_shapes_for_binary_op(lhs, rhs, builder)
    lhs = expensive_coerce_tensor_type(lhs, result_value_type)
    rhs = expensive_coerce_tensor_type(rhs, result_value_type)
    sh = shape.shape_of(lhs)
    dims = [shape.get_extent(sh, index_of(i)) for i in range(lhs.type.rank)]
    result_type = T.tensor(*lhs.type.shape, result_value_type)
    empty = tensor.empty(sizes=dims, element_type=result_value_type)

    lhs_conv, rhs_conv = (
        simple_scalar_conversion_op(lhs.type.element_type, result_value_type),
        simple_scalar_conversion_op(rhs.type.element_type, result_value_type),
    )
    lhs_etype, rhs_etype = lhs.type.element_type, rhs.type.element_type

    @linalg.map(
        result=[result_type],
        inputs=[lhs, rhs],
        init=empty,
    )
    def casted_div(lhs: lhs_etype, rhs: rhs_etype, init: result_value_type):
        lhs, rhs = lhs_conv(lhs), rhs_conv(rhs)
        return arith.divf(lhs, rhs)

    result = value_tensor_to_storage_memref(target_type, casted_div)
    builder.store_var(target, result)


@lower(int, types.Number)
@lower(int, types.Boolean)
@lower(bool, types.Number)
@lower(bool, types.Boolean)
@lower(float, types.Number)
@lower(float, types.Boolean)
def type_convert(builder, target, args, kwargs):
    target_numba_ty = builder.get_numba_type(target)
    to_type = builder.get_mlir_type(target)
    source_numba_ty = builder.get_numba_type(args[0])

    if isinstance(target_numba_ty, (types.IntegerLiteral, types.Literal)):
        result = constant(target_numba_ty.literal_value, to_type)
        builder.store_var(target, result)
        return

    value = builder.load_var(args[0])
    if not isinstance(value, ir.Value):
        value = constant(value, builder.get_mlir_type(source_numba_ty))
    value = convert(
        value, to_type, signed=get_conversion_signedness(source_numba_ty, target_numba_ty)
    )
    builder.store_var(target, value)


@lower(float, types.StringLiteral)
def float_from_string_literal(builder, target, args, kwargs):
    """Lower float("nan"), float("inf"), float("-inf"), etc."""
    from numba_cuda_mlir._mlir.extras import types as T

    # Get the string literal value from the type
    arg_type = builder.get_numba_type(args[0])
    string_val = arg_type.literal_value.lower()

    if string_val == "nan":
        val = float("nan")
    elif string_val == "inf" or string_val == "infinity":
        val = float("inf")
    elif string_val == "-inf" or string_val == "-infinity":
        val = float("-inf")
    else:
        raise NotImplementedError(f"float() with string literal '{string_val}' not supported")

    result = arith.constant(result=T.f64(), value=val)
    builder.store_var(target, result)


for type_name in dir(types):
    typ = getattr(types, type_name)
    if isinstance(typ, types.Type):
        lower(typ, types.Number)(type_convert)

# Register numpy type constructors (e.g. np.float32(x), np.int64(x))
import numpy as np

_numpy_type_constructors = [
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
    np.bool_,
    np.complex64,
    np.complex128,
]
for np_type in _numpy_type_constructors:
    lower(np_type, types.Number)(type_convert)

# When callee is a type (e.g. uint8(x)), lookup uses types.NumberClass
lower(types.NumberClass, types.Number)(type_convert)
lower(types.NumberClass, types.Boolean)(type_convert)


def _minmax_operands(builder, target, args):
    """Convert operands to the inferred common type using source signedness."""
    target_type = builder.get_numba_type(target)
    mlir_type = builder.get_mlir_type(target)
    return tuple(
        convert(
            builder.load_var(arg),
            mlir_type,
            signed=get_conversion_signedness(builder.get_numba_type(arg), target_type),
        )
        for arg in args
    )


@lower(max, types.VarArg(types.Any))
@lower(max, types.Number, types.Number)
def lower_max(builder, target, args, kwargs):
    """Lower built-in max(a, b, ...) using the inferred common numeric type."""
    values = _minmax_operands(builder, target, args)
    result = values[0]
    for value in values[1:]:
        if isinstance(result.type, ir.FloatType):
            if len(args) == 2:
                result = arith.maxnumf(result, value)
            else:
                greater = arith.cmpf(arith.CmpFPredicate.OGT, value, result)
                result = arith.select(greater, value, result)
        elif isinstance(result.type, ir.IntegerType | ir.IndexType):
            result = (
                arith.maxsi(result, value)
                if builder.get_numba_type(target).signed
                else arith.maxui(result, value)
            )
        else:
            raise NotImplementedError(f"max not implemented for type {result.type}")

    builder.store_var(target, result)


@lower(min, types.VarArg(types.Any))
@lower(min, types.Number, types.Number)
def lower_min(builder, target, args, kwargs):
    """Lower built-in min(a, b, ...) using the inferred common numeric type."""
    values = _minmax_operands(builder, target, args)
    result = values[0]
    for value in values[1:]:
        if isinstance(result.type, ir.FloatType):
            if len(args) == 2:
                result = arith.minnumf(result, value)
            else:
                less = arith.cmpf(arith.CmpFPredicate.OLT, value, result)
                result = arith.select(less, value, result)
        elif isinstance(result.type, ir.IntegerType | ir.IndexType):
            result = (
                arith.minsi(result, value)
                if builder.get_numba_type(target).signed
                else arith.minui(result, value)
            )
        else:
            raise NotImplementedError(f"min not implemented for type {result.type}")

    builder.store_var(target, result)


@lower(round, types.Number, types.Number)
def lower_round(builder, target, args, kwargs):
    from numba_cuda_mlir.runtime import round

    trace()
    value = builder.load_var(args[0])
    ndigits = builder.load_var(args[1])
    value_type = value.type
    if isinstance(value_type, ir.IntegerType):
        # Numba types round(int, ndigits) as (float, intp) -> float, so pick the
        # float variant the signature declares. The call lowering converts each
        # operand to the callee's declared input type.
        value_type = builder.get_mlir_type(builder.get_numba_type(target.name))
    fname = f"round_ndigits_type_{str(value_type)}_type_{str(ndigits.type)}"
    if func := getattr(round, fname, None):
        builder.lower_call_external_mlir_library_function(target, func, args, {})
        return
    raise NotImplementedError(f"round intrinsic for types {value.type} and {ndigits.type}")


@lower(round, types.Integer)
@lower(round, types.Boolean)
def lower_round_integer(builder, target, args, kwargs):
    # Boolean is not a subclass of Integer in Numba's type hierarchy, so it
    # needs its own registration to reach this already-rounded path.
    source_type = builder.get_numba_type(args[0].name)
    target_type = builder.get_numba_type(target.name)
    value = builder.lower_cast(source_type, target_type, builder.load_var(args[0]))
    builder.store_var(target, value)


@lower(round, types.Number)
def lower_round_single(builder, target, args, kwargs):
    from numba_cuda_mlir._mlir.dialects import math

    value = builder.load_var(args[0])
    # math.round takes halfway cases away from zero; Python, NumPy and
    # numba-cuda take them to even, which is math.roundeven.  The two-argument
    # lowering already goes through runtime.round_intrinsics for this reason.
    res = math.roundeven(value)
    builder.store_var(target, res)


@lower(breakpoint)
def lower_breakpoint(builder, target, args, kwargs):
    nvvm.breakpoint()
    builder.store_var(target, None)


@lower(abs, types.Number)
def lower_abs_number(builder, target, args, kwargs):
    """Lower built-in abs() for numeric types (int, float, complex)."""
    assert len(args) == 1, "abs expects 1 argument"
    value = builder.load_var(args[0])
    arg_type = builder.get_numba_type(args[0].name)

    if isinstance(arg_type, types.Complex):
        from numba_cuda_mlir._mlir.dialects import complex as complex_dialect

        result = complex_dialect.abs(value)
    elif isinstance(arg_type, types.Float):
        result = math.absf(value)
    elif isinstance(arg_type, types.Integer):
        if arg_type.signed:
            result = math.absi(value)
        else:
            result = value
    else:
        result = math.absi(value)

    builder.store_var(target, result)


@lower_getattr(types.Number, "bit_count")
def lower_number_bit_count(_, builder, target, num):
    def lower(builder, target, args, kwargs):
        from numba_cuda_mlir._mlir.dialects import math

        value = builder.load_var(num)
        res = math.ctpop(value)
        builder.store_var(target, res)

    builder.store_var(target, DeferredMethodCall(num, lower))


@lower(operator.add, types.Array, types.Array)
@lower(operator.add, types.Array, types.Number)
@lower(operator.add, types.Number, types.Array)
def operator_add_array_lower(builder, target, args, kwargs):
    """Lower operator.add for arrays by using linalg.add"""
    from numba_cuda_mlir._mlir.dialects import linalg
    from numba_cuda_mlir.lowering_utilities.linalg_lowering import lower_np_binop

    target_type = builder.get_numba_type(target.name)
    lower_np_binop(builder, target, target_type, args, linalg.add)


@lower(operator.iadd, types.Array, types.Array)
@lower(operator.iadd, types.Array, types.Number)
@lower(operator.iadd, types.Number, types.Array)
def operator_iadd_array_lower(builder, target, args, kwargs):
    """Lower operator.iadd for arrays by using linalg.add"""
    from numba_cuda_mlir._mlir.dialects import linalg
    from numba_cuda_mlir.lowering_utilities.linalg_lowering import lower_np_binop

    target_type = builder.get_numba_type(target.name)
    lower_np_binop(builder, target, target_type, args, linalg.add)


@lower(operator.sub, types.Array, types.Array)
@lower(operator.sub, types.Array, types.Number)
@lower(operator.sub, types.Number, types.Array)
def operator_sub_array_lower(builder, target, args, kwargs):
    """Lower operator.sub for arrays by using linalg.sub"""
    from numba_cuda_mlir._mlir.dialects import linalg
    from numba_cuda_mlir.lowering_utilities.linalg_lowering import lower_np_binop

    target_type = builder.get_numba_type(target.name)
    lower_np_binop(builder, target, target_type, args, linalg.sub)


@lower(operator.isub, types.Array, types.Array)
@lower(operator.isub, types.Array, types.Number)
@lower(operator.isub, types.Number, types.Array)
def operator_isub_array_lower(builder, target, args, kwargs):
    """Lower operator.isub for arrays by using linalg.sub"""
    from numba_cuda_mlir._mlir.dialects import linalg
    from numba_cuda_mlir.lowering_utilities.linalg_lowering import lower_np_binop

    target_type = builder.get_numba_type(target.name)
    lower_np_binop(builder, target, target_type, args, linalg.sub)


@lower(operator.mul, types.Array, types.Array)
@lower(operator.mul, types.Array, types.Number)
@lower(operator.mul, types.Number, types.Array)
def operator_mul_array_lower(builder, target, args, kwargs):
    """Lower operator.mul for arrays by using linalg.mul"""
    from numba_cuda_mlir._mlir.dialects import linalg
    from numba_cuda_mlir.lowering_utilities.linalg_lowering import lower_np_binop

    target_type = builder.get_numba_type(target.name)
    lower_np_binop(builder, target, target_type, args, linalg.mul)


@lower(operator.imul, types.Array, types.Array)
@lower(operator.imul, types.Array, types.Number)
@lower(operator.imul, types.Number, types.Array)
def operator_imul_array_lower(builder, target, args, kwargs):
    """Lower operator.imul for arrays by using linalg.mul"""
    from numba_cuda_mlir._mlir.dialects import linalg
    from numba_cuda_mlir.lowering_utilities.linalg_lowering import lower_np_binop

    target_type = builder.get_numba_type(target.name)
    lower_np_binop(builder, target, target_type, args, linalg.mul)


@lower(operator.neg, types.Number)
def operator_neg_number_lower(builder, target, args, kwargs):
    """Lower operator.neg for numbers"""
    value = builder.load_var(args[0])
    match value.type:
        case ir.FloatType():
            # Flip the sign bit: 0.0 - x would give +0.0 for x = 0.0, and fold
            # constants such as -nan to +nan
            result = arith.negf(value)
        case ir.ComplexType():
            from numba_cuda_mlir._mlir.dialects import complex as complex_dialect

            result = complex_dialect.neg(value)
        case _:
            result = constant(0, value.type) - value
    source_type = builder.get_numba_type(args[0].name)
    if isinstance(source_type, types.Integer) and not source_type.signed:
        # Wrap at the input width before zero-extending, like stock numba-cuda.
        target_type = builder.get_numba_type(target.name)
        result = convert(result, builder.get_mlir_type(target_type), signed=False)
    builder.store_var(target, result)


@lower(operator.eq, types.Number, types.NoneType)
@lower(operator.eq, types.NoneType, types.Number)
def operator_eq_none_lower(builder, target, args, kwargs):
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=False)
    builder.store_var(target, result)


@lower(operator.ne, types.Number, types.NoneType)
@lower(operator.ne, types.NoneType, types.Number)
def operator_ne_none_lower(builder, target, args, kwargs):
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=True)
    builder.store_var(target, result)


@lower(operator.eq, types.NoneType, types.NoneType)
def operator_eq_none_none_lower(builder, target, args, kwargs):
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=True)
    builder.store_var(target, result)


@lower(operator.ne, types.NoneType, types.NoneType)
def operator_ne_none_none_lower(builder, target, args, kwargs):
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=False)
    builder.store_var(target, result)


@lower(operator.is_, types.Number, types.NoneType)
@lower(operator.is_, types.NoneType, types.Number)
def operator_is_none_lower(builder, target, args, kwargs):
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=False)
    builder.store_var(target, result)


@lower(operator.is_, types.BaseTuple, types.NoneType)
@lower(operator.is_, types.NoneType, types.BaseTuple)
def operator_is_tuple_none_lower(builder, target, args, kwargs):
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=False)
    builder.store_var(target, result)


@lower(operator.is_, types.NoneType, types.NoneType)
def operator_is_none_none_lower(builder, target, args, kwargs):
    """Lower 'None is None' - always True."""
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=True)
    builder.store_var(target, result)


@lower(operator.is_, types.Optional, types.NoneType)
@lower(operator.is_, types.NoneType, types.Optional)
def operator_is_optional_none_lower(builder, target, args, kwargs):
    """Lower 'optional_val is None' - check valid bit is false."""
    from numba_cuda_mlir.mlir.dialect_exts import llvm

    lhs_type = builder.get_numba_type(args[0].name)
    opt_arg = args[0] if isinstance(lhs_type, types.Optional) else args[1]
    opt_val = builder.load_var(opt_arg)
    i1 = ir.IntegerType.get_signless(1)
    valid = llvm.extractvalue(i1, opt_val, [1])
    result = arith.xori(valid, arith.constant(i1, 1))
    builder.store_var(target, result)


@lower(operator.is_, types.Boolean, types.Literal)
@lower(operator.is_, types.Literal, types.Boolean)
def operator_is_bool_literal_lower(builder, target, args, kwargs):
    """Lower 'x is True' or 'x is False' - compare values."""
    left = builder.load_var(args[0])
    right = builder.load_var(args[1])
    left_val = try_extract_constant(left)
    right_val = try_extract_constant(right)
    if left_val is not None and right_val is not None:
        result = arith.constant(result=ir.IntegerType.get_signless(1), value=left_val is right_val)
    elif left_val is not None:
        result = arith.cmpi(
            arith.CmpIPredicate.eq,
            arith.constant(result=ir.IntegerType.get_signless(1), value=left_val),
            right,
        )
    elif right_val is not None:
        result = arith.cmpi(
            arith.CmpIPredicate.eq,
            left,
            arith.constant(result=ir.IntegerType.get_signless(1), value=right_val),
        )
    else:
        result = arith.cmpi(arith.CmpIPredicate.eq, left, right)
    builder.store_var(target, result)


@lower(operator.is_not, types.Number, types.NoneType)
@lower(operator.is_not, types.NoneType, types.Number)
def operator_is_not_none_lower(builder, target, args, kwargs):
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=True)
    builder.store_var(target, result)


@lower(operator.is_not, types.BaseTuple, types.NoneType)
@lower(operator.is_not, types.NoneType, types.BaseTuple)
def operator_is_not_tuple_none_lower(builder, target, args, kwargs):
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=True)
    builder.store_var(target, result)


@lower(operator.is_not, types.NoneType, types.NoneType)
def operator_is_not_none_none_lower(builder, target, args, kwargs):
    """Lower 'None is not None' - always False."""
    result = arith.constant(result=ir.IntegerType.get_signless(1), value=False)
    builder.store_var(target, result)


@lower(operator.is_not, types.Optional, types.NoneType)
@lower(operator.is_not, types.NoneType, types.Optional)
def operator_is_not_optional_none_lower(builder, target, args, kwargs):
    """Lower 'optional_val is not None' - check valid bit is true."""
    from numba_cuda_mlir.mlir.dialect_exts import llvm

    lhs_type = builder.get_numba_type(args[0].name)
    opt_arg = args[0] if isinstance(lhs_type, types.Optional) else args[1]
    opt_val = builder.load_var(opt_arg)
    i1 = ir.IntegerType.get_signless(1)
    valid = llvm.extractvalue(i1, opt_val, [1])
    builder.store_var(target, valid)


@lower(operator.is_not, types.Boolean, types.Literal)
@lower(operator.is_not, types.Literal, types.Boolean)
def operator_is_not_bool_literal_lower(builder, target, args, kwargs):
    """Lower 'x is not True' or 'x is not False' - compare values."""
    left = builder.load_var(args[0])
    right = builder.load_var(args[1])
    left_val = try_extract_constant(left)
    right_val = try_extract_constant(right)
    if left_val is not None and right_val is not None:
        result = arith.constant(
            result=ir.IntegerType.get_signless(1), value=left_val is not right_val
        )
    elif left_val is not None:
        result = arith.cmpi(
            arith.CmpIPredicate.ne,
            arith.constant(result=ir.IntegerType.get_signless(1), value=left_val),
            right,
        )
    elif right_val is not None:
        result = arith.cmpi(
            arith.CmpIPredicate.ne,
            left,
            arith.constant(result=ir.IntegerType.get_signless(1), value=right_val),
        )
    else:
        result = arith.cmpi(arith.CmpIPredicate.ne, left, right)
    builder.store_var(target, result)


@lower(operator.pos, types.Number)
def operator_pos_number_lower(builder, target, args, kwargs):
    """Lower operator.neg for numbers by using arith.negf"""
    value = builder.load_var(args[0])
    builder.store_var(target, value)
