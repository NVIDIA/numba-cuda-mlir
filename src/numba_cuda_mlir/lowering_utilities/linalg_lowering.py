# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import functools
import operator

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, memref, linalg, tensor, shape, gpu
from numba_cuda_mlir.mlir.dialect_exts import scf
from numba_cuda_mlir._mlir.extras import types as T
from numba_cuda_mlir.lowering_utilities import (
    memref_to_tensor,
    tensor_to_memref,
    memref_to_value_tensor,
    value_tensor_to_storage_memref,
    array_alloca,
    array_element_value_store,
    set_error_code_if_zero,
    convert,
    mul,
    add,
    expensive_coerce_tensor_type,
    constant,
    dense_array_storage,
    get_conversion_signedness,
    get_storage_type,
    index_of,
    storage_to_value,
    strided_view,
    value_to_storage,
)
from numba_cuda_mlir.array_storage import ArrayStorageLayout
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.mlir_lowering import KERNEL_ERROR_CODES


def lower_matmul(mlir_lower, target, target_type, args):
    """
    linalg_matmul(array: types.Array, array: types.Array) -> array: types.Array
    """
    lhs = args[0]
    rhs = args[1]

    lhs_type = mlir_lower.get_numba_type(lhs.name)
    rhs_type = mlir_lower.get_numba_type(rhs.name)

    assert lhs_type.ndim == 2, f"linalg.matmul requires 2D arrays, got {lhs_type.ndim}D for lhs"
    assert rhs_type.ndim == 2, f"linalg.matmul requires 2D arrays, got {rhs_type.ndim}D for rhs"

    lhs_dims = []
    rhs_dims = []
    for i in range(2):
        index = arith.constant(result=ir.IndexType.get(), value=i)
        lhs_dim = memref.dim(source=mlir_lower.load_var(lhs), index=index)
        rhs_dim = memref.dim(source=mlir_lower.load_var(rhs), index=index)
        lhs_dims.append(lhs_dim)
        rhs_dims.append(rhs_dim)

    # Verify matrix dimensions are compatible for multiplication
    # For A(m,n) * B(n,p), we need the inner dimensions to match
    dims_match = arith.cmpi(
        predicate=arith.CmpIPredicate.eq,
        lhs=lhs_dims[1],  # A's columns
        rhs=rhs_dims[0],  # B's rows
    )
    error_memref = mlir_lower._get_or_create_error_global()
    dims_mismatch = arith.xori(dims_match, arith.constant(result=T.i(1), value=1))
    with scf.if_ctx_manager(dims_mismatch):
        set_error_code_if_zero(error_memref, KERNEL_ERROR_CODES[ValueError])
        scf.yield_([])

    result_dims = [lhs_dims[0], rhs_dims[1]]
    element_type = mlir_lower.get_value_type(target_type.dtype)

    lhs_tensor = memref_to_value_tensor(lhs_type, mlir_lower.load_var(lhs))
    rhs_tensor = memref_to_value_tensor(rhs_type, mlir_lower.load_var(rhs))
    lhs_tensor = expensive_coerce_tensor_type(lhs_tensor, element_type)
    rhs_tensor = expensive_coerce_tensor_type(rhs_tensor, element_type)

    result_tensor = tensor.empty(sizes=result_dims, element_type=element_type)

    # Initialize result tensor with zeros
    zero_value = 0.0 if isinstance(target_type.dtype, types.Float) else 0
    zero = arith.constant(result=element_type, value=zero_value)
    result_tensor = linalg.fill(zero, outs=[result_tensor])

    matmul_result = linalg.matmul(lhs_tensor, rhs_tensor, outs=[result_tensor])

    mlir_lower.store_var(target, value_tensor_to_storage_memref(target_type, matmul_result))


def _array_shape(array):
    """The extents of a memref: static ones as ints, dynamic ones as index values."""
    return [
        memref.dim(array, index_of(i)) if array.type.is_dynamic_dim(i) else size
        for i, size in enumerate(array.type.shape)
    ]


def _broadcast_shapes(mlir_lower, shapes, rank):
    """
    Broadcast array shapes to `rank` dimensions as NumPy does, and set a ValueError if they
    are incompatible. Static extents come out as ints, dynamic ones as index values.
    """
    one = index_of(1)
    compatible = []
    extents = []
    for k in range(rank):
        dims = [shape[k + len(shape) - rank] for shape in shapes if k + len(shape) >= rank]
        if len(dims) == 1:
            extents.append(dims[0])
            continue
        a, b = dims
        # Incompatible extents take the smaller one, so that every read stays in bounds.
        if isinstance(a, int) and a == 1:
            extent = b
        elif isinstance(b, int) and b == 1:
            extent = a
        elif isinstance(a, int) and isinstance(b, int):
            extent = min(a, b)
            if a != b:
                compatible.append(arith.constant(T.bool(), False))
        else:
            a, b = index_of(a), index_of(b)
            a_is_one = arith.cmpi(arith.CmpIPredicate.eq, a, one)
            b_is_one = arith.cmpi(arith.CmpIPredicate.eq, b, one)
            same = arith.cmpi(arith.CmpIPredicate.eq, a, b)
            compatible.append(arith.ori(arith.ori(a_is_one, b_is_one), same))
            extent = arith.select(a_is_one, b, arith.select(b_is_one, a, arith.minui(a, b)))
        extents.append(extent)
    if compatible:
        incompatible = arith.xori(
            functools.reduce(arith.andi, compatible), arith.constant(T.bool(), True)
        )
        with scf.if_ctx_manager(incompatible):
            set_error_code_if_zero(
                mlir_lower._get_or_create_error_global(), KERNEL_ERROR_CODES[ValueError]
            )
            scf.yield_([])
    return extents


def _broadcast_input(array, shape, extents):
    """
    The tensor that reads an array operand and its indexing map onto the result.

    Missing and static size-1 dimensions broadcast through the map. A dimension that may
    differ from its extent goes through a view of the extent's size, with stride 0 where a
    dynamic dimension is 1, so that the array is not copied.
    """
    rank = len(extents)
    lead = rank - len(shape)
    exprs, sizes, steps = [], [], []
    needs_view = False
    for i, size in enumerate(shape):
        extent = extents[lead + i]
        static = isinstance(size, int)
        if static and size == 1:
            exprs.append(ir.AffineConstantExpr.get(0))
        else:
            exprs.append(ir.AffineDimExpr.get(lead + i))
        if size is extent or static and (size == 1 or isinstance(extent, int) and size == extent):
            sizes.append(size)
            steps.append(1)
            continue
        needs_view = True
        sizes.append(extent)
        if static:
            steps.append(1)
        else:
            is_one = arith.cmpi(arith.CmpIPredicate.eq, size, index_of(1))
            steps.append(arith.select(is_one, index_of(0), index_of(1)))
    if needs_view:
        array = strided_view(array, [0] * len(shape), sizes, steps)
    return memref_to_tensor(array), ir.AffineMap.get(rank, 0, exprs)


def _floor_divide(mlir_lower, dtype, x, y):
    """NumPy's floor_divide: for integers, x // 0 is 0 and MIN // -1 wraps around to MIN."""
    if isinstance(x.type, ir.FloatType):
        from numba_cuda_mlir.lowering.math import _float_divmod

        return _float_divmod(mlir_lower, x, y)[0]
    zero = constant(0, x.type)
    one = constant(1, x.type)
    y_zero = arith.cmpi(arith.CmpIPredicate.eq, y, zero)
    divisor = arith.select(y_zero, one, y)
    if dtype.signed:
        int_min = constant(-(1 << (x.type.width - 1)), x.type)
        overflow = arith.andi(
            arith.cmpi(arith.CmpIPredicate.eq, x, int_min),
            arith.cmpi(arith.CmpIPredicate.eq, y, constant(-1, x.type)),
        )
        quotient = arith.floordivsi(x, arith.select(overflow, one, divisor))
    else:
        quotient = arith.divui(x, divisor)
    return arith.select(y_zero, zero, quotient)


def _binop_element(mlir_lower, op, dtype, x, y):
    """`op` on two elements of the result's value type, `dtype` being its Numba type."""
    from numba_cuda_mlir._mlir.dialects import complex as complex_dialect

    match op, x.type:
        case operator.floordiv, _:
            return _floor_divide(mlir_lower, dtype, x, y)
        case operator.add, ir.ComplexType():
            return complex_dialect.add(x, y)
        case operator.sub, ir.ComplexType():
            return complex_dialect.sub(x, y)
        case operator.mul, ir.ComplexType():
            return complex_dialect.mul(x, y)
        case operator.truediv, ir.ComplexType():
            return complex_dialect.div(x, y)
        case operator.add, ir.FloatType():
            return arith.addf(x, y)
        case operator.sub, ir.FloatType():
            return arith.subf(x, y)
        case operator.mul, ir.FloatType():
            return arith.mulf(x, y)
        case operator.truediv, ir.FloatType():
            return arith.divf(x, y)
        case operator.add, ir.IntegerType(width=1):
            return arith.ori(x, y)
        case operator.mul, ir.IntegerType(width=1):
            return arith.andi(x, y)
        case operator.add, ir.IntegerType():
            return arith.addi(x, y)
        case operator.sub, ir.IntegerType():
            return arith.subi(x, y)
        case operator.mul, ir.IntegerType():
            return arith.muli(x, y)
    raise NotImplementedError(f"{op.__name__} on arrays of {dtype}")


def lower_np_binop(mlir_lower, target, target_type, args, op):
    """
    Lower a NumPy binary operation (+, -, *, /, //) on arrays and scalars, with broadcasting.

    A single linalg.generic reads the operands' storage directly and writes the result:
    no operand is converted or broadcast into a temporary array first.

    Args:
        mlir_lower: The MLIR lowering instance
        target: Target variable for the result
        target_type: Numba type of the target
        args: List of argument variables
        op: operator.add, operator.sub, operator.mul, operator.truediv or operator.floordiv
    """
    dtype = target_type.dtype
    element_type = mlir_lower.get_value_type(dtype)
    rank = target_type.ndim

    def to_element_type(value, value_type):
        signed = get_conversion_signedness(value_type, dtype)
        return convert(value, element_type, signed=signed)

    arg_types = [mlir_lower.get_numba_type(arg.name) for arg in args]
    arrays, operands = {}, {}
    for i, (arg, arg_type) in enumerate(zip(args, arg_types)):
        if isinstance(arg_type, types.Array):
            arrays[i] = dense_array_storage(arg_type, mlir_lower.load_var(arg))
        else:
            operands[i] = to_element_type(mlir_lower.load_var(arg), arg_type)
    shapes = {i: _array_shape(array) for i, array in arrays.items()}
    extents = _broadcast_shapes(mlir_lower, list(shapes.values()), rank)

    inputs, indexing_maps = [], []
    for i, array in arrays.items():
        tensor_value, indexing_map = _broadcast_input(array, shapes[i], extents)
        inputs.append(tensor_value)
        indexing_maps.append(indexing_map)
    indexing_maps.append(ir.AffineMap.get_identity(rank))
    init = tensor.empty(sizes=extents, element_type=get_storage_type(dtype))

    @linalg.generic(inputs, [init], indexing_maps, [linalg.IteratorType.parallel] * rank)
    def result(*elements):
        for i, element in zip(arrays, elements):
            arg_dtype = arg_types[i].dtype
            operands[i] = to_element_type(storage_to_value(arg_dtype, element), arg_dtype)
        value = _binop_element(mlir_lower, op, dtype, operands[0], operands[1])
        return value_to_storage(dtype, value)

    mlir_lower.store_var(target, value_tensor_to_storage_memref(target_type, result))


def lower_transpose(mlir_lower, target, array):
    input_array = mlir_lower.load_var(array)
    input_type = mlir_lower.get_numba_type(array.name)
    if ArrayStorageLayout(input_type).byte_addressed:
        source_type = input_array.type
        target_type = mlir_lower.get_mlir_type(mlir_lower.get_numba_type(target))
        target_type = ir.MemRefType.get(
            target_type.shape,
            source_type.element_type,
            layout=target_type.layout,
            memory_space=source_type.memory_space,
        )
        permutation = ir.AffineMap.get_permutation(list(reversed(range(source_type.rank))))
        result = memref.transpose(target_type, input_array, permutation)
        mlir_lower.store_var(target, result)
        return

    input_tensor = memref_to_tensor(input_array)

    dims = []
    for i in range(input_type.ndim):
        dim = memref.dim(
            source=input_array, index=arith.constant(result=ir.IndexType.get(), value=i)
        )
        dims.append(dim)

    empty_tensor = tensor.empty(
        sizes=list(reversed(dims)),
        element_type=mlir_lower.get_storage_type(input_type.dtype),
    )
    transpose_op = linalg.transpose(
        input=input_tensor,
        outs=[empty_tensor],
        permutation=list(reversed(range(input_type.ndim))),
    )
    mlir_lower.store_var(target, tensor_to_memref(transpose_op.results[0]))


def lower_linalg_dot(mlir_lower, target, target_type, args):
    lhs_type = mlir_lower.get_numba_type(args[0].name)
    rhs_type = mlir_lower.get_numba_type(args[1].name)
    if (lhs_type.ndim == 0 and rhs_type.ndim == 0) or (lhs_type.ndim == 1 and rhs_type.ndim == 1):
        lower_linalg_dot_vector(mlir_lower, target, target_type, args)
    elif (lhs_type.ndim == 0 and rhs_type.ndim == 1) or (lhs_type.ndim == 1 and rhs_type.ndim == 0):
        lower_linalg_scalar_array_dot(mlir_lower, target, target_type, args)
    elif (lhs_type.ndim == 0 and rhs_type.ndim > 1) or (lhs_type.ndim > 1 and rhs_type.ndim == 0):
        lower_np_binop(mlir_lower, target, target_type, args, operator.mul)
    elif lhs_type.ndim >= 2 and rhs_type.ndim == 1:
        lower_linalg_nd_1d_dot(mlir_lower, target, target_type, args)
    elif lhs_type.ndim >= 1 and rhs_type.ndim >= 2:
        lower_linalg_nd_md_dot(mlir_lower, target, target_type, args)
    else:
        raise NotImplementedError(f"Not support np.dot between {lhs_type} and {rhs_type}.")


def lower_linalg_scalar_array_dot(mlir_lower, target, target_type, args):
    lhs_type = mlir_lower.get_numba_type(args[0].name)
    rhs_type = mlir_lower.get_numba_type(args[1].name)
    lhs_ndim = lhs_type.ndim

    if lhs_ndim == 0:
        scalar_type = lhs_type.dtype
        scalar_tensor = memref_to_value_tensor(lhs_type, mlir_lower.load_var(args[0]))
        scalar_value = tensor.extract(tensor=scalar_tensor, indices=[])
        array_type = rhs_type
        array_tensor = memref_to_value_tensor(array_type, mlir_lower.load_var(args[1]))
        n = memref.dim(
            source=mlir_lower.load_var(args[1]),
            index=arith.constant(result=ir.IndexType.get(), value=0),
        )
    else:
        scalar_type = rhs_type.dtype
        scalar_tensor = memref_to_value_tensor(rhs_type, mlir_lower.load_var(args[1]))
        scalar_value = tensor.extract(tensor=scalar_tensor, indices=[])
        array_type = lhs_type
        array_tensor = memref_to_value_tensor(array_type, mlir_lower.load_var(args[0]))
        n = memref.dim(
            source=mlir_lower.load_var(args[0]),
            index=arith.constant(result=ir.IndexType.get(), value=0),
        )

    # Create result tensor with same shape as array
    element_type = mlir_lower.get_value_type(target_type.dtype)
    empty_tensor = tensor.empty(sizes=[n], element_type=element_type)

    index_type = ir.IndexType.get()
    target_shape = shape.shape_of(array_tensor)
    index = arith.constant(result=index_type, value=0)
    target_extracts = [tensor.extract(target_shape, [index])]

    # Type convert arguments if needed
    if scalar_type != target_type.dtype:
        scalar_value = convert(scalar_value, element_type)

    array_tensor = expensive_coerce_tensor_type(array_tensor, element_type)

    @tensor.generate(empty_tensor.type, dynamic_extents=target_extracts)
    def generate_scalar_array_dot(i1: index_type):
        return mul(scalar_value, tensor.extract(array_tensor, [i1]))

    mlir_lower.store_var(
        target, value_tensor_to_storage_memref(target_type, generate_scalar_array_dot)
    )


def lower_linalg_nd_1d_dot(mlir_lower, target, target_type, args):
    lhs_type = mlir_lower.get_numba_type(args[0].name)
    rhs_type = mlir_lower.get_numba_type(args[1].name)
    lhs_ndim = lhs_type.ndim
    rhs_ndim = rhs_type.ndim

    # Ensure lhs is N-dimensional and rhs is 1D
    assert lhs_ndim > 1 and rhs_ndim == 1, (
        f"linalg_nd_1d expects lhs.ndim > 1 and rhs.ndim == 1, got lhs.ndim={lhs_ndim}, rhs.ndim={rhs_ndim}"
    )

    # Get dimensions
    lhs_dims = []
    for i in range(lhs_ndim):
        index = arith.constant(result=ir.IndexType.get(), value=i)
        dim = memref.dim(source=mlir_lower.load_var(args[0]), index=index)
        lhs_dims.append(dim)

    rhs_dim = memref.dim(
        source=mlir_lower.load_var(args[1]),
        index=arith.constant(result=ir.IndexType.get(), value=0),
    )

    # Verify that the last dimension of lhs matches the dimension of rhs
    dims_match = arith.cmpi(predicate=arith.CmpIPredicate.eq, lhs=lhs_dims[-1], rhs=rhs_dim)
    error_memref = mlir_lower._get_or_create_error_global()
    dims_mismatch = arith.xori(dims_match, arith.constant(result=T.i(1), value=1))
    with scf.if_ctx_manager(dims_mismatch):
        set_error_code_if_zero(error_memref, KERNEL_ERROR_CODES[ValueError])
        scf.yield_([])

    # Result dimensions are all but the last dimension of lhs
    result_dims = lhs_dims[:-1]

    # Create result memref
    element_type = mlir_lower.get_value_type(target_type.dtype)
    if ArrayStorageLayout(target_type).byte_addressed:
        result_memref = array_alloca(target_type, result_dims)
    else:
        result_memref = memref.alloc(
            memref=mlir_lower.get_mlir_type(target_type),
            dynamic_sizes=result_dims,
            symbol_operands=[],
        )

    # Convert inputs to source-level value tensors
    lhs_tensor = memref_to_value_tensor(lhs_type, mlir_lower.load_var(args[0]))
    rhs_tensor = memref_to_value_tensor(rhs_type, mlir_lower.load_var(args[1]))

    # Create nested loops to compute dot product
    def build_nested_dot_loops(result_memref, indices_so_far, dim_idx):
        if dim_idx == len(result_dims):
            # Base case - compute dot product over the last dimension
            last_dim_size = lhs_dims[-1]

            # Create parallel loop to iterate over the last dimension with reduction
            init_value = arith.constant(
                result=element_type,
                value=0.0 if isinstance(element_type, ir.FloatType) else 0,
            )

            parallel_op = scf.ParallelOp(
                lowerBound=[arith.constant(result=ir.IndexType.get(), value=0)],
                upperBound=[last_dim_size],
                step=[arith.constant(result=ir.IndexType.get(), value=1)],
                initVals=[init_value],
                results_=[init_value.type],
            )
            parallel_block = ir.Block.create_at_start(parallel_op.regions[0], [ir.IndexType.get()])

            with ir.InsertionPoint(parallel_block):
                k = parallel_block.arguments[0]

                # Extract elements from lhs and rhs
                lhs_indices = indices_so_far + [k]
                rhs_indices = [k]

                lhs_element = tensor.extract(tensor=lhs_tensor, indices=lhs_indices)
                rhs_element = tensor.extract(tensor=rhs_tensor, indices=rhs_indices)

                # Multiply
                product = mul(lhs_element, rhs_element)

                # Reduce by adding
                reduce_op = scf.reduce([product], num_reductions=1)
                reduction_block = ir.Block.create_at_start(
                    reduce_op.reductions[0], [product.type, product.type]
                )
                with ir.InsertionPoint(reduction_block):
                    lhs_arg = reduction_block.arguments[0]
                    rhs_arg = reduction_block.arguments[1]
                    sum_result = add(lhs_arg, rhs_arg)
                    scf.reduce_return(sum_result)

            # Store the result from the parallel operation
            final_sum = parallel_op.results[0]
            array_element_value_store(target_type, result_memref, indices_so_far, final_sum)
            return

        # Create loop for current dimension
        lb = arith.constant(result=ir.IndexType.get(), value=0)
        ub = result_dims[dim_idx]
        step = arith.constant(result=ir.IndexType.get(), value=1)

        loop = scf.ForOp(lower_bound=lb, upper_bound=ub, step=step, iter_args=[])

        with ir.InsertionPoint(loop.body):
            iv = loop.induction_variable
            new_indices = indices_so_far + [iv]

            # Recurse to next dimension
            build_nested_dot_loops(result_memref, new_indices, dim_idx + 1)
            scf.yield_([])

    # Start the nested loop construction
    build_nested_dot_loops(result_memref, [], 0)
    mlir_lower.store_var(target, result_memref)


def lower_linalg_nd_md_dot(mlir_lower, target, target_type, args):
    lhs_type = mlir_lower.get_numba_type(args[0].name)
    rhs_type = mlir_lower.get_numba_type(args[1].name)
    lhs_ndim = lhs_type.ndim
    rhs_ndim = rhs_type.ndim

    # Get dimensions
    lhs_dims = []
    for i in range(lhs_ndim):
        index = arith.constant(result=ir.IndexType.get(), value=i)
        dim = memref.dim(source=mlir_lower.load_var(args[0]), index=index)
        lhs_dims.append(dim)

    rhs_dims = []
    for i in range(rhs_ndim):
        index = arith.constant(result=ir.IndexType.get(), value=i)
        dim = memref.dim(source=mlir_lower.load_var(args[1]), index=index)
        rhs_dims.append(dim)

    # Verify that the last dimension of lhs matches the second last dimension of rhs
    dims_match = arith.cmpi(predicate=arith.CmpIPredicate.eq, lhs=lhs_dims[-1], rhs=rhs_dims[-2])
    error_memref = mlir_lower._get_or_create_error_global()
    dims_mismatch = arith.xori(dims_match, arith.constant(result=T.i(1), value=1))
    with scf.if_ctx_manager(dims_mismatch):
        set_error_code_if_zero(error_memref, KERNEL_ERROR_CODES[ValueError])
        scf.yield_([])

    # Result dimensions: all but the last dimension of lhs + all but the second last dimension of rhs
    result_dims = lhs_dims[:-1] + rhs_dims[:-2] + [rhs_dims[-1]]

    # Create result memref
    element_type = mlir_lower.get_value_type(target_type.dtype)
    if ArrayStorageLayout(target_type).byte_addressed:
        result_memref = array_alloca(target_type, result_dims)
    else:
        result_memref = memref.alloc(
            memref=mlir_lower.get_mlir_type(target_type),
            dynamic_sizes=result_dims,
            symbol_operands=[],
        )

    # Convert inputs to source-level value tensors
    lhs_tensor = memref_to_value_tensor(lhs_type, mlir_lower.load_var(args[0]))
    rhs_tensor = memref_to_value_tensor(rhs_type, mlir_lower.load_var(args[1]))

    # Create nested loops to compute dot product
    def build_nested_dot_loops(result_memref, indices_so_far, dim_idx):
        if dim_idx == len(result_dims):
            # Base case - compute dot product over the reduction dimension
            reduction_dim_size = lhs_dims[-1]  # same as rhs_dims[-2]

            # Create parallel loop to iterate over the last dimension with reduction
            init_value = arith.constant(
                result=element_type,
                value=0.0 if isinstance(element_type, ir.FloatType) else 0,
            )

            parallel_op = scf.ParallelOp(
                lowerBound=[arith.constant(result=ir.IndexType.get(), value=0)],
                upperBound=[reduction_dim_size],
                step=[arith.constant(result=ir.IndexType.get(), value=1)],
                initVals=[init_value],
                results_=[init_value.type],
            )
            parallel_block = ir.Block.create_at_start(parallel_op.regions[0], [ir.IndexType.get()])

            with ir.InsertionPoint(parallel_block):
                k = parallel_block.arguments[0]

                lhs_indices = indices_so_far[: len(lhs_dims) - 1] + [k]
                rhs_indices = (
                    indices_so_far[len(lhs_dims) - 1 : len(lhs_dims) - 1 + len(rhs_dims) - 2]
                    + [k]
                    + [indices_so_far[-1]]
                )

                lhs_element = tensor.extract(tensor=lhs_tensor, indices=lhs_indices)
                rhs_element = tensor.extract(tensor=rhs_tensor, indices=rhs_indices)

                product = mul(lhs_element, rhs_element)

                reduce_op = scf.reduce([product], num_reductions=1)
                reduction_block = ir.Block.create_at_start(
                    reduce_op.reductions[0], [product.type, product.type]
                )
                with ir.InsertionPoint(reduction_block):
                    lhs_arg = reduction_block.arguments[0]
                    rhs_arg = reduction_block.arguments[1]
                    sum_result = add(lhs_arg, rhs_arg)
                    scf.reduce_return(sum_result)

            # Store the result from the parallel operation
            final_sum = parallel_op.results[0]
            array_element_value_store(target_type, result_memref, indices_so_far, final_sum)
            return

        # Create loop for current dimension
        lb = arith.constant(result=ir.IndexType.get(), value=0)
        ub = result_dims[dim_idx]
        step = arith.constant(result=ir.IndexType.get(), value=1)

        loop = scf.ForOp(lower_bound=lb, upper_bound=ub, step=step, iter_args=[])

        with ir.InsertionPoint(loop.body):
            iv = loop.induction_variable
            new_indices = indices_so_far + [iv]

            # Recurse to next dimension
            build_nested_dot_loops(result_memref, new_indices, dim_idx + 1)
            scf.yield_([])

    # Start the nested loop construction
    build_nested_dot_loops(result_memref, [], 0)
    mlir_lower.store_var(target, result_memref)


def lower_linalg_dot_vector(mlir_lower, target, target_type, args):
    lhs_type = mlir_lower.get_numba_type(args[0].name)
    rhs_type = mlir_lower.get_numba_type(args[1].name)
    lhs_ndim = lhs_type.ndim
    rhs_ndim = rhs_type.ndim

    c0 = arith.constant(result=ir.IndexType.get(), value=0)
    c1 = arith.constant(result=ir.IndexType.get(), value=1)

    lhs_tensor = memref_to_value_tensor(lhs_type, mlir_lower.load_var(args[0]))
    rhs_tensor = memref_to_value_tensor(rhs_type, mlir_lower.load_var(args[1]))

    if lhs_ndim == 0 and rhs_ndim == 0:
        lhs_value = tensor.extract(tensor=lhs_tensor, indices=[])
        rhs_value = tensor.extract(tensor=rhs_tensor, indices=[])
        result = mul(lhs_value, rhs_value)
        mlir_lower.store_var(target, result)
    elif lhs_ndim == 1 and rhs_ndim == 1:
        n = memref.dim(source=mlir_lower.load_var(args[0]), index=c0)

        rhs_dim = memref.dim(source=mlir_lower.load_var(args[1]), index=c0)
        dims_match = arith.cmpi(predicate=arith.CmpIPredicate.eq, lhs=n, rhs=rhs_dim)
        error_memref = mlir_lower._get_or_create_error_global()
        dims_mismatch = arith.xori(dims_match, arith.constant(result=T.i(1), value=1))
        with scf.if_ctx_manager(dims_mismatch):
            set_error_code_if_zero(error_memref, KERNEL_ERROR_CODES[ValueError])
            scf.yield_([])

        element_type = mlir_lower.get_value_type(target_type)
        empty = tensor.empty(sizes=[c1, c1], element_type=element_type)

        zero = arith.constant(
            result=element_type,
            value=0 if isinstance(element_type, ir.IntegerType) else 0.0,
        )
        result_tensor = linalg.fill(zero, outs=[empty])

        # TODO: use linalg.dot instead of scf.ForOp. Currently, this exposes a race condition.
        loop = scf.ForOp(lower_bound=c0, upper_bound=n, step=c1, iter_args=[result_tensor])

        with ir.InsertionPoint(loop.body):
            i = loop.induction_variable
            current_result = loop.inner_iter_args[0]

            lhs_element = tensor.extract(tensor=lhs_tensor, indices=[i])
            rhs_element = tensor.extract(tensor=rhs_tensor, indices=[i])

            product = mul(lhs_element, rhs_element)
            current_value = tensor.extract(tensor=current_result, indices=[c0, c0])
            new_value = add(current_value, product)

            updated_result = tensor.insert(scalar=new_value, dest=current_result, indices=[c0, c0])
            scf.yield_([updated_result])

        result_tensor = loop.results[0]

        scalar_value = tensor.extract(tensor=result_tensor, indices=[c0, c0])
        mlir_lower.store_var(target, scalar_value)
