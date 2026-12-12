# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from numba_cuda_mlir import cuda, extending, types
from numba_cuda_mlir._mlir.dialects import llvm
from numba_cuda_mlir.models import StructModel, register_model
from numba_cuda_mlir.numba_cuda.core.errors import UnsupportedError

GLOBAL_SCALE = 7


@cuda.jit(device=True)
def consume(fn, value):
    return fn(value)


def extension_consume(fn, value):
    raise RuntimeError("device-only")


@extending.overload(extension_consume, typing_registry=extending.typing_registry)
def overload_extension_consume(fn, value):
    specialization = extending.get_callable_specialization(fn, (value,))
    if specialization is None:
        return None

    def impl(fn, value):
        return fn(value)

    return impl


def test_returned_device_closures_keep_independent_environments():
    @cuda.jit(device=True, inline="never")
    def make_adder(bias):
        def add(value):
            return value + bias

        return add

    @cuda.jit(device=True, inline="never")
    def invoke(fn, value):
        return fn(value)

    @cuda.jit
    def kernel(bias, value, out):
        first = make_adder(bias)
        second = make_adder(bias + 1)
        out[0] = invoke(first, value)
        out[1] = invoke(second, value)
        out[2] = invoke(first, value + 2)

    out = np.empty(3, dtype=np.int64)
    for bias, value in ((7, 4), (-3, 2)):
        kernel[1, 1](bias, value, out)
        np.testing.assert_array_equal(out, [bias + value + i for i in range(3)])


def test_closure_binds_keywords_before_passing_environment():
    @cuda.jit(device=True, inline="never")
    def make_affine(enabled, scale):
        def affine(left, right):
            return left * scale + right if enabled else right

        return affine

    @cuda.jit(device=True, inline="never")
    def invoke(fn, x, y):
        return fn(right=y, left=x)

    @cuda.jit
    def kernel(enabled, scale, out):
        fn = make_affine(enabled, scale)
        out[0] = invoke(fn, 3, 7)

    out = np.empty(1, dtype=np.float64)
    for enabled, scale, expected in ((True, 2.5, 14.5), (False, -4.0, 7.0)):
        kernel[1, 1](enabled, scale, out)
        assert out[0] == expected


def test_sibling_mutation_prevents_snapshot():
    @cuda.jit(device=True, inline="never")
    def make_adder(bias):
        def add(value):
            return value + bias

        def increment():
            nonlocal bias
            bias += 1

        increment()
        return add

    @cuda.jit
    def kernel(bias, out):
        out[0] = make_adder(bias)(2)

    with pytest.raises(UnsupportedError, match="mutable nonlocal cell"):
        kernel[1, 1](3, np.empty(1, dtype=np.int64))


def test_same_layout_different_bodies_in_one_kernel():
    @cuda.jit(device=True, inline="never")
    def make_add(bias):
        return lambda x: bias + x

    @cuda.jit(device=True, inline="never")
    def make_subtract(bias):
        return lambda x: bias - x

    @cuda.jit(device=True, inline="never")
    def apply(fn, value):
        return fn(value)

    @cuda.jit
    def kernel(bias, x, out):
        out[0] = apply(make_add(bias), x)
        out[1] = apply(make_subtract(bias), x)

    out = np.empty(2, dtype=np.int64)
    kernel[1, 1](10, 4, out)
    np.testing.assert_array_equal(out, [14, 6])


@pytest.mark.parametrize("inline", ["never", "always"])
def test_inline_and_noninline_device_factories(inline):
    @cuda.jit(device=True, inline=inline)
    def make_adder(bias):
        return lambda x: x + bias

    @cuda.jit(device=True, inline=inline)
    def forward(bias):
        return make_adder(bias)

    @cuda.jit
    def kernel(bias, other, output):
        first = forward(bias)
        second = forward(other)
        output[0] = consume(first, 6)
        output[1] = consume(second, 6)

    output = np.zeros(2, dtype=np.int64)
    kernel[1, 1](15, -7, output)
    np.testing.assert_array_equal(output, [21, -1])


def test_local_inlining_preserves_nested_escaping_capture_analysis():
    @cuda.jit
    def kernel(bias, output):
        def make(value):
            return lambda x: x + value

        output[0] = consume(make(bias), 4)

    output = np.zeros(1, dtype=np.int64)
    kernel[1, 1](7, output)
    assert output[0] == 11


def test_computed_local_host_freevar_and_global_captures():
    host_offset = 13

    @cuda.jit
    def kernel(bias, output):
        scaled = bias * 2
        fn = lambda x: x * GLOBAL_SCALE + scaled + host_offset
        output[0] = consume(fn, 4)

    output = np.zeros(1, dtype=np.int64)
    for bias in (3, 19, -8):
        kernel[1, 1](bias, output)
        assert output[0] == 4 * GLOBAL_SCALE + bias * 2 + host_offset


def test_runtime_capture_extension_and_independent_state():
    @cuda.jit
    def kernel(bias, other, output):
        first = lambda x: x + bias
        second = lambda x: x + other
        output[0] = extension_consume(first, 4)
        output[1] = extension_consume(second, 4)
        output[2] = extension_consume(first, 8)

    output = np.zeros(3, dtype=np.int64)
    kernel[1, 1](11, -5, output)
    np.testing.assert_array_equal(output, [15, -1, 19])
    kernel[1, 1](-9, 20, output)
    np.testing.assert_array_equal(output, [-5, 24, -1])


def test_array_boolean_and_atomic_captures():
    @cuda.jit(device=True, inline="never")
    def run(fn, index):
        fn(index)

    @cuda.jit
    def kernel(values, visits, enabled, output):
        def body(index):
            output[index] = values[index] if enabled else -values[index]
            cuda.atomic.add(visits, index, 1)

        run(body, 1)

    values = np.array([5, 13], dtype=np.int64)
    for enabled in (True, False):
        visits = np.zeros(2, dtype=np.int32)
        output = np.zeros(2, dtype=np.int64)
        kernel[1, 1](values, visits, enabled, output)
        assert output[1] == (13 if enabled else -13)
        np.testing.assert_array_equal(visits, [0, 1])


@pytest.mark.parametrize("nested", [False, True])
def test_shared_memory_array_capture_across_device_call(nested):
    @cuda.jit(device=True, inline="never")
    def forward(fn, index):
        return fn(index)

    @cuda.jit
    def kernel(bias, output):
        values = cuda.shared.array(2, types.int64)
        values[0] = bias
        values[1] = bias + 1
        if nested:
            environment = ((values, None), bias)
            fn = lambda index: environment[0][0][index] + environment[1]
        else:
            fn = lambda index: values[index]
        output[0] = forward(fn, 1)

    output = np.zeros(1, dtype=np.int64)
    for bias in (7, -3):
        kernel[1, 1](bias, output)
        assert output[0] == (2 * bias + 1 if nested else bias + 1)


def test_struct_model_extension_capture():
    class PairType(types.Type):
        def __init__(self):
            super().__init__("ClosureTestPair")

    @register_model(PairType)
    class PairModel(StructModel):
        def __init__(self, dmm, fe_type):
            super().__init__(dmm, fe_type, [("first", types.int64), ("second", types.int64)])

    def make_pair(a, b):
        raise RuntimeError("device-only")

    def pair_sum(pair):
        raise RuntimeError("device-only")

    @extending.type_callable(make_pair)
    def type_make_pair(context):
        return lambda a, b: PairType()

    @extending.lowering_registry.lower(make_pair, types.int64, types.int64)
    def lower_make_pair(ctx, target, args, kwargs):
        val = llvm.UndefOp(ctx.get_mlir_type(PairType())).result
        val = llvm.insertvalue(val, ctx.load_var(args[0]), [0])
        val = llvm.insertvalue(val, ctx.load_var(args[1]), [1])
        ctx.store_var(target, val)

    @extending.type_callable(pair_sum)
    def type_pair_sum(context):
        return lambda pair: types.int64

    @extending.lowering_registry.lower(pair_sum, PairType)
    def lower_pair_sum(ctx, target, args, kwargs):
        from numba_cuda_mlir._mlir.dialects import arith
        from numba_cuda_mlir._mlir.extras import types as T

        val = ctx.load_var(args[0])
        a = llvm.extractvalue(T.i64(), val, [0])
        b = llvm.extractvalue(T.i64(), val, [1])
        ctx.store_var(target, arith.addi(a, b))

    extending.refresh_registries()

    @cuda.jit(device=True, inline="never")
    def forward(fn, x):
        return fn(x)

    @cuda.jit
    def kernel(a, b, x, out):
        pair = make_pair(a, b)
        fn = lambda delta: pair_sum(pair) + delta
        out[0] = forward(fn, x)

    out = np.zeros(1, dtype=np.int64)
    for a, b, x in ((3, 4, 5), (-2, 9, 1)):
        kernel[1, 1](a, b, x, out)
        assert out[0] == a + b + x


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("capture_kind", ["scalar", "tuple", "closure"])
def test_complex_capture_preserves_real_and_imaginary_parts(dtype, capture_kind):
    if capture_kind == "scalar":

        @cuda.jit(device=True)
        def make(bias):
            return lambda value: value * bias + bias
    elif capture_kind == "tuple":

        @cuda.jit(device=True)
        def make(bias):
            environment = ((None, bias),)
            return lambda value: value * environment[0][1] + environment[0][1]
    else:

        @cuda.jit(device=True)
        def make(bias):
            inner = lambda value: value * bias
            return lambda value: inner(value) + bias

    @cuda.jit
    def kernel(bias, value, output):
        output[0] = consume(make(bias), value)

    output = np.zeros(1, dtype=dtype)
    value = dtype(2 - 3j)
    for bias in (dtype(3 + 2j), dtype(-7 + 5j)):
        kernel[1, 1](bias, value, output)
        np.testing.assert_array_equal(output, [value * bias + bias])


@pytest.mark.parametrize("nested", [False, True])
def test_captured_dtype_through_noninlined_device_call(nested):
    @cuda.jit(device=True, inline="never")
    def forward(fn, value):
        return fn(value)

    if nested:

        @cuda.jit
        def kernel(bias, output):
            environment = ((np.int64, None), bias)
            fn = lambda value: environment[0][0](value) + environment[1]
            output[0] = forward(fn, 3.5)
    else:

        @cuda.jit
        def kernel(bias, output):
            cast = np.int64
            fn = lambda value: cast(value) + bias
            output[0] = forward(fn, 3.5)

    output = np.zeros(1, dtype=np.int64)
    for bias in (7, -3):
        kernel[1, 1](bias, output)
        assert output[0] == np.int64(3.5) + bias


@pytest.mark.parametrize("inline", ["never", "always"])
@pytest.mark.parametrize("capture_kind", ["tuple", "closure"])
def test_composed_environments_across_nested_device_calls(inline, capture_kind):
    @cuda.jit(device=True)
    def transform(value):
        return value * 3

    if capture_kind == "tuple":

        @cuda.jit(device=True, inline=inline)
        def make(bias, enabled, values):
            environment = ((bias, enabled), (values, transform, None))
            return lambda index: (
                environment[1][1](environment[1][0][index]) + environment[0][0]
                if environment[0][1]
                else -environment[1][0][index]
            )
    else:

        @cuda.jit(device=True, inline=inline)
        def make(bias, enabled, values):
            inner = lambda index: values[index] if enabled else -values[index]
            return lambda index: inner(index) + bias

    @cuda.jit(device=True, inline=inline)
    def forward(bias, enabled, values):
        return make(bias, enabled, values)

    @cuda.jit
    def kernel(bias, enabled, values, output):
        output[0] = consume(forward(bias, enabled, values), 1)

    values = np.array([5, 13], dtype=np.int64)
    output = np.zeros(1, dtype=np.int64)
    for bias, enabled in ((7, True), (-2, False)):
        kernel[1, 1](bias, enabled, values, output)
        if capture_kind == "tuple":
            expected = 3 * values[1] + bias if enabled else -values[1]
        else:
            expected = (values[1] if enabled else -values[1]) + bias
        assert output[0] == expected


def test_static_function_module_and_dispatcher_captures():
    import math

    helper = abs

    @cuda.jit(device=True)
    def transform(value):
        return value * 3 - 2

    @cuda.jit(device=True, inline="never")
    def forward(fn, value):
        return fn(value)

    @cuda.jit
    def kernel(bias, value, output):
        alias = math
        fn = lambda x: helper(x) + bias
        fn_mod = lambda x: x + bias + alias.pi
        fn_static = lambda x: helper(x)
        output[0] = forward(fn, -4)
        output[1] = int(forward(fn_mod, 4))
        output[2] = forward(fn_static, -7)
        output[3] = extension_consume(transform, value)

    output = np.zeros(4, dtype=np.int64)
    kernel[1, 1](3, 7, output)
    np.testing.assert_array_equal(output, [7, int(7 + math.pi), 7, 19])


@pytest.mark.filterwarnings(
    "ignore::numba_cuda_mlir.numba_cuda.core.errors.NumbaExperimentalFeatureWarning"
)
@pytest.mark.parametrize("with_value", [False, True])
def test_static_callable_tuple_return_with_zero_or_one_runtime_leaf(with_value):
    @cuda.jit(device=True)
    def transform(value):
        return value * 3

    if with_value:

        @cuda.jit(device=True, inline="never")
        def package(fn, value):
            return ((fn, None), value)

        @cuda.jit
        def kernel(value, output):
            environment = package(transform, value)
            output[0] = environment[0][0](environment[1])
    else:

        @cuda.jit(device=True, inline="never")
        def package(fn):
            return ((fn,), None)

        @cuda.jit
        def kernel(value, output):
            environment = package(transform)
            output[0] = environment[0][0](value) if environment[1] is None else -1

    output = np.zeros(1, dtype=np.int64)
    for value in (7, -3):
        kernel[1, 1](value, output)
        assert output[0] == value * 3


def test_variadic_closure_across_device_call():
    @cuda.jit(device=True, inline="never")
    def forward(fn, left, right):
        return fn(left, right)

    @cuda.jit
    def kernel(bias, left, right, output):
        def fn(*values):
            return values[0] * 100 + values[1] + bias

        output[0] = forward(fn, left, right)

    output = np.zeros(1, dtype=np.int64)
    for bias, left, right in ((7, 2, 3), (-3, 5, -2)):
        kernel[1, 1](bias, left, right, output)
        assert output[0] == left * 100 + right + bias


@pytest.mark.parametrize("use_extension", [False, True])
def test_void_closure_side_effects(use_extension):
    @cuda.jit
    def kernel(bias, output):
        def write(value):
            output[0] = value + bias

        if use_extension:
            result = extension_consume(write, 4)
        else:
            result = consume(write, 4)
        output[1] = 1 if result is None else 0

    output = np.zeros(2, dtype=np.int64)
    for bias in (3, 19):
        kernel[1, 1](bias, output)
        np.testing.assert_array_equal(output, [4 + bias, 1])


def test_reassigned_shared_cell_rejected():
    @cuda.jit
    def kernel(bias, output):
        fn = lambda x: x + bias
        bias = bias + 1
        output[0] = consume(fn, 4)

    with pytest.raises(UnsupportedError, match="reassigned shared cell 'bias'"):
        kernel[1, 1](2, np.zeros(1, dtype=np.int64))


def test_loop_carried_shared_cell_rejected():
    @cuda.jit
    def kernel(output):
        for bias in range(3):
            fn = lambda x: x + bias
            if bias == 0:
                first = fn
        output[0] = consume(first, 10)

    with pytest.raises(UnsupportedError, match="loop-carried shared cell 'bias'"):
        kernel[1, 1](np.zeros(1, dtype=np.int64))


def test_capture_requires_dominating_initialization():
    @cuda.jit
    def kernel(initialize, bias, output):
        if initialize:
            local = bias
        fn = lambda x: x + local
        output[0] = consume(fn, 4)

    with pytest.raises(UnsupportedError, match="uninitialized shared cell 'local'"):
        kernel[1, 1](False, 7, np.zeros(1, dtype=np.int64))


def test_unrelated_reassignment_and_loop_construction_allowed():
    @cuda.jit
    def kernel(bias, output):
        temporary = 1
        temporary = temporary + 2
        for index in range(output.size):
            fn = lambda x: x + bias
            output[index] = consume(fn, index + temporary)

    output = np.zeros(3, dtype=np.int64)
    kernel[1, 1](7, output)
    np.testing.assert_array_equal(output, [10, 11, 12])


def test_directly_inlined_mutable_closure_remains_supported():
    @cuda.jit
    def kernel(bias, output):
        def update(value):
            nonlocal bias
            bias += value
            return bias

        output[0] = update(4)
        output[1] = update(5)

    output = np.zeros(2, dtype=np.int64)
    kernel[1, 1](3, output)
    np.testing.assert_array_equal(output, [7, 12])


def test_unsupported_dispatcher_specialization_declines():
    from numba_cuda_mlir.numba_cuda.types import Dispatcher

    @cuda.jit(types.int64(types.int64), device=True)
    def scalar_only(value):
        return value + 1

    scalar_only.disable_compile()
    specialization = extending.get_callable_specialization(
        Dispatcher(scalar_only), (types.float32[::1],)
    )
    assert specialization is None


@pytest.mark.parametrize("runtime_capture", [False, True])
def test_unspecializable_callable_allows_overload_fallback(runtime_capture):
    def invoke_or_negate(fn, value):
        raise RuntimeError("device-only")

    @extending.overload(invoke_or_negate, typing_registry=extending.typing_registry)
    def overload_invoke_or_negate(fn, value):
        if extending.get_callable_specialization(fn, (value,)) is None:

            def fallback(fn, value):
                return -value

            return fallback

        def invoke(fn, value):
            return fn(value)

        return invoke

    @cuda.jit(device=True)
    def array_only(value):
        return value[0]

    @cuda.jit
    def kernel(bias, output):
        if runtime_capture:
            fn = lambda value: value[0] + bias
            output[0] = invoke_or_negate(fn, bias)
        else:
            output[0] = invoke_or_negate(array_only, bias)

    output = np.zeros(1, dtype=np.int64)
    for bias in (7, -3):
        kernel[1, 1](bias, output)
        assert output[0] == -bias


def test_repeated_closure_conversion_does_not_grow_registries():
    from types import SimpleNamespace

    from numba_cuda_mlir.device_closures import ConvertDeviceClosures
    from numba_cuda_mlir.numba_cuda.compiler import run_frontend

    def factory(bias):
        return lambda value: value + bias

    registries = (
        extending.typing_registry.functions,
        extending.typing_registry.globals,
        extending.lowering_registry.functions,
    )
    previous = None
    for _ in range(3):
        state = SimpleNamespace(func_ir=run_frontend(factory))
        ConvertDeviceClosures().run_pass(state)
        sizes = tuple(len(registry) for registry in registries)
        if previous is not None:
            assert sizes == previous
        previous = sizes


def test_captured_array_store_survives_dce():
    @cuda.jit(device=True, inline="always")
    def helper(value):
        return value + 1

    @cuda.jit(device=True, inline="never")
    def invoke(fn, value):
        fn(value)

    @cuda.jit
    def kernel(values, bias, out):
        def write(index):
            if index >= 0:
                out[index] = helper(values[index]) + bias

        invoke(write, 1)

    values = np.array([10, 20], dtype=np.int64)
    out = np.zeros(2, dtype=np.int64)
    kernel[1, 1](values, 5, out)
    np.testing.assert_array_equal(out, [0, 26])
