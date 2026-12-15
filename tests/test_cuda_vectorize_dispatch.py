# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np
import pytest

from numba_cuda_mlir import cuda
from cuda.core.utils import StridedMemoryView
from ufunc_gpu_utils import CAIOnly, to_gpu, from_gpu
from numba_cuda_mlir.numba_cuda.core.errors import TypingError
from numba_cuda_mlir.numba_cuda.types import int32
from numba_cuda_mlir.testing import run_in_subprocess


def test_explicit_vectorize_from_cold_process():
    run_in_subprocess(
        """
        import numpy as np
        from cuda.bindings import driver
        from numba_cuda_mlir import cuda

        @cuda.vectorize("int64(int64)")
        def increment(x):
            return x + 1

        result = increment(41)
        assert result.dtype == np.dtype(np.int64)
        host = np.empty((), dtype=np.int64)
        assert driver.cuMemcpyDtoH(host.ctypes.data, result.ptr, host.nbytes)[0] == 0
        assert int(host) == 42
        """
    )


@pytest.mark.parametrize(
    "module_name",
    ["numba_cuda_mlir.ufunc_decorators", "numba_cuda_mlir.vectorizers"],
)
def test_vectorize_modules_import_before_cuda(module_name):
    run_in_subprocess(f"import {module_name}")


def test_vectorize_explicit_signature_conflicts_with_annotations():
    def add(a, b):
        return a + b

    add.__annotations__ = {"a": int32, "b": int32, "return": int32}
    with pytest.raises(TypeError, match="Conflicting signature sources") as exc:
        cuda.vectorize("int64(int32, int32)")(add)
    assert "annotations_as_signatures" not in str(exc.value)


def test_signatureless_annotated_vectorize_specializes_from_inputs():
    def identity(x):
        return x

    identity.__annotations__ = {"x": int32, "return": int32}
    vectorized = cuda.vectorize()(identity)
    assert not vectorized.functions
    for values in (np.array([1, 2], dtype=np.int32), np.array([1.5, -2.5], dtype=np.float32)):
        result = from_gpu(vectorized(to_gpu(values)))
        np.testing.assert_array_equal(result, values)
        assert result.dtype == values.dtype


def test_reused_vectorize_decorator_rejects_caching_every_time():
    decorate = cuda.vectorize(cache=True)
    for func in (lambda x: x + 1, lambda x: x * 2):
        with pytest.raises(TypeError, match="caching is not supported"):
            decorate(func)


def test_reused_vectorize_decorator_preserves_identity():
    decorate = cuda.vectorize(identity=0)
    for func in (lambda a, b: a + b, lambda a, b: a | b):
        assert decorate(func)._reduce_states()["identity"] == 0


def test_override_precedes_coercion_and_compilation():
    @cuda.vectorize()
    def square(x):
        return x * x

    class Wrapped:
        def __init__(self, values):
            self.values = values

        def __array__(self, *args, **kwargs):
            raise AssertionError("wrapper must not be coerced")

        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            assert method == "__call__"
            return Wrapped(ufunc(*(x.values for x in inputs), **kwargs))

    result = square(Wrapped(to_gpu(np.array([2.0, -3.0], dtype=np.float32))))
    np.testing.assert_array_equal(from_gpu(result.values), [4.0, 9.0])


def test_override_subclass_precedence_and_notimplemented():
    calls = []

    @cuda.vectorize()
    def add(x, y):
        return x + y

    class Base:
        def __array_ufunc__(self, ufunc, method, *args, **kwargs):
            calls.append("base")
            return 7

    class Sub(Base):
        def __array_ufunc__(self, ufunc, method, *args, **kwargs):
            calls.append("sub")
            return NotImplemented

    assert add(Base(), Sub()) == 7
    assert calls == ["sub", "base"]
    calls.clear()
    with pytest.raises(TypeError, match="NotImplemented"):
        add(Sub(), Sub())
    assert calls == ["sub"]


def test_override_preserves_eligible_unrelated_order():
    ternary = cuda.vectorize()(lambda x, y, z: x + y + z)

    class Base:
        def __array_ufunc__(self, *args, **kwargs):
            return "base"

    class Other:
        def __array_ufunc__(self, *args, **kwargs):
            return "other"

    class Sub(Base):
        def __array_ufunc__(self, *args, **kwargs):
            return "sub"

    assert ternary(Base(), Other(), Sub()) == "other"
    assert ternary(Base(), Sub(), Other()) == "sub"


def test_override_output_normalization_and_refusal():
    @cuda.vectorize()
    def square(x):
        return x * x

    class Output:
        def __array_ufunc__(self, ufunc, method, *args, **kwargs):
            assert kwargs["out"] == (self,)
            return self

    destination = Output()
    assert square(np.array([2.0]), destination) is destination
    assert square(np.array([2.0]), out=destination) is destination

    class Refuse:
        __array_ufunc__ = None

    with pytest.raises(TypeError, match="does not support ufuncs"):
        square(Refuse())


def test_override_exception_propagates():
    @cuda.vectorize()
    def square(x):
        return x * x

    class Broken:
        def __array_ufunc__(self, *args, **kwargs):
            raise RuntimeError("consumer failure")

    with pytest.raises(RuntimeError, match="consumer failure"):
        square(Broken())


def test_lazy_specializes_by_dtype_and_preserves_return_type():
    square = cuda.vectorize()(lambda x: x * x)
    a = np.array([2.0, -3.0], dtype=np.float32)
    b = np.array([1.5, 4.0, -2.0], dtype=np.float64)
    np.testing.assert_array_equal(from_gpu(square(to_gpu(a))), a * a)
    np.testing.assert_array_equal(from_gpu(square(to_gpu(b))), b * b)
    np.testing.assert_array_equal(from_gpu(square(to_gpu(a.reshape(1, 2)))), (a * a).reshape(1, 2))
    assert isinstance(square(to_gpu(a)), StridedMemoryView)
    assert square(to_gpu(a)).dtype == np.dtype(np.float32)
    assert square(to_gpu(b)).dtype == np.dtype(np.float64)


def test_explicit_signatures_do_not_add_new_dtypes():
    @cuda.vectorize(["float32(float32)"])
    def square(x):
        return x * x

    with pytest.raises(TypeError, match="No matching version"):
        square(to_gpu(np.ones(3, dtype=np.float64)))


def test_lazy_concurrent_first_call():
    @cuda.vectorize()
    def square(x):
        return x * x

    inputs = [np.array([i, i + 1], dtype=np.float32) for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(square, [to_gpu(value) for value in inputs]))
    for values, result in zip(inputs, results):
        np.testing.assert_array_equal(from_gpu(result), values * values)


def test_lazy_concurrent_distinct_dtypes():
    square = cuda.vectorize()(lambda x: x * x)
    dtypes = (np.float32, np.float64, np.int32, np.int64)
    inputs = [np.array([i, i + 1], dtype=dtype) for i, dtype in enumerate(dtypes)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(square, [to_gpu(value) for value in inputs]))
    for values, result in zip(inputs, results):
        np.testing.assert_array_equal(from_gpu(result), values * values)


def test_invalid_host_input_does_not_prevent_supported_dtype():
    @cuda.vectorize()
    def square(x):
        return x * x

    with pytest.raises(TypeError):
        square(np.array(["bad"]))
    np.testing.assert_array_equal(
        from_gpu(square(to_gpu(np.array([2.0], dtype=np.float32)))), [4.0]
    )


def test_failed_lazy_compile_does_not_prevent_supported_dtype():
    @cuda.vectorize()
    def sine(x):
        return math.sin(x)

    with pytest.raises(TypingError):
        sine(to_gpu(np.array([2.0j], dtype=np.complex128)))
    values = np.array([0.5, -1.0], dtype=np.float32)
    np.testing.assert_allclose(from_gpu(sine(to_gpu(values))), np.sin(values), rtol=1e-6)


def test_empty_vectorize_output():
    @cuda.vectorize()
    def square(x):
        return x * x

    values = np.empty((0, 3), dtype=np.float32)
    result = square(to_gpu(values))
    assert result.shape == values.shape
    assert result.dtype == values.dtype


@pytest.mark.parametrize("explicit_stream", [False, True])
def test_transposed_gpu_output_receives_values(explicit_stream):
    square = cuda.vectorize(["float32(float32)"])(lambda x: x * x)
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    out = to_gpu(np.full((3, 2), -1, dtype=np.float32).T)
    stream = cuda.stream() if explicit_stream else 0
    assert square(to_gpu(values), out=out, stream=stream) is out
    np.testing.assert_array_equal(from_gpu(out), values * values)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 9, 100, 1025])
def test_reduce_lazy_nonmutating_and_returns_0d_smv(n):
    add = cuda.vectorize()(lambda a, b: a + b)
    host = np.arange(1, n + 1, dtype=np.int64)
    gpu = to_gpu(host)
    result = add.reduce(gpu)
    assert isinstance(result, StridedMemoryView)
    assert result.shape == ()
    assert result.dtype == np.dtype(np.int64)
    assert int(from_gpu(result)) == int(host.sum())
    np.testing.assert_array_equal(from_gpu(gpu), host)


def test_reduce_readonly_reversed_and_out_identity():
    add = cuda.vectorize()(lambda a, b: a + b)
    storage = to_gpu(np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32))
    reversed_ro = CAIOnly(storage, strides=(-4,), offset=16, readonly=True)
    result = add.reduce(reversed_ro)
    assert isinstance(result, StridedMemoryView)
    assert result.shape == ()
    np.testing.assert_allclose(from_gpu(result), 15.0)
    out = to_gpu(np.array(0.0, dtype=np.float32))
    assert add.reduce(reversed_ro, out=out) is out
    np.testing.assert_allclose(from_gpu(out), 15.0)


@pytest.mark.parametrize("step", [1, 2, -2])
@pytest.mark.parametrize("values, expected", [([10, 3, 2, 1], 6), ([10, 3, 2, 1, 4, 5, 6], 7)])
def test_reduce_subtraction_matches_numba_cuda_tree(step, values, expected):
    subtract = cuda.vectorize("int64(int64, int64)")(lambda a, b: a - b)
    host = np.array(values, dtype=np.int64)
    backing = np.zeros((host.size - 1) * abs(step) + 1, dtype=host.dtype)
    backing[::step] = host
    offset = (backing.size - 1) * host.itemsize if step < 0 else 0
    gpu = to_gpu(backing)
    view = CAIOnly(gpu, shape=host.shape, strides=(step * host.itemsize,), offset=offset)
    assert int(from_gpu(subtract.reduce(view))) == expected
    np.testing.assert_array_equal(from_gpu(gpu), backing)


def test_reduce_empty_rejected_regardless_of_identity():
    empty = to_gpu(np.empty(0, dtype=np.int32))
    out = to_gpu(np.array(-1, dtype=np.int32))
    stream = cuda.stream()
    for identity in (None, "reorderable", 0, 1):
        op = (lambda a, b: a * b) if identity == 1 else (lambda a, b: a + b)
        reduce = cuda.vectorize("int32(int32, int32)", identity=identity)(op).reduce
        for kwargs in ({}, {"out": out}):
            with pytest.raises(TypeError, match="Reduction on an empty array"):
                reduce(empty, stream=stream, **kwargs)
        assert int(from_gpu(out)) == -1


def test_reduce_override_dispatches_method_reduce():
    add = cuda.vectorize()(lambda a, b: a + b)

    class Wrapped:
        def __init__(self, values):
            self.values = values

        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            assert method == "reduce"
            assert kwargs.get("axis") == 0
            return Wrapped(ufunc.reduce(inputs[0].values))

    wrapped = Wrapped(to_gpu(np.array([1.0, 2.0, 3.0], dtype=np.float64)))
    result = add.reduce(wrapped, axis=0)
    assert isinstance(result, Wrapped)
    np.testing.assert_allclose(from_gpu(result.values), 6.0)


def test_reduce_validation_errors():
    add = cuda.vectorize()(lambda a, b: a + b)
    square = cuda.vectorize()(lambda x: x * x)
    widen = cuda.vectorize(["float64(int32, int32)"])(lambda a, b: float(a + b))

    with pytest.raises(ValueError, match="binary"):
        square.reduce(to_gpu(np.array([1.0, 2.0], dtype=np.float32)))
    with pytest.raises(ValueError, match="1-D"):
        add.reduce(to_gpu(np.ones((2, 2), dtype=np.float32)))
    with pytest.raises(TypeError, match="empty"):
        add.reduce(to_gpu(np.empty(0, dtype=np.float32)))
    with pytest.raises(TypeError, match="matching input and return dtypes"):
        widen.reduce(to_gpu(np.array([1, 2], dtype=np.int32)))
    with pytest.raises(TypeError):
        add.reduce(np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(TypeError):
        add.reduce(cuda.to_device(np.array([1.0, 2.0], dtype=np.float32)))
