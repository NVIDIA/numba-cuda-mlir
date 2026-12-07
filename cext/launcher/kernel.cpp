/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "kernel.h"

#include "check.h"
#include "cuda_loader.h"
#include "cuda_helper.h"
#include "ref_ptr.h"

#include <cstdint>
#include "cuda_shim.h"
#include <dlpack.h>

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <optional>
#include <string>
#include <utility>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

PyObject* g___cuda_array_interface___pyunicode;
PyObject* g___array_interface___pyunicode;
PyObject* g_typestr_pyunicode;
PyObject* g_shape_pyunicode;
PyObject* g_data_pyunicode;
PyObject* g_strides_pyunicode;
PyObject* g_is_device_accessible_pyunicode;
PyObject* g_dtype_pyunicode;
PyObject* g_ptr_pyunicode;
PyObject* g__layout_pyunicode;
PyObject* g_str_pyunicode;
PyObject* g_strides_in_bytes_pyunicode;
PyObject* g___dlpack___pyunicode;
PyObject* g_int64_pyunicode;
PyObject* g_resolve_cuda_array_interface_dtype;
PyObject* g__dispatch_token_pyunicode;

PyTypeObject* g_torch_Tensor_type;
PyTypeObject* g_torch_cuda_Stream_type;
PyObject* g_torch_to_dlpack_func;
PyObject* g_torch_cuda_getCurrentRawStream;

PyTypeObject* g_cupy_ndarray_type;
PyTypeObject* g_cupy_cuda_Stream_type;
PyObject* g_cupy_cuda_get_current_stream;

PyTypeObject* g_numba_cuda_Stream_type;

PyTypeObject* g_cuda_core_Stream_type;

PyTypeObject* g_enum_Enum_type;

// numpy integer abstract base type; matches every signed/unsigned numpy
// integer scalar (int8/16/32/64, uint8/16/32/64, including aliases such as
// numpy.longlong).
PyTypeObject* g_numpy_integer_type;

constexpr uint8_t BYTE_BITWIDTH = 8;

constexpr const char* ERROR_CODE_GLOBAL_NAME = "__numba_cuda_mlir_error_code";

void* allocate_aligned_storage(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0)
        return nullptr;
    return ptr;
#endif
}

void free_aligned_storage(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

// Forward declarations
class CudaLibrary;
Status check_kernel_error_code(const CudaLibrary& lib);


// RAII wrapper around CUlibrary
class CudaLibrary {
public:
    explicit CudaLibrary(CUlibrary lib, CUcontext ctx) : lib_(lib), ctx_(ctx) {}

    CudaLibrary(CudaLibrary&& other) : lib_(other.lib_), ctx_(other.ctx_) {
        other.lib_ = nullptr;
        other.ctx_ = nullptr;
    }

    CudaLibrary(const CudaLibrary&) = delete;
    void operator=(const CudaLibrary&) = delete;

    ~CudaLibrary() {
        if (lib_) {
            CUresult res = g_cuLibraryUnload(lib_);
            CHECK(res == CUDA_SUCCESS);
        }
    }

    const CUlibrary& get() const {
        return lib_;
    }

    CUcontext context() const {
        return ctx_;
    }

private:
    CUlibrary lib_;
    CUcontext ctx_;
};

Result<CudaLibrary> load_cuda_library(const void* cubin) {
    if (!ensure_cuda_available())
        return ErrorRaised;
    // Get current context to associate with library.
    // We require that CUDA is already initialized and a context exists.
    // This is typically done by numba's driver or by the user.
    CUcontext ctx;
    CUresult res = g_cuCtxGetCurrent(&ctx);
    if (res != CUDA_SUCCESS || ctx == nullptr) {
        return raise(PyExc_RuntimeError,
            "No CUDA context available. Ensure CUDA is initialized before launching kernels. "
            "This typically happens automatically when using numba_cuda_mlir operations.");
    }

    CUlibrary lib;
    res = g_cuLibraryLoadData(&lib, cubin, nullptr, nullptr, 0,
                              nullptr, nullptr, 0);
    if (res == CUDA_SUCCESS)
        return CudaLibrary(lib, ctx);

    return raise(PyExc_RuntimeError, "Failed to load CUDA library from binary data: %s",
                 get_cuda_error(res));
}

struct CudaKernel {
    CudaLibrary lib;
    CUkernel kernel;
};

Result<CudaKernel> load_cuda_kernel(const void* cubin, const char* func_name) {
    Result<CudaLibrary> lib = load_cuda_library(cubin);
    if (!lib.is_ok()) return ErrorRaised;

    CUkernel kernel;
    CUresult res = g_cuLibraryGetKernel(&kernel, lib->get(), func_name);
    if (res == CUDA_SUCCESS)
        return CudaKernel{std::move(*lib), kernel};

    return raise(PyExc_RuntimeError, "Failed to get kernel '%s' from library: %s",
                 func_name, get_cuda_error(res));
}

Status raise_kernel_error(int32_t code) {
    switch (code) {
        case 1: return raise(PyExc_AssertionError, "Kernel assertion failed");
        case 2: return raise(PyExc_IndexError, "Index out of bounds in kernel");
        case 3: return raise(PyExc_ValueError, "Invalid value in kernel");
        case 4: return raise(PyExc_RuntimeError, "Runtime error in kernel");
        case 5: return raise(PyExc_ZeroDivisionError, "Division by zero in kernel");
        default: return raise(PyExc_RuntimeError, "Kernel error (code %d)", code);
    }
}

Status check_kernel_error_code(const CudaLibrary& lib) {
    // Get error global from module
    CUmodule mod;
    CUresult err_res = g_cuLibraryGetModule(&mod, lib.get());
    if (err_res != CUDA_SUCCESS)
        return OK;

    CUdeviceptr error_ptr;
    size_t error_size;
    err_res = g_cuModuleGetGlobal(&error_ptr, &error_size, mod, ERROR_CODE_GLOBAL_NAME);
    if (err_res != CUDA_SUCCESS || error_size < sizeof(int32_t))
        return OK;

    // Ensure we're in the correct context
    CUcontext current_ctx;
    err_res = g_cuCtxGetCurrent(&current_ctx);
    if (err_res != CUDA_SUCCESS)
        return OK;

    CUcontext lib_ctx = lib.context();
    bool need_ctx_switch = (current_ctx != lib_ctx);
    CUcontext old_ctx = nullptr;

    if (need_ctx_switch) {
        err_res = g_cuCtxPushCurrent(lib_ctx);
        if (err_res != CUDA_SUCCESS)
            return OK;
    }

    // Synchronize to ensure kernel has completed
    err_res = g_cuCtxSynchronize();
    if (err_res != CUDA_SUCCESS) {
        if (need_ctx_switch) g_cuCtxPopCurrent(&old_ctx);
        return raise(PyExc_RuntimeError, "Failed to synchronize CUDA context: %s",
                     get_cuda_error(err_res));
    }

    // Read error code from device
    int32_t error_code = 0;
    err_res = g_cuMemcpyDtoH(&error_code, error_ptr, sizeof(int32_t));

    if (need_ctx_switch) {
        g_cuCtxPopCurrent(&old_ctx);
    }

    if (err_res != CUDA_SUCCESS)
        return OK;

    if (error_code != 0) {
        // Reset error code for next launch
        if (need_ctx_switch)
            g_cuCtxPushCurrent(lib_ctx);
        int32_t zero = 0;
        g_cuMemcpyHtoD(error_ptr, &zero, sizeof(int32_t));
        if (need_ctx_switch)
            g_cuCtxPopCurrent(&old_ctx);
        return raise_kernel_error(error_code);
    }

    return OK;
}

enum class ConstantArgType {
    INT64,
    UINT64,
    BOOL,
    FLOAT64,
    STRING,
};

struct ConstantArg {
    ConstantArgType type;
    union {
        int64_t i64;
        uint64_t u64;
        double f64;
    } value;
    std::string str;

    template <typename T>
    ConstantArg(T val) :
        type(std::is_floating_point_v<T> ? ConstantArgType::FLOAT64 : ConstantArgType::INT64),
        value{}
    {
        if constexpr (std::is_floating_point_v<T>) {
            value.f64 = static_cast<double>(val);
        } else {
            value.i64 = static_cast<int64_t>(val);
        }
    }

    ConstantArg(uint64_t val) :
        type(ConstantArgType::UINT64),
        value{}
    {
        value.u64 = val;
    }

    ConstantArg(bool val) :
        type(ConstantArgType::BOOL),
        value{}
    {
        value.i64 = static_cast<int64_t>(val);
    }

    explicit ConstantArg(std::string val) :
        type(ConstantArgType::STRING),
        value{},
        str(std::move(val))
    {}

    bool operator==(const ConstantArg& other) const {
        if (type != other.type) return false;
        switch (type) {
        case ConstantArgType::INT64:
        case ConstantArgType::BOOL:
            return value.i64 == other.value.i64;
        case ConstantArgType::UINT64:
            return value.u64 == other.value.u64;
        case ConstantArgType::FLOAT64:
            // compare bits of two floats directly
            uint64_t this_float_bits, other_float_bits;
            std::memcpy(&this_float_bits, &value.f64, sizeof(value.f64));
            std::memcpy(&other_float_bits, &other.value.f64, sizeof(other.value.f64));
            return this_float_bits == other_float_bits;
        case ConstantArgType::STRING:
            return str == other.str;
        default:
            return false;
        }
    }
};

[[maybe_unused]]
inline void hash_combine(size_t& h, size_t other) {
    h ^= other + 0x9e3779b9 + (h << 6) + (h >> 2);
}

template <typename T>
struct HashVector {
    size_t operator() (const std::vector<T>& v) const {
        size_t ret = 0;
        const std::hash<T> elem_hash;
        for (const T& x : v)
            hash_combine(ret, elem_hash(x));
        return ret;
    }
};

struct CudaKernelHandle {
    CudaKernel cukernel;
    PyPtr post_load_callback;
    bool cooperative = false;
    bool has_runtime_sized_shared_memory = false;
    // Descriptor units and required pointer alignment, in bytes, per array.
    std::vector<std::pair<int64_t, int64_t>> array_abi;
};

// This should compile to a no-op
inline uint32_t dtype_as_uint(DLDataType dtype) {
    return static_cast<uint32_t>(dtype.code)
        | (static_cast<uint32_t>(dtype.bits) << 8)
        | (static_cast<uint32_t>(dtype.lanes) << 16);
}

// Pack data type and array rank in a single int64_t so it could be used
// as a single constant for looking up the kernel in a family
int64_t pack_dtype_and_ndim(DLDataType dtype, size_t ndim) {
    uint64_t dtype_u = static_cast<uint64_t>(dtype_as_uint(dtype));
    return static_cast<int64_t>(dtype_u | (static_cast<uint64_t>(ndim) << 32));
}

struct KernelFamily : SimpleRefcount<KernelFamily> {
    using KernelMap = std::unordered_map<
            std::vector<ConstantArg>, CudaKernelHandle, HashVector<ConstantArg>>;

    KernelMap kernels_by_constants;
};

union CudaArg {
    void* device_ptr;
    uint16_t u16;
    int32_t i32;
    int64_t i64;
    float f32;
    double f64;
    struct {
        float real32;
        float imag32;
    } complex64;  // For complex64 (packed into 8 bytes)
};

CudaArg cuda_arg_device_ptr(void* ptr) {
    CudaArg arg = {};
    arg.device_ptr = ptr;
    return arg;
}

CudaArg cuda_arg_u16(uint16_t value) {
    CudaArg arg = {};
    arg.u16 = value;
    return arg;
}

CudaArg cuda_arg_i64(int64_t value) {
    CudaArg arg = {};
    arg.i64 = value;
    return arg;
}

CudaArg cuda_arg_f32(float value) {
    CudaArg arg = {};
    arg.f32 = value;
    return arg;
}

CudaArg cuda_arg_f64(double value) {
    CudaArg arg = {};
    arg.f64 = value;
    return arg;
}

// Metadata describing where each argument's data is stored in the flat cuargs vector
struct ArgMetadata {
    enum class Kind { Scalar, Array, TMADescriptor };
    Kind kind;
    size_t start_idx;  // Start index in LaunchHelper.cuargs
    size_t ndim;       // For arrays: number of dimensions; for scalars: 0

    bool is_array() const { return kind == Kind::Array; }
    bool is_tma_descriptor() const { return kind == Kind::TMADescriptor; }
};

// Info needed to copy scalar records back from device to host after kernel
struct RecordCopyInfo {
    void* host_ptr;
    CUdeviceptr device_ptr;
    size_t size;
};

struct LaunchHelper {
    std::vector<PyTypeObject*> pyarg_types;
    std::vector<ArgMetadata> arg_metadata;  // Metadata for each argument
    std::vector<CudaArg> cuargs;  // Flat storage: all ptrs, offsets, shapes, strides, scalars
    std::vector<void*> cuarg_pointers;  // Built just before launch
    std::vector<ConstantArg> constants;
    CUcontext cuda_context;
    LaunchHelper* next_free;
    std::vector<void*> aligned_tma_descriptors; // 128-byte aligned storage for TMA descriptors
    std::vector<RecordCopyInfo> record_copies; // Info for copying scalar records back to host

    ~LaunchHelper() {
        for (void* ptr : aligned_tma_descriptors) {
            if (ptr)
                free_aligned_storage(ptr);
        }
        for (const auto& info : record_copies) {
            if (info.device_ptr)
                g_cuMemFree(info.device_ptr);
        }
    }
};

LaunchHelper* g_helper_freelist;

#ifdef Py_GIL_DISABLED
std::mutex& helper_freelist_mutex() {
    static auto* mutex = new std::mutex;
    return *mutex;
}
#endif

struct LaunchHelperDeleter {
    void operator() (LaunchHelper* helper) const {
#ifdef Py_GIL_DISABLED
        std::lock_guard<std::mutex> guard(helper_freelist_mutex());
#endif
        helper->next_free = g_helper_freelist;
        g_helper_freelist = helper;
    }
};

using LaunchHelperPtr = std::unique_ptr<LaunchHelper, LaunchHelperDeleter>;


LaunchHelperPtr launch_helper_get() {
#ifdef Py_GIL_DISABLED
    std::lock_guard<std::mutex> guard(helper_freelist_mutex());
#endif
    if (g_helper_freelist) {
        LaunchHelper* ret = g_helper_freelist;
        g_helper_freelist = ret->next_free;
        return LaunchHelperPtr(ret);
    } else {
        return LaunchHelperPtr(new LaunchHelper());
    }
}

enum class PythonArgKind {
    // A torch.Tensor that we can access via torch._C._to_dlpack
    TorchTensorDlpack,
    // An object with __dlpack__ method
    DlpackArray,
    StridedMemoryView,
    // An object with __cuda_array_interface__
    CudaArray,
    // Python `int`,
    PyLong,
    // Python `float`
    PyFloat,
    // numpy.float16 (half precision float)
    NpFloat16,
    // numpy.float32 (single precision float)
    NpFloat32,
    // Python `complex` or numpy.complex128 (both are complex128)
    PyComplex,
    // numpy.complex64 (single precision complex)
    NpComplex64,
    // A TMA descriptor
    TMADescriptor,
    // numpy.void (scalar record/structured dtype, host memory)
    NumpyVoid,
    // DeviceRecord (scalar record already on device)
    DeviceRecord,
    // Python Enum with int or float value (IntEnum is handled directly as PyLong)
    PyEnum,
    // numpy.datetime64 or numpy.timedelta64 scalar (stored as int64)
    NpDatetime,
    // numpy signed/unsigned integer scalar (int8/16/32/64, uint8/16/32/64)
    NpInteger,
};

enum class ParameterKind {
    Array,
    Integer,
    Float,
    Complex,
    Record
};

Result<std::pair<PythonArgKind, ParameterKind>> classify_arg(PyObject* arg) {
    if (PyLong_Check(arg))
        return {{PythonArgKind::PyLong, ParameterKind::Integer}};

    if (PyFloat_Check(arg))
        return {{PythonArgKind::PyFloat, ParameterKind::Float}};

    // Check for Python Enum types. IntEnum members pass PyLong_Check above,
    // but regular Enum members need special handling to extract their value.
    if (g_enum_Enum_type) {
        int is_enum = PyObject_IsInstance(arg, (PyObject*)g_enum_Enum_type);
        if (is_enum < 0)
            return ErrorRaised;
        if (is_enum) {
            PyObject* value = PyObject_GetAttrString(arg, "value");
            if (!value)
                return ErrorRaised;
            bool is_int = PyLong_Check(value);
            bool is_float = PyFloat_Check(value);
            const char* val_type_name = Py_TYPE(value)->tp_name;
            Py_DECREF(value);
            if (is_int)
                return {{PythonArgKind::PyEnum, ParameterKind::Integer}};
            if (is_float)
                return {{PythonArgKind::PyEnum, ParameterKind::Float}};
            // Enum with unsupported value type (tuple, str, etc.)
            return raise(PyExc_TypeError,
                "Enum members with %s values are not supported. "
                "Only integer and float valued enums are supported.",
                val_type_name);
        }
    }

    // Check for numpy scalar types by name
    const char* type_name = Py_TYPE(arg)->tp_name;

    // numpy.float16 (half precision float)
    if (type_name && strcmp(type_name, "numpy.float16") == 0)
        return {{PythonArgKind::NpFloat16, ParameterKind::Float}};

    // numpy.float32 (single precision float)
    if (type_name && strcmp(type_name, "numpy.float32") == 0)
        return {{PythonArgKind::NpFloat32, ParameterKind::Float}};

    // numpy.datetime64 and numpy.timedelta64 scalars (stored as int64)
    if (type_name && (strcmp(type_name, "numpy.datetime64") == 0
                   || strcmp(type_name, "numpy.timedelta64") == 0))
        return {{PythonArgKind::NpDatetime, ParameterKind::Integer}};

    // numpy signed/unsigned integer scalars. These must be marshalled with
    // their native width preserved, so the launcher classifies them directly
    // instead of letting the Python side widen them to a Python int.
    if (g_numpy_integer_type) {
        int is_np_int = PyObject_IsInstance(arg, (PyObject*)g_numpy_integer_type);
        if (is_np_int < 0)
            return ErrorRaised;
        if (is_np_int)
            return {{PythonArgKind::NpInteger, ParameterKind::Integer}};
    }

    // Check for numpy.complex64 before PyComplex_Check
    // numpy.complex64 is NOT a subclass of Python complex, but numpy.complex128 IS
    if (type_name && strcmp(type_name, "numpy.complex64") == 0)
        return {{PythonArgKind::NpComplex64, ParameterKind::Complex}};

    if (PyComplex_Check(arg))
        return {{PythonArgKind::PyComplex, ParameterKind::Complex}};

    if (g_torch_Tensor_type && PyObject_TypeCheck(arg, g_torch_Tensor_type)) {
        // Calling torch._C._to_dlpack(arg) is much faster than calling arg.__dlpack__()
        // because it goes straight into C++ code, with no Python in between.
        if (g_torch_to_dlpack_func)
            return {{PythonArgKind::TorchTensorDlpack, ParameterKind::Array}};
    }

    // Recognize TMA descriptors
    // Custom TMA descriptor wrappers have __tma_descriptor_c_api__()
    if (PyObject_HasAttrString(arg, "__tma_descriptor_c_api__"))
        return {{PythonArgKind::TMADescriptor, ParameterKind::Integer}};

    // cuda.bindings.driver.CUtensorMap from cuda-python
    if (type_name && strcmp(type_name, "cuda.bindings.driver.CUtensorMap") == 0) {
        if (PyObject_HasAttrString(arg, "getPtr") && PyObject_HasAttrString(arg, "opaque"))
            return {{PythonArgKind::TMADescriptor, ParameterKind::Integer}};
    }

    // Check for numpy.void or record (scalar record/structured dtype) before __cuda_array_interface__
    // numpy.void has __array_interface__ but not __cuda_array_interface__
    // Numba wraps numpy.void scalars in a type called "record"
    if (type_name && (strcmp(type_name, "numpy.void") == 0 || strcmp(type_name, "record") == 0))
        return {{PythonArgKind::NumpyVoid, ParameterKind::Record}};

    // DeviceRecord: a scalar record already resident in device memory.
    // It has __cuda_array_interface__ (inherited) but must be passed as a single pointer,
    // not as a memref descriptor — check before the generic __cuda_array_interface__ path.
    if (PyObject_HasAttrString(arg, "__device_record__"))
        return {{PythonArgKind::DeviceRecord, ParameterKind::Record}};

    if (type_name && strcmp(type_name, "cuda.core._memoryview.StridedMemoryView") == 0)
        return {{PythonArgKind::StridedMemoryView, ParameterKind::Array}};
    // Check __cuda_array_interface__ first - CUDA arrays (including managed arrays)
    // may also have __dlpack__ from numpy inheritance, but we should use the CUDA
    // interface for better compatibility
    if (PyObject_HasAttr(arg, g___cuda_array_interface___pyunicode))
        return {{PythonArgKind::CudaArray, ParameterKind::Array}};

    if (PyObject_HasAttr(arg, g___dlpack___pyunicode))
        return {{PythonArgKind::DlpackArray, ParameterKind::Array}};

    PyErr_Format(PyExc_TypeError, "Unsupported argument type %s", Py_TYPE(arg)->tp_name);
    return ErrorRaised;
}


using ScalarExtractor = void(*)(PyObject*, CudaArg*);

inline void fast_extract_np_float32(PyObject* obj, CudaArg* out) {
    out->f32 = (float)PyFloat_AsDouble(obj);
}

inline void fast_extract_py_float(PyObject* obj, CudaArg* out) {
    out->f64 = PyFloat_AS_DOUBLE(obj);
}

inline void fast_extract_py_long(PyObject* obj, CudaArg* out) {
    out->i64 = PyLong_AsLongLong(obj);
}

inline void fast_extract_np_integer(PyObject* obj, CudaArg* out) {
    // Convert the numpy scalar to a real Python int, then reuse pylong_as,
    // which reinterprets uint64 values above INT64_MAX as their bit pattern.
    PyObject* as_int = PyNumber_Index(obj);
    if (as_int) {
        out->i64 = pylong_as<int64_t>(as_int);
        Py_DECREF(as_int);
    }
}

ScalarExtractor get_scalar_extractor(PythonArgKind kind) {
    switch (kind) {
    case PythonArgKind::NpFloat32:  return fast_extract_np_float32;
    case PythonArgKind::PyFloat:    return fast_extract_py_float;
    case PythonArgKind::PyLong:     return fast_extract_py_long;
    case PythonArgKind::NpInteger:  return fast_extract_np_integer;
    default:                        return nullptr;
    }
}

std::vector<bool> effective_constant_arg_flags(
        const std::vector<bool>& constant_arg_flags,
        const std::vector<bool>& literal_arg_flags,
        const std::vector<PyTypeObject*>& arg_types) {
    assert(constant_arg_flags.size() == literal_arg_flags.size());

    // Tuple/list arguments are flattened before the native launch, while the
    // flags describe top-level Python parameters. Literal retry rejects that
    // ABI today, but every profile still needs one safe flag per native arg.
    std::vector<bool> effective_flags(arg_types.size(), false);
    const size_t represented_arg_count = std::min(arg_types.size(), constant_arg_flags.size());
    for (size_t i = 0; i < represented_arg_count; ++i) {
        // Numba literal typing accepts exact built-in int/bool values, not
        // int subclasses, IntEnum members, or NumPy integer scalars.
        bool literal_eligible = arg_types[i] == &PyLong_Type || arg_types[i] == &PyBool_Type;
        effective_flags[i] = constant_arg_flags[i] || (literal_arg_flags[i] && literal_eligible);
    }
    return effective_flags;
}

struct PythonArgProfile {
    RefPtr<KernelFamily> family;
    std::vector<PythonArgKind> arg_kinds;
    std::vector<bool> constant_arg_flags;

    // Populated on first use: per-arg fast extractors for all-scalar, no-constant profiles.
    // Empty if the profile contains arrays, TMA descriptors, or unsupported scalar types.
    std::vector<ScalarExtractor> fast_extractors;
    bool fast_path_checked = false;

    void maybe_init_fast_path() {
        if (fast_path_checked) return;
        fast_path_checked = true;

        // Only enable if no arg is constant and all args have a fast extractor
        std::vector<ScalarExtractor> extractors;
        extractors.reserve(arg_kinds.size());
        for (size_t i = 0; i < arg_kinds.size(); ++i) {
            if (constant_arg_flags[i])
                return;  // constant args need the full path
            ScalarExtractor ex = get_scalar_extractor(arg_kinds[i]);
            if (!ex) return;  // unsupported type (array, complex, etc.)
            extractors.push_back(ex);
        }
        fast_extractors = std::move(extractors);
    }
};

// Concatenate values of two chars in a single unsigned integer
#define CHAR_PAIR(x, y) \
    (\
        (static_cast<unsigned>(static_cast<unsigned char>((x))) << 16) \
        | (static_cast<unsigned>(static_cast<unsigned char>((y)))) \
    )


// First character of the type code in a DLPack/CAI typestr ("|V16" -> 'V').
char str_first_char(PyObject* typestr) {
    Py_ssize_t len;
    const char* str = PyUnicode_AsUTF8AndSize(typestr, &len);
    if (!str || len < 2) return '\0';
    return str[1];
}


Result<DLDataType> parse_typestr(PyObject* typestr, const char* label) {
    if (!PyUnicode_Check(typestr)) {
        PyErr_Format(PyExc_TypeError, "%s is not a string", label);
        return ErrorRaised;
    }

    Py_ssize_t len;
    const char* str = PyUnicode_AsUTF8AndSize(typestr, &len);
    if (!str) return ErrorRaised;

    if (len < 3) {
        PyErr_Format(PyExc_TypeError, "%s has invalid value %S", label, typestr);
        return ErrorRaised;
    }

    // TODO: support big endian one day?
    if (str[0] != '<' && str[0] != '|') {
        PyErr_SetString(PyExc_TypeError, "Only little-endian types are supported");
        return ErrorRaised;
    }

    DLDataType ret;
    ret.lanes = 1;

    switch (str[1]) {
    case 'b': ret.code = kDLBool; break;
    case 'i': ret.code = kDLInt; break;
    case 'u': ret.code = kDLUInt; break;
    case 'f': ret.code = kDLFloat; break;
    case 'V': ret.code = kDLOpaqueHandle; break;  // void/record type
    case 'c': ret.code = kDLComplex; break;
    case 'M': ret.code = kDLInt; break;  // datetime64 - stored as int64
    case 'm': ret.code = kDLInt; break;  // timedelta64 - stored as int64
    case 'S': ret.code = kDLOpaqueHandle; break;  // byte string (CharSeq) - opaque bytes
    case 'U': ret.code = kDLOpaqueHandle; break;  // unicode string (UnicodeCharSeq) - opaque bytes
    default:
        PyErr_Format(PyExc_TypeError, "Unsupported type code %c", str[1]);
        return ErrorRaised;
    }

    // Void/record and byte strings encode bytes; Unicode encodes UTF-32 codepoints.
    if (str[1] == 'V' || str[1] == 'S' || str[1] == 'U') {
        char* endptr;
        long size = strtol(str + 2, &endptr, 10);
        if (endptr == str + 2 || *endptr != '\0' || size < 0) {
            PyErr_Format(PyExc_TypeError, "Invalid byte size in typestr: %s", str + 2);
            return ErrorRaised;
        }
        constexpr long max_opaque_size = (1L << 24) - 1;
        if (size > max_opaque_size / (str[1] == 'U' ? 4 : 1))
            return raise(PyExc_OverflowError, "Opaque dtype size exceeds native size encoding");
        if (str[1] == 'U')
            size *= 4;
        // Opaque sizes use bits for the low 8 bits and lanes for the high 16.
        // Keep exact logical bytes until the compiled storage ABI is selected.
        ret.bits = static_cast<uint8_t>(size & 0xFF);
        ret.lanes = static_cast<uint16_t>(size >> 8);
        return ret;
    }

    // datetime64/timedelta64 typestr has a unit suffix like "<M8[D]" or "<m8[ns]".
    // Parse only the byte count and ignore the unit.
    if (str[1] == 'M' || str[1] == 'm') {
        char* endptr;
        long size = strtol(str + 2, &endptr, 10);
        if (endptr == str + 2 || size <= 0) {
            PyErr_Format(PyExc_TypeError, "Invalid byte size in typestr: %s", str + 2);
            return ErrorRaised;
        }
        ret.bits = static_cast<uint8_t>(size * 8);
        return ret;
    }

    // str[3] is safe to index because there is always a NUL byte at the end
    switch (CHAR_PAIR(str[2], str[3])) {
    case CHAR_PAIR('1', '\0'): ret.bits = 8; break;
    case CHAR_PAIR('2', '\0'): ret.bits = 16; break;
    case CHAR_PAIR('4', '\0'): ret.bits = 32; break;
    case CHAR_PAIR('8', '\0'): ret.bits = 64; break;
    case CHAR_PAIR('1', '6'):
        if (!str[4]) {
            ret.bits = 128;
            break;
        }
        [[fallthrough]];
    default:
        PyErr_Format(PyExc_TypeError, "Unsupported byte size in typestr: %s", str + 2);
        return ErrorRaised;
    }


    return ret;
}


Result<PyPtr> resolve_cuda_array_dtype(PyObject* pyobj, PyObject* typestr,
                                        PyObject* owner_dtype = nullptr) {
    if (!g_resolve_cuda_array_interface_dtype) {
        PyPtr module = steal(PyImport_ImportModule("numba_cuda_mlir.numba_cuda.api_util"));
        if (!module) return ErrorRaised;
        PyPtr resolver = steal(PyObject_GetAttrString(module.get(), "resolve_cuda_array_interface_dtype"));
        if (!resolver) return ErrorRaised;
        g_resolve_cuda_array_interface_dtype = resolver.release();
    }
    PyPtr fetched_owner_dtype;
    if (!owner_dtype) {
        fetched_owner_dtype = steal(PyObject_GetAttr(pyobj, g_dtype_pyunicode));
        if (!fetched_owner_dtype) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return ErrorRaised;
            PyErr_Clear();
        }
        owner_dtype = fetched_owner_dtype.get();
    }
    PyPtr dtype = steal(PyObject_CallFunctionObjArgs(
        g_resolve_cuda_array_interface_dtype, typestr,
        owner_dtype ? owner_dtype : Py_None, nullptr));
    if (!dtype) return ErrorRaised;
    return std::move(dtype);
}


Result<std::string> array_dtype_identity_constant(PyObject* dtype, PyObject* typestr) {
    Py_ssize_t len;
    const char* str = PyUnicode_AsUTF8AndSize(typestr, &len);
    if (!str) return ErrorRaised;

    if (len < 2) return std::string();

    // DLDataType loses schema/unit information for opaque records and
    // datetime-like arrays, so include the Python dtype in the kernel key.
    switch (str[1]) {
    case 'V':
    case 'S':
    case 'U':
    case 'M':
    case 'm':
        break;
    default:
        return std::string();
    }

    if (dtype) {
        PyPtr repr = steal(PyObject_Repr(dtype));
        if (!repr) return ErrorRaised;

        Py_ssize_t repr_len;
        const char* repr_str = PyUnicode_AsUTF8AndSize(repr.get(), &repr_len);
        if (!repr_str) return ErrorRaised;
        return std::string(repr_str, repr_len);
    }

    return std::string(str, len);
}


Status compute_compact_row_major_strides(const std::vector<int64_t>& shapes,
                                          std::vector<int64_t>& strides) {
    size_t ndim = shapes.size();
    if (ndim == 0) return OK;

    strides.resize(ndim);
    strides[ndim - 1] = 1;

    for (size_t i = 0; i < ndim - 1; ++i) {
        size_t idx = ndim - 2 - i;
        strides[idx] = strides[idx + 1] * shapes[idx + 1];
        if (strides[idx] < INT64_MIN || strides[idx] > INT64_MAX)
            return raise(PyExc_OverflowError, "stride is too big");
    }

    return OK;
}


#define UNPACK_ARRAY_INTERFACE(dict, key) \
    PyObject* key = PyDict_GetItemWithError((dict).get(), g_##key##_pyunicode); \
    if (!key) { \
        if (!PyErr_Occurred()) \
            PyErr_SetString(PyExc_TypeError, \
                            "__cuda_array_interface__ is missing the '" #key "' key"); \
        return ErrorRaised; \
    }


#define ASSERT_NDIM(ndim) \
    if (static_cast<uintmax_t>(ndim) > UINT32_MAX) \
        return raise(PyExc_TypeError, "Input array exceeds max supported dimensions: %ld > %u", \
                     ndim, UINT32_MAX);


Status pack_array_metadata(PyObject* pyobj, PyObject* typestr, PyObject* owner_dtype,
                           intptr_t data_ptr_int, PyObject* shape, PyObject* strides,
                           const char* typestr_label, LaunchHelper& helper) {
    Result<DLDataType> dtype = parse_typestr(typestr, typestr_label);
    if (!dtype.is_ok()) return ErrorRaised;
    PyPtr resolved_dtype;
    const char type_code = str_first_char(typestr);
    if (type_code == 'V' || type_code == 'S' || type_code == 'U'
            || type_code == 'M' || type_code == 'm') {
        Result<PyPtr> resolved = resolve_cuda_array_dtype(pyobj, typestr, owner_dtype);
        if (!resolved.is_ok()) return ErrorRaised;
        resolved_dtype = std::move(*resolved);
    }

    void* data_ptr = reinterpret_cast<void*>(data_ptr_int);
    if (!helper.cuda_context)
        g_cuPointerGetAttribute(&helper.cuda_context, CU_POINTER_ATTRIBUTE_CONTEXT,
                                reinterpret_cast<CUdeviceptr>(data_ptr));

    if (!PyTuple_Check(shape))
        return raise(PyExc_TypeError, "Array shape is not a tuple");
    Py_ssize_t ndim = PyTuple_GET_SIZE(shape);
    ASSERT_NDIM(ndim);

    std::vector<int64_t> shapes;
    shapes.reserve(ndim);
    for (Py_ssize_t i = 0; i < ndim; ++i) {
        int64_t size = pylong_as<int64_t>(PyTuple_GET_ITEM(shape, i));
        if (PyErr_Occurred()) return ErrorRaised;
        shapes.push_back(size);
    }

    const int64_t itemsize = dtype->code == kDLOpaqueHandle
        ? (static_cast<int64_t>(dtype->lanes) << 8) | dtype->bits
        : std::max<int64_t>(1, (static_cast<int64_t>(dtype->bits) * dtype->lanes + 7) / BYTE_BITWIDTH);
    std::vector<int64_t> strides_vec;
    strides_vec.reserve(ndim);
    if (!strides || strides == Py_None) {
        if (!compute_compact_row_major_strides(shapes, strides_vec)) return ErrorRaised;
        for (auto& stride : strides_vec) stride *= itemsize;
    } else if (PyTuple_Check(strides) && PyTuple_GET_SIZE(strides) == ndim) {
        for (Py_ssize_t i = 0; i < ndim; ++i) {
            int64_t stride = pylong_as<int64_t>(PyTuple_GET_ITEM(strides, i));
            if (PyErr_Occurred()) return ErrorRaised;
            strides_vec.push_back(stride);
        }
    } else {
        return raise(PyExc_TypeError, "Array strides must be absent, None, or a tuple matching rank");
    }
    int64_t alignment = dtype->code == kDLComplex ? itemsize / 2 : itemsize;
    bool aligned = itemsize != 0;
    if (dtype->code == kDLOpaqueHandle) {
        alignment = str_first_char(typestr) == 'U' ? 4 : 1;
        if (str_first_char(typestr) == 'V') {
            PyPtr py_alignment = steal(PyObject_GetAttrString(resolved_dtype.get(), "alignment"));
            PyPtr py_fields = steal(PyObject_GetAttrString(resolved_dtype.get(), "fields"));
            PyPtr py_aligned = steal(PyObject_GetAttrString(resolved_dtype.get(), "isalignedstruct"));
            if (!py_alignment || !py_fields || !py_aligned) return ErrorRaised;
            alignment = pylong_as<int64_t>(py_alignment.get());
            if (PyErr_Occurred()) return ErrorRaised;
            int has_fields = PyObject_IsTrue(py_fields.get());
            int aligned_struct = PyObject_IsTrue(py_aligned.get());
            if (has_fields < 0 || aligned_struct < 0) return ErrorRaised;
            aligned = aligned && (!has_fields || aligned_struct);
        }
    }
    aligned = aligned && data_ptr_int % std::max<int64_t>(alignment, 1) == 0;
    for (int64_t stride : strides_vec) aligned = aligned && stride % itemsize == 0;

    // Store in flat cuargs vector: ptr, ptr, offset, shapes..., strides...
    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_device_ptr(data_ptr));  // allocated ptr
    helper.cuargs.push_back(cuda_arg_device_ptr(data_ptr));  // aligned ptr
    helper.cuargs.push_back(cuda_arg_i64(0));  // offset
    for (int64_t dim : shapes) {
        helper.cuargs.push_back(cuda_arg_i64(dim));
    }
    for (int64_t stride : strides_vec) {
        helper.cuargs.push_back(cuda_arg_i64(stride));
    }

    helper.arg_metadata.push_back({ArgMetadata::Kind::Array, start_idx, static_cast<size_t>(ndim)});
    helper.constants.push_back(ConstantArg(pack_dtype_and_ndim(*dtype, ndim)));
    helper.constants.push_back(ConstantArg(aligned));
    Result<std::string> dtype_identity = array_dtype_identity_constant(resolved_dtype.get(), typestr);
    if (!dtype_identity.is_ok()) return ErrorRaised;
    if (!dtype_identity->empty())
        helper.constants.push_back(ConstantArg(std::move(*dtype_identity)));
    return OK;
}

Status extract_cuda_array(PyObject* pyobj, LaunchHelper& helper) {
    PyPtr metadata = steal(PyObject_GetAttr(pyobj, g___cuda_array_interface___pyunicode));
    if (!metadata) return ErrorRaised;
    if (!PyDict_Check(metadata.get())) {
        PyErr_SetString(PyExc_TypeError,
                        "__cuda_array_interface__ returned a non-dictionary object");
        return ErrorRaised;
    }
    UNPACK_ARRAY_INTERFACE(metadata, typestr);
    UNPACK_ARRAY_INTERFACE(metadata, shape);
    UNPACK_ARRAY_INTERFACE(metadata, data);
    if (!PyTuple_Check(data) || PyTuple_GET_SIZE(data) != 2) {
        PyErr_SetString(PyExc_TypeError,
                        "__cuda_array_interface['data'] is not a tuple of length 2");
        return ErrorRaised;
    }
    PyObject* data_ptr_pylong = PyTuple_GET_ITEM(data, 0);
    if (!PyLong_Check(data_ptr_pylong)) {
        PyErr_SetString(PyExc_TypeError, "__cuda_array_interface['data'][0] is not an integer");
        return ErrorRaised;
    }
    if (!PyTuple_Check(shape))
        return raise(PyExc_TypeError, "__cuda_array_interface['shape'] is not a tuple");
    intptr_t data_ptr_int = pylong_as<intptr_t>(data_ptr_pylong);
    if (PyErr_Occurred()) return ErrorRaised;
    PyObject* strides = PyDict_GetItemWithError(metadata.get(), g_strides_pyunicode);
    if (!strides && PyErr_Occurred()) return ErrorRaised;
    return pack_array_metadata(pyobj, typestr, nullptr, data_ptr_int, shape, strides,
                               "__cuda_array_interface__['typestr']", helper);
}

Status extract_strided_memory_view(PyObject* pyobj, LaunchHelper& helper) {
    PyPtr is_dev = steal(PyObject_GetAttr(pyobj, g_is_device_accessible_pyunicode));
    if (!is_dev) return ErrorRaised;
    int dev_accessible = PyObject_IsTrue(is_dev.get());
    if (dev_accessible < 0) return ErrorRaised;
    if (!dev_accessible) {
        PyErr_SetString(PyExc_ValueError, "StridedMemoryView is not device-accessible");
        return ErrorRaised;
    }
    PyPtr dtype = steal(PyObject_GetAttr(pyobj, g_dtype_pyunicode));
    if (!dtype) return ErrorRaised;
    PyPtr shape = steal(PyObject_GetAttr(pyobj, g_shape_pyunicode));
    if (!shape) return ErrorRaised;
    PyPtr ptr = steal(PyObject_GetAttr(pyobj, g_ptr_pyunicode));
    if (!ptr) return ErrorRaised;
    PyPtr layout = steal(PyObject_GetAttr(pyobj, g__layout_pyunicode));
    if (!layout) return ErrorRaised;
    PyPtr typestr = steal(PyObject_GetAttr(dtype.get(), g_str_pyunicode));
    if (!typestr) return ErrorRaised;
    PyPtr strides = steal(PyObject_GetAttr(layout.get(), g_strides_in_bytes_pyunicode));
    if (!typestr || !strides) return ErrorRaised;
    if (!PyLong_Check(ptr.get()))
        return raise(PyExc_TypeError, "StridedMemoryView.ptr is not an integer");
    if (!PyTuple_Check(shape.get()))
        return raise(PyExc_TypeError, "StridedMemoryView.shape is not a tuple");
    intptr_t data_ptr_int = pylong_as<intptr_t>(ptr.get());
    if (PyErr_Occurred()) return ErrorRaised;
    return pack_array_metadata(pyobj, typestr.get(), dtype.get(), data_ptr_int, shape.get(),
                               strides.get(), "StridedMemoryView.dtype.str", helper);
}

Status extract_dlpack_common(PyObject* dlpack_capsule, LaunchHelper& helper) {
    void* ptr = PyCapsule_GetPointer(dlpack_capsule, "dltensor");
    if (!ptr) return ErrorRaised;
    DLManagedTensor* tensor = static_cast<DLManagedTensor*>(ptr);

    if (tensor->dl_tensor.device.device_type != kDLCUDA)
        return raise(PyExc_ValueError, "Input array is not on a CUDA device");

    // TODO: check device ID

    void* data_ptr = static_cast<char*>(tensor->dl_tensor.data) + tensor->dl_tensor.byte_offset;

    if (!helper.cuda_context)
        g_cuPointerGetAttribute(&helper.cuda_context, CU_POINTER_ATTRIBUTE_CONTEXT,
                                reinterpret_cast<CUdeviceptr>(data_ptr));

    int32_t ndim = tensor->dl_tensor.ndim;
    ASSERT_NDIM(ndim);

    std::vector<int64_t> shapes;
    shapes.reserve(ndim);
    for (int32_t i = 0; i < ndim; ++i) {
        shapes.push_back(tensor->dl_tensor.shape[i]);
    }

    std::vector<int64_t> strides_vec;
    strides_vec.reserve(ndim);
    if (!tensor->dl_tensor.strides) {
        if (!compute_compact_row_major_strides(shapes, strides_vec))
            return ErrorRaised;
    } else {
        for (int32_t i = 0; i < ndim; ++i) {
            strides_vec.push_back(tensor->dl_tensor.strides[i]);
        }
    }

    // DLPack bits describes the complete scalar, including both complex components.
    int64_t itemsize = std::max<int64_t>(1,
        (static_cast<int64_t>(tensor->dl_tensor.dtype.bits) * tensor->dl_tensor.dtype.lanes + 7)
        / BYTE_BITWIDTH);
    int64_t alignment = tensor->dl_tensor.dtype.code == kDLComplex ? itemsize / 2 : itemsize;
    bool aligned = reinterpret_cast<uintptr_t>(data_ptr) % std::max<int64_t>(alignment, 1) == 0;
    for (auto& stride : strides_vec) stride *= itemsize;

    // Store in flat cuargs vector: ptr, ptr, offset, shapes..., strides...
    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_device_ptr(data_ptr));  // allocated ptr
    helper.cuargs.push_back(cuda_arg_device_ptr(data_ptr));  // aligned ptr
    helper.cuargs.push_back(cuda_arg_i64(0));  // offset
    for (int64_t dim : shapes) {
        helper.cuargs.push_back(cuda_arg_i64(dim));
    }
    for (int64_t stride : strides_vec) {
        helper.cuargs.push_back(cuda_arg_i64(stride));
    }

    helper.arg_metadata.push_back({ArgMetadata::Kind::Array, start_idx, static_cast<size_t>(ndim)});
    helper.constants.push_back(ConstantArg(pack_dtype_and_ndim(tensor->dl_tensor.dtype, ndim)));
    helper.constants.push_back(ConstantArg(aligned));

    PyCapsule_SetName(dlpack_capsule, "used_dltensor");

    // We assume that __dlpack__ returns a view of the tensor,
    // so we release the capsule immediately. This should be OK for using with PyTorch
    // since it always returns a view.
    //
    // This is technically an incorrect implementation. To do it correctly, we would
    // need to implement a mechanism similar to the one found in Torch's CUDACachingAllocator:
    // instead of calling the deleter immediately, we would push a cudaEvent to the stream
    // after we launch the kernel, and only call the deleter once the event is ready.
    tensor->deleter(tensor);
    return OK;
}

Status extract_torch_tensor_dlpack(PyObject* pyobj, LaunchHelper& helper) {
    PyPtr dlpack_capsule = steal(PyObject_CallFunctionObjArgs(
                g_torch_to_dlpack_func, pyobj, nullptr));
    if (!dlpack_capsule) return ErrorRaised;

    return extract_dlpack_common(dlpack_capsule.get(), helper);
}

Status extract_dlpack(PyObject* pyobj, LaunchHelper& helper) {
    PyPtr dlpack_method = steal(PyObject_GetAttr(pyobj, g___dlpack___pyunicode));
    if (!dlpack_method) return ErrorRaised;

    PyPtr empty_args = steal(PyTuple_New(0));
    if (!empty_args) return ErrorRaised;

    PyPtr kwargs = steal(PyDict_New());
    if (!kwargs) return ErrorRaised;

    // stream -1 signals "producer must not perform any synchronization"
    PyPtr stream_value = steal(PyLong_FromLong(-1));
    if (!stream_value) return ErrorRaised;
    PyDict_SetItemString(kwargs.get(), "stream", stream_value.get());

    PyPtr dlpack_capsule = steal(PyObject_Call(
                dlpack_method.get(), empty_args.get(), kwargs.get()));
    if (!dlpack_capsule) return ErrorRaised;

    return extract_dlpack_common(dlpack_capsule.get(), helper);
}

inline Status extract_np_datetime(PyObject* pyobj, bool is_constant, LaunchHelper& helper) {
    // numpy.datetime64/timedelta64 are stored as int64 internally.
    // Call view() with the cached "int64" PyUnicode to get the numpy.int64
    // scalar, then extract.
    PyPtr int_view = steal(PyObject_CallMethod(pyobj, "view", "O", g_int64_pyunicode));
    if (!int_view) return ErrorRaised;
    int64_t value = pylong_as<int64_t>(int_view.get());
    if (PyErr_Occurred()) return ErrorRaised;

    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_i64(value));
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 0});

    if (is_constant)
        helper.constants.push_back(ConstantArg(value));

    return OK;
}

inline Status extract_py_long(PyObject* pyobj, bool is_constant, LaunchHelper& helper) {
    int64_t value;
    uint64_t unsigned_value = 0;
    bool is_unsigned = false;
    long long signed_value = PyLong_AsLongLong(pyobj);
    if (PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return ErrorRaised;
        PyErr_Clear();
        unsigned long long raw_unsigned_value = PyLong_AsUnsignedLongLong(pyobj);
        if (PyErr_Occurred()) return ErrorRaised;
        unsigned_value = static_cast<uint64_t>(raw_unsigned_value);
        value = static_cast<int64_t>(unsigned_value);
        is_unsigned = true;
    } else {
        value = static_cast<int64_t>(signed_value);
    }

    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_i64(value));
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 0});

    if (is_constant) {
        if (PyBool_Check(pyobj))
            helper.constants.push_back(ConstantArg(value != 0));
        else if (is_unsigned)
            helper.constants.push_back(ConstantArg(unsigned_value));
        else
            helper.constants.push_back(ConstantArg(value));
    }

    return OK;
}

inline Status extract_np_integer(PyObject* pyobj, bool is_constant, LaunchHelper& helper) {
    // Promote numpy integer scalar to PyLong, required for pylong_as's unsigned retry;
    // pylong_as keeps the exact 64-bit pattern, so uint64 > INT64_MAX round-trips.
    PyPtr as_int = steal(PyNumber_Index(pyobj));
    if (!as_int) return ErrorRaised;

    int64_t value = pylong_as<int64_t>(as_int.get());
    if (PyErr_Occurred()) return ErrorRaised;

    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_i64(value));
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 0});

    if (is_constant)
        helper.constants.push_back(ConstantArg(value));

    return OK;
}

inline Status extract_py_enum(PyObject* pyobj, bool is_constant, LaunchHelper& helper) {
    PyObject* value_attr = PyObject_GetAttrString(pyobj, "value");
    if (!value_attr) return ErrorRaised;

    size_t start_idx = helper.cuargs.size();
    PyObject* enum_type = (PyObject*)Py_TYPE(pyobj);
    if (is_constant)
        helper.constants.push_back(ConstantArg(reinterpret_cast<int64_t>(enum_type)));

    if (PyLong_Check(value_attr)) {
        int64_t value = pylong_as<int64_t>(value_attr);
        Py_DECREF(value_attr);
        if (PyErr_Occurred()) return ErrorRaised;
        helper.cuargs.push_back(cuda_arg_i64(value));
        if (is_constant)
            helper.constants.push_back(ConstantArg(value));
    } else {
        double value = PyFloat_AsDouble(value_attr);
        Py_DECREF(value_attr);
        if (PyErr_Occurred()) return ErrorRaised;
        helper.cuargs.push_back(cuda_arg_f64(value));
        if (is_constant)
            helper.constants.push_back(ConstantArg(value));
    }

    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 0});
    return OK;
}

Status extract_tma_descriptor(PyObject* pyobj, LaunchHelper& helper) {
  PyObject *res = nullptr;

  // Try __tma_descriptor_c_api__() first (custom wrapper objects)
  if (PyObject_HasAttrString(pyobj, "__tma_descriptor_c_api__")) {
    res = PyObject_CallMethod(pyobj, "__tma_descriptor_c_api__", nullptr);
    if (PyErr_Occurred())
      return ErrorRaised;
  }
  // Fall back to getPtr() for cuda.bindings.driver.CUtensorMap
  else if (PyObject_HasAttrString(pyobj, "getPtr")) {
    res = PyObject_CallMethod(pyobj, "getPtr", nullptr);
    if (PyErr_Occurred())
      return ErrorRaised;
  }
  else {
    return raise(PyExc_TypeError,
                 "TMA descriptor must have either __tma_descriptor_c_api__() or getPtr() method");
  }

  if (!PyLong_Check(res))
    return raise(PyExc_TypeError,
                 "TMA descriptor method returned a non-integer");

  intptr_t source_ptr = pylong_as<intptr_t>(res);

  // TMA descriptors are 128 bytes and MUST be 128-byte aligned
  const size_t TMA_DESCRIPTOR_SIZE = 128;

  // Allocate 128-byte aligned storage
  void* aligned_ptr = allocate_aligned_storage(128, TMA_DESCRIPTOR_SIZE);
  if (!aligned_ptr) {
    return raise(PyExc_MemoryError, "Failed to allocate aligned memory for TMA descriptor");
  }

  // Copy the 128-byte descriptor to aligned storage
  std::memcpy(aligned_ptr, reinterpret_cast<void*>(source_ptr), TMA_DESCRIPTOR_SIZE);

  // Store the pointer so we can free it later
  helper.aligned_tma_descriptors.push_back(aligned_ptr);

  // Store the aligned pointer
  helper.cuargs.push_back(cuda_arg_device_ptr(aligned_ptr));
  helper.arg_metadata.push_back(
      {ArgMetadata::Kind::TMADescriptor, helper.cuargs.size() - 1, 0});

  return OK;
}

void extract_py_float(PyObject* pyobj, bool is_constant, LaunchHelper& helper) {
    double value = PyFloat_AS_DOUBLE(pyobj);

    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_f64(value));
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 0});

    if (is_constant)
        helper.constants.push_back(ConstantArg(value));
}

static uint16_t double_to_f16_bits(double d) {
    float f = (float)d;
    uint32_t fbits;
    memcpy(&fbits, &f, sizeof(fbits));

    uint16_t sign = (fbits >> 16) & 0x8000;
    int32_t exp = ((fbits >> 23) & 0xFF) - 127;
    uint32_t mant = fbits & 0x7FFFFF;

    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00 | (mant ? ((mant >> 13) | 1) : 0));
    } else if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00);
    } else if (exp > -15) {
        return static_cast<uint16_t>(sign | ((uint16_t)(exp + 15) << 10) | (uint16_t)(mant >> 13));
    } else if (exp >= -24) {
        mant |= 0x800000;
        return static_cast<uint16_t>(sign | (uint16_t)(mant >> (-exp - 14 + 23)));
    }
    return sign;
}

Status extract_np_float16(PyObject* pyobj, bool is_constant, LaunchHelper& helper) {
    PyPtr py_float = steal(PyNumber_Float(pyobj));
    if (!py_float) return ErrorRaised;
    double value = PyFloat_AS_DOUBLE(py_float.get());

    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_u16(double_to_f16_bits(value)));
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 0});

    if (is_constant)
        helper.constants.push_back(ConstantArg(value));
    return OK;
}

void extract_np_float32(PyObject* pyobj, bool is_constant, LaunchHelper& helper) {
    // numpy.float32 scalar - extract as 32-bit float
    // Use PyFloat_AsDouble to convert numpy scalar to C double, then cast to float
    float value = (float)PyFloat_AsDouble(pyobj);

    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_f32(value));
    // Use ndim=3 to indicate this is a 32-bit float (distinguish from 64-bit which uses ndim=0)
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 3});

    if (is_constant)
        helper.constants.push_back(ConstantArg((double)value));
}

void extract_py_complex(PyObject* pyobj, bool is_constant, LaunchHelper& helper) {
    // Python complex uses two doubles internally (complex128)
    // Push real and imaginary parts as consecutive f64 values
    double real = PyComplex_RealAsDouble(pyobj);
    double imag = PyComplex_ImagAsDouble(pyobj);

    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_f64(real));
    helper.cuargs.push_back(cuda_arg_f64(imag));
    // Complex128 is 2 f64 scalars, use ndim=2 to indicate complex128 (2 doubles)
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 2});

    // Note: constants for complex not yet supported
    (void)is_constant;
}

void extract_np_complex64(PyObject* pyobj, bool is_constant, LaunchHelper& helper) {
    // numpy.complex64 stores two float32 values packed into 8 bytes
    // Extract via Python's __complex__ protocol, then convert to float
    float real, imag;
    PyObject* py_complex = PyObject_CallMethod(pyobj, "__complex__", nullptr);
    if (!py_complex) {
        PyErr_Clear();
        // Fallback: try to get real and imag attributes
        PyObject* real_obj = PyObject_GetAttrString(pyobj, "real");
        PyObject* imag_obj = PyObject_GetAttrString(pyobj, "imag");
        real = real_obj ? (float)PyFloat_AsDouble(real_obj) : 0.0f;
        imag = imag_obj ? (float)PyFloat_AsDouble(imag_obj) : 0.0f;
        Py_XDECREF(real_obj);
        Py_XDECREF(imag_obj);
    } else {
        real = (float)PyComplex_RealAsDouble(py_complex);
        imag = (float)PyComplex_ImagAsDouble(py_complex);
        Py_DECREF(py_complex);
    }

    // Pack both f32 values into a single 8-byte CudaArg entry
    // PTX expects one parameter pointing to 8 contiguous bytes
    size_t start_idx = helper.cuargs.size();
    CudaArg arg = {};
    arg.complex64.real32 = real;
    arg.complex64.imag32 = imag;
    helper.cuargs.push_back(arg);
    // ndim=1 indicates complex64 (one 8-byte entry containing two f32)
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 1});

    (void)is_constant;
}

Status extract_numpy_void(PyObject* pyobj, LaunchHelper& helper) {
    // numpy.void is a scalar record (structured dtype) on the HOST.
    // We need to allocate device memory, copy data there, and pass the device pointer.

    PyPtr dict = steal(PyObject_GetAttr(pyobj, g___array_interface___pyunicode));
    if (!dict) return ErrorRaised;

    if (!PyDict_Check(dict.get())) {
        PyErr_SetString(PyExc_TypeError, "__array_interface__ is not a dict");
        return ErrorRaised;
    }

    // Get the data pointer (host memory)
    PyObject* data = PyDict_GetItemWithError(dict.get(), g_data_pyunicode);
    if (!data) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_TypeError, "__array_interface__ is missing 'data'");
        return ErrorRaised;
    }

    if (!PyTuple_Check(data) || PyTuple_GET_SIZE(data) != 2) {
        PyErr_SetString(PyExc_TypeError, "__array_interface__['data'] is not a tuple of length 2");
        return ErrorRaised;
    }

    PyObject* data_ptr_pylong = PyTuple_GET_ITEM(data, 0);
    if (!PyLong_Check(data_ptr_pylong)) {
        PyErr_SetString(PyExc_TypeError, "__array_interface__['data'][0] is not an integer");
        return ErrorRaised;
    }

    intptr_t host_ptr_int = pylong_as<intptr_t>(data_ptr_pylong);
    if (PyErr_Occurred()) return ErrorRaised;
    void* host_ptr = reinterpret_cast<void*>(host_ptr_int);

    // Get record size from the itemsize attribute of the numpy.void object
    PyPtr itemsize_obj = steal(PyObject_GetAttrString(pyobj, "itemsize"));
    if (!itemsize_obj) return ErrorRaised;
    int64_t record_size = pylong_as<int64_t>(itemsize_obj.get());
    if (PyErr_Occurred()) return ErrorRaised;
    if (record_size <= 0) {
        PyErr_SetString(PyExc_ValueError, "Record itemsize must be positive");
        return ErrorRaised;
    }

    // Allocate device memory for the record
    CUdeviceptr device_ptr = 0;
    CUresult err = g_cuMemAlloc(&device_ptr, record_size);
    if (err != CUDA_SUCCESS) {
        const char* error_name = nullptr;
        g_cuGetErrorName(err, &error_name);
        PyErr_Format(PyExc_RuntimeError, "Failed to allocate device memory for record: %s",
                     error_name ? error_name : "unknown error");
        return ErrorRaised;
    }

    // Copy record data from host to device
    err = g_cuMemcpyHtoD(device_ptr, host_ptr, record_size);
    if (err != CUDA_SUCCESS) {
        g_cuMemFree(device_ptr);
        const char* error_name = nullptr;
        g_cuGetErrorName(err, &error_name);
        PyErr_Format(PyExc_RuntimeError, "Failed to copy record to device: %s",
                     error_name ? error_name : "unknown error");
        return ErrorRaised;
    }

    // Save info for copying back after kernel and for cleanup
    helper.record_copies.push_back({host_ptr, device_ptr, static_cast<size_t>(record_size)});

    // Store the device pointer
    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_device_ptr(reinterpret_cast<void*>(device_ptr)));
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 0});

    return OK;
}

Status extract_device_record(PyObject* pyobj, LaunchHelper& helper) {
    // DeviceRecord: data is already on device — extract pointer from __cuda_array_interface__
    // and pass it as a single pointer (no allocation or copy).
    PyPtr dict = steal(PyObject_GetAttr(pyobj, g___cuda_array_interface___pyunicode));
    if (!dict || !PyDict_Check(dict.get())) {
        PyErr_SetString(PyExc_TypeError, "DeviceRecord missing __cuda_array_interface__");
        return ErrorRaised;
    }

    PyObject* data = PyDict_GetItemWithError(dict.get(), g_data_pyunicode);
    if (!data) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_TypeError, "__cuda_array_interface__ is missing 'data'");
        return ErrorRaised;
    }
    if (!PyTuple_Check(data) || PyTuple_GET_SIZE(data) != 2) {
        PyErr_SetString(PyExc_TypeError, "__cuda_array_interface__['data'] is not a 2-tuple");
        return ErrorRaised;
    }

    PyObject* data_ptr_pylong = PyTuple_GET_ITEM(data, 0);
    if (!PyLong_Check(data_ptr_pylong)) {
        PyErr_SetString(PyExc_TypeError, "__cuda_array_interface__['data'][0] is not an integer");
        return ErrorRaised;
    }

    intptr_t device_ptr_int = pylong_as<intptr_t>(data_ptr_pylong);
    if (PyErr_Occurred()) return ErrorRaised;
    void* device_ptr = reinterpret_cast<void*>(device_ptr_int);

    if (!helper.cuda_context)
        g_cuPointerGetAttribute(&helper.cuda_context, CU_POINTER_ATTRIBUTE_CONTEXT,
                                reinterpret_cast<CUdeviceptr>(device_ptr));

    size_t start_idx = helper.cuargs.size();
    helper.cuargs.push_back(cuda_arg_device_ptr(device_ptr));
    helper.arg_metadata.push_back({ArgMetadata::Kind::Scalar, start_idx, 0});
    return OK;
}

Status extract_cuda_args(PyObject* const* pyargs, size_t num_pyargs,
                         const std::vector<PythonArgKind>& arg_kinds,
                         const std::vector<bool>& constant_arg_flags,
                         LaunchHelper& helper) {
    assert(num_pyargs == arg_kinds.size());
    helper.cuargs.clear();
    helper.arg_metadata.clear();
    helper.constants.clear();

    // Free old TMA descriptor allocations from previous launch
    for (void* ptr : helper.aligned_tma_descriptors) {
        if (ptr) free_aligned_storage(ptr);
    }
    helper.aligned_tma_descriptors.clear();

    // Free old record device allocations from previous launch
    for (const auto& info : helper.record_copies) {
        if (info.device_ptr) g_cuMemFree(info.device_ptr);
    }
    helper.record_copies.clear();

    helper.cuda_context = nullptr;
    for (size_t i = 0; i < num_pyargs; ++i) {
        PyObject* pyobj = pyargs[i];
        // constant_arg_flags is sized to the number of Python-level kernel
        // parameters, but pyargs may contain more entries because tuple/list
        // arguments are flattened before reaching the C++ launcher (see
        // _flatten_arg in descriptor.py).  Flags beyond the original parameter
        // count default to false (non-constant), matching the behaviour of
        // PythonArgProfile::maybe_init_fast_path above.
        bool is_constant = i < constant_arg_flags.size() && constant_arg_flags[i];

        switch (arg_kinds[i]) {
        case PythonArgKind::TorchTensorDlpack:
            if (!extract_torch_tensor_dlpack(pyobj, helper)) return ErrorRaised;
            break;
        case PythonArgKind::DlpackArray:
            if (!extract_dlpack(pyobj, helper)) return ErrorRaised;
            break;
        case PythonArgKind::StridedMemoryView:
            if (!extract_strided_memory_view(pyobj, helper)) return ErrorRaised;
            break;
        case PythonArgKind::CudaArray:
            if (!extract_cuda_array(pyobj, helper)) return ErrorRaised;
            break;
        case PythonArgKind::TMADescriptor:
            if (!extract_tma_descriptor(pyobj, helper)) return ErrorRaised;
            break;
        case PythonArgKind::PyLong:
            if (!extract_py_long(pyobj, is_constant, helper)) return ErrorRaised;
            break;
        case PythonArgKind::NpInteger:
            if (!extract_np_integer(pyobj, is_constant, helper)) return ErrorRaised;
            break;
        case PythonArgKind::PyEnum:
            if (!extract_py_enum(pyobj, is_constant, helper)) return ErrorRaised;
            break;
        case PythonArgKind::PyFloat:
            extract_py_float(pyobj, is_constant, helper);
            break;
        case PythonArgKind::NpFloat16:
            if (!extract_np_float16(pyobj, is_constant, helper)) return ErrorRaised;
            break;
        case PythonArgKind::NpFloat32:
            extract_np_float32(pyobj, is_constant, helper);
            break;
        case PythonArgKind::PyComplex:
            extract_py_complex(pyobj, is_constant, helper);
            break;
        case PythonArgKind::NpComplex64:
            extract_np_complex64(pyobj, is_constant, helper);
            break;
        case PythonArgKind::NumpyVoid:
            if (!extract_numpy_void(pyobj, helper)) return ErrorRaised;
            break;
        case PythonArgKind::DeviceRecord:
            if (!extract_device_record(pyobj, helper)) return ErrorRaised;
            break;
        case PythonArgKind::NpDatetime:
            if (!extract_np_datetime(pyobj, is_constant, helper)) return ErrorRaised;
            break;
        }
    }
    return OK;
}

class ProfileMap {
    // NOTE: ideally, we'd store a std::vector<PyPtr> that owns references to type objects,
    // but std::unordered_map doesn't support heterogenous lookup.
    // So we manually increase the reference counts when inserting into the map.
    using Map = std::unordered_map<
            std::vector<PyTypeObject*>, PythonArgProfile, HashVector<PyTypeObject*>>;
    Map map_;

public:
    ProfileMap() = default;

    ProfileMap(const ProfileMap&) = delete;
    void operator=(const ProfileMap&) = delete;

    ~ProfileMap() {
        for (auto& e : map_) {
            for (PyTypeObject* obj : e.first)
                Py_DECREF(obj);
        }
    }

    PythonArgProfile* find(const std::vector<PyTypeObject*>& types) {
        Map::iterator it = map_.find(types);
        return it == map_.end() ? nullptr : &it->second;
    }

    PythonArgProfile* insert(std::vector<PyTypeObject*>&& types, PythonArgProfile&& profile) {
        auto [it, inserted] = map_.emplace(
                std::make_pair(std::move(types), std::move(profile)));
        CHECK(inserted);
        for (PyTypeObject* obj : it->first)
            Py_INCREF(obj);
        return &it->second;
    }
};

struct KernelDispatcher {
    using FamilyMap = std::unordered_map<
            std::vector<ParameterKind>,
            RefPtr<KernelFamily>,
            HashVector<ParameterKind>>;

    PyPtr compile_func;
    PyPtr ensure_context_func;
    std::vector<bool> constant_arg_flags;
    std::vector<bool> literal_arg_flags;
    ProfileMap arg_profiles;
    FamilyMap kernel_families;
    // When false, launches stay asynchronous: the post-launch device-side error
    // readback (cuCtxSynchronize + cuMemcpyDtoH of __numba_cuda_mlir_error_code)
    // is skipped. Mirrors numba-cuda, which only surfaces kernel exceptions
    // (raise/assert/bounds checks) when the kernel is compiled with debug=True.
    bool debug = false;
};

void get_pyarg_types(PyObject* const* pyargs, Py_ssize_t num_pyargs,
                     std::vector<PyTypeObject*>& pyarg_types) {
    pyarg_types.clear();
    for (Py_ssize_t i = 0; i < num_pyargs; ++i)
        pyarg_types.push_back(Py_TYPE(pyargs[i]));
}

Result<CudaKernelHandle> compile(PyObject* compile_func,
                           PyObject* const* pyargs, Py_ssize_t num_pyargs) {
    PyPtr pyargs_tuple = steal(PyTuple_New(num_pyargs));
    if (!pyargs_tuple) return ErrorRaised;

    for (Py_ssize_t i = 0; i < num_pyargs; ++i)
        PyTuple_SET_ITEM(pyargs_tuple.get(), i, Py_NewRef(pyargs[i]));

    PyPtr compile_result = steal(
            PyObject_CallFunctionObjArgs(compile_func, pyargs_tuple.get(), nullptr));
    if (!compile_result) return ErrorRaised;

    if (!PyTuple_Check(compile_result.get()))
        return raise(PyExc_TypeError, "Expected compile() to return a tuple, got %s",
                     Py_TYPE(compile_result.get())->tp_name);

    Py_ssize_t tuple_size = PyTuple_GET_SIZE(compile_result.get());
    if (tuple_size < 3 || tuple_size > 6)
        return raise(PyExc_TypeError, "Expected compile() to return a 3-, 4-, 5-, or 6-tuple, got length %zd",
                     tuple_size);

    PyObject* py_cubin = PyTuple_GET_ITEM(compile_result.get(), 0);
    PyObject* py_cufunc_name = PyTuple_GET_ITEM(compile_result.get(), 1);
    PyObject* py_cooperative = PyTuple_GET_ITEM(compile_result.get(), 2);

    if (!PyBytes_Check(py_cubin) || !PyUnicode_Check(py_cufunc_name))
        return raise(PyExc_TypeError,
                     "Expected compile() to return (bytes, str, ...) for (cubin, func_name, ...),"
                     " got %s, %s",
                     Py_TYPE(py_cubin)->tp_name,
                     Py_TYPE(py_cufunc_name)->tp_name);

    const void* cubin = PyBytes_AsString(py_cubin);
    if (!cubin) return ErrorRaised;

    const char* cufunc_name = PyUnicode_AsUTF8(py_cufunc_name);
    if (!cufunc_name) return ErrorRaised;

    bool cooperative = (py_cooperative == Py_True);

    Result<CudaKernel> cukernel = load_cuda_kernel(cubin, cufunc_name);
    if (!cukernel.is_ok()) return ErrorRaised;

    CudaKernelHandle handle{std::move(*cukernel), {}, cooperative};
    if (tuple_size >= 4) {
        PyObject* post_load_cb = PyTuple_GET_ITEM(compile_result.get(), 3);
        if (post_load_cb != Py_None && PyCallable_Check(post_load_cb))
            handle.post_load_callback = newref(post_load_cb);
    }
    if (tuple_size >= 5) {
        PyObject* abi = PyTuple_GET_ITEM(compile_result.get(), 4);
        if (!PyTuple_Check(abi)) return raise(PyExc_TypeError, "Expected array ABI tuple");
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(abi); ++i) {
            long long unit, alignment;
            if (!PyArg_ParseTuple(PyTuple_GET_ITEM(abi, i), "LL", &unit, &alignment))
                return ErrorRaised;
            if (unit <= 0 || alignment <= 0) return raise(PyExc_ValueError, "Invalid array ABI units");
            handle.array_abi.emplace_back(unit, alignment);
        }
    }
    if (tuple_size == 6)
        handle.has_runtime_sized_shared_memory = PyTuple_GET_ITEM(compile_result.get(), 5) == Py_True;
    return handle;
}

Status ensure_numba_context(PyObject* ensure_context_func) {
    if (!ensure_context_func || ensure_context_func == Py_None)
        return OK;

    PyPtr ctx = steal(PyObject_CallNoArgs(ensure_context_func));
    if (!ctx) return ErrorRaised;

    return OK;
}

inline bool has_torch_tensor_input(const std::vector<PyTypeObject*>& pyarg_types) {
    return std::any_of(pyarg_types.begin(), pyarg_types.end(), [](PyTypeObject* pytype) {
        return PyType_IsSubtype(pytype, g_torch_Tensor_type);
    });
}

inline bool has_cupy_array_input(const std::vector<PyTypeObject*>& pyarg_types) {
    return std::any_of(pyarg_types.begin(), pyarg_types.end(), [](PyTypeObject* pytype) {
        return PyType_IsSubtype(pytype, g_cupy_ndarray_type);
    });
}

Result<CUstream> parse_stream(PyObject* py_stream) {
    PyPtr py_raw_stream;
    if (g_torch_cuda_Stream_type && PyObject_TypeCheck(py_stream, g_torch_cuda_Stream_type)) {
        py_raw_stream = getattr(py_stream, "cuda_stream");
        if (!py_raw_stream) return ErrorRaised;

    } else if (g_cupy_cuda_Stream_type && PyObject_TypeCheck(py_stream, g_cupy_cuda_Stream_type)) {
        py_raw_stream = getattr(py_stream, "ptr");
        if (!py_raw_stream) return ErrorRaised;

    } else if (g_numba_cuda_Stream_type
            && PyObject_TypeCheck(py_stream, g_numba_cuda_Stream_type)) {
        PyPtr py_stream_handle = getattr(py_stream, "handle");
        if (!py_stream_handle) return ErrorRaised;

        if (py_stream_handle.get() == Py_None)
            return static_cast<CUstream>(nullptr);

        // cuda.bindings.driver.CUstream supports int() but not .value
        PyPtr py_stream_int = steal(PyNumber_Long(py_stream_handle.get()));
        if (!py_stream_int) return ErrorRaised;
        py_raw_stream = std::move(py_stream_int);

    } else if (g_cuda_core_Stream_type
            && PyObject_TypeCheck(py_stream, g_cuda_core_Stream_type)) {
        // cuda.core.Stream has a handle property that returns the raw CUstream
        PyPtr py_stream_handle = getattr(py_stream, "handle");
        if (!py_stream_handle) return ErrorRaised;

        if (py_stream_handle.get() == Py_None)
            return static_cast<CUstream>(nullptr);

        // The handle is a cuda.bindings.driver.CUstream which supports int()
        PyPtr py_stream_int = steal(PyNumber_Long(py_stream_handle.get()));
        if (!py_stream_int) return ErrorRaised;
        py_raw_stream = std::move(py_stream_int);

    } else if (PyLong_Check(py_stream)) {
        py_raw_stream = newref(py_stream);
    } else {
        return raise(PyExc_TypeError, "Unsupported stream type %s.",
                     Py_TYPE(py_stream)->tp_name);
    }

    if (!PyLong_Check(py_raw_stream.get())) {
        return raise(PyExc_TypeError, "Raw stream pointer must be a long, got %s",
                     Py_TYPE(py_raw_stream.get())->tp_name);
    }

    CUstream stream = static_cast<CUstream>(PyLong_AsVoidPtr(py_raw_stream.get()));
    if (PyErr_Occurred()) return ErrorRaised;

    return stream;
}

Result<CUstream> call_current_stream_function_obj(PyObject* current_stream_func_obj,
                                                  PyObject* device) {
    PyPtr py_stream = steal(PyObject_CallFunctionObjArgs(
        current_stream_func_obj, device, nullptr));
    if (!py_stream) return ErrorRaised;

    return parse_stream(py_stream.get());
}

Result<CUstream> get_torch_current_stream() {
    if (g_torch_cuda_getCurrentRawStream) {
        // device_index -1 means current device
        PyPtr device_index = steal(PyLong_FromLong(-1));
        if (!device_index) return ErrorRaised;

        return call_current_stream_function_obj(
            g_torch_cuda_getCurrentRawStream, device_index.get());
    } else {
        return raise(PyExc_RuntimeError,
                     "torch._C._cuda_getCurrentRawStream is not available");
    }
}

Result<CUstream> get_cupy_current_stream() {
    if (g_cupy_cuda_get_current_stream) {
        // device_index -1 means current device
        PyPtr device_index = steal(PyLong_FromLong(-1));
        if (!device_index) return ErrorRaised;

        return call_current_stream_function_obj(
            g_cupy_cuda_get_current_stream, device_index.get());
    } else {
        return raise(PyExc_RuntimeError,
                     "cupy.cuda.get_current_stream is not available");
    }
}

Result<CUstream> get_current_stream(const std::vector<PyTypeObject*>& pyarg_types) {
    if (g_torch_Tensor_type && has_torch_tensor_input(pyarg_types)) {
        return get_torch_current_stream();
    } else if (g_cupy_ndarray_type && has_cupy_array_input(pyarg_types)) {
        return get_cupy_current_stream();
    } else {
        // fallback to NULL stream
        return static_cast<CUstream>(nullptr);
    }
    // TODO: support other libraries
}

struct ContextGuard {
    bool need_to_pop;

    ContextGuard() : need_to_pop(false) {}

    ContextGuard(const ContextGuard&) = delete;
    void operator=(const ContextGuard&) = delete;

    ~ContextGuard() {
        if (need_to_pop) {
            CUcontext old;
            CUresult res = g_cuCtxPopCurrent(&old);
            CHECK(res == CUDA_SUCCESS);
        }
    }
};

Status maybe_switch_context(CUcontext target, ContextGuard& guard) {
    if (!target) return OK;

    CUcontext current;
    CUresult res = g_cuCtxGetCurrent(&current);
    if (res != CUDA_SUCCESS) {
        return raise(PyExc_RuntimeError, "Failed to get current CUDA context: %s",
                     get_cuda_error(res));
    }

    if (current == target) return OK;

    res = g_cuCtxPushCurrent(target);
    if (res != CUDA_SUCCESS) {
        return raise(PyExc_RuntimeError, "Failed to switch CUDA context: %s",
                     get_cuda_error(res));
    }

    guard.need_to_pop = true;
    return OK;
}

struct Grid {
    enum { Len = 3 };
    unsigned dims[Len];
};

bool try_clarify_invalid_value_error(const Grid& grid) {
    // If we can't read the data we need to try to clarify, this is a no-op.
    CUdevice dev;
    if (g_cuCtxGetDevice(&dev) != CUDA_SUCCESS) return false;

    for (int i = 0; i < Grid::Len; ++i) {
        int v;
        CUdevice_attribute attr = static_cast<CUdevice_attribute>(
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X + i
        );
        if (g_cuDeviceGetAttribute(&v, attr, dev) != CUDA_SUCCESS) return false;

        if (grid.dims[i] > static_cast<unsigned>(v)) {
            raise(PyExc_ValueError, "Grid[%d] is too big: max=%d, got=%lu",
                  i, v, grid.dims[i]);
            return true;
        }
    }
    return false;
}

bool try_clarify_launch_out_of_resources_error(CUkernel kernel, const Grid& block) {
    // If we can't read the data we need to try to clarify, this is a no-op.
    CUfunction function;
    if (g_cuKernelGetFunction(&function, kernel) != CUDA_SUCCESS) return false;

    int registers_per_thread;
    if (g_cuFuncGetAttribute(&registers_per_thread, CU_FUNC_ATTRIBUTE_NUM_REGS, function)
            != CUDA_SUCCESS)
        return false;

    CUdevice device;
    if (g_cuCtxGetDevice(&device) != CUDA_SUCCESS) return false;

    int max_registers_per_block;
    if (g_cuDeviceGetAttribute(&max_registers_per_block,
            CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, device) != CUDA_SUCCESS)
        return false;

    uint64_t threads_per_block = 1;
    for (unsigned dim : block.dims)
        threads_per_block *= dim;
    uint64_t required_registers = threads_per_block * registers_per_thread;
    if (required_registers <= static_cast<uint64_t>(max_registers_per_block)) return false;

    uint64_t suggested_max_registers = max_registers_per_block / threads_per_block;
    raise(PyExc_RuntimeError,
          "Failed to launch CUDA kernel: CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES (%s). "
          "The kernel uses %d registers per thread and the launch block has %llu threads, "
          "requiring %llu registers per block, but the device limit is %d. Recompile the "
          "kernel with cuda.jit(max_registers=%llu) to force the compiler to use fewer "
          "registers, or reduce the threads per block.",
          get_cuda_error(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES), registers_per_thread,
          static_cast<unsigned long long>(threads_per_block),
          static_cast<unsigned long long>(required_registers), max_registers_per_block,
          static_cast<unsigned long long>(suggested_max_registers));
    return true;
}

Status launch(KernelDispatcher& dispatcher, Grid grid, Grid block, std::optional<Grid> cluster,
              std::optional<CUstream> stream, int sharedmem, uint64_t dispatch_token,
              PyObject* const* pyargs, Py_ssize_t num_pyargs) {
    LaunchHelperPtr helper = launch_helper_get();
    get_pyarg_types(pyargs, num_pyargs, helper->pyarg_types);

    CUstream launch_stream;
    if (stream.has_value()) {
        launch_stream = *stream;
    } else {
        Result<CUstream> current_stream = get_current_stream(helper->pyarg_types);
        if (!current_stream.is_ok()) return ErrorRaised;
        launch_stream = *current_stream;
    }

    PythonArgProfile* profile = dispatcher.arg_profiles.find(helper->pyarg_types);
    if (!profile) {
        // Slower path: classify args and find/create kernel family

        std::vector<PythonArgKind> arg_kinds;
        arg_kinds.reserve(num_pyargs);
        std::vector<ParameterKind> param_kinds;
        param_kinds.reserve(num_pyargs);
        for (Py_ssize_t i = 0; i < num_pyargs; ++i) {
            Result<std::pair<PythonArgKind, ParameterKind>> c = classify_arg(pyargs[i]);
            if (!c.is_ok()) return ErrorRaised;
            arg_kinds.push_back(c->first);
            param_kinds.push_back(c->second);
        }

        // Find or create kernel family for this parameter pattern
        KernelDispatcher::FamilyMap::iterator family_iter
                = dispatcher.kernel_families.find(param_kinds);
        if (family_iter == dispatcher.kernel_families.end()) {
            RefPtr<KernelFamily> new_family = steal(new KernelFamily());
            family_iter = dispatcher.kernel_families.emplace(
                    std::make_pair(std::move(param_kinds), std::move(new_family))).first;
        }

        std::vector<bool> profile_constant_arg_flags = effective_constant_arg_flags(
                dispatcher.constant_arg_flags,
                dispatcher.literal_arg_flags,
                helper->pyarg_types);
        profile = dispatcher.arg_profiles.insert(
                    std::move(helper->pyarg_types),
                    PythonArgProfile{
                        family_iter->second,
                        std::move(arg_kinds),
                        std::move(profile_constant_arg_flags)});
    }

    // Try fast scalar extraction path
    profile->maybe_init_fast_path();

    KernelFamily::KernelMap::iterator kernel_iter;
    ContextGuard ctx_guard;

    if (!profile->fast_extractors.empty()) {
        // Fast path: all args are simple scalars with no constants.
        // Single loop: extract values + build pointers simultaneously.
        // Clean up any leftover state from previous (non-scalar) launches
        // since LaunchHelper is reused from a freelist.
        for (void* ptr : helper->aligned_tma_descriptors) {
            if (ptr) free_aligned_storage(ptr);
        }
        helper->aligned_tma_descriptors.clear();
        for (const auto& info : helper->record_copies) {
            if (info.device_ptr) g_cuMemFree(info.device_ptr);
        }
        helper->record_copies.clear();

        size_t n = static_cast<size_t>(num_pyargs);
        helper->cuargs.resize(n);
        helper->cuarg_pointers.resize(n);
        CudaArg* base = helper->cuargs.data();
        const ScalarExtractor* extractors = profile->fast_extractors.data();
        for (size_t i = 0; i < n; ++i) {
            extractors[i](pyargs[i], &base[i]);
            // Fast extractors return void; propagate any exception they raised
            if (PyErr_Occurred()) return ErrorRaised;
            helper->cuarg_pointers[i] = &base[i];
        }
        helper->constants.clear();
        helper->constants.emplace_back(dispatch_token);
        helper->cuda_context = nullptr;

        if (!ensure_numba_context(dispatcher.ensure_context_func.get()))
            return ErrorRaised;

        KernelFamily::KernelMap& kernel_map = profile->family->kernels_by_constants;
        kernel_iter = kernel_map.find(helper->constants);
        if (kernel_iter == kernel_map.end()) {
            // Slowest path: need to compile a new kernel
            Result<CudaKernelHandle> kernel = compile(dispatcher.compile_func.get(), pyargs, num_pyargs);
            if (!kernel.is_ok()) return ErrorRaised;
            // Defer the post-load callback until after emplace so that racing
            // threads that compile the same kernel don't fire duplicate callbacks.
            PyPtr post_load_cb = std::move(kernel->post_load_callback);
            auto [it, inserted] = kernel_map.emplace(helper->constants, std::move(*kernel));
            kernel_iter = it;
            if (inserted && post_load_cb) {
                PyPtr py_handle = steal(PyLong_FromVoidPtr(
                        static_cast<void*>(kernel_iter->second.cukernel.lib.get())));
                if (!py_handle) return ErrorRaised;
                PyPtr cb_result = steal(
                        PyObject_CallOneArg(post_load_cb.get(), py_handle.get()));
                if (!cb_result) return ErrorRaised;
            }
        }

        if (!maybe_switch_context(kernel_iter->second.cukernel.lib.context(), ctx_guard))
            return ErrorRaised;
    } else {
        // Standard path: full extraction with per-type switch
        if (!extract_cuda_args(pyargs, num_pyargs, profile->arg_kinds,
                               profile->constant_arg_flags, *helper)) {
            return ErrorRaised;
        }

        if (helper->cuda_context) {
            if (!maybe_switch_context(helper->cuda_context, ctx_guard))
                return ErrorRaised;
        } else {
            if (!ensure_numba_context(dispatcher.ensure_context_func.get()))
                return ErrorRaised;
        }

        // Packing can erase frontend types; include their exact identity.
        helper->constants.emplace_back(dispatch_token);
        KernelFamily::KernelMap& kernel_map = profile->family->kernels_by_constants;
        kernel_iter = kernel_map.find(helper->constants);
        if (kernel_iter == kernel_map.end()) {
            // Slowest path: need to compile a new kernel
            Result<CudaKernelHandle> kernel = compile(dispatcher.compile_func.get(), pyargs, num_pyargs);
            if (!kernel.is_ok()) return ErrorRaised;

            // Defer the post-load callback until after emplace so that racing
            // threads that compile the same kernel don't fire duplicate callbacks.
            PyPtr post_load_cb = std::move(kernel->post_load_callback);
            auto [it, inserted] = kernel_map.emplace(helper->constants, std::move(*kernel));
            kernel_iter = it;
            if (inserted && post_load_cb) {
                PyPtr py_handle = steal(PyLong_FromVoidPtr(
                        static_cast<void*>(kernel_iter->second.cukernel.lib.get())));
                if (!py_handle) return ErrorRaised;
                PyPtr cb_result = steal(
                        PyObject_CallOneArg(post_load_cb.get(), py_handle.get()));
                if (!cb_result) return ErrorRaised;
            }
        }

        if (!helper->cuda_context
                && !maybe_switch_context(kernel_iter->second.cukernel.lib.context(), ctx_guard))
            return ErrorRaised;

        helper->cuarg_pointers.clear();

        // Build kernel arguments in MLIR memref calling convention order.
        // For each array: (ptr, ptr, offset, shapes..., strides...)
        // For scalars: just the value
        // For TMA descriptors: the descriptor pointer
        // All values are already stored in the flat cuargs vector, we just build pointers to them.

        size_t array_index = 0;
        for (const ArgMetadata& meta : helper->arg_metadata) {
            if (meta.is_array()) {
                const auto& abi = kernel_iter->second.array_abi;
                if (array_index >= abi.size())
                    return raise(PyExc_TypeError, "Missing compiled array storage ABI");
                auto [unit, alignment] = abi[array_index++];
                if (reinterpret_cast<uintptr_t>(helper->cuargs[meta.start_idx].device_ptr) % alignment)
                    return raise(PyExc_ValueError, "Array pointer does not satisfy signature alignment");
                for (size_t d = 0; d < meta.ndim; ++d) {
                    auto& stride = helper->cuargs[meta.start_idx + 3 + meta.ndim + d].i64;
                    if (stride % unit)
                        return raise(PyExc_ValueError, "Array byte stride is not divisible by signature storage unit");
                    stride /= unit;
                }
                // Array: cuargs contains [ptr, ptr, offset, shapes..., strides...]
                // All already in correct order, just create pointers
                size_t num_values = 3 + 2 * meta.ndim;  // ptr, ptr, offset, ndim shapes, ndim strides
                for (size_t i = 0; i < num_values; ++i) {
                    helper->cuarg_pointers.push_back(&helper->cuargs[meta.start_idx + i]);
                }
            } else if (meta.is_tma_descriptor()) {
                // TMA descriptor: cuLaunchKernel expects kernel_params[i] to point to the descriptor data.
                // We pass the 128-byte aligned storage we created in extract_tma_descriptor.
                helper->cuarg_pointers.push_back(helper->cuargs[meta.start_idx].device_ptr);
            } else {
                // Scalar: always one pointer
                // ndim=0: regular scalar (1 entry)
                // ndim=1: complex64 (1 entry with packed f32 pair)
                // ndim=2: complex128 (2 consecutive f64 entries, 1 pointer to first)
                helper->cuarg_pointers.push_back(&helper->cuargs[meta.start_idx]);
            }
        }
    }

    if (sharedmem == 0 && kernel_iter->second.has_runtime_sized_shared_memory) {
        return raise(PyExc_ValueError,
                     "Runtime-sized shared arrays require a nonzero sharedmem launch argument; "
                     "use kernel[grid, block, stream, sharedmem](...).");
    }

    // Configure dynamic shared memory if needed.
    //
    // Every function has a default cap on dynamic shared memory
    // (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES). This default is the
    // device's standard per-block limit (typically 48 KiB) minus any static
    // shared memory the kernel uses, so it can be anything up to 48 KiB. When
    // the requested dynamic shared memory exceeds this default, we must
    // explicitly opt in to the larger limit, otherwise the driver rejects the
    // launch with CUDA_ERROR_INVALID_VALUE.
    //
    // We compare against the function's actual default (queried at runtime)
    // rather than a hard-coded 48 KiB so that the window [default, 48 KiB] is
    // reachable. A kernel asking for exactly 48 KiB while using even a single
    // byte of static shared memory has a default below 48 KiB and therefore
    // needs the opt-in.
    {
        // Convert CUkernel to CUfunction for attribute configuration
        CUfunction cu_function = nullptr;
        CUkernel cu_kernel = kernel_iter->second.cukernel.kernel;
        CUresult func_res = g_cuKernelGetFunction(&cu_function, cu_kernel);
        if (func_res != CUDA_SUCCESS) {
            return raise(PyExc_RuntimeError,
                        "Failed to get CUfunction from CUkernel: %s",
                        get_cuda_error(func_res));
        }

        // The function's default dynamic limit is the device's standard
        // per-block limit minus the kernel's static shared memory
        // (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK -
        //  CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES).
        int default_dyn_limit = 0;
        CUresult get_res = g_cuFuncGetAttribute(
            &default_dyn_limit,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            cu_function
        );
        if (get_res != CUDA_SUCCESS) {
            return raise(PyExc_RuntimeError,
                        "Failed to query max dynamic shared memory size: %s",
                        get_cuda_error(get_res));
        }

        if (sharedmem > default_dyn_limit) {
            // Surface a clear error if the request exceeds what the device can
            // provide instead of letting the attribute set fail with an opaque
            // INVALID_VALUE.
            //
            // The device opt-in limit (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_
            // PER_BLOCK_OPTIN) covers the *total* per-block shared memory, i.e.
            // static + dynamic. The kernel's static shared memory therefore
            // reduces the dynamic budget, so we subtract it before comparing.
            // Otherwise we could opt in to a dynamic size that, combined with
            // static usage, overflows the device limit and fails at launch.
            int max_optin = 0;
            CUdevice dev;
            if (g_cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
                g_cuDeviceGetAttribute(
                    &max_optin,
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                    dev
                );
            }

            int static_smem = 0;
            CUresult static_res = g_cuFuncGetAttribute(
                &static_smem,
                CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                cu_function
            );
            if (static_res != CUDA_SUCCESS) {
                return raise(PyExc_RuntimeError,
                            "Failed to query static shared memory size: %s",
                            get_cuda_error(static_res));
            }

            if (max_optin > 0 && sharedmem > max_optin - static_smem) {
                return raise(PyExc_ValueError,
                            "Requested dynamic shared memory (%d bytes) plus the kernel's "
                            "static shared memory (%d bytes) exceeds the device maximum "
                            "opt-in shared memory per block (%d bytes)",
                            sharedmem, static_smem, max_optin);
            }

            CUresult attr_res = g_cuFuncSetAttribute(
                cu_function,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                sharedmem
            );

            if (attr_res != CUDA_SUCCESS) {
                return raise(PyExc_RuntimeError,
                            "Failed to set max dynamic shared memory size to %d bytes: %s",
                            sharedmem, get_cuda_error(attr_res));
            }
        }
    }

    CUresult res;
    CUfunction cu_function = reinterpret_cast<CUfunction>(kernel_iter->second.cukernel.kernel);
    bool cooperative = kernel_iter->second.cooperative;

    if (cluster.has_value() || cooperative) {
        // Use cuLaunchKernelEx for cluster and/or cooperative launch
        CUlaunchAttribute launch_attrs[3];
        int num_attrs = 0;

        if (cluster.has_value()) {
            launch_attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            launch_attrs[num_attrs].value.clusterDim.x = cluster->dims[0];
            launch_attrs[num_attrs].value.clusterDim.y = cluster->dims[1];
            launch_attrs[num_attrs].value.clusterDim.z = cluster->dims[2];
            num_attrs++;

            launch_attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE;
            launch_attrs[num_attrs].value.clusterSchedulingPolicyPreference = CU_CLUSTER_SCHEDULING_POLICY_SPREAD;
            num_attrs++;
        }

        if (cooperative) {
            launch_attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
            launch_attrs[num_attrs].value.cooperative = 1;
            num_attrs++;
        }

        CUlaunchConfig launch_config = {};
        launch_config.gridDimX = grid.dims[0];
        launch_config.gridDimY = grid.dims[1];
        launch_config.gridDimZ = grid.dims[2];
        launch_config.blockDimX = block.dims[0];
        launch_config.blockDimY = block.dims[1];
        launch_config.blockDimZ = block.dims[2];
        launch_config.sharedMemBytes = static_cast<unsigned int>(sharedmem);
        launch_config.hStream = launch_stream;
        launch_config.attrs = launch_attrs;
        launch_config.numAttrs = num_attrs;

        res = g_cuLaunchKernelEx(&launch_config, cu_function,
                                  helper->cuarg_pointers.data(), nullptr);
    } else {
        // Standard launch without cluster or cooperative
        res = g_cuLaunchKernel(
                cu_function,
                grid.dims[0], grid.dims[1], grid.dims[2],
                block.dims[0], block.dims[1], block.dims[2],
                sharedmem,
                launch_stream,
                helper->cuarg_pointers.data(),
                nullptr);
    }

    if (res != CUDA_SUCCESS) {
        if (res == CUDA_ERROR_INVALID_VALUE && try_clarify_invalid_value_error(grid))
            return ErrorRaised;
        if (res == CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES
                && try_clarify_launch_out_of_resources_error(
                    kernel_iter->second.cukernel.kernel, block))
            return ErrorRaised;

        const char* error_name = nullptr;
        g_cuGetErrorName(res, &error_name);
        if (!error_name) error_name = "UNKNOWN";
        return raise(PyExc_RuntimeError, "Failed to launch CUDA kernel: %s (%s)",
                     error_name, get_cuda_error(res));
    }

    // Check for kernel error codes (set by device-side assertion replacements).
    // Only done for debug kernels, matching numba-cuda: this is the sole point
    // that forces a synchronous cuCtxSynchronize + status readback, so gating it
    // here keeps ordinary (debug=False) launches asynchronous. check_kernel_error_code
    // synchronizes the context, so track whether that already happened.
    bool context_synchronized = false;
    if (dispatcher.debug) {
        if (!check_kernel_error_code(kernel_iter->second.cukernel.lib))
            return ErrorRaised;
        context_synchronized = true;
    }

    // Copy scalar records back from device to host. These blocking DtoH copies
    // read results the kernel just wrote, so the kernel must have completed
    // first. Previously that ordering came for free from the (unconditional)
    // error-check synchronization above; now that the check is debug-gated,
    // synchronize here when it did not already run.
    if (!helper->record_copies.empty()) {
        if (!context_synchronized) {
            CUresult sync_res = g_cuCtxSynchronize();
            if (sync_res != CUDA_SUCCESS)
                return raise(PyExc_RuntimeError, "Failed to synchronize CUDA context: %s",
                             get_cuda_error(sync_res));
        }
        for (const auto& info : helper->record_copies) {
            CUresult copy_res = g_cuMemcpyDtoH(info.host_ptr, info.device_ptr, info.size);
            if (copy_res != CUDA_SUCCESS) {
                return raise(PyExc_RuntimeError, "Failed to copy record back from device: %s",
                             get_cuda_error(copy_res));
            }
        }
    }

    return OK;
}

Result<std::vector<bool>> parse_constant_arg_flags(PyObject* tuple) {
    if (!PyTuple_Check(tuple))
        return raise(PyExc_TypeError, "constant_arg_flags must be a tuple");

    std::vector<bool> constant_arg_flags;
    Py_ssize_t tuple_size = PyTuple_GET_SIZE(tuple);
    constant_arg_flags.reserve(tuple_size);
    for (Py_ssize_t i = 0; i < tuple_size; ++i) {
        PyObject* item = PyTuple_GET_ITEM(tuple, i);
        if (!PyBool_Check(item))
            return raise(PyExc_TypeError, "constant_arg_flags must be a tuple of booleans");

        int is_constant = PyObject_IsTrue(item);
        if (is_constant < 0) return ErrorRaised;
        constant_arg_flags.push_back(static_cast<bool>(is_constant));
    }
    return constant_arg_flags;
}

int KernelDispatcher_init(PyObject* self, PyObject* args, PyObject* kwargs) {
    const char* keywords[] = {"", "", "", "debug", "literal_arg_flags", nullptr};
    PyObject* compile_func = nullptr;
    PyObject* py_constant_arg_flags = nullptr;
    PyObject* ensure_context_func = Py_None;
    PyObject* py_literal_arg_flags = Py_None;
    int debug = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|OpO", const_cast<char**>(keywords),
                                     &compile_func, &py_constant_arg_flags,
                                     &ensure_context_func, &debug, &py_literal_arg_flags))
        return -1;

    Result<std::vector<bool>> constant_arg_flags = parse_constant_arg_flags(py_constant_arg_flags);
    if (!constant_arg_flags.is_ok()) return -1;
    std::vector<bool> literal_arg_flags(constant_arg_flags->size(), false);
    if (py_literal_arg_flags != Py_None) {
        Result<std::vector<bool>> parsed = parse_constant_arg_flags(py_literal_arg_flags);
        if (!parsed.is_ok()) return -1;
        if (parsed->size() != constant_arg_flags->size()) {
            PyErr_SetString(
                PyExc_TypeError,
                "literal_arg_flags must have the same length as constant_arg_flags");
            return -1;
        }
        literal_arg_flags = std::move(*parsed);
    }

    KernelDispatcher& dispatcher = py_unwrap<KernelDispatcher>(self);
    dispatcher.compile_func = newref(compile_func);
    dispatcher.ensure_context_func = newref(ensure_context_func);
    dispatcher.constant_arg_flags = std::move(*constant_arg_flags);
    dispatcher.literal_arg_flags = std::move(literal_arg_flags);
    dispatcher.debug = (debug != 0);
    return 0;
}


PyTypeObject KernelDispatcher_type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

Result<Grid> parse_grid(PyObject* tuple) {
    if (!PyTuple_Check(tuple))
        return raise(PyExc_TypeError, "Grid must be a tuple");

    Py_ssize_t tuple_size = PyTuple_GET_SIZE(tuple);
    if (tuple_size > Grid::Len)
        return raise(PyExc_ValueError, "Grid dimensions must be at most %d, got length %zd",
                     Grid::Len, tuple_size);

    Grid grid;
    for (int i = 0; i < Grid::Len; ++i) {
        // Pad with 1s on the right if tuple size < Grid::Len
        unsigned long val = 1;
        if (i < tuple_size) {
            val = PyLong_AsUnsignedLong(PyTuple_GET_ITEM(tuple, i));
            if (PyErr_Occurred()) return ErrorRaised;
            if (val > UINT_MAX)
                return raise(PyExc_ValueError, "Grid[%d] value too big: got=%lu",
                             i, val);
        }
        grid.dims[i] = val;
    }

    return grid;
}

struct LaunchConfiguration {
    vectorcallfunc vectorcall;
    PyPtr dispatcher;
    Grid grid;
    Grid block;
    std::optional<Grid> cluster;
    std::optional<CUstream> stream;
    int sharedmem;
};

PyObject* LaunchConfiguration_vectorcall(PyObject* self, PyObject *const *args,
                                             size_t nargsf, PyObject* kwnames) {
    Py_ssize_t num_args = PyVectorcall_NARGS(nargsf);
    uint64_t dispatch_token = 0;
    if (kwnames && PyTuple_GET_SIZE(kwnames)) {
        if (PyTuple_GET_SIZE(kwnames) != 1 ||
                PyObject_RichCompareBool(PyTuple_GET_ITEM(kwnames, 0),
                                        g__dispatch_token_pyunicode, Py_EQ) != 1) {
            if (!PyErr_Occurred())
                PyErr_SetString(PyExc_TypeError, "Only _dispatch_token keyword is supported");
            return nullptr;
        }
        dispatch_token = PyLong_AsUnsignedLongLong(args[num_args]);
        if (PyErr_Occurred()) return nullptr;
    }

    LaunchConfiguration& config = py_unwrap<LaunchConfiguration>(self);


    KernelDispatcher& dispatcher = py_unwrap<KernelDispatcher>(config.dispatcher.get());
    if (!launch(dispatcher, config.grid, config.block, config.cluster, config.stream,
                config.sharedmem, dispatch_token, args, num_args))
        return nullptr;

    return Py_NewRef(Py_None);
}

PyObject* LaunchConfiguration_call(PyObject* self, PyObject* args, PyObject* kwargs) {
    uint64_t dispatch_token = 0;
    if (kwargs && PyDict_Size(kwargs)) {
        PyObject* value = PyDict_GetItemWithError(kwargs, g__dispatch_token_pyunicode);
        if (!value || PyDict_Size(kwargs) != 1) {
            if (!PyErr_Occurred())
                PyErr_SetString(PyExc_TypeError, "Only _dispatch_token keyword is supported");
            return nullptr;
        }
        dispatch_token = PyLong_AsUnsignedLongLong(value);
        if (PyErr_Occurred()) return nullptr;
    }

    LaunchConfiguration& config = py_unwrap<LaunchConfiguration>(self);

    KernelDispatcher& dispatcher = py_unwrap<KernelDispatcher>(config.dispatcher.get());

    PyObject** pyargs = &_PyTuple_CAST(args)->ob_item[0];
    Py_ssize_t num_pyargs = PyTuple_GET_SIZE(args);

    if (!launch(dispatcher, config.grid, config.block, config.cluster, config.stream,
                config.sharedmem, dispatch_token, pyargs, num_pyargs))
        return nullptr;

    return Py_NewRef(Py_None);
}

int LaunchConfiguration_init(PyObject* self, PyObject* args, PyObject* kwargs) {
    const char* keywords[] = {"dispatcher", "grid", "block", "stream", "sharedmem", "cluster", nullptr};
    PyObject* dispatcher = nullptr;
    PyObject* py_grid = nullptr;
    PyObject* py_block = nullptr;
    PyObject* py_stream = Py_None;
    PyObject* py_sharedmem = Py_None;
    PyObject* py_cluster = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O!OO|OOO", const_cast<char**>(keywords),
                                     &KernelDispatcher_type, &dispatcher,
                                     &py_grid, &py_block, &py_stream, &py_sharedmem, &py_cluster))
        return -1;

    Result<Grid> grid = parse_grid(py_grid);
    if (!grid.is_ok()) return -1;

    Result<Grid> block = parse_grid(py_block);
    if (!block.is_ok()) return -1;

    std::optional<Grid> cluster = std::nullopt;
    if (py_cluster != Py_None) {
        Result<Grid> cluster_parsed = parse_grid(py_cluster);
        if (!cluster_parsed.is_ok()) return -1;
        cluster = *cluster_parsed;
    }

    std::optional<CUstream> stream = std::nullopt;
    if (py_stream != Py_None) {
        Result<CUstream> stream_parsed = parse_stream(py_stream);
        if (!stream_parsed.is_ok()) return -1;
        stream = *stream_parsed;
    }

    int sharedmem = 0;
    if (py_sharedmem != Py_None) {
        if (!PyLong_Check(py_sharedmem)) {
            PyErr_SetString(PyExc_TypeError, "sharedmem must be an integer");
            return -1;
        }
        sharedmem = pylong_as<int>(py_sharedmem);
        if (sharedmem < 0) {
            PyErr_Format(PyExc_ValueError, "sharedmem must be non-negative, got %d", sharedmem);
            return -1;
        }
    }

    LaunchConfiguration& config = py_unwrap<LaunchConfiguration>(self);
    config.vectorcall = LaunchConfiguration_vectorcall,
    config.dispatcher = newref(dispatcher);
    config.grid = *grid;
    config.block = *block;
    config.cluster = cluster;
    config.stream = stream;
    config.sharedmem = sharedmem;
    return 0;
}

PyTypeObject LaunchConfiguration_type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};


void try_get_torch_globals() {
    PyPtr torch = try_import("torch");
    if (!torch) return;

    // Save a reference to torch.Tensor
    if (PyPtr torch_Tensor = try_getattr(torch, "Tensor")) {
        if (PyType_Check(torch_Tensor.get()))
            g_torch_Tensor_type = reinterpret_cast<PyTypeObject*>(torch_Tensor.release());
    }

    // Save references to torch.cuda.current_stream, torch.cuda.Stream
    if (PyPtr torch_cuda = try_getattr(torch, "cuda")) {
        if (PyPtr torch_cuda_Stream = try_getattr(torch_cuda, "Stream")) {
            if (PyType_Check(torch_cuda_Stream.get())) {
                g_torch_cuda_Stream_type = reinterpret_cast<PyTypeObject*>(
                        torch_cuda_Stream.release());
            }
        }
    }

    // Save references to torch._C._to_dlpack, torch._C._cuda_getCurrentRawStream
    if (PyPtr torch_C = try_getattr(torch, "_C")) {
        g_torch_to_dlpack_func = try_getattr(torch_C, "_to_dlpack").release();
        g_torch_cuda_getCurrentRawStream = try_getattr(
                torch_C, "_cuda_getCurrentRawStream").release();
    }
}

void try_get_cupy_globals() {
    PyPtr cupy = try_import("cupy");
    if (!cupy) return;

    // Save a reference to cupy.ndarray
    if (PyPtr cupy_ndarray = try_getattr(cupy, "ndarray")) {
        if (PyType_Check(cupy_ndarray.get()))
            g_cupy_ndarray_type = reinterpret_cast<PyTypeObject*>(cupy_ndarray.release());
    }

    // Save references to cupy.cuda.get_current_stream, cupy.cuda.Stream
    if (PyPtr cupy_cuda = try_getattr(cupy, "cuda")) {
        g_cupy_cuda_get_current_stream = try_getattr(cupy_cuda, "get_current_stream").release();
        if (PyPtr cupy_cuda_Stream = try_getattr(cupy_cuda, "Stream")) {
            if (PyType_Check(cupy_cuda_Stream.get())) {
                g_cupy_cuda_Stream_type = reinterpret_cast<PyTypeObject*>(
                        cupy_cuda_Stream.release());
            }
        }
    }
}

void try_get_numba_globals() {
    PyPtr numba_cuda = try_import("numba_cuda_mlir.numba_cuda");
    if (!numba_cuda) return;

    // Save a reference to numba.cuda.driver.Stream
    if (PyPtr numba_cuda_driver = try_getattr(numba_cuda, "driver")) {
        if (PyPtr numba_cuda_Stream = try_getattr(numba_cuda_driver, "Stream")) {
            if (PyType_Check(numba_cuda_Stream.get())) {
                g_numba_cuda_Stream_type = reinterpret_cast<PyTypeObject*>(
                        numba_cuda_Stream.release());
            }
        }
    }
}

void try_get_cuda_core_globals() {
    PyPtr cuda_core = try_import("cuda.core");
    if (!cuda_core) return;

    // Save a reference to cuda.core.Stream
    if (PyPtr cuda_core_Stream = try_getattr(cuda_core, "Stream")) {
        if (PyType_Check(cuda_core_Stream.get())) {
            g_cuda_core_Stream_type = reinterpret_cast<PyTypeObject*>(
                    cuda_core_Stream.release());
        }
    }
}

void try_get_enum_globals() {
    PyPtr enum_module = try_import("enum");
    if (!enum_module) return;

    if (PyPtr enum_Enum = try_getattr(enum_module, "Enum")) {
        if (PyType_Check(enum_Enum.get()))
            g_enum_Enum_type = reinterpret_cast<PyTypeObject*>(enum_Enum.release());
    }
}

void try_get_numpy_globals() {
    PyPtr numpy = try_import("numpy");
    if (!numpy) return;

    if (PyPtr numpy_integer = try_getattr(numpy, "integer")) {
        if (PyType_Check(numpy_integer.get()))
            g_numpy_integer_type = reinterpret_cast<PyTypeObject*>(numpy_integer.release());
    }
}

} // anonymous namespace


namespace std {
template<>
struct hash<ConstantArg> {
    size_t operator()(const ConstantArg& arg) const {
        switch (arg.type) {
        case ConstantArgType::INT64:
            return std::hash<int64_t>{}(arg.value.i64);
        case ConstantArgType::UINT64:
            return std::hash<uint64_t>{}(arg.value.u64)
                 ^ (static_cast<size_t>(ConstantArgType::UINT64) << 1);
        case ConstantArgType::BOOL:
            // Shift the BOOL tag past the 0/1 payload bit before mixing it into
            // the integer hash, so BOOL values do not just swap INT64 0/1 hashes.
            return std::hash<int64_t>{}(arg.value.i64)
                 ^ (static_cast<size_t>(ConstantArgType::BOOL) << 1);
        case ConstantArgType::FLOAT64:
            // hash float bits directly
            uint64_t float_bits;
            std::memcpy(&float_bits, &arg.value.f64, sizeof(arg.value.f64));
            return std::hash<uint64_t>{}(float_bits);
        case ConstantArgType::STRING:
            return std::hash<std::string>{}(arg.str);
        }
        // unreachable code
        assert(false && "Unsupported constant arg type");
        return 0;
    }
};
} // std namespace


#define INIT_STRING_CONSTANT(ident) \
    if (!(g_##ident##_pyunicode = PyUnicode_InternFromString(#ident))) return ErrorRaised;

Status kernel_init(PyObject* m) {
    INIT_STRING_CONSTANT(__cuda_array_interface__);
    INIT_STRING_CONSTANT(__array_interface__);
    INIT_STRING_CONSTANT(typestr);
    INIT_STRING_CONSTANT(shape);
    INIT_STRING_CONSTANT(data);
    INIT_STRING_CONSTANT(strides);
    INIT_STRING_CONSTANT(is_device_accessible);
    INIT_STRING_CONSTANT(dtype);
    INIT_STRING_CONSTANT(ptr);
    INIT_STRING_CONSTANT(_layout);
    INIT_STRING_CONSTANT(str);
    INIT_STRING_CONSTANT(strides_in_bytes);
    INIT_STRING_CONSTANT(__dlpack__);
    INIT_STRING_CONSTANT(int64);
    INIT_STRING_CONSTANT(_dispatch_token);

    try_get_torch_globals();
    try_get_cupy_globals();
    try_get_numba_globals();
    try_get_cuda_core_globals();
    try_get_enum_globals();
    try_get_numpy_globals();

    KernelDispatcher_type.tp_name = "numba_cuda_mlir._cext.KernelDispatcher";
    KernelDispatcher_type.tp_basicsize = sizeof(PythonWrapper<KernelDispatcher>);
    KernelDispatcher_type.tp_dealloc = pywrapper_dealloc<KernelDispatcher>;
    KernelDispatcher_type.tp_flags = Py_TPFLAGS_DEFAULT;
    KernelDispatcher_type.tp_init = KernelDispatcher_init;
    KernelDispatcher_type.tp_new = pywrapper_new<KernelDispatcher>;

    LaunchConfiguration_type.tp_name = "numba_cuda_mlir._cext.LaunchConfiguration";
    LaunchConfiguration_type.tp_basicsize = sizeof(PythonWrapper<LaunchConfiguration>);
    LaunchConfiguration_type.tp_dealloc = pywrapper_dealloc<LaunchConfiguration>;
    LaunchConfiguration_type.tp_vectorcall_offset =
        static_cast<Py_ssize_t>(offsetof(PythonWrapper<LaunchConfiguration>, object)
                                + offsetof(LaunchConfiguration, vectorcall));
    LaunchConfiguration_type.tp_call = LaunchConfiguration_call;
    LaunchConfiguration_type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL;
    LaunchConfiguration_type.tp_init = LaunchConfiguration_init;
    LaunchConfiguration_type.tp_new = pywrapper_new<LaunchConfiguration>;

    if (PyType_Ready(&KernelDispatcher_type) < 0)
        return ErrorRaised;

    if (PyModule_AddObjectRef(m, "KernelDispatcher",
                reinterpret_cast<PyObject*>(&KernelDispatcher_type)) < 0)
        return ErrorRaised;

    if (PyType_Ready(&LaunchConfiguration_type) < 0)
        return ErrorRaised;

    if (PyModule_AddObjectRef(m, "LaunchConfiguration",
                reinterpret_cast<PyObject*>(&LaunchConfiguration_type)) < 0)
        return ErrorRaised;

    return OK;
}
