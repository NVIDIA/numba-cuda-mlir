// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
#include "cuda_core.h"

#include <unordered_map>

namespace {

bool g_ready = false;
PyObject* g_launch = nullptr;             // cuda.core.launch
PyObject* g_LaunchConfig = nullptr;       // cuda.core.LaunchConfig
PyObject* g_Stream = nullptr;             // cuda.core.Stream
PyObject* g_Stream_from_handle = nullptr; // cuda.core.Stream.from_handle
PyObject* g_default_stream = nullptr;     // cuda.core.LEGACY_DEFAULT_STREAM
PyObject* g_spread = nullptr;             // ClusterSchedulingPolicy.SPREAD

// Keyword tuples, built once. launch() takes params= by keyword, and
// LaunchConfig takes everything by keyword.
PyObject* g_kw_params = nullptr;
PyObject* g_kw_config_plain = nullptr;
PyObject* g_kw_config_cluster = nullptr;

// Wrappers for raw stream handles, keyed by handle. A configured kernel keeps
// its own reference; this only avoids rebuilding the wrapper per launch.
std::unordered_map<uintptr_t, PyObject*>* g_stream_cache = nullptr;

PyObject* steal_attr(PyObject* obj, const char* name) {
    return PyObject_GetAttrString(obj, name);
}

}  // namespace

Status cuda_core_ensure_available() {
    if (g_ready) return OK;

    PyPtr core = steal(PyImport_ImportModule("cuda.core"));
    if (!core) return ErrorRaised;

    g_launch = steal_attr(core.get(), "launch");
    g_LaunchConfig = steal_attr(core.get(), "LaunchConfig");
    g_Stream = steal_attr(core.get(), "Stream");
    g_default_stream = steal_attr(core.get(), "LEGACY_DEFAULT_STREAM");
    if (!g_launch || !g_LaunchConfig || !g_Stream || !g_default_stream)
        return ErrorRaised;

    g_Stream_from_handle = steal_attr(g_Stream, "from_handle");
    if (!g_Stream_from_handle) return ErrorRaised;

    // LaunchConfig takes the policy as a string, not an enum member.
    g_spread = PyUnicode_InternFromString("SPREAD");
    if (!g_spread) return ErrorRaised;

    g_kw_params = Py_BuildValue("(s)", "params");
    g_kw_config_plain = Py_BuildValue("(ssss)", "grid", "block", "shmem_size",
                                      "is_cooperative");
    g_kw_config_cluster = Py_BuildValue("(ssssss)", "grid", "block", "cluster",
                                        "shmem_size", "is_cooperative",
                                        "cluster_scheduling_policy_preference");
    if (!g_kw_params || !g_kw_config_plain || !g_kw_config_cluster)
        return ErrorRaised;

    g_stream_cache = new std::unordered_map<uintptr_t, PyObject*>();
    g_ready = true;
    return OK;
}

Status cuda_core_launch(PyObject* stream, PyObject* config, PyObject* kernel,
                        void** params) {
    PyPtr addr = steal(PyLong_FromVoidPtr(static_cast<void*>(params)));
    if (!addr) return ErrorRaised;

    PyObject* args[4] = {stream, config, kernel, addr.get()};
    PyPtr result = steal(PyObject_Vectorcall(g_launch, args, 3, g_kw_params));
    if (!result) return ErrorRaised;
    return OK;
}

Result<PyPtr> cuda_core_make_launch_config(const unsigned* grid_dims,
                                           const unsigned* block_dims,
                                           const unsigned* cluster_dims,
                                           int shmem_size, bool cooperative) {
    auto triple = [](unsigned x, unsigned y, unsigned z) -> PyPtr {
        return steal(Py_BuildValue("(III)", x, y, z));
    };

    PyPtr grid;
    PyPtr cluster;
    if (cluster_dims) {
        // numba-cuda-mlir counts blocks; LaunchConfig counts clusters and
        // multiplies. Divide here so the launch runs the blocks that were
        // asked for. A grid that is not a whole number of clusters is a user
        // error the driver cannot see, so reject it rather than round.
        unsigned divided[3];
        for (int i = 0; i < 3; ++i) {
            unsigned c = cluster_dims[i] ? cluster_dims[i] : 1u;
            if (grid_dims[i] % c)
                return raise(PyExc_ValueError,
                             "Grid dimension %d (%u blocks) is not a multiple of the "
                             "cluster dimension (%u)",
                             i, grid_dims[i], c);
            divided[i] = grid_dims[i] / c;
        }
        grid = triple(divided[0], divided[1], divided[2]);
        cluster = triple(cluster_dims[0], cluster_dims[1], cluster_dims[2]);
        if (!cluster) return ErrorRaised;
    } else {
        grid = triple(grid_dims[0], grid_dims[1], grid_dims[2]);
    }
    if (!grid) return ErrorRaised;

    PyPtr block = triple(block_dims[0], block_dims[1], block_dims[2]);
    PyPtr shmem = steal(PyLong_FromLong(shmem_size));
    if (!block || !shmem) return ErrorRaised;
    PyObject* coop = cooperative ? Py_True : Py_False;

    PyPtr config;
    if (cluster_dims) {
        PyObject* args[6] = {grid.get(), block.get(), cluster.get(),
                             shmem.get(), coop, g_spread};
        config = steal(PyObject_Vectorcall(g_LaunchConfig, args, 0, g_kw_config_cluster));
    } else {
        PyObject* args[4] = {grid.get(), block.get(), shmem.get(), coop};
        config = steal(PyObject_Vectorcall(g_LaunchConfig, args, 0, g_kw_config_plain));
    }
    if (!config) return ErrorRaised;
    return config;
}

Result<PyObject*> cuda_core_stream_for(std::optional<uintptr_t> handle) {
    // No stream, or the null stream, both mean the legacy default stream,
    // which is what the driver would have used.
    if (!handle.has_value() || *handle == 0)
        return static_cast<PyObject*>(g_default_stream);

    auto it = g_stream_cache->find(*handle);
    if (it != g_stream_cache->end())
        return static_cast<PyObject*>(it->second);

    PyPtr py_handle = steal(PyLong_FromUnsignedLongLong(*handle));
    if (!py_handle) return ErrorRaised;
    PyPtr stream = steal(PyObject_CallOneArg(g_Stream_from_handle, py_handle.get()));
    if (!stream) return ErrorRaised;

    PyObject* borrowed = stream.get();
    (*g_stream_cache)[*handle] = stream.release();
    return static_cast<PyObject*>(borrowed);
}
