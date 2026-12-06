// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <Python.h>

#include <cstdint>
#include <optional>

#include "py.h"

// The launcher's view of cuda.core.
//
// Resolving the stream, describing the launch geometry and issuing the launch
// are cuda.core's to do; this file is the only place that knows how to reach
// it. Everything resolved here is looked up once and cached, because the
// alternative is an attribute walk on a path that runs per launch.
//
// cuda.core is a dependency of launching but not of importing
// numba_cuda_mlir, so a failed import is reported when a launch needs it
// rather than at module load.
Status cuda_core_ensure_available();

// cuda.core.launch(stream, config, kernel, params=<address>).
//
// params is the kernelParams array the driver expects: one pointer per kernel
// parameter, each pointing at that parameter's value. cuda.core passes the
// address straight to cuLaunchKernelEx, so the caller owns the array and must
// keep it alive and unmoved until this returns.
Status cuda_core_launch(PyObject* stream, PyObject* config, PyObject* kernel,
                        void** params);

// A cuda.core.LaunchConfig for this geometry.
//
// grid_dims is a count of BLOCKS, which is what numba-cuda-mlir means by a
// grid. cuda.core's LaunchConfig means clusters when a cluster is given and
// multiplies the grid by it, so the division happens here. Without it a
// clustered launch runs cluster-size times too many blocks, and a kernel that
// bounds-checks its writes reports nothing.
Result<PyPtr> cuda_core_make_launch_config(const unsigned* grid_dims,
                                           const unsigned* block_dims,
                                           const unsigned* cluster_dims,
                                           int shmem_size, bool cooperative);

// A cuda.core.Stream for a raw driver handle, or the legacy default stream for
// a null one. Wrapping the same handle on every launch would be pure overhead,
// so wrappers are cached by handle. Borrowed; the cache owns the reference.
Result<PyObject*> cuda_core_stream_for(std::optional<uintptr_t> handle);
