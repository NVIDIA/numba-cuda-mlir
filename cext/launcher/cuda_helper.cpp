/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cuda_helper.h"
#include "cuda_loader.h"


const char* get_cuda_error(CUresult res) {
    const char* str = nullptr;
    g_cuGetErrorString(res, &str);
    return str ? str : "Unknown error";
}

Status cuda_helper_init(PyObject*) {
    return OK;
}
