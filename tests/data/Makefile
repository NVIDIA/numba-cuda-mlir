# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Builds the isolation-test poisoning shim and CAPI-name decoy. Consumed by
# tests/test_symbol_isolation.py via NUMBA_CUDA_MLIR_TEST_BIN_DIR.

CC ?= cc
CXX ?= c++
CFLAGS ?= -O0 -fPIC
CXXFLAGS ?= -std=c++17 -O0 -fPIC
OUT ?= fake_mlir_shim.so

all: $(OUT) fake_mlir_capi.so fake_gnu_unique.so

$(OUT): fake_mlir_shim.c
	$(CC) $(CFLAGS) -shared -o $@ $<

fake_mlir_capi.so: fake_mlir_capi.c
	$(CC) $(CFLAGS) -shared -Wl,-soname,libMLIRPythonCAPI.so -o $@ $<

fake_gnu_unique.so: fake_gnu_unique.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

clean:
	rm -f $(OUT) fake_mlir_capi.so fake_gnu_unique.so

.PHONY: all clean
