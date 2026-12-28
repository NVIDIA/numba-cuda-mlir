// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Companion library for tests/test_symbol_isolation.py: exports an
// STB_GNU_UNIQUE data symbol matching llvm::APFloatBase::semIEEEsingle in the
// bundled CAPI library, mimicking another GCC-built LLVM loaded with RTLD_LOCAL
// in the same process. If the bundled CAPI library also uses STB_GNU_UNIQUE,
// glibc merges the two definitions across RTLD_LOCAL and both libraries resolve
// to the same address.
#include <cstdint>

namespace llvm {
struct fltSemantics {
    int16_t maxExponent;
    int16_t minExponent;
    unsigned int precision;
    unsigned int sizeInBits;
};

struct APFloatBase {
    static inline const fltSemantics semIEEEsingle = {127, -126, 24, 32};
};
}  // namespace llvm

extern "C" const void* fake_get_ieee_single(void) {
    return &llvm::APFloatBase::semIEEEsingle;
}
