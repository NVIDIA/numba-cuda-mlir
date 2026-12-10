/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */
#include "llvm70/LLVM70Target.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

static constexpr const char *kDefaultDataLayout =
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32"
    "-i64:64:64-f32:32:32-f64:64:64"
    "-v16:16:16-v32:32:32-v64:64:64-v128:128:128"
    "-n16:32:64";

static void fatalErrorHandler(void *, const char *reason, bool) {
  throw std::runtime_error(reason ? reason : "unknown fatal error");
}

static std::mutex fatalErrorHandlerMutex;
static size_t activeTranslations = 0;

// Keep the process-wide handler installed until every translation has exited,
// without holding the mutex during translation itself.
class FatalErrorHandlerGuard {
public:
  FatalErrorHandlerGuard() {
    std::lock_guard<std::mutex> lock(fatalErrorHandlerMutex);
    if (activeTranslations == 0)
      llvm::install_fatal_error_handler(fatalErrorHandler, nullptr);
    ++activeTranslations;
  }

  ~FatalErrorHandlerGuard() {
    std::lock_guard<std::mutex> lock(fatalErrorHandlerMutex);
    if (--activeTranslations == 0)
      llvm::remove_fatal_error_handler();
  }

  FatalErrorHandlerGuard(const FatalErrorHandlerGuard &) = delete;
  FatalErrorHandlerGuard &operator=(const FatalErrorHandlerGuard &) = delete;
};

static char *copyCString(const char *message) {
#ifdef _WIN32
  return _strdup(message);
#else
  return strdup(message);
#endif
}

extern "C" {

/// Translate a gpu.module Operation* directly to PTX.
/// The caller passes a raw mlir::Operation* (as void*) that must be a
/// gpu::GPUModuleOp. All paths (libllvm, libnvvm, libdevice) are passed
/// explicitly — no text parsing, no MLIRContext creation.
int llvm70_translate_gpu_module_from_op(
    void *raw_op,
    const char *chip, const char *data_layout,
    const char *libllvm, const char *libnvvm, const char *libdevice,
    int gen_lto, int gen_llvmir, int opt_level, int gen_lineinfo,
    const char *nvvm_options,
    int nvvm_ir_major, int nvvm_ir_minor, int nvvm_debug_major,
    int nvvm_debug_minor,
    char **out, size_t *out_len, char **nvvm_out, size_t *nvvm_out_len,
    char **err_out) {

  *out = nullptr;
  *out_len = 0;
  if (nvvm_out)
    *nvvm_out = nullptr;
  if (nvvm_out_len)
    *nvvm_out_len = 0;
  *err_out = nullptr;

  if (!raw_op) {
    *err_out = copyCString("null Operation*");
    return 1;
  }

  auto *op = static_cast<mlir::Operation *>(raw_op);
  auto gpuMod = mlir::dyn_cast<mlir::gpu::GPUModuleOp>(op);
  if (!gpuMod) {
    std::string msg = "Operation is not a gpu.module";
    std::string opName = op->getName().getStringRef().str();
    if (!opName.empty()) {
      msg += " (operation name: " + opName + ")";
      if (opName == mlir::gpu::GPUModuleOp::getOperationName()) {
        msg += "; operation name matches gpu.module, which suggests an MLIR "
               "registered-operation TypeID mismatch between MLIRToLLVM70 "
               "and MLIRPythonCAPI";
      }
    }
    *err_out = copyCString(msg.c_str());
    return 1;
  }

  llvm70::LLVM70Options opts;
  opts.chip = chip ? chip : "sm_80";
  opts.dataLayout = (data_layout && data_layout[0]) ? data_layout
                                                    : kDefaultDataLayout;
  if (libllvm && libllvm[0]) opts.libLLVMPath = libllvm;
  if (libnvvm && libnvvm[0]) opts.libnvvmPath = libnvvm;
  if (libdevice && libdevice[0]) opts.linkLibs.push_back(libdevice);
  opts.genLTO = gen_lto != 0;
  opts.optLevel = (opt_level >= 0 && opt_level <= 3) ? opt_level : 2;
  opts.debugLevel = gen_lineinfo;  // 0=none, 1=lineinfo, 2=full debug
  opts.nvvmIRMajor = nvvm_ir_major;
  opts.nvvmIRMinor = nvvm_ir_minor;
  opts.nvvmDebugMajor = nvvm_debug_major;
  opts.nvvmDebugMinor = nvvm_debug_minor;

  // Space-separated extra nvvmCompileProgram options (e.g. "-prec-div=0").
  if (nvvm_options) {
    llvm::SmallVector<llvm::StringRef> pieces;
    llvm::StringRef(nvvm_options).split(pieces, ' ', /*MaxSplit=*/-1,
                                        /*KeepEmpty=*/false);
    for (llvm::StringRef piece : pieces)
      opts.nvvmOptions.push_back(piece.str());
  }

  try {
    // Convert fatal errors to exceptions with proper C++ stack unwinding.
    FatalErrorHandlerGuard fatalErrorHandlerGuard;
    std::string nvvmBitcode;
    bool captureNVVM = gen_llvmir == 0 && nvvm_out && nvvm_out_len;
    auto outputOrErr = gen_llvmir != 0
                           ? llvm70::translateToNVVMIR(gpuMod, opts)
                           : llvm70::translateToPTX(
                                 gpuMod, opts,
                                 captureNVVM ? &nvvmBitcode : nullptr);

    if (captureNVVM && !nvvmBitcode.empty()) {
      *nvvm_out = static_cast<char *>(malloc(nvvmBitcode.size()));
      if (!*nvvm_out) {
        *err_out = copyCString("malloc failed");
        return 1;
      }
      memcpy(*nvvm_out, nvvmBitcode.data(), nvvmBitcode.size());
      *nvvm_out_len = nvvmBitcode.size();
    }

    if (!outputOrErr) {
      std::string msg = llvm::toString(outputOrErr.takeError());
      *err_out = copyCString(msg.c_str());
      return 1;
    }

    const std::string &output = *outputOrErr;
    *out = static_cast<char *>(malloc(output.size()));
    if (!*out) {
      *err_out = copyCString("malloc failed");
      return 1;
    }
    memcpy(*out, output.data(), output.size());
    *out_len = output.size();

    return 0;
  } catch (const std::exception &e) {
    *err_out = copyCString(e.what());
    return 1;
  } catch (...) {
    *err_out = copyCString("unknown exception");
    return 1;
  }
}

void llvm70_free(void *ptr) { free(ptr); }

} // extern "C"
