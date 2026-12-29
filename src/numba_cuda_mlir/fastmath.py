# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply a compile's fast-math flags to its MLIR and to the libnvvm options."""

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import llvm
from numba_cuda_mlir.numba_cuda.core.options import FastMathOptions
from numba_cuda_mlir.tools import parse_compute_capability

# Flag order used by the attribute printer.
_FLAG_ORDER = ("reassoc", "nnan", "ninf", "nsz", "arcp", "contract", "afn")


def nvvm_fastmath_options(fastmath) -> dict:
    """Return the libnvvm options that the fast-math flags turn on.

    Leave out every option that no flag turns on, so that libnvvm uses its default.
    """
    flags = FastMathOptions(fastmath).flags
    opts = {}
    if flags & {"ftz", "fast"}:
        opts["ftz"] = True
    if flags & {"contract", "fast"}:
        opts["fma"] = True
    if flags & {"arcp", "fast"}:
        opts["prec_div"] = False
    if flags & {"afn", "fast"}:
        opts["prec_sqrt"] = False
    return opts


def apply_fastmath(root, fastmath) -> None:
    """Set the fast-math flags on every op nested in ``root`` that takes them."""
    # ftz is a libnvvm option, not an op flag.
    flags = FastMathOptions(fastmath).flags - {"ftz"}
    if "fast" in flags:
        # Expand fast to every flag except nnan and ninf, as CUDA fast math does.
        flags = (flags - {"fast"}) | (set(_FLAG_ORDER) - {"nnan", "ninf"})
    if not flags:
        return
    names = ",".join(f for f in _FLAG_ORDER if f in flags)
    attr = ir.Attribute.parse(f"#arith.fastmath<{names}>")

    def _set_flags(op):
        if "fastmath" in op.attributes:
            op.attributes["fastmath"] = attr
        return ir.WalkResult.ADVANCE

    root.operation.walk(_set_flags)


def rewrite_approx_tanh(root, fastmath, chip) -> None:
    """Replace f32 ``math.tanh`` with ``tanh.approx.f32`` when ``afn`` is set on sm_75 or later."""
    flags = FastMathOptions(fastmath).flags
    if not (flags & {"afn", "fast"}) or parse_compute_capability(chip) < (7, 5):
        return

    tanh_ops = []

    def _collect(op):
        if op.name == "math.tanh" and isinstance(op.results[0].type, ir.F32Type):
            tanh_ops.append(op)
        return ir.WalkResult.ADVANCE

    root.operation.walk(_collect)

    for op in tanh_ops:
        with ir.InsertionPoint(op), op.location:
            result = llvm.inline_asm(
                op.results[0].type,
                [op.operands[0]],
                "tanh.approx.f32 $0, $1;",
                "=f,f",
            )
        op.results[0].replace_all_uses_with(result)
        op.erase()
