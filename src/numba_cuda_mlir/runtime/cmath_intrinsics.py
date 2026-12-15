# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Complex math intrinsics with IEEE 754 special case handling.
"""

import math
from typing import TypeVar
from numba_cuda_mlir._mlir.dialects import math as math_dialect
from numba_cuda_mlir.mlir.dialect_exts import func, scf, arith
from numba_cuda_mlir.mlir.context import mlir_mod_ctx
from numba_cuda_mlir._mlir.extras import types as T
from numba_cuda_mlir.mlir.dialect_exts.scf import (
    if_ctx_manager as if_,
    else_ctx_manager as else_,
)
from numba_cuda_mlir._mlir.ir import UnitAttr

FTy = TypeVar("FTy")


def _nan(fty):
    return arith.constant(float("nan"), fty)


def _inf(fty):
    return arith.constant(float("inf"), fty)


def _neg_inf(fty):
    return arith.constant(float("-inf"), fty)


def _zero(fty):
    return arith.constant(0.0, fty)


def _neg_zero(fty):
    return arith.constant(-0.0, fty)


def _modulus(x, y, fty):
    """``|x + iy|``, scaled so it holds wherever the answer is representable.

    ``sqrt(x*x + y*y)`` overflows above ``sqrt(DBL_MAX)`` and underflows to
    zero below ``sqrt(DBL_TRUE_MIN)``, for inputs whose modulus is an ordinary
    number. Factoring out the larger component bounds the squared term by 1.
    This is the expansion ``convert-complex-to-standard`` gives ``complex.abs``;
    the dialect op is unavailable here because this module builds its bodies
    from separate real and imaginary floats.
    """
    abs_x = math_dialect.absf(x)
    abs_y = math_dialect.absf(y)
    larger = arith.maximumf(abs_x, abs_y)
    smaller = arith.minimumf(abs_x, abs_y)
    ratio = arith.divf(smaller, larger)
    one = arith.constant(1.0, fty)
    scaled = arith.mulf(larger, math_dialect.sqrt(arith.addf(one, arith.mulf(ratio, ratio))))
    # larger == 0 means both components are zero, and 0/0 would be NaN.
    both_zero = arith.cmpf(arith.CmpFPredicate.OEQ, larger, _zero(fty))
    return arith.select(both_zero, _zero(fty), scaled)


def _float_limits(fty):
    """Return IEEE 754 scaling constants for ``f32`` or ``f64``.

    Returns ``(max_finite, min_normal, sqrt_scale_up, inv_sqrt_scale_up)``,
    where ``sqrt_scale_up`` is an even power of two large enough to lift the
    smallest subnormal well above ``min_normal`` even after halving, and
    ``inv_sqrt_scale_up`` is its inverse square root.
    """
    if fty == T.f32():
        return (
            3.4028234663852886e38,
            1.1754943508222875e-38,
            float(2**28),
            float(2**-14),
        )
    if fty == T.f64():
        return (
            1.7976931348623157e308,
            2.2250738585072014e-308,
            float(2**56),
            float(2**-28),
        )
    raise ValueError(f"Unsupported float type for cmath intrinsic: {fty}")


def _csqrt(x, y, fty):
    """``sqrt(x + iy)`` for finite operands, as a (real, imaginary) pair.

    Scales extreme inputs by exact powers of two before taking the modulus so
    large operands (up to ``(MAX, MAX)``) do not overflow ``_modulus`` and
    subnormal operands do not underflow ``0.5 * modulus`` to zero. Factored out
    so both ``cmath_sqrt`` and ``_asinh_finite`` share the same implementation.
    """
    c0 = _zero(fty)
    quarter = arith.constant(0.25, fty)
    half = arith.constant(0.5, fty)
    one = arith.constant(1.0, fty)
    two = arith.constant(2.0, fty)
    max_finite, min_normal, scale_up_val, inv_sqrt_scale_val = _float_limits(fty)
    large_thresh = arith.constant(max_finite / 4.0, fty)
    small_thresh = arith.constant(4.0 * min_normal, fty)
    scale_up = arith.constant(scale_up_val, fty)
    inv_sqrt_scale = arith.constant(inv_sqrt_scale_val, fty)

    abs_x = math_dialect.absf(x)
    abs_y = math_dialect.absf(y)
    max_xy = arith.maximumf(abs_x, abs_y)
    is_large = arith.cmpf(arith.CmpFPredicate.OGE, max_xy, large_thresh)
    is_small = arith.cmpf(arith.CmpFPredicate.OLT, max_xy, small_thresh)
    in_scale = arith.select(is_large, quarter, arith.select(is_small, scale_up, one))
    out_scale = arith.select(is_large, two, arith.select(is_small, inv_sqrt_scale, one))

    sx = arith.mulf(x, in_scale)
    sy = arith.mulf(y, in_scale)
    abs_sx = arith.mulf(abs_x, in_scale)
    modulus = _modulus(sx, sy, fty)
    t = math_dialect.sqrt(arith.addf(arith.mulf(half, abs_sx), arith.mulf(half, modulus)))
    # Restore the dominant component before dividing the unscaled imaginary
    # part, so scaling down a large real part does not underflow a tiny
    # imaginary quotient before out_scale can restore it.
    dominant = arith.mulf(t, out_scale)
    two_dominant = arith.mulf(two, dominant)
    x_is_neg = arith.cmpf(arith.CmpFPredicate.OLT, x, c0)
    real = arith.select(x_is_neg, arith.divf(abs_y, two_dominant), dominant)
    imag = arith.select(x_is_neg, math_dialect.copysign(dominant, y), arith.divf(y, two_dominant))
    both_zero = arith.cmpf(arith.CmpFPredicate.OEQ, max_xy, c0)
    return (
        arith.select(both_zero, c0, real),
        arith.select(both_zero, math_dialect.copysign(c0, y), imag),
    )


def _asinh_finite(x, y, fty):
    """``asinh(x + iy)`` for operands that are neither infinite nor NaN.

    CPython's ``c_asinh``, plus a near-origin short-circuit. ``f32`` inputs
    are evaluated in ``f64`` and rounded once at the end so subnormal and
    mixed-scale components do not lose precision inside the two-root
    intermediates. The large branch halves both operands before taking the
    modulus, which keeps ``log`` in range up to ``max_finite``; the tiny
    branch returns ``(x, y)`` where ``|asinh(z) - z| ~ |z|^3 / 6`` is below
    half an ULP; the middle branch goes through two square roots rather than
    ``log(a + sqrt(a*a - 1))``, which loses the whole imaginary part to
    cancellation once ``a`` rounds to 1.
    """
    if fty == T.f32():
        f64 = T.f64()
        real_res, imag_res = _asinh_finite(arith.extf(f64, x), arith.extf(f64, y), f64)
        return arith.truncf(fty, real_res), arith.truncf(fty, imag_res)

    ln2_times_2 = arith.constant(1.3862943611198906, fty)
    half = arith.constant(0.5, fty)
    one = arith.constant(1.0, fty)
    max_finite, _, _, _ = _float_limits(fty)
    # A quarter of the largest finite value for fty, above which the squared
    # intermediates of the small branch would overflow.
    large = arith.constant(max_finite / 4.0, fty)
    # Below tiny, |z|^2 / 2 is well under half an ULP in f64 (2^-57 < 2^-53).
    tiny = arith.constant(float(2**-28), fty)

    abs_x = math_dialect.absf(x)
    abs_y = math_dialect.absf(y)
    max_xy = arith.maximumf(abs_x, abs_y)
    is_large = arith.cmpf(arith.CmpFPredicate.OGT, max_xy, large)

    with if_(is_large, results=[fty, fty]) as result:
        magnitude = arith.addf(
            math_dialect.log(_modulus(arith.mulf(half, x), arith.mulf(half, y), fty)),
            ln2_times_2,
        )
        scf.yield_(
            math_dialect.copysign(magnitude, x),
            math_dialect.atan2(y, abs_x),
        )
    with else_(result):
        is_tiny = arith.cmpf(arith.CmpFPredicate.OLE, max_xy, tiny)
        with if_(is_tiny, results=[fty, fty]) as result_small:
            scf.yield_(x, y)
        with else_(result_small):
            s_real, s_imag = _csqrt(arith.addf(one, y), arith.negf(x), fty)
            t_real, t_imag = _csqrt(arith.subf(one, y), x, fty)
            real_res = math_dialect.asinh(
                arith.subf(arith.mulf(s_real, t_imag), arith.mulf(t_real, s_imag))
            )
            imag_res = math_dialect.atan2(
                y, arith.subf(arith.mulf(s_real, t_real), arith.mulf(s_imag, t_imag))
            )
            scf.yield_(real_res, imag_res)
        scf.yield_(result_small.results)
    return result.results[0], result.results[1]


def _atanh_finite(x, y, fty):
    """``atanh(x + iy)`` for operands that are neither infinite nor NaN.

    CPython's ``c_atanh``. ``f32`` inputs are evaluated in ``f64`` and rounded
    once at the end so subnormal and mixed-scale quotients do not flush to zero
    before ``log1p`` and the final scaling. Three regimes: far out, where
    ``atanh(z)`` is ``1/z ± i*pi/2`` and halving before the modulus keeps it in
    range; next to the pole at 1, where the ordinary form cancels; and
    everywhere else, where ``log1p`` keeps precision that ``log`` of a near-1
    argument would lose.
    """
    if fty == T.f32():
        f64 = T.f64()
        real_res, imag_res = _atanh_finite(arith.extf(f64, x), arith.extf(f64, y), f64)
        return arith.truncf(fty, real_res), arith.truncf(fty, imag_res)

    c0 = _zero(fty)
    one = arith.constant(1.0, fty)
    two = arith.constant(2.0, fty)
    four = arith.constant(4.0, fty)
    quarter = arith.constant(0.25, fty)
    half = arith.constant(0.5, fty)
    inf = _inf(fty)
    pi_over_2 = arith.constant(1.5707963267948966, fty)
    max_finite, min_normal, _, _ = _float_limits(fty)
    # sqrt(max_finite / 4) and sqrt(min_normal), width-specific equivalents of
    # CPython's CM_SQRT_LARGE_DOUBLE and CM_SQRT_DBL_MIN.
    sqrt_large = arith.constant(math.sqrt(max_finite / 4.0), fty)
    sqrt_min = arith.constant(math.sqrt(min_normal), fty)

    # atanh(-z) = -atanh(z), so compute on a non-negative real part and flip
    # the result. CPython recurses here; a select does the same job.
    negate = arith.cmpf(arith.CmpFPredicate.OLT, x, c0)
    xx = arith.select(negate, arith.negf(x), x)
    yy = arith.select(negate, arith.negf(y), y)
    ay = math_dialect.absf(yy)

    is_large = arith.ori(
        arith.cmpf(arith.CmpFPredicate.OGT, xx, sqrt_large),
        arith.cmpf(arith.CmpFPredicate.OGT, ay, sqrt_large),
    )

    with if_(is_large, results=[fty, fty]) as result:
        h = _modulus(arith.mulf(half, xx), arith.mulf(half, yy), fty)
        real_res = arith.divf(arith.divf(arith.mulf(quarter, xx), h), h)
        imag_res = arith.negf(math_dialect.copysign(pi_over_2, arith.negf(yy)))
        scf.yield_(real_res, imag_res)
    with else_(result):
        # Include equality: at ay == sqrt(min_normal), 4 / ay^2 == 4 / min_normal
        # overflows max_finite in the general branch.
        near_one = arith.andi(
            arith.cmpf(arith.CmpFPredicate.OEQ, xx, one),
            arith.cmpf(arith.CmpFPredicate.OLE, ay, sqrt_min),
        )
        with if_(near_one, results=[fty, fty]) as result_near:
            ay_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, ay, c0)
            with if_(ay_is_zero, results=[fty, fty]) as result_pole:
                # The pole. C99 gives inf; CPython raises instead, which a
                # kernel cannot do.
                scf.yield_(inf, yy)
            with else_(result_pole):
                real_res = arith.negf(
                    math_dialect.log(
                        arith.divf(
                            math_dialect.sqrt(ay),
                            math_dialect.sqrt(_modulus(ay, two, fty)),
                        )
                    )
                )
                imag_res = math_dialect.copysign(
                    arith.mulf(half, math_dialect.atan2(two, arith.negf(ay))), yy
                )
                scf.yield_(real_res, imag_res)
            scf.yield_(result_pole.results)
        with else_(result_near):
            one_minus = arith.subf(one, xx)
            ay_sq = arith.mulf(ay, ay)
            denom = arith.addf(arith.mulf(one_minus, one_minus), ay_sq)
            real_res = arith.mulf(
                quarter, math_dialect.log1p(arith.divf(arith.mulf(four, xx), denom))
            )
            imag_res = arith.negf(
                arith.mulf(
                    half,
                    math_dialect.atan2(
                        arith.mulf(arith.negf(two), yy),
                        arith.subf(arith.mulf(one_minus, arith.addf(one, xx)), ay_sq),
                    ),
                )
            )
            scf.yield_(real_res, imag_res)
        scf.yield_(result_near.results)
    real_res, imag_res = result.results[0], result.results[1]
    return (
        arith.select(negate, arith.negf(real_res), real_res),
        arith.select(negate, arith.negf(imag_res), imag_res),
    )


def _atanh_pair(x, y, fty):
    """``atanh(x + iy)`` including every special value, as a pair.

    cmath_atan derives from this by ``atan(z) = -i * atanh(iz)``, the same
    way cmath_asin derives from asinh.
    """
    c0 = _zero(fty)
    nan = _nan(fty)
    pi_over_2 = arith.constant(1.5707963267948966, fty)

    x_isnan = math_dialect.isnan(x)
    y_isnan = math_dialect.isnan(y)
    x_isinf = math_dialect.isinf(x)
    y_isinf = math_dialect.isinf(y)

    with if_(y_isinf, results=[fty, fty]) as result:
        # An infinite imaginary part dominates whatever the real part was,
        # including NaN, where the real part comes back +0.
        real_res = arith.select(x_isnan, c0, math_dialect.copysign(c0, x))
        scf.yield_(real_res, math_dialect.copysign(pi_over_2, y))
    with else_(result):
        with if_(x_isinf, results=[fty, fty]) as result_xinf:
            with if_(y_isnan, results=[fty, fty]) as result_ynan:
                scf.yield_(math_dialect.copysign(c0, x), nan)
            with else_(result_ynan):
                scf.yield_(math_dialect.copysign(c0, x), math_dialect.copysign(pi_over_2, y))
            scf.yield_(result_ynan.results)
        with else_(result_xinf):
            with if_(x_isnan, results=[fty, fty]) as result_xnan:
                scf.yield_(nan, nan)
            with else_(result_xnan):
                with if_(y_isnan, results=[fty, fty]) as result_ynan2:
                    x_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, x, c0)
                    with if_(x_is_zero, results=[fty, fty]) as result_xz:
                        scf.yield_(x, nan)
                    with else_(result_xz):
                        scf.yield_(nan, nan)
                    scf.yield_(result_xz.results)
                with else_(result_ynan2):
                    real_res, imag_res = _atanh_finite(x, y, fty)
                    scf.yield_(real_res, imag_res)
                scf.yield_(result_ynan2.results)
            scf.yield_(result_xnan.results)
        scf.yield_(result_xinf.results)
    return result.results[0], result.results[1]


def _asinh_pair(x, y, fty):
    """``asinh(x + iy)`` including every special value, as a pair.

    Emitted inline rather than called, because the runtime functions in this
    module are independent. cmath_asin derives from this by the identity
    ``asin(z) = -i * asinh(iz)``, which is how CPython defines it and which
    gives asin its whole special-value table for free.
    """
    c0 = _zero(fty)
    nan = _nan(fty)
    inf = _inf(fty)
    pi_over_2 = arith.constant(1.5707963267948966, fty)
    pi_over_4 = arith.constant(0.7853981633974483, fty)

    x_isnan = math_dialect.isnan(x)
    y_isnan = math_dialect.isnan(y)
    x_isinf = math_dialect.isinf(x)
    y_isinf = math_dialect.isinf(y)

    with if_(x_isinf, results=[fty, fty]) as result:
        with if_(y_isnan, results=[fty, fty]) as result_ynan:
            scf.yield_(x, nan)
        with else_(result_ynan):
            with if_(y_isinf, results=[fty, fty]) as result_yinf:
                scf.yield_(math_dialect.copysign(inf, x), math_dialect.copysign(pi_over_4, y))
            with else_(result_yinf):
                scf.yield_(math_dialect.copysign(inf, x), math_dialect.copysign(c0, y))
            scf.yield_(result_yinf.results)
        scf.yield_(result_ynan.results)
    with else_(result):
        with if_(y_isinf, results=[fty, fty]) as result_yinf2:
            with if_(x_isnan, results=[fty, fty]) as result_xnan:
                # asinh(nan ± inf j) is (inf, nan): the magnitude is known to
                # be infinite whatever the real part was.
                scf.yield_(inf, nan)
            with else_(result_xnan):
                scf.yield_(math_dialect.copysign(inf, x), math_dialect.copysign(pi_over_2, y))
            scf.yield_(result_xnan.results)
        with else_(result_yinf2):
            with if_(x_isnan, results=[fty, fty]) as result_xnan2:
                y_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, y, c0)
                with if_(y_is_zero, results=[fty, fty]) as result_yz:
                    scf.yield_(x, y)
                with else_(result_yz):
                    scf.yield_(nan, nan)
                scf.yield_(result_yz.results)
            with else_(result_xnan2):
                with if_(y_isnan, results=[fty, fty]) as result_ynan2:
                    scf.yield_(nan, nan)
                with else_(result_ynan2):
                    real_res, imag_res = _asinh_finite(x, y, fty)
                    scf.yield_(real_res, imag_res)
                scf.yield_(result_ynan2.results)
            scf.yield_(result_xnan2.results)
        scf.yield_(result_yinf2.results)
    return result.results[0], result.results[1]


@func.func(sym_visibility="private", generics=[FTy])
def cmath_exp(z_real: FTy, z_imag: FTy):
    c0 = _zero(FTy)
    nan = _nan(FTy)
    neg_inf = _neg_inf(FTy)

    x_is_finite = math_dialect.isfinite(z_real)
    y_is_finite = math_dialect.isfinite(z_imag)
    x_isnan = math_dialect.isnan(z_real)
    x_is_neg_inf = arith.cmpf(arith.CmpFPredicate.OEQ, z_real, neg_inf)
    y_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, z_imag, c0)

    with if_(x_is_finite, results=[FTy, FTy]) as result:
        with if_(y_is_finite, results=[FTy, FTy]) as result_inner:
            exp_x = math_dialect.exp(z_real)
            cos_y = math_dialect.cos(z_imag)
            sin_y = math_dialect.sin(z_imag)
            real_part = arith.mulf(exp_x, cos_y)
            imag_part = arith.mulf(exp_x, sin_y)
            scf.yield_(real_part, imag_part)
        with else_(result_inner):
            scf.yield_(nan, nan)
        scf.yield_(result_inner.results)
    with else_(result):
        with if_(x_isnan, results=[FTy, FTy]) as result_outer:
            with if_(y_is_zero, results=[FTy, FTy]) as result_nan:
                scf.yield_(z_real, z_imag)
            with else_(result_nan):
                scf.yield_(nan, nan)
            scf.yield_(result_nan.results)
        with else_(result_outer):
            with if_(x_is_neg_inf, results=[FTy, FTy]) as result_inf:
                with if_(y_is_finite, results=[FTy, FTy]) as result_neg_inf_yfin:
                    cos_y_neg = math_dialect.cos(z_imag)
                    sin_y_neg = math_dialect.sin(z_imag)
                    real_part_neg = math_dialect.copysign(c0, cos_y_neg)
                    imag_part_neg = math_dialect.copysign(c0, sin_y_neg)
                    scf.yield_(real_part_neg, imag_part_neg)
                with else_(result_neg_inf_yfin):
                    scf.yield_(c0, c0)
                scf.yield_(result_neg_inf_yfin.results)
            with else_(result_inf):
                with if_(y_is_finite, results=[FTy, FTy]) as result_pos_inf:
                    cos_y = math_dialect.cos(z_imag)
                    sin_y = math_dialect.sin(z_imag)
                    cos_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, cos_y, c0)
                    sin_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, sin_y, c0)
                    real_mul = arith.mulf(z_real, cos_y)
                    imag_mul = arith.mulf(z_real, sin_y)
                    real_part = arith.select(cos_is_zero, cos_y, real_mul)
                    imag_part = arith.select(sin_is_zero, sin_y, imag_mul)
                    scf.yield_(real_part, imag_part)
                with else_(result_pos_inf):
                    scf.yield_(z_real, nan)
                scf.yield_(result_pos_inf.results)
            scf.yield_(result_inf.results)
        scf.yield_(result_outer.results)
    return result.results[0], result.results[1]


@func.func(sym_visibility="private", generics=[FTy])
def cmath_sinh(z_real: FTy, z_imag: FTy):
    c0 = _zero(FTy)
    nan = _nan(FTy)

    x_isinf = math_dialect.isinf(z_real)
    y_isnan = math_dialect.isnan(z_imag)
    y_is_finite = math_dialect.isfinite(z_imag)
    x_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, z_real, c0)

    with if_(x_isinf, results=[FTy, FTy]) as result:
        with if_(y_isnan, results=[FTy, FTy]) as result_inf:
            scf.yield_(z_real, z_imag)
        with else_(result_inf):
            cos_y = math_dialect.cos(z_imag)
            sin_y = math_dialect.sin(z_imag)
            cos_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, cos_y, c0)
            sin_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, sin_y, c0)
            abs_x = math_dialect.absf(z_real)
            real_mul = arith.mulf(z_real, cos_y)
            imag_mul = arith.mulf(abs_x, sin_y)
            real_part = arith.select(cos_is_zero, cos_y, real_mul)
            imag_part = arith.select(sin_is_zero, sin_y, imag_mul)
            scf.yield_(real_part, imag_part)
        scf.yield_(result_inf.results)
    with else_(result):
        with if_(y_is_finite, results=[FTy, FTy]) as result_finite:
            sinh_x = math_dialect.sinh(z_real)
            cosh_x = math_dialect.cosh(z_real)
            cos_y = math_dialect.cos(z_imag)
            sin_y = math_dialect.sin(z_imag)
            real_part = arith.mulf(sinh_x, cos_y)
            imag_part = arith.mulf(cosh_x, sin_y)
            scf.yield_(real_part, imag_part)
        with else_(result_finite):
            with if_(x_is_zero, results=[FTy, FTy]) as result_yinf:
                scf.yield_(z_real, nan)
            with else_(result_yinf):
                scf.yield_(nan, nan)
            scf.yield_(result_yinf.results)
        scf.yield_(result_finite.results)
    return result.results[0], result.results[1]


@func.func(sym_visibility="private", generics=[FTy])
def cmath_cosh(z_real: FTy, z_imag: FTy):
    c0 = _zero(FTy)
    nan = _nan(FTy)

    x_isinf = math_dialect.isinf(z_real)
    x_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, z_real, c0)
    y_isnan = math_dialect.isnan(z_imag)
    y_is_finite = math_dialect.isfinite(z_imag)
    y_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, z_imag, c0)

    with if_(x_isinf, results=[FTy, FTy]) as result:
        abs_x = math_dialect.absf(z_real)
        with if_(y_isnan, results=[FTy, FTy]) as result_inf:
            scf.yield_(abs_x, z_imag)
        with else_(result_inf):
            with if_(y_is_zero, results=[FTy, FTy]) as result_not_nan:
                one = arith.constant(1.0, FTy)
                x_sign = math_dialect.copysign(one, z_real)
                y_sign = math_dialect.copysign(one, z_imag)
                sign_product = arith.mulf(x_sign, y_sign)
                imag_with_sign = math_dialect.copysign(c0, sign_product)
                scf.yield_(abs_x, imag_with_sign)
            with else_(result_not_nan):
                cos_y = math_dialect.cos(z_imag)
                sin_y = math_dialect.sin(z_imag)
                real_sign = math_dialect.copysign(z_real, cos_y)
                imag_sign = math_dialect.copysign(z_real, sin_y)
                x_is_neg = arith.cmpf(arith.CmpFPredicate.OLT, z_real, c0)
                neg_imag_sign = arith.negf(imag_sign)
                imag_part = arith.select(x_is_neg, neg_imag_sign, imag_sign)
                scf.yield_(real_sign, imag_part)
            scf.yield_(result_not_nan.results)
        scf.yield_(result_inf.results)
    with else_(result):
        with if_(y_is_finite, results=[FTy, FTy]) as result_finite:
            cosh_x = math_dialect.cosh(z_real)
            sinh_x = math_dialect.sinh(z_real)
            cos_y = math_dialect.cos(z_imag)
            sin_y = math_dialect.sin(z_imag)
            real_part = arith.mulf(cosh_x, cos_y)
            imag_part = arith.mulf(sinh_x, sin_y)
            scf.yield_(real_part, imag_part)
        with else_(result_finite):
            with if_(x_is_zero, results=[FTy, FTy]) as result_yinf:
                scf.yield_(nan, c0)
            with else_(result_yinf):
                scf.yield_(nan, nan)
            scf.yield_(result_yinf.results)
        scf.yield_(result_finite.results)
    return result.results[0], result.results[1]


@func.func(sym_visibility="private", generics=[FTy])
def cmath_sin(z_real: FTy, z_imag: FTy):
    c0 = _zero(FTy)
    nan = _nan(FTy)
    inf = _inf(FTy)

    x_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, z_real, c0)
    y_isinf = math_dialect.isinf(z_imag)
    y_isnan = math_dialect.isnan(z_imag)
    x_is_finite = math_dialect.isfinite(z_real)
    y_is_finite = math_dialect.isfinite(z_imag)

    pure_imag_inf = arith.andi(x_is_zero, y_isinf)
    with if_(pure_imag_inf, results=[FTy, FTy]) as result:
        scf.yield_(z_real, z_imag)
    with else_(result):
        pure_imag_nan = arith.andi(x_is_zero, y_isnan)
        with if_(pure_imag_nan, results=[FTy, FTy]) as result_pure:
            scf.yield_(z_real, z_imag)
        with else_(result_pure):
            with if_(x_is_finite, results=[FTy, FTy]) as result_normal:
                with if_(y_is_finite, results=[FTy, FTy]) as result_xfin:
                    sin_x = math_dialect.sin(z_real)
                    cos_x = math_dialect.cos(z_real)
                    sinh_y = math_dialect.sinh(z_imag)
                    cosh_y = math_dialect.cosh(z_imag)
                    real_part = arith.mulf(sin_x, cosh_y)
                    imag_part = arith.mulf(cos_x, sinh_y)
                    scf.yield_(real_part, imag_part)
                with else_(result_xfin):
                    with if_(y_isinf, results=[FTy, FTy]) as result_ynotfin:
                        sin_x = math_dialect.sin(z_real)
                        cos_x = math_dialect.cos(z_real)
                        real_part = math_dialect.copysign(inf, sin_x)
                        imag_sign = arith.mulf(cos_x, z_imag)
                        imag_part = math_dialect.copysign(inf, imag_sign)
                        scf.yield_(real_part, imag_part)
                    with else_(result_ynotfin):
                        scf.yield_(nan, nan)
                    scf.yield_(result_ynotfin.results)
                scf.yield_(result_xfin.results)
            with else_(result_normal):
                with if_(y_is_finite, results=[FTy, FTy]) as result_xinf:
                    y_is_zero_inner = arith.cmpf(arith.CmpFPredicate.OEQ, z_imag, c0)
                    with if_(y_is_zero_inner, results=[FTy, FTy]) as result_yzero:
                        scf.yield_(nan, z_imag)
                    with else_(result_yzero):
                        scf.yield_(nan, nan)
                    scf.yield_(result_yzero.results)
                with else_(result_xinf):
                    scf.yield_(nan, nan)
                scf.yield_(result_xinf.results)
            scf.yield_(result_normal.results)
        scf.yield_(result_pure.results)
    return result.results[0], result.results[1]


@func.func(sym_visibility="private", generics=[FTy])
def cmath_cos(z_real: FTy, z_imag: FTy):
    c0 = _zero(FTy)
    nan = _nan(FTy)

    x_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, z_real, c0)
    x_is_finite = math_dialect.isfinite(z_real)
    y_is_finite = math_dialect.isfinite(z_imag)

    with if_(x_is_finite, results=[FTy, FTy]) as result:
        with if_(y_is_finite, results=[FTy, FTy]) as result_xfin:
            cos_x = math_dialect.cos(z_real)
            sin_x = math_dialect.sin(z_real)
            cosh_y = math_dialect.cosh(z_imag)
            sinh_y = math_dialect.sinh(z_imag)
            real_part = arith.mulf(cos_x, cosh_y)
            sin_sinh = arith.mulf(sin_x, sinh_y)
            imag_part = arith.negf(sin_sinh)
            scf.yield_(real_part, imag_part)
        with else_(result_xfin):
            y_isnan = math_dialect.isnan(z_imag)
            with if_(y_isnan, results=[FTy, FTy]) as result_ynan:
                scf.yield_(nan, nan)
            with else_(result_ynan):
                with if_(x_is_zero, results=[FTy, FTy]) as result_yinf:
                    abs_y = math_dialect.absf(z_imag)
                    one = arith.constant(1.0, FTy)
                    x_sign = math_dialect.copysign(one, z_real)
                    y_sign = math_dialect.copysign(one, z_imag)
                    neg_x_sign = arith.negf(x_sign)
                    imag_sign = arith.mulf(neg_x_sign, y_sign)
                    imag_zero = math_dialect.copysign(c0, imag_sign)
                    scf.yield_(abs_y, imag_zero)
                with else_(result_yinf):
                    inf_val = _inf(FTy)
                    cos_x = math_dialect.cos(z_real)
                    sin_x = math_dialect.sin(z_real)
                    neg_sin_x = arith.negf(sin_x)
                    imag_sign = arith.mulf(neg_sin_x, z_imag)
                    real_part_yinf = math_dialect.copysign(inf_val, cos_x)
                    imag_part_yinf = math_dialect.copysign(inf_val, imag_sign)
                    scf.yield_(real_part_yinf, imag_part_yinf)
                scf.yield_(result_yinf.results)
            scf.yield_(result_ynan.results)
        scf.yield_(result_xfin.results)
    with else_(result):
        with if_(y_is_finite, results=[FTy, FTy]) as result_xinf:
            y_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, z_imag, c0)
            with if_(y_is_zero, results=[FTy, FTy]) as result_yzero:
                scf.yield_(nan, z_imag)
            with else_(result_yzero):
                scf.yield_(nan, nan)
            scf.yield_(result_yzero.results)
        with else_(result_xinf):
            scf.yield_(nan, nan)
        scf.yield_(result_xinf.results)
    return result.results[0], result.results[1]


@func.func(sym_visibility="private", generics=[FTy])
def cmath_rect(r: FTy, phi: FTy):
    c0 = _zero(FTy)
    nan = _nan(FTy)

    r_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, r, c0)
    r_isinf = math_dialect.isinf(r)
    phi_is_finite = math_dialect.isfinite(phi)

    with if_(phi_is_finite, results=[FTy, FTy]) as result:
        cos_phi = math_dialect.cos(phi)
        sin_phi = math_dialect.sin(phi)
        with if_(r_isinf, results=[FTy, FTy]) as result_finite:
            cos_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, cos_phi, c0)
            sin_is_zero = arith.cmpf(arith.CmpFPredicate.OEQ, sin_phi, c0)
            real_mul = arith.mulf(r, cos_phi)
            imag_mul = arith.mulf(r, sin_phi)
            one = arith.constant(1.0, FTy)
            r_sign = math_dialect.copysign(one, r)
            cos_sign = math_dialect.copysign(one, cos_phi)
            sin_sign = math_dialect.copysign(one, sin_phi)
            real_sign = arith.mulf(r_sign, cos_sign)
            imag_sign = arith.mulf(r_sign, sin_sign)
            real_zero = math_dialect.copysign(c0, real_sign)
            imag_zero = math_dialect.copysign(c0, imag_sign)
            real_part = arith.select(cos_is_zero, real_zero, real_mul)
            imag_part = arith.select(sin_is_zero, imag_zero, imag_mul)
            scf.yield_(real_part, imag_part)
        with else_(result_finite):
            real_part = arith.mulf(r, cos_phi)
            imag_part = arith.mulf(r, sin_phi)
            scf.yield_(real_part, imag_part)
        scf.yield_(result_finite.results)
    with else_(result):
        with if_(r_is_zero, results=[FTy, FTy]) as result_phi_inf:
            abs_r = math_dialect.absf(r)
            scf.yield_(abs_r, c0)
        with else_(result_phi_inf):
            with if_(r_isinf, results=[FTy, FTy]) as result_r_nonzero:
                scf.yield_(r, nan)
            with else_(result_r_nonzero):
                scf.yield_(nan, nan)
            scf.yield_(result_r_nonzero.results)
        scf.yield_(result_phi_inf.results)
    return result.results[0], result.results[1]


@func.func(sym_visibility="private", generics=[FTy])
def cmath_sqrt(z_real: FTy, z_imag: FTy):
    c0 = _zero(FTy)
    nan = _nan(FTy)
    inf = _inf(FTy)
    neg_inf = _neg_inf(FTy)

    x = z_real
    y = z_imag

    x_isinf = math_dialect.isinf(x)
    y_isinf = math_dialect.isinf(y)
    x_isnan = math_dialect.isnan(x)
    y_isnan = math_dialect.isnan(y)
    x_is_pos_inf = arith.cmpf(arith.CmpFPredicate.OEQ, x, inf)
    x_is_neg_inf = arith.cmpf(arith.CmpFPredicate.OEQ, x, neg_inf)

    with if_(y_isinf, results=[FTy, FTy]) as result:
        scf.yield_(inf, y)
    with else_(result):
        with if_(x_is_neg_inf, results=[FTy, FTy]) as result_xinf:
            with if_(y_isnan, results=[FTy, FTy]) as result_ynan:
                scf.yield_(y, y)
            with else_(result_ynan):
                imag_res = math_dialect.copysign(inf, y)
                scf.yield_(c0, imag_res)
            scf.yield_(result_ynan.results)
        with else_(result_xinf):
            with if_(x_is_pos_inf, results=[FTy, FTy]) as result_xposinf:
                with if_(y_isnan, results=[FTy, FTy]) as result_ynan2:
                    scf.yield_(inf, y)
                with else_(result_ynan2):
                    imag_res = math_dialect.copysign(c0, y)
                    scf.yield_(inf, imag_res)
                scf.yield_(result_ynan2.results)
            with else_(result_xposinf):
                with if_(x_isnan, results=[FTy, FTy]) as result_xnan:
                    scf.yield_(nan, nan)
                with else_(result_xnan):
                    with if_(y_isnan, results=[FTy, FTy]) as result_ynan3:
                        scf.yield_(nan, nan)
                    with else_(result_ynan3):
                        final_real, final_imag = _csqrt(x, y, FTy)
                        scf.yield_(final_real, final_imag)
                    scf.yield_(result_ynan3.results)
                scf.yield_(result_xnan.results)
            scf.yield_(result_xposinf.results)
        scf.yield_(result_xinf.results)
    return result.results[0], result.results[1]


@func.func(sym_visibility="private", generics=[FTy])
def cmath_atanh(z_real: FTy, z_imag: FTy):
    """atanh(z), CPython's c_atanh including its special values."""
    return _atanh_pair(z_real, z_imag, FTy)


@func.func(sym_visibility="private", generics=[FTy])
def cmath_atan(z_real: FTy, z_imag: FTy):
    """atan(z) = -i * atanh(i z), the identity CPython uses."""
    real_res, imag_res = _atanh_pair(arith.negf(z_imag), z_real, FTy)
    return imag_res, arith.negf(real_res)


@func.func(sym_visibility="private", generics=[FTy])
def cmath_asin(z_real: FTy, z_imag: FTy):
    """asin(z) = -i * asinh(i z), the identity CPython uses.

    Deriving it this way rather than repeating the algorithm gives asin the
    whole of asinh's special-value table rotated, which is where the table
    comes from in the first place.
    """
    real_res, imag_res = _asinh_pair(arith.negf(z_imag), z_real, FTy)
    return imag_res, arith.negf(real_res)


@func.func(sym_visibility="private", generics=[FTy])
def cmath_asinh(z_real: FTy, z_imag: FTy):
    """asinh(z), CPython's c_asinh including its special values."""
    return _asinh_pair(z_real, z_imag, FTy)


def get_cmath_intrinsics_module():
    with mlir_mod_ctx() as ctx:
        for fty in [T.f32(), T.f64()]:
            for fn in [
                cmath_exp,
                cmath_sinh,
                cmath_cosh,
                cmath_sin,
                cmath_cos,
                cmath_rect,
                cmath_sqrt,
                cmath_atan,
                cmath_atanh,
                cmath_asin,
                cmath_asinh,
            ]:
                f = fn[fty]
                f.func_attrs["alwaysinline"] = UnitAttr.get()
                f.emit()
    return str(ctx.module)
