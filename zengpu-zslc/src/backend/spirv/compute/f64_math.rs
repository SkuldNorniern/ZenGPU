//! f64 `exp`, `log`, `pow` and `tanh` for SPIR-V, which has no 64-bit GLSL.std.450 forms of them.
//!
//! Each is built from ops that accept f64 (`Fma`, `Ldexp`, `FrexpStruct`, `RoundEven`) with the
//! same argument reduction as a libm: results land within a few ulp of the correctly rounded
//! value over the normal range.

use std::f64::consts::{FRAC_1_SQRT_2, LOG2_E};

use super::{LowerCtx, Val, glsl_op};
use crate::backend::spirv::builder::Id;

const GLSL_FREXP_STRUCT: u32 = 52;
const GLSL_LDEXP: u32 = 53;
const GLSL_FLOOR: u32 = 8;
const LN2_HI: f64 = 6.931_471_803_691_238e-1;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;

fn c(ctx: &mut LowerCtx<'_>, v: f64) -> Id {
    ctx.spv.constant_f64(ctx.t_f64, v)
}

fn fma(ctx: &mut LowerCtx<'_>, a: Id, b: Id, acc: Id) -> Id {
    let (t, glsl) = (ctx.t_f64, ctx.glsl_ext);
    ctx.spv.op_ext_inst(t, glsl, glsl_op::FMA, &[a, b, acc])
}

fn ext1(ctx: &mut LowerCtx<'_>, opcode: u32, x: Id) -> Id {
    let (t, glsl) = (ctx.t_f64, ctx.glsl_ext);
    ctx.spv.op_ext_inst(t, glsl, opcode, &[x])
}

fn nan(ctx: &mut LowerCtx<'_>) -> Id {
    c(ctx, f64::NAN)
}

pub(super) fn exp(ctx: &mut LowerCtx<'_>, x: Id) -> Id {
    let (t_f64, t_i32, t_bool, glsl) = (ctx.t_f64, ctx.t_i32, ctx.t_bool, ctx.glsl_ext);
    let lo = c(ctx, -746.0);
    let hi = c(ctx, 710.0);
    let xc = ctx
        .spv
        .op_ext_inst(t_f64, glsl, glsl_op::F_CLAMP, &[x, lo, hi]);
    let inv_ln2 = c(ctx, LOG2_E);
    let scaled = ctx.spv.op_fmul(t_f64, xc, inv_ln2);
    let k = ext1(ctx, glsl_op::ROUND_EVEN, scaled);
    let neg_k = ctx.spv.op_fnegate(t_f64, k);
    let ln2_hi = c(ctx, LN2_HI);
    let ln2_lo = c(ctx, LN2_LO);
    let r = fma(ctx, neg_k, ln2_hi, xc);
    let r = fma(ctx, neg_k, ln2_lo, r);

    let mut inv_fact = [1.0_f64; 14];
    for n in 1..14 {
        inv_fact[n] = inv_fact[n - 1] / n as f64;
    }
    let mut p = c(ctx, inv_fact[13]);
    for coeff in inv_fact[..13].iter().rev() {
        let coeff = c(ctx, *coeff);
        p = fma(ctx, p, r, coeff);
    }

    let ki = ctx.spv.op_convert_f_to_s(t_i32, k);
    let one = ctx.spv.constant_u32(t_i32, 1);
    let half = ctx.spv.op_shift_right_arithmetic(t_i32, ki, one);
    let rest = ctx.spv.op_isub(t_i32, ki, half);
    let scaled = ctx.spv.op_ext_inst(t_f64, glsl, GLSL_LDEXP, &[p, half]);
    let res = ctx
        .spv
        .op_ext_inst(t_f64, glsl, GLSL_LDEXP, &[scaled, rest]);

    let over = c(ctx, 709.782_712_893_384);
    let under = c(ctx, -745.133_219_101_941_1);
    let inf = c(ctx, f64::INFINITY);
    let zero = c(ctx, 0.0);
    let is_over = ctx.spv.op_ford_gt(t_bool, x, over);
    let is_under = ctx.spv.op_ford_lt(t_bool, x, under);
    let is_nan = ctx.spv.op_is_nan(t_bool, x);
    let res = ctx.spv.op_select(t_f64, is_under, zero, res);
    let res = ctx.spv.op_select(t_f64, is_over, inf, res);
    ctx.spv.op_select(t_f64, is_nan, x, res)
}

pub(super) fn log(ctx: &mut LowerCtx<'_>, x: Id) -> Id {
    let (t_f64, t_i32, t_bool, glsl) = (ctx.t_f64, ctx.t_i32, ctx.t_bool, ctx.glsl_ext);
    let frexp_ty = ctx.spv.type_struct(&[t_f64, t_i32]);
    let parts = ctx.spv.op_ext_inst(frexp_ty, glsl, GLSL_FREXP_STRUCT, &[x]);
    let m = ctx.spv.op_composite_extract(t_f64, parts, &[0]);
    let e = ctx.spv.op_composite_extract(t_i32, parts, &[1]);

    let sqrt_half = c(ctx, FRAC_1_SQRT_2);
    let small = ctx.spv.op_ford_lt(t_bool, m, sqrt_half);
    let two = c(ctx, 2.0);
    let doubled = ctx.spv.op_fmul(t_f64, m, two);
    let m = ctx.spv.op_select(t_f64, small, doubled, m);
    let one_i = ctx.spv.constant_u32(t_i32, 1);
    let e_dec = ctx.spv.op_isub(t_i32, e, one_i);
    let e = ctx.spv.op_select(t_i32, small, e_dec, e);
    let ef = ctx.spv.op_convert_s_to_f(t_f64, e);

    let one = c(ctx, 1.0);
    let num = ctx.spv.op_fsub(t_f64, m, one);
    let den = ctx.spv.op_fadd(t_f64, m, one);
    let s = ctx.spv.op_fdiv(t_f64, num, den);
    let z = ctx.spv.op_fmul(t_f64, s, s);
    let mut p = c(ctx, 1.0 / 21.0);
    for k in (0..10).rev() {
        let coeff = c(ctx, 1.0 / (2.0 * k as f64 + 1.0));
        p = fma(ctx, p, z, coeff);
    }
    let two_s = ctx.spv.op_fmul(t_f64, s, two);
    let series = ctx.spv.op_fmul(t_f64, two_s, p);
    let ln2_hi = c(ctx, LN2_HI);
    let ln2_lo = c(ctx, LN2_LO);
    let tail = fma(ctx, ef, ln2_lo, series);
    let res = fma(ctx, ef, ln2_hi, tail);

    let zero = c(ctx, 0.0);
    let neg_inf = c(ctx, f64::NEG_INFINITY);
    let inf = c(ctx, f64::INFINITY);
    let nan_v = nan(ctx);
    let is_zero = ctx.spv.op_ford_eq(t_bool, x, zero);
    let is_neg = ctx.spv.op_ford_lt(t_bool, x, zero);
    let is_inf = ctx.spv.op_ford_eq(t_bool, x, inf);
    let is_nan = ctx.spv.op_is_nan(t_bool, x);
    let res = ctx.spv.op_select(t_f64, is_inf, inf, res);
    let res = ctx.spv.op_select(t_f64, is_zero, neg_inf, res);
    let res = ctx.spv.op_select(t_f64, is_neg, nan_v, res);
    ctx.spv.op_select(t_f64, is_nan, x, res)
}

pub(super) fn tanh(ctx: &mut LowerCtx<'_>, x: Id) -> Id {
    let (t_f64, t_bool) = (ctx.t_f64, ctx.t_bool);
    let ax = ext1(ctx, glsl_op::F_ABS, x);
    let two = c(ctx, 2.0);
    let y = ctx.spv.op_fmul(t_f64, ax, two);
    let one = c(ctx, 1.0);

    let neg_y = ctx.spv.op_fnegate(t_f64, y);
    let t = exp(ctx, neg_y);
    let num = ctx.spv.op_fsub(t_f64, one, t);
    let den = ctx.spv.op_fadd(t_f64, one, t);
    let large = ctx.spv.op_fdiv(t_f64, num, den);

    let mut inv_fact = [1.0_f64; 17];
    for n in 1..17 {
        inv_fact[n] = inv_fact[n - 1] / n as f64;
    }
    let mut p = c(ctx, inv_fact[16]);
    for coeff in inv_fact[1..16].iter().rev() {
        let coeff = c(ctx, *coeff);
        p = fma(ctx, p, y, coeff);
    }
    let em1 = ctx.spv.op_fmul(t_f64, p, y);
    let em1_plus_two = ctx.spv.op_fadd(t_f64, em1, two);
    let small = ctx.spv.op_fdiv(t_f64, em1, em1_plus_two);

    let half = c(ctx, 0.5);
    let use_small = ctx.spv.op_ford_lt(t_bool, y, half);
    let mag = ctx.spv.op_select(t_f64, use_small, small, large);
    let limit = c(ctx, 22.0);
    let saturated = ctx.spv.op_ford_gt(t_bool, ax, limit);
    let mag = ctx.spv.op_select(t_f64, saturated, one, mag);
    let sign = ext1(ctx, glsl_op::F_SIGN, x);
    let res = ctx.spv.op_fmul(t_f64, mag, sign);
    let is_nan = ctx.spv.op_is_nan(t_bool, x);
    ctx.spv.op_select(t_f64, is_nan, x, res)
}

pub(super) fn pow(ctx: &mut LowerCtx<'_>, a: Val, b: Val) -> Id {
    let (t_f64, t_bool) = (ctx.t_f64, ctx.t_bool);
    let (a, b) = (a.id, b.id);
    let zero = c(ctx, 0.0);
    let one = c(ctx, 1.0);
    let two = c(ctx, 2.0);
    let inf = c(ctx, f64::INFINITY);
    let nan_v = nan(ctx);

    let abs_a = ext1(ctx, glsl_op::F_ABS, a);
    let ln = log(ctx, abs_a);
    let scaled = ctx.spv.op_fmul(t_f64, b, ln);
    let mag = exp(ctx, scaled);

    let floor_b = ext1(ctx, GLSL_FLOOR, b);
    let b_int = ctx.spv.op_ford_eq(t_bool, floor_b, b);
    let half_b = ctx.spv.op_fdiv(t_f64, b, two);
    let floor_half = ext1(ctx, GLSL_FLOOR, half_b);
    let b_even = ctx.spv.op_ford_eq(t_bool, floor_half, half_b);
    let b_odd = {
        let not_even = ctx.spv.op_logical_not(t_bool, b_even);
        ctx.spv.op_logical_and(t_bool, b_int, not_even)
    };
    let neg_mag = ctx.spv.op_fnegate(t_f64, mag);
    let a_neg = ctx.spv.op_ford_lt(t_bool, a, zero);
    let signed = ctx.spv.op_select(t_f64, b_odd, neg_mag, mag);
    let neg_result = ctx.spv.op_select(t_f64, b_int, signed, nan_v);
    let res = ctx.spv.op_select(t_f64, a_neg, neg_result, mag);

    let a_zero = ctx.spv.op_ford_eq(t_bool, a, zero);
    let b_pos = ctx.spv.op_ford_gt(t_bool, b, zero);
    let b_zero = ctx.spv.op_ford_eq(t_bool, b, zero);
    let zero_result = ctx.spv.op_select(t_f64, b_pos, zero, inf);
    let res = ctx.spv.op_select(t_f64, a_zero, zero_result, res);
    let a_one = ctx.spv.op_ford_eq(t_bool, a, one);
    let either_one = ctx.spv.op_logical_or(t_bool, a_one, b_zero);
    ctx.spv.op_select(t_f64, either_one, one, res)
}
