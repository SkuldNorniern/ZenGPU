//! CUDA lowering of `frag<…>`.
//!
//! f16/bf16 a and b and f32 acc live in registers in the `mma.sync` m16n8k16 layout, a 16x16 tile as
//! two n halves: loads are `ldmatrix` from shared, element builtins are plain register math.
//! f32 a and b keep their own fixed layout and multiply as exact f32. i8 a/b and i32 acc stay on
//! `nvcuda::wmma`, whose element mapping is opaque: `frag_row`/`frag_col` load a tile of indices
//! and `frag_set` goes through a per-warp tile.

use std::fmt::Write;

use super::{Ctx, emit_expr};
use crate::frontend::diagnostic::{Diagnostic, DiagnosticCode};
use crate::ir::arena::TypeArena;
use crate::ir::node::{BuiltinFn, FragSrc, IrExpr};
use crate::ir::typeck::frag_parts;
use crate::ir::types::{FloatFormat, FragUse, IntWidth, Type, TypeId};

pub(super) const FRAG_PRELUDE: &str = r#"#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
// f16/bf16 a, b and f32 acc in the mma.sync m16n8k16 register layout, two n halves per tile.
// g = lane / 4, t = lane % 4. Element i is at
//   a, acc: row g + 8 * (i / 2 % 2), col 2t + i % 2 + 8 * (i / 4)
//   b:      k 2t + i % 2 + 8 * (i / 2 % 2), n g + 8 * (i / 4)
template <typename T, bool kB> struct __align__(16) zsl_mma_frag { T x[8]; static const int num_elements = 8; };
typedef zsl_mma_frag<float, false> zsl_acc;
template <bool kB> __device__ __forceinline__ unsigned int zsl_mma_row(unsigned int lane, unsigned int i) {
    return kB ? 2u * (lane & 3u) + (i & 1u) + 8u * ((i >> 1) & 1u) : (lane >> 2) + 8u * ((i >> 1) & 1u);
}
template <bool kB> __device__ __forceinline__ unsigned int zsl_mma_col(unsigned int lane, unsigned int i) {
    return kB ? (lane >> 2) + 8u * (i >> 2) : 2u * (lane & 3u) + (i & 1u) + 8u * (i >> 2);
}
template <typename T, bool kB, typename V>
__device__ __forceinline__ void zsl_frag_put(zsl_mma_frag<T, kB>& f, unsigned int i, V v) { f.x[i] = (T)(float)v; }
__device__ __forceinline__ float zsl_elem_f32(float v) { return v; }
__device__ __forceinline__ float zsl_elem_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float zsl_elem_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
// bf16 buffers and shared arrays hold the bits as `unsigned short`.
__device__ __forceinline__ float zsl_elem_f32(unsigned short v) { return __uint_as_float((unsigned int)v << 16); }
// Any float source, element by element, converting. `kT`: b from an N x K tile, (k, n) at n * ld + k.
template <bool kT, typename T, bool kB, typename S>
__device__ __forceinline__ void zsl_mma_ldcvt(zsl_mma_frag<T, kB>& f, const S* p, unsigned int ld, unsigned int lane) {
    for (unsigned int i = 0; i < 8u; ++i) {
        const unsigned int r = zsl_mma_row<kB>(lane, i), c = zsl_mma_col<kB>(lane, i);
        f.x[i] = (T)zsl_elem_f32(p[kT ? c * ld + r : r * ld + c]);
    }
}
// From device memory. Pairs adjacent in memory (a along its row, transposed b along k) load as one
// word, so `p` and `ld` must be even. b and transposed a go element by element.
template <bool kT, typename T, bool kB>
__device__ __forceinline__ void zsl_mma_ldg(zsl_mma_frag<T, kB>& f, const T* p, unsigned int ld, unsigned int lane) {
    if (kB != kT) {
        zsl_mma_ldcvt<kT>(f, p, ld, lane);
        return;
    }
    const unsigned int g = lane >> 2, t = lane & 3u;
    unsigned int* u = reinterpret_cast<unsigned int*>(f.x);
    for (unsigned int k = 0; k < 4u; ++k) {
        const unsigned int major = g + 8u * (kB ? k >> 1 : k & 1u);
        const unsigned int minor = 2u * t + 8u * (kB ? k & 1u : k >> 1);
        u[k] = *reinterpret_cast<const unsigned int*>(p + major * ld + minor);
    }
}
// From shared: one ldmatrix.x4 (sm_75+). Row starts must be 16-byte aligned: `p` and `ld` multiples
// of 8 elements.
template <bool kT, typename T, bool kB>
__device__ __forceinline__ void zsl_mma_ldsm(zsl_mma_frag<T, kB>& f, const T* p, unsigned int ld, unsigned int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    zsl_mma_ldcvt<kT>(f, p, ld, lane);
#else
    // Transposed tiles (a from K x M, b from N x K) give the 8x8 blocks in the other order.
    const unsigned int r = kT ? (lane & 7u) + 8u * (lane >> 4) : (lane & 15u);
    const unsigned int c = kT ? 8u * ((lane >> 3) & 1u) : 8u * (lane >> 4);
    const unsigned int addr = (unsigned int)__cvta_generic_to_shared(p + r * ld + c);
    unsigned int* u = reinterpret_cast<unsigned int*>(f.x);
    // Pairs run across stored rows for b and for transposed a.
    if (kB != kT)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]) : "r"(addr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]) : "r"(addr));
#endif
}
// acc pairs are adjacent along the row: 8-byte accesses, so `p` and `ld` must be even.
__device__ __forceinline__ void zsl_acc_load(zsl_acc& f, const float* p, unsigned int ld, unsigned int lane) {
    const unsigned int g = lane >> 2, t = lane & 3u;
    for (unsigned int k = 0; k < 4u; ++k) {
        const float2 v = *reinterpret_cast<const float2*>(p + (g + 8u * (k & 1u)) * ld + 2u * t + 8u * (k >> 1));
        f.x[2u * k] = v.x;
        f.x[2u * k + 1u] = v.y;
    }
}
__device__ __forceinline__ void zsl_acc_store(float* p, const zsl_acc& f, unsigned int ld, unsigned int lane) {
    const unsigned int g = lane >> 2, t = lane & 3u;
    for (unsigned int k = 0; k < 4u; ++k) {
        *reinterpret_cast<float2*>(p + (g + 8u * (k & 1u)) * ld + 2u * t + 8u * (k >> 1)) = make_float2(f.x[2u * k], f.x[2u * k + 1u]);
    }
}
// Before sm_75: each lane sums its own elements, reading a and b from their lanes.
template <typename T>
__device__ __forceinline__ void zsl_mma_shfl(zsl_acc& d, const zsl_mma_frag<T, false>& a, const zsl_mma_frag<T, true>& b, const zsl_acc& c, unsigned int lane) {
    zsl_acc out;
    for (unsigned int i = 0; i < 8u; ++i) {
        const unsigned int r = zsl_mma_row<false>(lane, i), n = zsl_mma_col<false>(lane, i);
        float s = c.x[i];
        for (unsigned int k = 0; k < 16u; ++k) {
            const float av = __shfl_sync(0xffffffffu, (float)a.x[(k & 1u) + 2u * (r >> 3) + 4u * (k >> 3)], 4u * (r & 7u) + ((k & 7u) >> 1));
            const float bv = __shfl_sync(0xffffffffu, (float)b.x[(k & 1u) + 2u * ((k >> 3) & 1u) + 4u * (n >> 3)], 4u * (n & 7u) + ((k & 7u) >> 1));
            s = fmaf(av, bv, s);
        }
        out.x[i] = s;
    }
    d = out;
}
#define ZSL_MMA_16816(ty)                                                                                   \
    for (int j = 0; j < 2; ++j)                                                                             \
        asm("mma.sync.aligned.m16n8k16.row.col.f32." ty "." ty ".f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "  \
            "{%8, %9}, {%10, %11, %12, %13};\n"                                                             \
            : "=f"(d.x[4 * j]), "=f"(d.x[4 * j + 1]), "=f"(d.x[4 * j + 2]), "=f"(d.x[4 * j + 3])            \
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[2 * j]), "r"(B[2 * j + 1]),                 \
              "f"(c.x[4 * j]), "f"(c.x[4 * j + 1]), "f"(c.x[4 * j + 2]), "f"(c.x[4 * j + 3]))
__device__ __forceinline__ void zsl_mma(zsl_acc& d, const zsl_mma_frag<__half, false>& a, const zsl_mma_frag<__half, true>& b, const zsl_acc& c, unsigned int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    zsl_mma_shfl(d, a, b, c, lane);
#else
    const unsigned int* A = reinterpret_cast<const unsigned int*>(a.x);
    const unsigned int* B = reinterpret_cast<const unsigned int*>(b.x);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // sm_75 has k = 8: the first k half, then the second.
    zsl_acc e;
    for (int j = 0; j < 2; ++j)
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
            : "=f"(e.x[4 * j]), "=f"(e.x[4 * j + 1]), "=f"(e.x[4 * j + 2]), "=f"(e.x[4 * j + 3])
            : "r"(A[0]), "r"(A[1]), "r"(B[2 * j]), "f"(c.x[4 * j]), "f"(c.x[4 * j + 1]), "f"(c.x[4 * j + 2]), "f"(c.x[4 * j + 3]));
    for (int j = 0; j < 2; ++j)
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
            : "=f"(d.x[4 * j]), "=f"(d.x[4 * j + 1]), "=f"(d.x[4 * j + 2]), "=f"(d.x[4 * j + 3])
            : "r"(A[2]), "r"(A[3]), "r"(B[2 * j + 1]), "f"(e.x[4 * j]), "f"(e.x[4 * j + 1]), "f"(e.x[4 * j + 2]), "f"(e.x[4 * j + 3]));
#else
    ZSL_MMA_16816("f16");
#endif
#endif
}
__device__ __forceinline__ void zsl_mma(zsl_acc& d, const zsl_mma_frag<__nv_bfloat16, false>& a, const zsl_mma_frag<__nv_bfloat16, true>& b, const zsl_acc& c, unsigned int) {
    const unsigned int* A = reinterpret_cast<const unsigned int*>(a.x);
    const unsigned int* B = reinterpret_cast<const unsigned int*>(b.x);
    ZSL_MMA_16816("bf16");
}
// f32 a and b: no exact f32 tensor product (tf32 is not f32), so they hold 8 floats per lane in the
// fixed layout below. Lane l holds A[l%16][8*(l/16)+i] (kA), B at [8*(l/16)+i][l%16].
template <bool kA> struct zsl_f32_ab { float x[8]; static const int num_elements = 8; };
typedef zsl_f32_ab<true> zsl_f32_a;
typedef zsl_f32_ab<false> zsl_f32_b;
template <bool kA> __device__ __forceinline__ unsigned int zsl_f32_row(unsigned int lane, unsigned int i) {
    return kA ? (lane & 15u) : (8u * (lane >> 4) + i);
}
template <bool kA> __device__ __forceinline__ unsigned int zsl_f32_col(unsigned int lane, unsigned int i) {
    return kA ? (8u * (lane >> 4) + i) : (lane & 15u);
}
// `off`, `ld` in elements. `T`: B from N x K row-major, element (k, n) at n * ld + k.
template <bool kA, bool T>
__device__ __forceinline__ zsl_f32_ab<kA> zsl_load_f32_ab(const float* p, unsigned int off, unsigned int ld, unsigned int lane) {
    zsl_f32_ab<kA> v;
    for (unsigned int i = 0; i < 8u; ++i) {
        unsigned int r = zsl_f32_row<kA>(lane, i);
        unsigned int c = zsl_f32_col<kA>(lane, i);
        if (T) { unsigned int t = r; r = c; c = t; }
        v.x[i] = p[off + r * ld + c];
    }
    return v;
}
// Each lane takes its acc elements as f32 FMA chains over k, reading a and b from their lanes, so
// the result is exact f32.
__device__ __forceinline__ void zsl_mma(zsl_acc& d, const zsl_f32_a& a, const zsl_f32_b& b, const zsl_acc& c, unsigned int lane) {
    zsl_acc out;
    for (unsigned int i = 0; i < 8u; ++i) {
        const unsigned int r = zsl_mma_row<false>(lane, i), n = zsl_mma_col<false>(lane, i);
        float s = c.x[i];
        for (unsigned int k = 0; k < 16u; ++k) {
            const float av = __shfl_sync(0xffffffffu, a.x[k & 7u], r + 16u * (k >> 3));
            const float bv = __shfl_sync(0xffffffffu, b.x[k & 7u], n + 16u * (k >> 3));
            s = fmaf(av, bv, s);
        }
        out.x[i] = s;
    }
    d = out;
}
template <typename F> struct zsl_frag_col_major { static const bool value = false; };
template <typename U, int M, int N, int K, typename T>
struct zsl_frag_col_major<nvcuda::wmma::fragment<U, M, N, K, T, nvcuda::wmma::col_major> > {
    static const bool value = true;
};
template <typename U, int M, int N, int K, typename T, typename L>
__device__ __forceinline__ void zsl_frag_fill(nvcuda::wmma::fragment<U, M, N, K, T, L>& f, const T* p) {
    nvcuda::wmma::load_matrix_sync(f, p, 16);
}
template <int M, int N, int K, typename T>
__device__ __forceinline__ void zsl_frag_fill(nvcuda::wmma::fragment<nvcuda::wmma::accumulator, M, N, K, T, void>& f, const T* p) {
    nvcuda::wmma::load_matrix_sync(f, p, 16, nvcuda::wmma::mem_row_major);
}
// wmma: `d` gets each element's row (or column): it is loaded from a tile of indices. `mem` is the
// warp's first 1 KiB of scratch.
template <typename U, int M, int N, int K, typename T, typename L>
__device__ __forceinline__ void zsl_frag_index(nvcuda::wmma::fragment<U, M, N, K, T, L>& d, bool row, unsigned char* mem, unsigned int lane) {
    T* tile = reinterpret_cast<T*>(mem);
    const bool col_major = zsl_frag_col_major<nvcuda::wmma::fragment<U, M, N, K, T, L> >::value;
    __syncwarp();
    for (unsigned int e = lane; e < 256u; e += 32u) {
        unsigned int r = col_major ? (e & 15u) : (e >> 4);
        unsigned int c = col_major ? (e >> 4) : (e & 15u);
        tile[e] = (T)(float)(row ? r : c);
    }
    __syncwarp();
    zsl_frag_fill(d, tile);
    __syncwarp();
}
template <typename U, int M, int N, int K, typename T, typename L>
__device__ __forceinline__ unsigned int zsl_frag_pos(const nvcuda::wmma::fragment<U, M, N, K, T, L>&, unsigned int i, bool row, unsigned char* mem, unsigned int lane) {
    nvcuda::wmma::fragment<U, M, N, K, T, L> d;
    zsl_frag_index(d, row, mem, lane);
    return (unsigned int)(float)d.x[i];
}
// wmma: every lane writes its elements to the warp's tile, the caller's element changes, and every
// lane reloads, so duplicated elements stay equal. `mem` is the warp's 2 KiB of scratch.
template <typename U, int M, int N, int K, typename T, typename L, typename V>
__device__ __forceinline__ void zsl_frag_set(nvcuda::wmma::fragment<U, M, N, K, T, L>& f, unsigned int i, V v, unsigned char* mem, unsigned int lane) {
    nvcuda::wmma::fragment<U, M, N, K, T, L> dr, dc;
    zsl_frag_index(dr, true, mem, lane);
    zsl_frag_index(dc, false, mem, lane);
    T* tile = reinterpret_cast<T*>(mem + 1024);
    for (int k = 0; k < f.num_elements; ++k) {
        tile[(unsigned int)(float)dr.x[k] * 16u + (unsigned int)(float)dc.x[k]] = f.x[k];
    }
    __syncwarp();
    tile[(unsigned int)(float)dr.x[i] * 16u + (unsigned int)(float)dc.x[i]] = (T)v;
    __syncwarp();
    for (int k = 0; k < f.num_elements; ++k) {
        f.x[k] = tile[(unsigned int)(float)dr.x[k] * 16u + (unsigned int)(float)dc.x[k]];
    }
    __syncwarp();
}
"#;

const LAYOUT_ROW: &str = "nvcuda::wmma::mem_row_major";

/// The C++ type of a fragment local, or `None` for other types.
pub(super) fn cuda_frag_type(types: &TypeArena, ty: TypeId) -> Option<&'static str> {
    let (elem, usage) = frag_parts(types, ty)?;
    Some(match (types.get(elem), usage) {
        (Type::Float { format }, FragUse::A | FragUse::B) => match (format, usage) {
            (FloatFormat::F16, FragUse::A) => "zsl_mma_frag<__half, false>",
            (FloatFormat::F16, _) => "zsl_mma_frag<__half, true>",
            (FloatFormat::Bf16, FragUse::A) => "zsl_mma_frag<__nv_bfloat16, false>",
            (FloatFormat::Bf16, _) => "zsl_mma_frag<__nv_bfloat16, true>",
            (FloatFormat::F32, FragUse::A) => "zsl_f32_a",
            (FloatFormat::F32, _) => "zsl_f32_b",
            _ => return None,
        },
        (
            Type::Int {
                width: IntWidth::W8,
                ..
            },
            FragUse::A,
        ) => {
            "nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, signed char, nvcuda::wmma::row_major>"
        }
        (
            Type::Int {
                width: IntWidth::W8,
                ..
            },
            FragUse::B,
        ) => {
            "nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, signed char, nvcuda::wmma::row_major>"
        }
        (
            Type::Float {
                format: FloatFormat::F32,
            },
            FragUse::Acc,
        ) => "zsl_acc",
        (
            Type::Int {
                width: IntWidth::W32,
                ..
            },
            FragUse::Acc,
        ) => "nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int>",
        _ => return None,
    })
}

/// How a fragment local is held.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// f16/bf16 a or b, f32 acc: the `mma.sync` register layout.
    Mma(FragUse),
    /// f32 a or b: the fixed exact-f32 layout.
    F32(FragUse),
    /// i8 a or b, i32 acc: `nvcuda::wmma`.
    Wmma(FragUse),
}

fn kind(ctx: &Ctx<'_>, local: &str) -> Option<Kind> {
    let types = ctx.types.borrow();
    let ty = *ctx.type_ctx.locals.get(local)?;
    let (elem, usage) = frag_parts(&types, ty)?;
    Some(match types.get(elem) {
        Type::Float {
            format: FloatFormat::F32,
        } if usage != FragUse::Acc => Kind::F32(usage),
        Type::Float { .. } => Kind::Mma(usage),
        _ => Kind::Wmma(usage),
    })
}

fn unsupported(msg: impl Into<String>) -> Diagnostic {
    Diagnostic::new(
        DiagnosticCode::Unsupported,
        format!("CUDA backend: {}", msg.into()),
    )
}

/// Fragment ops used as values are errors: fragments come only from `let` or assignment.
pub(super) fn expr_error(func: &str) -> Diagnostic {
    unsupported(format!(
        "{func} is a statement on CUDA: bind it with `let` or assign it to a frag local"
    ))
}

pub(super) fn is_frag_statement(e: &IrExpr) -> bool {
    matches!(
        e,
        IrExpr::FragLoad { .. }
            | IrExpr::Builtin {
                func: BuiltinFn::FragZeroAcc | BuiltinFn::Mma | BuiltinFn::FragSet,
                ..
            }
    )
}

/// This thread's lane, and with `scratch` the wmma element builtins' 2 KiB per warp.
pub(super) fn element_prologue(local_size: [u32; 3], block_size: u32, scratch: bool) -> String {
    let [lx, ly, _] = local_size;
    let mut s = format!(
        "    const unsigned int zsl_frag_lin = threadIdx.x + {lx}u * (threadIdx.y + {ly}u * threadIdx.z);\n\
         \x20   const unsigned int zsl_frag_lane = zsl_frag_lin & 31u;\n"
    );
    if scratch {
        let warps = block_size.div_ceil(32);
        let _ = write!(
            s,
            "    __shared__ __align__(16) unsigned char zsl_frag_mem[{warps}][2048];\n\
             \x20   unsigned char* zsl_frag_scratch = zsl_frag_mem[zsl_frag_lin >> 5];\n"
        );
    }
    s
}

/// Each wmma accumulator type's element positions, `row << 16 | col`, found once with every lane
/// converged.
pub(super) fn acc_position_prologue(types: &[&'static str]) -> String {
    let mut s = String::new();
    for (slot, ty) in types.iter().enumerate() {
        let _ = write!(
            s,
            "    unsigned int zsl_acc_pos{slot}[8];\n\
             \x20   {{\n\
             \x20       {ty} r, c;\n\
             \x20       zsl_frag_index(r, true, zsl_frag_scratch, zsl_frag_lane);\n\
             \x20       zsl_frag_index(c, false, zsl_frag_scratch, zsl_frag_lane);\n\
             \x20       for (int k = 0; k < 8; ++k) zsl_acc_pos{slot}[k] = ((unsigned int)(float)r.x[k] << 16) | (unsigned int)(float)c.x[k];\n\
             \x20   }}\n"
        );
    }
    s
}

/// `frag_len`, `frag_row`, `frag_col` and `frag_get` as expressions.
pub(super) fn element_expr(
    ctx: &Ctx<'_>,
    func: BuiltinFn,
    args: &[IrExpr],
) -> Result<String, Diagnostic> {
    let IrExpr::Local(f) = &args[0] else {
        return Err(unsupported(format!(
            "{}: the first argument must be a frag local",
            func.name()
        )));
    };
    ctx.frag_lane.set(true);
    if func == BuiltinFn::FragLen {
        return Ok(format!("((unsigned int){f}.num_elements)"));
    }
    let i = emit_expr(ctx, &args[1])?;
    let kind = kind(ctx, f).ok_or_else(|| unsupported(format!("`{f}` is not a frag local")))?;
    let axis = if func == BuiltinFn::FragRow {
        "row"
    } else {
        "col"
    };
    Ok(match (func, kind) {
        (BuiltinFn::FragRow | BuiltinFn::FragCol, Kind::Mma(usage)) => {
            format!(
                "zsl_mma_{axis}<{}>(zsl_frag_lane, {i})",
                usage == FragUse::B
            )
        }
        (BuiltinFn::FragRow | BuiltinFn::FragCol, Kind::F32(usage)) => {
            format!(
                "zsl_f32_{axis}<{}>(zsl_frag_lane, {i})",
                usage == FragUse::A
            )
        }
        (BuiltinFn::FragRow | BuiltinFn::FragCol, Kind::Wmma(FragUse::Acc)) => {
            ctx.frag_scratch.set(true);
            let ty = ctx.locals.get(f.as_str()).copied().unwrap_or_default();
            let mut seen = ctx.acc_positions.borrow_mut();
            let slot = seen.iter().position(|&t| t == ty).unwrap_or_else(|| {
                seen.push(ty);
                seen.len() - 1
            });
            if func == BuiltinFn::FragRow {
                format!("(zsl_acc_pos{slot}[{i}] >> 16)")
            } else {
                format!("(zsl_acc_pos{slot}[{i}] & 65535u)")
            }
        }
        (BuiltinFn::FragRow | BuiltinFn::FragCol, Kind::Wmma(_)) => {
            ctx.frag_scratch.set(true);
            format!(
                "zsl_frag_pos({f}, {i}, {}, zsl_frag_scratch, zsl_frag_lane)",
                func == BuiltinFn::FragRow
            )
        }
        (_, Kind::Wmma(_)) => format!("((int)({f}.x[{i}]))"),
        _ => format!("((float)({f}.x[{i}]))"),
    })
}

/// The element type of a load or store's buffer or shared array.
fn src_elem(ctx: &Ctx<'_>, src: &FragSrc) -> Option<Type> {
    let elem = match src {
        FragSrc::Buffer(n) => ctx.type_ctx.buffers.get(n),
        FragSrc::Shared(n) => ctx.type_ctx.shared.get(n),
    }?;
    Some(ctx.types.borrow().get(*elem).clone())
}

fn src_name(src: &FragSrc) -> &str {
    match src {
        FragSrc::Buffer(n) | FragSrc::Shared(n) => n,
    }
}

/// A load into a `mma.sync` layout fragment.
fn mma_load(
    ctx: &Ctx<'_>,
    name: &str,
    usage: FragUse,
    src: &FragSrc,
    off: &str,
    ld: &str,
    trans: bool,
) -> Result<String, Diagnostic> {
    ctx.frag_lane.set(true);
    let src_n = src_name(src);
    let elem = src_elem(ctx, src);
    let f32 = Type::Float {
        format: FloatFormat::F32,
    };
    if usage == FragUse::Acc {
        if elem.as_ref() != Some(&f32) {
            return Err(unsupported(format!(
                "frag load from `{src_n}`: CUDA loads an f32 acc from f32 buffers or shared arrays"
            )));
        }
        return Ok(format!(
            "zsl_acc_load({name}, (const float*){src_n} + ({off}), {ld}, zsl_frag_lane);"
        ));
    }
    let ty = ctx.locals.get(name).copied().unwrap_or_default();
    let own = match elem {
        Some(Type::Float {
            format: FloatFormat::F16,
        }) if ty.contains("__half") => Some("__half"),
        Some(Type::Float {
            format: FloatFormat::Bf16,
        }) if ty.contains("__nv_bfloat16") => Some("__nv_bfloat16"),
        Some(Type::Float { .. }) => None,
        _ => {
            return Err(unsupported(format!(
                "frag load from `{src_n}`: CUDA loads f16/bf16 a and b from f16, bf16 or f32 buffers or shared arrays"
            )));
        }
    };
    Ok(match (own, src) {
        (Some(t), FragSrc::Shared(_)) => format!(
            "zsl_mma_ldsm<{trans}>({name}, (const {t}*){src_n} + ({off}), {ld}, zsl_frag_lane);"
        ),
        (Some(t), FragSrc::Buffer(_)) => format!(
            "zsl_mma_ldg<{trans}>({name}, (const {t}*){src_n} + ({off}), {ld}, zsl_frag_lane);"
        ),
        (None, _) => {
            format!("zsl_mma_ldcvt<{trans}>({name}, {src_n} + ({off}), {ld}, zsl_frag_lane);")
        }
    })
}

fn wmma_load_args(
    ctx: &Ctx<'_>,
    src: &FragSrc,
    usage: FragUse,
    offset: &str,
    ld: &str,
) -> Result<String, Diagnostic> {
    let name = src_name(src);
    let ptr = match (usage, src, src_elem(ctx, src)) {
        (
            FragUse::A | FragUse::B,
            FragSrc::Shared(_),
            Some(Type::Int {
                width: IntWidth::W8,
                ..
            }),
        ) => {
            format!("(const signed char*){name}")
        }
        (
            FragUse::A | FragUse::B,
            FragSrc::Buffer(_),
            Some(Type::Int {
                width: IntWidth::W32,
                ..
            }),
        ) => {
            format!("(const signed char*){name}")
        }
        (
            FragUse::Acc,
            FragSrc::Buffer(_),
            Some(Type::Int {
                width: IntWidth::W32,
                ..
            }),
        ) => {
            format!("(const int*){name}")
        }
        (FragUse::Acc, FragSrc::Shared(_), _) => name.to_string(),
        _ => {
            return Err(unsupported(format!(
                "frag load from `{name}`: CUDA loads i8 a/b from packed-i8 buffers or i8 shared, and an i32 acc from i32 buffers or shared arrays"
            )));
        }
    };
    let layout = if usage == FragUse::Acc {
        format!(", {LAYOUT_ROW}")
    } else {
        String::new()
    };
    Ok(format!("({ptr} + ({offset})), {ld}{layout}"))
}

fn load_stmt(
    ctx: &Ctx<'_>,
    name: &str,
    src: &FragSrc,
    off: &str,
    ldv: &str,
    trans: bool,
) -> Result<String, Diagnostic> {
    match kind(ctx, name) {
        Some(Kind::Mma(usage)) => mma_load(ctx, name, usage, src, off, ldv, trans),
        Some(Kind::F32(usage)) => {
            ctx.frag_lane.set(true);
            let k_a = usage == FragUse::A;
            Ok(format!(
                "{name} = zsl_load_f32_ab<{k_a}, {trans}>((const float*){}, {off}, {ldv}, zsl_frag_lane);",
                src_name(src)
            ))
        }
        Some(Kind::Wmma(usage)) => {
            let args = wmma_load_args(ctx, src, usage, off, ldv)?;
            Ok(format!("nvcuda::wmma::load_matrix_sync({name}, {args});"))
        }
        None => Err(unsupported("frag load must produce a frag type")),
    }
}

pub(super) fn let_stmt(
    ctx: &Ctx<'_>,
    ty: &str,
    name: &str,
    init: &IrExpr,
) -> Result<String, Diagnostic> {
    let mut out = format!("{ty} {name};");
    match init {
        IrExpr::FragLoad {
            src,
            offset,
            ld,
            trans,
            ..
        } => {
            let off = emit_expr(ctx, offset)?;
            let ldv = emit_expr(ctx, ld)?;
            if *trans && matches!(kind(ctx, name), Some(Kind::Wmma(_))) {
                // A col_major fragment reads the row-major block transposed.
                out = format!("{} {name};", ty.replace("row_major>", "col_major>"));
            }
            let _ = write!(out, " {}", load_stmt(ctx, name, src, &off, &ldv, *trans)?);
        }
        _ => out.push_str(&mma_or_zero(ctx, name, init)?),
    }
    Ok(out)
}

pub(super) fn assign_stmt(ctx: &Ctx<'_>, name: &str, value: &IrExpr) -> Result<String, Diagnostic> {
    match value {
        IrExpr::FragLoad {
            src,
            offset,
            ld,
            trans,
            ..
        } => {
            if *trans && matches!(kind(ctx, name), Some(Kind::Wmma(_))) {
                return Err(unsupported(
                    "an i8 frag_load_b_t must initialize a let local on CUDA (its wmma layout is part of the declaration)",
                ));
            }
            let off = emit_expr(ctx, offset)?;
            let ldv = emit_expr(ctx, ld)?;
            load_stmt(ctx, name, src, &off, &ldv, *trans)
        }
        _ => mma_or_zero(ctx, name, value),
    }
}

fn mma_or_zero(ctx: &Ctx<'_>, name: &str, value: &IrExpr) -> Result<String, Diagnostic> {
    let wmma = matches!(kind(ctx, name), Some(Kind::Wmma(_)));
    let zero = if wmma {
        format!("nvcuda::wmma::fill_fragment({name}, 0);")
    } else {
        format!("{name} = zsl_acc();")
    };
    match value {
        IrExpr::Builtin {
            func: BuiltinFn::FragSet,
            args,
        } => {
            let IrExpr::Local(src) = &args[0] else {
                return Err(unsupported(
                    "frag_set: the first argument must be a frag local",
                ));
            };
            ctx.frag_lane.set(true);
            let copy = if src == name {
                String::new()
            } else {
                format!("{name} = {src}; ")
            };
            let i = emit_expr(ctx, &args[1])?;
            let x = emit_expr(ctx, &args[2])?;
            // Outside wmma each element is held by one lane, so the write is the lane's own.
            Ok(match kind(ctx, name) {
                Some(Kind::Mma(_)) => format!("{copy}zsl_frag_put({name}, {i}, {x});"),
                Some(Kind::F32(_)) => format!("{copy}{name}.x[{i}] = (float)({x});"),
                _ => {
                    ctx.frag_scratch.set(true);
                    format!(
                        "{copy}zsl_frag_set({name}, {i}, {x}, zsl_frag_scratch, zsl_frag_lane);"
                    )
                }
            })
        }
        IrExpr::Builtin {
            func: BuiltinFn::FragZeroAcc,
            ..
        } => Ok(zero),
        IrExpr::Builtin {
            func: BuiltinFn::Mma,
            args,
        } => {
            let a = emit_expr(ctx, &args[0])?;
            let b = emit_expr(ctx, &args[1])?;
            let zero_acc = matches!(
                args[2],
                IrExpr::Builtin {
                    func: BuiltinFn::FragZeroAcc,
                    ..
                }
            );
            let (zero, c) = if zero_acc {
                (format!("{zero} "), name.to_string())
            } else {
                (String::new(), emit_expr(ctx, &args[2])?)
            };
            if wmma {
                return Ok(format!(
                    "{zero}nvcuda::wmma::mma_sync({name}, {a}, {b}, {c});"
                ));
            }
            ctx.frag_lane.set(true);
            Ok(format!(
                "{zero}zsl_mma({name}, {a}, {b}, {c}, zsl_frag_lane);"
            ))
        }
        other => Err(unsupported(format!(
            "frag local `{name}` must be set by frag_load, mma or frag_zero_acc, not {other:?}"
        ))),
    }
}

pub(super) fn store_stmt(
    ctx: &Ctx<'_>,
    src: &FragSrc,
    offset: &IrExpr,
    ld: &IrExpr,
    value: &IrExpr,
) -> Result<String, Diagnostic> {
    let name = src_name(src);
    let off = emit_expr(ctx, offset)?;
    let ldv = emit_expr(ctx, ld)?;
    let val = emit_expr(ctx, value)?;
    let wmma = matches!(value, IrExpr::Local(v) if matches!(kind(ctx, v), Some(Kind::Wmma(_))));
    if !wmma {
        ctx.frag_lane.set(true);
        return Ok(format!(
            "zsl_acc_store((float*){name} + ({off}), {val}, {ldv}, zsl_frag_lane);"
        ));
    }
    Ok(format!(
        "nvcuda::wmma::store_matrix_sync((int*){name} + ({off}), {val}, {ldv}, {LAYOUT_ROW});"
    ))
}
