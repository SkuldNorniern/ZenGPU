//! Unified ZSL type model for compute and graphics. Parsers and backends compare `TypeId`s. Only
//! `TypeArena` builds or inspects `Type`.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeId(pub(crate) u32);

/// Nominal struct type. Not yet: user-defined structs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StructId(pub(crate) u32);

/// Compile-time constant for [`ArrayLen::Specialization`]. Not yet: specialization constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConstId(pub(crate) u32);

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntWidth {
    W8,
    W16,
    W32,
    W64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Signedness {
    Signed,
    Unsigned,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FloatFormat {
    F16,
    Bf16,
    F32,
    F64,
    Fp8E4M3,
    Fp8E5M2,
}

/// ZSL address space. It is explicit only where it changes behavior.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AddressSpace {
    Private,
    Workgroup,
    Device,
    Uniform,
    Push,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatrixMajor {
    Column,
    Row,
}

/// Array length: a fixed constant, specialization-dependent, or unbounded (a trailing storage
/// buffer member).
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ArrayLen {
    Const(u32),
    Specialization(ConstId),
    Runtime,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TextureDim {
    D1,
    D2,
    D3,
    Cube,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TextureClass {
    Sampled,
    Storage { access: Access },
    Depth,
}

/// Which operand of `mma` a fragment is: `a` (MxK), `b` (KxN), or the accumulator `acc` (MxN).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FragUse {
    A,
    B,
    Acc,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SamplerKind {
    Filtering,
    NonFiltering,
    Comparison,
}

/// children are interned [`TypeId`]s, so `Type` stays hashable. built via
/// [`crate::ir::arena::TypeArena`].
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Type {
    Void,
    Bool,
    Int {
        width: IntWidth,
        signedness: Signedness,
    },
    Float {
        format: FloatFormat,
    },
    Vector {
        element: TypeId,
        lanes: u8,
    },
    Matrix {
        element: TypeId,
        rows: u8,
        columns: u8,
        major: MatrixMajor,
    },
    Array {
        element: TypeId,
        length: ArrayLen,
    },
    Struct(StructId),
    Bitset {
        bits: u32,
    },
    Ref {
        space: AddressSpace,
        access: Access,
        pointee: TypeId,
    },
    Buffer {
        space: AddressSpace,
        access: Access,
        element: TypeId,
    },
    Texture {
        dim: TextureDim,
        arrayed: bool,
        multisampled: bool,
        class: TextureClass,
        texel: TypeId,
    },
    Sampler(SamplerKind),
    /// A matrix tile owned by one subgroup, held in registers. Only locals and `let` bindings hold
    /// it; never a buffer element or parameter. f16/bf16 operands accumulate into f32.
    Frag {
        element: TypeId,
        rows: u8,
        cols: u8,
        usage: FragUse,
    },
}
