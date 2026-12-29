use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use crate::ir::node::IrStmt;
use crate::ir::typeck::{ComputeTypeCtx, GraphicsTypeCtx};
use crate::ir::types::TypeId;
use crate::ir::{GfxSlot, Mutability};

use super::structs::{StructKind, StructSymbol};

/// An `out` param. The call-site argument must be a plain, pre-declared local that receives
/// the writes.
#[derive(Clone)]
pub(super) struct FnParamDef {
    pub(super) name: String,
    pub(super) is_out: bool,
    pub(super) ty: TypeId,
}

/// Locals declared by the function itself (`let` and loop variables), not its params.
///
/// Renamed fresh per call.
pub(super) struct FunctionDef {
    pub(super) params: Vec<FnParamDef>,
    pub(super) locals: Vec<(String, TypeId)>,
    pub(super) body: Vec<IrStmt>,
}

pub(super) struct Ctx {
    pub(super) buffers: HashMap<String, BufferSymbol>,
    pub(super) scalars: HashMap<String, TypeId>,
    /// Scalars that are params of their own, read as `name` and not `p.name`.
    pub(super) bare: HashSet<String>,
    pub(super) push_param: Option<String>,
    pub(super) id_param: Option<String>,
    pub(super) locals: HashMap<String, TypeId>,
    pub(super) locals_order: Vec<(String, TypeId)>,
    /// Names a `let` shadowed, to the fresh local each now means; a block puts them back.
    pub(super) renames: HashMap<String, String>,
    pub(super) shadows: u32,
    pub(super) shared: HashMap<String, PendingShared>,
    pub(super) shared_order: Vec<String>,
    pub(super) textures: HashMap<String, bool>,
    pub(super) structs: HashMap<String, StructSymbol>,
}

impl Ctx {
    /// The local `name` means here, past any `let` that shadowed it.
    pub(super) fn resolve(&self, name: String) -> String {
        self.renames.get(&name).cloned().unwrap_or(name)
    }

    /// The local a new `name` gets, and stands for from here on: a fresh one when the name is
    /// taken, so a shadowing `let` never shares another's storage or type.
    pub(super) fn fresh(&mut self, name: String) -> String {
        if self.locals.contains_key(&name)
            || self.bare.contains(&name)
            || self.structs.contains_key(&name)
        {
            self.shadows += 1;
            let fresh = format!("__shadow{}_{name}", self.shadows);
            self.renames.insert(name, fresh.clone());
            fresh
        } else {
            self.renames.remove(&name);
            name
        }
    }

    /// Binds `name` to a local of `ty`.
    pub(super) fn declare(&mut self, name: String, ty: TypeId) -> String {
        let local = self.fresh(name);
        self.locals.insert(local.clone(), ty);
        self.locals_order.push((local.clone(), ty));
        local
    }

    pub(super) fn type_ctx(&self) -> ComputeTypeCtx {
        let structs = |shared: bool| {
            self.structs.iter().filter_map(move |(name, s)| {
                let found = match s.kind {
                    StructKind::Buffer { .. } => !shared,
                    StructKind::Shared => shared,
                    StructKind::Local | StructKind::Param => false,
                };
                found.then(|| (name.clone(), s.word()))
            })
        };
        ComputeTypeCtx {
            locals: self.locals.clone(),
            scalars: self.scalars.clone(),
            buffers: self
                .buffers
                .iter()
                .map(|(k, v)| (k.clone(), v.elem))
                .chain(structs(false))
                .collect(),
            shared: self
                .shared
                .iter()
                .map(|(k, v)| (k.clone(), v.elem))
                .chain(structs(true))
                .collect(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct BufferSymbol {
    pub(super) writable: bool,
    pub(super) elem: TypeId,
}

pub(super) struct PendingShared {
    pub(super) elem: TypeId,
    pub(super) len: u32,
    pub(super) view_of: Option<String>,
}

pub(super) struct PendingParam {
    pub(super) name: String,
    pub(super) kind: PendingParamKind,
}

pub(super) enum PendingParamKind {
    Buffer {
        elem: TypeId,
        mutability: Mutability,
    },
    Scalar(TypeId),
    Texture,
    Image,
}

pub(super) struct PendingGfxInput {
    pub(super) name: String,
    pub(super) slot: GfxSlot,
    pub(super) ty: TypeId,
}

pub(super) struct PendingGfxScalar {
    pub(super) name: String,
    pub(super) ty: TypeId,
}

pub(super) struct GfxCtx {
    pub(super) is_fragment: bool,
    pub(super) inputs: HashMap<String, TypeId>,
    pub(super) scalars: HashMap<String, TypeId>,
    pub(super) push_param: Option<String>,
    /// Each buffer's writability and element type.
    pub(super) buffers: HashMap<String, (bool, TypeId)>,
    pub(super) textures: Option<String>,
    pub(super) texture_arrays: Option<String>,
    pub(super) locals: HashMap<String, TypeId>,
    pub(super) locals_order: Vec<(String, TypeId)>,
    /// Names a `let` shadowed, to the fresh local each now means; a block puts them back.
    pub(super) renames: HashMap<String, String>,
    pub(super) shadows: u32,
    /// Array-literal locals, readable only as `name[i]`.
    pub(super) arrays: HashSet<String>,
    /// Set when the body calls `.sample_compare`, so the table gets a depth image type.
    pub(super) compares: Cell<bool>,
}

impl GfxCtx {
    /// The local `name` means here, past any `let` that shadowed it.
    pub(super) fn resolve(&self, name: String) -> String {
        self.renames.get(&name).cloned().unwrap_or(name)
    }

    /// Binds `name` to a local of `ty`: a fresh one when the name is taken, so a shadowing
    /// `let` never shares another's storage or type.
    pub(super) fn declare(&mut self, name: String, ty: TypeId) -> String {
        let local = if self.locals.contains_key(&name) {
            self.shadows += 1;
            let fresh = format!("__shadow{}_{name}", self.shadows);
            self.renames.insert(name, fresh.clone());
            fresh
        } else {
            self.renames.remove(&name);
            name
        };
        self.locals.insert(local.clone(), ty);
        self.locals_order.push((local.clone(), ty));
        local
    }

    pub(super) fn type_ctx(&self) -> GraphicsTypeCtx {
        GraphicsTypeCtx {
            inputs: self.inputs.clone(),
            scalars: self.scalars.clone(),
            locals: self.locals.clone(),
            buffers: self
                .buffers
                .iter()
                .map(|(n, (_, e))| (n.clone(), *e))
                .collect(),
        }
    }
}
