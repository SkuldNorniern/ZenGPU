//! Index checks: a copy of a kernel that reports the first index past the end of what it reads or
//! writes, and stays inside.
//!
//! The copy takes one more `buffer<u32>` after its own: whether something is reported, which
//! place, the index, the thread's `global_id`, then from word [`LENS`] on the length of each
//! buffer in elements.

use std::collections::HashMap;

use crate::ir::arena::TypeArena;
use crate::ir::node::{AtomicOp, BuiltinFn, IrBinOp, IrExpr, IrStmt};
use crate::ir::typeck::{ComputeTypeCtx, private_array, type_of_compute_expr};
use crate::ir::types::TypeId;
use crate::ir::{Module, Mutability, Param, ParamKind};

/// First length in the report.
pub const LENS: u32 = 8;

const REPORT: &str = "__report";

/// Something a kernel indexes, in the order the report counts them.
pub struct Place {
    pub name: String,
    /// Elements, unless it is a buffer.
    pub len: Option<u32>,
}

/// The kernel with every index checked, and what it indexes: buffers first, as bound.
///
/// Matrix tiles, `copy_async` and `load_u32_at` stay as they are.
pub fn checked(module: &Module) -> (Module, Vec<Place>) {
    let mut out = module.clone();
    let entry = &mut out.entry;
    let types = &mut out.types;
    let mut places = Vec::new();
    let mut known = ComputeTypeCtx {
        locals: entry.locals.iter().cloned().collect(),
        ..ComputeTypeCtx::default()
    };
    for param in &entry.params {
        match param.kind {
            ParamKind::Buffer { elem, .. } => {
                known.buffers.insert(param.name.clone(), elem);
                places.push(Place {
                    name: param.name.clone(),
                    len: None,
                });
            }
            ParamKind::Scalar(ty) => {
                known.scalars.insert(param.name.clone(), ty);
            }
            _ => {}
        }
    }
    let buffers = places.len();
    for shared in &entry.shared {
        known.shared.insert(shared.name.clone(), shared.elem);
        places.push(Place {
            name: shared.name.clone(),
            len: Some(shared.len),
        });
    }
    for (name, ty) in &entry.locals {
        if let Some((_, len)) = private_array(types, *ty) {
            places.push(Place {
                name: name.clone(),
                len: Some(len),
            });
        }
    }
    let mut pass = Checker {
        ids: (0..)
            .zip(&places)
            .map(|(i, p)| (p.name.clone(), i))
            .collect(),
        places: &places,
        u32_id: types.u32_id(),
        types,
        known,
        locals: Vec::new(),
    };
    let mut body = Vec::new();
    for id in 0..buffers as u32 {
        let len = report(LENS + id);
        pass.bind(len_name(id), len, &mut body);
        let last = binary(
            IrBinOp::Sub,
            builtin(BuiltinFn::Max, vec![local(len_name(id)), IrExpr::LitU32(1)]),
            IrExpr::LitU32(1),
        );
        pass.bind(last_name(id), last, &mut body);
    }
    for stmt in &entry.body {
        pass.stmt(stmt, &mut body);
    }
    let u32_id = pass.u32_id;
    entry.locals.append(&mut pass.locals);
    entry.body = body;
    entry.params.push(Param {
        name: REPORT.into(),
        kind: ParamKind::Buffer {
            elem: u32_id,
            mutability: Mutability::ReadWrite,
        },
    });
    (out, places)
}

fn len_name(id: u32) -> String {
    format!("__len{id}")
}

fn last_name(id: u32) -> String {
    format!("__last{id}")
}

fn local(name: String) -> IrExpr {
    IrExpr::Local(name)
}

fn report(word: u32) -> IrExpr {
    IrExpr::BufferLoad {
        buf: REPORT.into(),
        index: Box::new(IrExpr::LitU32(word)),
    }
}

fn binary(op: IrBinOp, lhs: IrExpr, rhs: IrExpr) -> IrExpr {
    IrExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

fn builtin(func: BuiltinFn, args: Vec<IrExpr>) -> IrExpr {
    IrExpr::Builtin { func, args }
}

fn when(cond: IrExpr, then: Vec<IrStmt>) -> IrStmt {
    IrStmt::If {
        cond,
        then,
        else_: None,
    }
}

struct Checker<'a> {
    ids: HashMap<String, u32>,
    places: &'a [Place],
    u32_id: TypeId,
    types: &'a mut TypeArena,
    known: ComputeTypeCtx,
    /// The locals it adds.
    locals: Vec<(String, TypeId)>,
}

impl Checker<'_> {
    fn bind(&mut self, name: String, init: IrExpr, out: &mut Vec<IrStmt>) {
        self.known.locals.insert(name.clone(), self.u32_id);
        self.locals.push((name.clone(), self.u32_id));
        out.push(IrStmt::Let { name, init });
    }

    fn fresh(&self, what: &str) -> String {
        format!("__{what}{}", self.locals.len())
    }

    /// Length and last index of a place.
    fn ends(&self, id: u32) -> (IrExpr, IrExpr) {
        match self.places[id as usize].len {
            Some(len) => (IrExpr::LitU32(len), IrExpr::LitU32(len - 1)),
            None => (local(len_name(id)), local(last_name(id))),
        }
    }

    fn report(&mut self, id: u32, index: &IrExpr) -> Vec<IrStmt> {
        let old = self.fresh("first");
        self.known.locals.insert(old.clone(), self.u32_id);
        self.locals.push((old.clone(), self.u32_id));
        let words = [
            IrExpr::LitU32(id),
            index.clone(),
            IrExpr::GlobalId(0),
            IrExpr::GlobalId(1),
            IrExpr::GlobalId(2),
        ];
        let store = (1..).zip(words).map(|(word, value)| IrStmt::AssignBuffer {
            buf: REPORT.into(),
            index: IrExpr::LitU32(word),
            value,
        });
        vec![
            IrStmt::Atomic {
                op: AtomicOp::Exchange,
                buf: REPORT.into(),
                index: IrExpr::LitU32(0),
                value: IrExpr::LitU32(1),
                compare: None,
                old: Some(old.clone()),
            },
            when(
                binary(IrBinOp::Eq, local(old), IrExpr::LitU32(0)),
                store.collect(),
            ),
        ]
    }

    /// `index` as `u32`, its own accesses checked. A local unless `guarded`: behind `&&` or `||`
    /// it may be there only when the other side allows it.
    fn index(&mut self, index: &IrExpr, guarded: bool, out: &mut Vec<IrStmt>) -> IrExpr {
        let index = self.expr(index, guarded, out);
        if matches!(index, IrExpr::LitU32(_)) {
            return index;
        }
        let ty = type_of_compute_expr(&index, &self.known, self.types);
        let index = if ty == self.u32_id {
            index
        } else {
            builtin(BuiltinFn::U32, vec![index])
        };
        if guarded {
            return index;
        }
        let name = self.fresh("index");
        self.bind(name.clone(), index, out);
        local(name)
    }

    /// The index to read at: checked, and the last one when it is past that.
    fn inside(
        &mut self,
        name: &str,
        index: &IrExpr,
        guarded: bool,
        out: &mut Vec<IrStmt>,
    ) -> Box<IrExpr> {
        let index = self.index(index, guarded, out);
        let Some(&id) = self.ids.get(name) else {
            return Box::new(index);
        };
        let (len, last) = self.ends(id);
        if let (IrExpr::LitU32(index), IrExpr::LitU32(len)) = (&index, &len)
            && index < len
        {
            return Box::new(IrExpr::LitU32(*index));
        }
        let said = self.report(id, &index);
        out.push(when(binary(IrBinOp::Ge, index.clone(), len), said));
        Box::new(builtin(BuiltinFn::Min, vec![index, last]))
    }

    /// Runs `store` only at an index that is there.
    fn store(
        &mut self,
        name: &str,
        index: &IrExpr,
        out: &mut Vec<IrStmt>,
        store: impl FnOnce(IrExpr) -> IrStmt,
    ) {
        let index = self.index(index, false, out);
        let Some(&id) = self.ids.get(name) else {
            out.push(store(index));
            return;
        };
        let (len, _) = self.ends(id);
        let said = self.report(id, &index);
        out.push(IrStmt::If {
            cond: binary(IrBinOp::Lt, index.clone(), len),
            then: vec![store(index)],
            else_: Some(said),
        });
    }

    fn exprs(&mut self, list: &[IrExpr], guarded: bool, out: &mut Vec<IrStmt>) -> Vec<IrExpr> {
        list.iter().map(|e| self.expr(e, guarded, out)).collect()
    }

    /// `e` with its loads inside their places. The checks go to `out`, to run before it.
    fn expr(&mut self, e: &IrExpr, guarded: bool, out: &mut Vec<IrStmt>) -> IrExpr {
        match e {
            IrExpr::BufferLoad { buf, index } => IrExpr::BufferLoad {
                buf: buf.clone(),
                index: self.inside(buf, index, guarded, out),
            },
            IrExpr::SharedLoad { name, index } => IrExpr::SharedLoad {
                name: name.clone(),
                index: self.inside(name, index, guarded, out),
            },
            IrExpr::Index { array, index } => IrExpr::Index {
                array: array.clone(),
                index: self.inside(array, index, guarded, out),
            },
            IrExpr::Binary {
                op: op @ (IrBinOp::And | IrBinOp::Or),
                lhs,
                rhs,
            } => {
                let lhs = self.expr(lhs, guarded, out);
                let mut checks = Vec::new();
                let rhs = self.expr(rhs, true, &mut checks);
                if !checks.is_empty() {
                    out.push(match op {
                        IrBinOp::And => when(lhs.clone(), checks),
                        _ => IrStmt::If {
                            cond: lhs.clone(),
                            then: Vec::new(),
                            else_: Some(checks),
                        },
                    });
                }
                binary(*op, lhs, rhs)
            }
            IrExpr::Binary { op, lhs, rhs } => {
                let lhs = self.expr(lhs, guarded, out);
                binary(*op, lhs, self.expr(rhs, guarded, out))
            }
            IrExpr::Neg(value) => IrExpr::Neg(Box::new(self.expr(value, guarded, out))),
            // its load counts in bytes
            IrExpr::Builtin {
                func: BuiltinFn::LoadU32At,
                ..
            } => e.clone(),
            IrExpr::Builtin { func, args } => builtin(*func, self.exprs(args, guarded, out)),
            IrExpr::Texel {
                tex,
                op,
                args,
                component,
            } => IrExpr::Texel {
                tex: tex.clone(),
                op: *op,
                args: self.exprs(args, guarded, out),
                component: *component,
            },
            IrExpr::FieldAccess { base, component } => IrExpr::FieldAccess {
                base: Box::new(self.expr(base, guarded, out)),
                component: *component,
            },
            IrExpr::Construct { ty, dim, args } => IrExpr::Construct {
                ty: *ty,
                dim: *dim,
                args: self.exprs(args, guarded, out),
            },
            _ => e.clone(),
        }
    }

    fn block(&mut self, stmts: &[IrStmt]) -> Vec<IrStmt> {
        let mut out = Vec::new();
        for stmt in stmts {
            self.stmt(stmt, &mut out);
        }
        out
    }

    fn stmt(&mut self, stmt: &IrStmt, out: &mut Vec<IrStmt>) {
        let checked = match stmt {
            IrStmt::Let { name, init } => IrStmt::Let {
                name: name.clone(),
                init: self.expr(init, false, out),
            },
            IrStmt::AssignLocal { name, value } => IrStmt::AssignLocal {
                name: name.clone(),
                value: self.expr(value, false, out),
            },
            IrStmt::AssignBuffer { buf, index, value } => {
                let value = self.expr(value, false, out);
                return self.store(buf, index, out, |index| IrStmt::AssignBuffer {
                    buf: buf.clone(),
                    index,
                    value,
                });
            }
            IrStmt::AssignShared { name, index, value } => {
                let value = self.expr(value, false, out);
                return self.store(name, index, out, |index| IrStmt::AssignShared {
                    name: name.clone(),
                    index,
                    value,
                });
            }
            IrStmt::AssignIndex {
                array,
                index,
                value,
            } => {
                let value = self.expr(value, false, out);
                return self.store(array, index, out, |index| IrStmt::AssignIndex {
                    array: array.clone(),
                    index,
                    value,
                });
            }
            IrStmt::Atomic {
                op,
                buf,
                index,
                value,
                compare,
                old,
            } => {
                let value = self.expr(value, false, out);
                let compare = compare.as_ref().map(|e| self.expr(e, false, out));
                let atomic = |index| IrStmt::Atomic {
                    op: *op,
                    buf: buf.clone(),
                    index,
                    value,
                    compare,
                    old: old.clone(),
                };
                if old.is_none() {
                    return self.store(buf, index, out, atomic);
                }
                // what comes after needs `old`
                atomic(*self.inside(buf, index, false, out))
            }
            IrStmt::ImageStore { image, args } => IrStmt::ImageStore {
                image: image.clone(),
                args: self.exprs(args, false, out),
            },
            IrStmt::If { cond, then, else_ } => IrStmt::If {
                cond: self.expr(cond, false, out),
                then: self.block(then),
                else_: else_.as_ref().map(|stmts| self.block(stmts)),
            },
            IrStmt::For { var, lo, hi, body } => IrStmt::For {
                var: var.clone(),
                lo: self.expr(lo, false, out),
                hi: self.expr(hi, false, out),
                body: self.block(body),
            },
            IrStmt::Eval(value) => IrStmt::Eval(self.expr(value, false, out)),
            _ => stmt.clone(),
        };
        out.push(checked);
    }
}
