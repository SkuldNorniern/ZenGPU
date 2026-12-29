//! Structs: a named run of words. Every access becomes loads and stores of single words, so the
//! layout is the same on every backend, and the one Rust gives a `#[repr(C)]` struct.
//!
//! ```text
//! struct := "struct" Ident "{" (Ident ":" field ","?)* "}"
//! field  := scalar | "array" "<" scalar ("," Int)+ ">"
//! place  := Ident ("[" expr "]")? ("." Ident ("[" expr "]")*)?
//! ```

use std::mem::replace;
use std::rc::Rc;

use super::*;

pub(super) struct Struct {
    pub(super) name: String,
    pub(super) fields: Vec<Field>,
    /// Element type of the memory that holds it: the fields' own type when they share one, else
    /// `u32`.
    pub(super) word: TypeId,
    pub(super) words: u32,
}

pub(super) struct Field {
    name: String,
    ty: TypeId,
    /// Array lengths, outermost first. Empty for a plain value.
    dims: Vec<u32>,
    /// First word.
    start: u32,
}

impl Field {
    fn words(&self) -> u32 {
        self.dims.iter().product()
    }
}

/// What a name that stands for a struct, or for many, is.
#[derive(Clone)]
pub(super) struct StructSymbol {
    pub(super) def: Rc<Struct>,
    pub(super) kind: StructKind,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum StructKind {
    Buffer {
        writable: bool,
    },
    Shared,
    /// A local for each field, `name.field`.
    Local,
    /// A scalar param for each word: `name.field`, `name.field[1]`.
    Param,
}

impl StructSymbol {
    pub(super) fn word(&self) -> TypeId {
        self.def.word
    }

    fn indexed(&self) -> bool {
        matches!(self.kind, StructKind::Buffer { .. } | StructKind::Shared)
    }
}

/// A whole struct, or a value in one.
pub(super) struct Place {
    root: String,
    symbol: StructSymbol,
    /// Which one, in a buffer or a shared array.
    item: Option<IrExpr>,
    value: Option<Value>,
}

struct Value {
    /// In the struct's fields.
    field: usize,
    /// Word inside the field.
    word: IrExpr,
}

impl Place {
    fn field(&self, value: &Value) -> &Field {
        &self.symbol.def.fields[value.field]
    }
}

fn param_word(root: &str, field: &Field, mut word: u32) -> String {
    let mut at = vec![0; field.dims.len()];
    for (at, dim) in at.iter_mut().zip(&field.dims).rev() {
        *at = word % dim;
        word /= dim;
    }
    let at: String = at.iter().map(|i| format!("[{i}]")).collect();
    format!("{root}.{}{at}", field.name)
}

fn plus(a: IrExpr, b: IrExpr) -> IrExpr {
    match (a, b) {
        (IrExpr::LitU32(a), IrExpr::LitU32(b)) => IrExpr::LitU32(a.wrapping_add(b)),
        (a, IrExpr::LitU32(0)) => a,
        (IrExpr::LitU32(0), b) => b,
        (a, b) => bin(IrBinOp::Add, a, b),
    }
}

fn times(a: IrExpr, n: u32) -> IrExpr {
    match a {
        IrExpr::LitU32(a) => IrExpr::LitU32(a.wrapping_mul(n)),
        a if n == 1 => a,
        a => bin(IrBinOp::Mul, a, IrExpr::LitU32(n)),
    }
}

impl<'a> Parser<'a> {
    /// Reads every `struct` ahead of the rest, so they may stand anywhere.
    pub(super) fn parse_structs(&mut self) -> Result<(), ParseError> {
        let (start, mut depth) = (self.pos, 0u32);
        while let Some(tok) = self.peek() {
            match tok {
                Tok::LBrace => depth += 1,
                Tok::RBrace => depth = depth.saturating_sub(1),
                Tok::Ident(kw) if kw == "struct" && depth == 0 => {
                    self.parse_struct()?;
                    continue;
                }
                _ => {}
            }
            self.pos += 1;
        }
        self.pos = start;
        Ok(())
    }

    pub(super) fn skip_struct(&mut self) {
        while self.peek().is_some_and(|tok| *tok != Tok::RBrace) {
            self.pos += 1;
        }
        self.pos += 1;
    }

    fn parse_struct(&mut self) -> Result<(), ParseError> {
        self.eat_kw("struct");
        let name = self.ident()?;
        if self.structs.contains_key(&name) {
            return self.err_last(format!("struct `{name}` is declared twice"));
        }
        self.expect(&Tok::LBrace, "`{` after struct name")?;
        let mut fields: Vec<Field> = Vec::new();
        let mut words = 0u32;
        while !self.eat(&Tok::RBrace) {
            let field = self.ident()?;
            if fields.iter().any(|f| f.name == field) {
                return self.err_last(format!("field `{field}` is declared twice"));
            }
            self.expect(&Tok::Colon, "`:` after field name")?;
            let (ty, dims) = self.parse_field_type()?;
            let field = Field {
                name: field,
                ty,
                dims,
                start: words,
            };
            let len = field.dims.iter().try_fold(1u32, |n, d| n.checked_mul(*d));
            let Some(end) = len.and_then(|n| words.checked_add(n)) else {
                return self.err_last(format!("struct `{name}` is too large"));
            };
            words = end;
            fields.push(field);
            self.eat(&Tok::Comma);
        }
        let Some(first) = fields.first() else {
            return self.err_last(format!("struct `{name}` has no fields"));
        };
        let word = if fields.iter().all(|f| f.ty == first.ty) {
            first.ty
        } else if fields
            .iter()
            .all(|f| storage_byte_size(&self.types, f.ty) == Some(4))
        {
            self.types.u32_id()
        } else {
            return self.err_last(format!(
                "struct `{name}` mixes f64 or u64 with other types; keep them in a struct of their own"
            ));
        };
        self.structs.insert(
            name.clone(),
            Rc::new(Struct {
                name,
                fields,
                word,
                words,
            }),
        );
        Ok(())
    }

    fn parse_field_type(&mut self) -> Result<(TypeId, Vec<u32>), ParseError> {
        let array = self.eat_kw("array");
        if array {
            self.expect(&Tok::Lt, "`<` in array<T, N>")?;
        }
        let ty = self.parse_scalar_type()?;
        if ty == self.types.bool_id() {
            return self.err_last("a struct holds f32, u32, i32, f64 or u64, and arrays of them");
        }
        let mut dims = Vec::new();
        if array {
            while self.eat(&Tok::Comma) {
                match self.peek() {
                    Some(&Tok::Int(n)) if (1..=u64::from(u32::MAX)).contains(&n) => {
                        dims.push(n as u32);
                        self.pos += 1;
                    }
                    _ => return self.err("array lengths are literals from 1 up"),
                }
            }
            self.expect(&Tok::Gt, "`>` in array<T, N>")?;
            if dims.is_empty() {
                return self.err_last("expected a length in array<T, N>");
            }
        }
        Ok((ty, dims))
    }

    /// The struct a type name stands for, read past when it is one.
    pub(super) fn eat_struct(&mut self) -> Option<Rc<Struct>> {
        let Some(Tok::Ident(name)) = self.peek() else {
            return None;
        };
        let def = self.structs.get(name).cloned()?;
        self.pos += 1;
        Some(def)
    }

    /// `name: Struct` as kernel param: its words join the scalars.
    pub(super) fn struct_param(
        &mut self,
        ctx: &mut Ctx,
        name: &str,
        def: Rc<Struct>,
        params: &mut Vec<PendingParam>,
    ) -> Result<(), ParseError> {
        for field in &def.fields {
            if storage_byte_size(&self.types, field.ty) != Some(4) {
                return self.err_last(format!(
                    "`{name}` holds f64 or u64, which only buffers take; pass a buffer<{}>",
                    def.name
                ));
            }
            for word in 0..field.words() {
                let word = param_word(name, field, word);
                ctx.scalars.insert(word.clone(), field.ty);
                params.push(PendingParam {
                    name: word,
                    kind: PendingParamKind::Scalar(field.ty),
                });
            }
        }
        let kind = StructKind::Param;
        ctx.structs
            .insert(name.to_string(), StructSymbol { def, kind });
        Ok(())
    }

    /// The struct, or the value in one, that starts here. `None` for any other name.
    pub(super) fn parse_place(&mut self, ctx: &Ctx) -> Result<Option<Place>, ParseError> {
        let Some(Tok::Ident(name)) = self.peek() else {
            return Ok(None);
        };
        let root = ctx.resolve(name.clone());
        let Some(symbol) = ctx.structs.get(&root).cloned() else {
            return Ok(None);
        };
        self.pos += 1;
        let item = if symbol.indexed() {
            self.expect(&Tok::LBracket, "`[` to pick one struct")?;
            let item = self.parse_struct_index(ctx)?;
            self.expect(&Tok::RBracket, "`]`")?;
            Some(item)
        } else {
            None
        };
        let value = if self.eat(&Tok::Dot) {
            Some(self.parse_value(ctx, &symbol.def)?)
        } else {
            None
        };
        Ok(Some(Place {
            root,
            symbol,
            item,
            value,
        }))
    }

    fn parse_value(&mut self, ctx: &Ctx, def: &Struct) -> Result<Value, ParseError> {
        let name = self.ident()?;
        let Some(field) = def.fields.iter().position(|f| f.name == name) else {
            return self.err_last(format!("`{}` has no field `{name}`", def.name));
        };
        let mut word = IrExpr::LitU32(0);
        for &dim in &def.fields[field].dims {
            if !self.eat(&Tok::LBracket) {
                return self.err_last(format!("`{name}` is an array; index it as `{name}[i]`"));
            }
            let index = self.parse_struct_index(ctx)?;
            if matches!(index, IrExpr::LitU32(i) if i >= dim) {
                return self.err_last(format!("`{name}` has only {dim} elements here"));
            }
            self.expect(&Tok::RBracket, "`]`")?;
            word = plus(times(word, dim), index);
        }
        Ok(Value { field, word })
    }

    fn parse_struct_index(&mut self, ctx: &Ctx) -> Result<IrExpr, ParseError> {
        let index = self.parse_expr(ctx)?;
        if type_of_compute_expr(&index, &ctx.type_ctx(), &mut self.types) != self.types.u32_id() {
            return self.err("this index must be u32");
        }
        Ok(index)
    }

    /// A value out of a struct, read.
    pub(super) fn read_place(&mut self, place: &Place) -> Result<IrExpr, ParseError> {
        let Some(value) = &place.value else {
            return self.err_last(format!(
                "a whole `{}` only goes into a `let` or an assignment; pick a field",
                place.symbol.def.name
            ));
        };
        let field = place.field(value);
        let name = || format!("{}.{}", place.root, field.name);
        let load = match place.symbol.kind {
            StructKind::Local if field.dims.is_empty() => return Ok(IrExpr::Local(name())),
            StructKind::Local => {
                return Ok(IrExpr::Index {
                    array: name(),
                    index: Box::new(value.word.clone()),
                });
            }
            StructKind::Param => {
                let IrExpr::LitU32(word) = value.word else {
                    return self.err_last(format!(
                        "an array in a param takes literal indices; `let` copy `{}` to index the copy",
                        place.root
                    ));
                };
                return Ok(IrExpr::ScalarParam(param_word(&place.root, field, word)));
            }
            StructKind::Buffer { .. } => IrExpr::BufferLoad {
                buf: place.root.clone(),
                index: Box::new(self.word_of(place, value)),
            },
            StructKind::Shared => IrExpr::SharedLoad {
                name: place.root.clone(),
                index: Box::new(self.word_of(place, value)),
            },
        };
        Ok(self.cast(load, place.symbol.word(), field.ty))
    }

    /// Index of a value's word in the memory of its buffer or shared array.
    fn word_of(&self, place: &Place, value: &Value) -> IrExpr {
        let item = place.item.clone().unwrap_or(IrExpr::LitU32(0));
        let start = IrExpr::LitU32(place.field(value).start);
        plus(
            times(item, place.symbol.def.words),
            plus(start, value.word.clone()),
        )
    }

    /// The same bits as another 4-byte type.
    fn cast(&mut self, value: IrExpr, from: TypeId, to: TypeId) -> IrExpr {
        let func = match to {
            _ if from == to => return value,
            to if to == self.types.f32_id() => BuiltinFn::BitcastF32,
            to if to == self.types.i32_id() => BuiltinFn::BitcastI32,
            _ => BuiltinFn::BitcastU32,
        };
        IrExpr::Builtin {
            func,
            args: vec![value],
        }
    }

    /// The buffer and word index of an atomic on a struct's field.
    pub(super) fn atomic_place(
        &mut self,
        place: &Place,
    ) -> Result<(String, IrExpr, BufferSymbol), ParseError> {
        let StructKind::Buffer { writable } = place.symbol.kind else {
            return self.err_last(format!("`{}` is not a device buffer", place.root));
        };
        let elem = place.symbol.word();
        let value = place
            .value
            .as_ref()
            .filter(|value| place.field(value).ty == elem);
        let Some(value) = value else {
            return self.err_last(format!(
                "an atomic on a field of `{}` takes a u32 one, or any if all share its type",
                place.symbol.def.name
            ));
        };
        let index = self.word_of(place, value);
        Ok((place.root.clone(), index, BufferSymbol { writable, elem }))
    }

    /// `= value` after a place.
    pub(super) fn parse_place_assign(
        &mut self,
        ctx: &mut Ctx,
        place: Place,
    ) -> Result<Vec<IrStmt>, ParseError> {
        if !self.eat(&Tok::Eq) {
            return Ok(vec![IrStmt::Eval(self.read_place(&place)?)]);
        }
        match place.symbol.kind {
            StructKind::Buffer { writable: false } => {
                return self.err_last(format!(
                    "`{}` is read-only; declare it `device mut buffer`",
                    place.root
                ));
            }
            StructKind::Param => {
                return self.err_last(format!(
                    "`{}` is a param; `let` copy it to change the copy",
                    place.root
                ));
            }
            _ => {}
        }
        let Some(value) = &place.value else {
            let from = match self.parse_place(ctx)? {
                Some(from) if from.value.is_none() => from,
                _ => {
                    return self.err_last(format!("expected a whole `{}`", place.symbol.def.name));
                }
            };
            return self.copy_struct(ctx, from, place);
        };
        let rhs = self.parse_expr(ctx)?;
        let ty = place.field(value).ty;
        let rhs = self.literal_as(rhs, ty);
        if type_of_compute_expr(&rhs, &ctx.type_ctx(), &mut self.types) != ty {
            return self.err_last(format!(
                "`{}.{}` is {}",
                place.root,
                place.field(value).name,
                buffer_elem_name(ty, &self.types)
            ));
        }
        Ok(vec![self.write_value(&place, value, rhs)])
    }

    fn write_value(&mut self, place: &Place, value: &Value, rhs: IrExpr) -> IrStmt {
        let field = place.field(value);
        let name = format!("{}.{}", place.root, field.name);
        match place.symbol.kind {
            StructKind::Buffer { .. } => IrStmt::AssignBuffer {
                buf: place.root.clone(),
                index: self.word_of(place, value),
                value: self.cast(rhs, field.ty, place.symbol.word()),
            },
            StructKind::Shared => IrStmt::AssignShared {
                name: place.root.clone(),
                index: self.word_of(place, value),
                value: self.cast(rhs, field.ty, place.symbol.word()),
            },
            _ if field.dims.is_empty() => IrStmt::AssignLocal { name, value: rhs },
            _ => IrStmt::AssignIndex {
                array: name,
                index: value.word.clone(),
                value: rhs,
            },
        }
    }

    fn read_word(
        &mut self,
        from: &mut Place,
        field: usize,
        word: u32,
    ) -> Result<IrExpr, ParseError> {
        let word = IrExpr::LitU32(word);
        from.value = Some(Value { field, word });
        self.read_place(from)
    }

    /// Works out which struct once, before a copy can change what that reads.
    fn hoist(&mut self, ctx: &mut Ctx, place: &mut Place, out: &mut Vec<IrStmt>) {
        if let Some(item) = &mut place.item
            && !matches!(item, IrExpr::LitU32(_) | IrExpr::GlobalId(_))
        {
            let name = ctx.declare("__item".into(), self.types.u32_id());
            let init = replace(item, IrExpr::Local(name.clone()));
            out.push(IrStmt::Let { name, init });
        }
    }

    fn zero(&mut self, ty: TypeId) -> IrExpr {
        if ty == self.types.i32_id() {
            let u32_id = self.types.u32_id();
            return self.cast(IrExpr::LitU32(0), u32_id, ty);
        }
        if ty == self.types.f32_id() {
            return IrExpr::LitF32(0.0);
        }
        let zero = if ty == self.types.f64_id() {
            IrExpr::LitF32(0.0)
        } else {
            IrExpr::LitU32(0)
        };
        self.literal_as(zero, ty)
    }

    /// `to = from`, word by word.
    fn copy_struct(
        &mut self,
        ctx: &mut Ctx,
        mut from: Place,
        mut to: Place,
    ) -> Result<Vec<IrStmt>, ParseError> {
        let def = Rc::clone(&to.symbol.def);
        if !Rc::ptr_eq(&def, &from.symbol.def) {
            return self.err_last(format!(
                "`{}` is not a `{}`",
                from.symbol.def.name, def.name
            ));
        }
        let mut out = Vec::new();
        self.hoist(ctx, &mut from, &mut out);
        self.hoist(ctx, &mut to, &mut out);
        for (index, field) in def.fields.iter().enumerate() {
            for word in 0..field.words() {
                let rhs = self.read_word(&mut from, index, word)?;
                let value = Value {
                    field: index,
                    word: IrExpr::LitU32(word),
                };
                out.push(self.write_value(&to, &value, rhs));
            }
        }
        Ok(out)
    }

    /// `let name: Struct`, zeroed, or `let name = a whole struct`. Back where it was for any
    /// other `let`.
    pub(super) fn parse_struct_let(
        &mut self,
        ctx: &mut Ctx,
    ) -> Result<Option<Vec<IrStmt>>, ParseError> {
        let start = self.pos;
        let name = self.ident()?;
        let annot = if self.eat(&Tok::Colon) {
            let Some(def) = self.eat_struct() else {
                self.pos = start;
                return Ok(None);
            };
            Some(def)
        } else {
            None
        };
        let from = if self.eat(&Tok::Eq) {
            match self.parse_place(ctx)? {
                Some(place) if place.value.is_none() => Some(place),
                _ if annot.is_none() => {
                    self.pos = start;
                    return Ok(None);
                }
                _ => return self.err_last("expected a whole struct"),
            }
        } else {
            None
        };
        let Some(def) = annot.or_else(|| from.as_ref().map(|p| Rc::clone(&p.symbol.def))) else {
            return self.err("expected `=` in let binding");
        };
        if ctx.shared.contains_key(&name) {
            return self.err_last(format!("`{name}` is already a shared array"));
        }
        let local = ctx.fresh(name);
        let mut out = Vec::new();
        let mut from = from;
        if let Some(from) = &mut from {
            self.hoist(ctx, from, &mut out);
        }
        for (index, field) in def.fields.iter().enumerate() {
            let array = !field.dims.is_empty();
            let ty = if array {
                self.private_array_of(field.ty, field.words())?
            } else {
                field.ty
            };
            let name = format!("{local}.{}", field.name);
            ctx.locals.insert(name.clone(), ty);
            ctx.locals_order.push((name.clone(), ty));
            let init = match &mut from {
                Some(from) if !array => self.read_word(from, index, 0)?,
                _ if array => IrExpr::ArrayLit(Vec::new()),
                _ => self.zero(field.ty),
            };
            out.push(IrStmt::Let {
                name: name.clone(),
                init,
            });
            let Some(from) = from.as_mut().filter(|_| array) else {
                continue;
            };
            for word in 0..field.words() {
                out.push(IrStmt::AssignIndex {
                    array: name.clone(),
                    index: IrExpr::LitU32(word),
                    value: self.read_word(from, index, word)?,
                });
            }
        }
        let kind = StructKind::Local;
        ctx.structs.insert(local, StructSymbol { def, kind });
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::backend::hip;

    const P: &str = "struct P { pos: array<f32, 3>, n: u32, m: array<i32, 2, 2> }";

    fn kernel(params: &str, body: &str) -> Result<Module, String> {
        let src = format!("kernel k({params}, id: global_id) {{ {body} }} {P}");
        parse_compute(&src).map_err(|e| e.msg)
    }

    fn source(params: &str, body: &str) -> String {
        let module = kernel(params, body).unwrap();
        hip::lower_compute(&module).unwrap().source
    }

    #[test]
    fn a_field_is_the_word_rust_puts_it_at() {
        assert_eq!(
            source("a: device mut buffer<P>", "a[id.x].m[1][0] = a[2].m[0][1]"),
            source(
                "a: device mut buffer<u32>",
                "a[id.x * 8 + 6] = bitcast_u32(bitcast_i32(a[21]))"
            )
        );
    }

    #[test]
    fn a_field_alone_shadows_and_names_nothing_else() {
        // `p.n` and a param that C would spell the same
        let text = source(
            "p: P, p_n: u32, a: device mut buffer<u32>",
            "a[0] = p.n + p_n let p = p p.n = 3 a[1] = p.n",
        );
        assert!(text.contains("p_n_") && text.contains("p_n"), "{text}");
    }

    #[test]
    fn misuse_says_what_is_wrong() {
        for (body, says) in [
            ("a[0].x = 1.0", "no field `x`"),
            ("a[0].pos = 1.0", "index it"),
            ("a[0].pos[3] = 1.0", "only 3"),
            ("a[0].n = 1.0", "is u32"),
            ("let x = p.pos[id.x]", "literal indices"),
            ("p.n = 1", "`let` copy it"),
            ("b[0].n = 1", "read-only"),
            ("a[0] = p.n", "whole `P`"),
            ("let x = p.n + a[0]", "pick a field"),
            ("a[1.0].n = 1", "must be u32"),
            ("atomic_add(a[0].pos[0], 1.0)", "takes a u32"),
        ] {
            let params = "p: P, a: device mut buffer<P>, b: device buffer<P>";
            let msg = kernel(params, body).unwrap_err();
            assert!(msg.contains(says), "{body}: {msg}");
        }
        for src in [
            "struct A { x: f64, y: u32 } kernel k() {}",
            "struct A { x: f32 } struct A { x: f32 } kernel k() {}",
            "struct A { x: f64 } kernel k(a: A) {}",
            "struct A { } kernel k() {}",
        ] {
            assert!(parse_compute(src).is_err(), "{src}");
        }
    }

    #[test]
    fn only_types_left_out_are_missing() {
        let src = "type T = f32 push Q { n: u32 } kernel k(a: device buffer<T>, q: Q, p: P) { }";
        assert_eq!(missing_type(src), Some(("P".into(), src.len() - 6)));
        assert_eq!(missing_type(&format!("{src} {P}")), None);
    }
}
