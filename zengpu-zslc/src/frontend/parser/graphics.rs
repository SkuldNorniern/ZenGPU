use std::cell::Cell;

use super::*;

impl<'a> Parser<'a> {
    pub(super) fn parse_graphics_rest(
        &mut self,
        is_fragment: bool,
    ) -> Result<GraphicsModule, ParseError> {
        let mut ctx = GfxCtx {
            is_fragment,
            inputs: HashMap::new(),
            scalars: HashMap::new(),
            push_param: None,
            buffers: HashMap::new(),
            textures: None,
            texture_arrays: None,
            locals: HashMap::new(),
            locals_order: Vec::new(),
            renames: HashMap::new(),
            shadows: 0,
            arrays: HashSet::new(),
            compares: Cell::new(false),
        };
        let (inputs, scalar_params, buf_params) = self.parse_gfx_params(&mut ctx, is_fragment)?;

        self.expect(&Tok::Arrow, "`->` return type")?;
        let (varyings, outputs) = if is_fragment {
            let slots = self.parse_ret_slots()?;
            (Vec::new(), self.fragment_outputs(&slots)?)
        } else {
            let ret_types = self.parse_ret_types()?;
            if ret_types[0] != self.types.vec_id(4) {
                return self.err("first return type must be f32x4 (position)");
            }
            (ret_types[1..].to_vec(), Vec::new())
        };
        let expected = if is_fragment {
            outputs.len()
        } else {
            1 + varyings.len()
        };

        let (body, ret) = self.parse_gfx_body(&mut ctx, expected)?;

        let inputs: Vec<GfxInput> = inputs
            .into_iter()
            .map(|i| GfxInput {
                name: i.name,
                slot: i.slot,
                ty: i.ty,
            })
            .collect();
        let scalar_params: Vec<GfxScalar> = scalar_params
            .into_iter()
            .map(|s| GfxScalar {
                name: s.name,
                ty: s.ty,
            })
            .collect();
        let locals = ctx.locals_order;

        let body: Vec<IrStmt> = body
            .iter()
            .map(|s| resolve_construct_types_stmt(s, &mut self.types))
            .collect();
        let ret: Vec<IrExpr> = ret
            .iter()
            .map(|e| resolve_construct_types_expr(e, &mut self.types))
            .collect();

        Ok(GraphicsModule {
            entry: GraphicsEntry {
                is_fragment,
                inputs,
                scalar_params,
                buf_elems: buf_params.iter().map(|b| ctx.buffers[b].1).collect(),
                buf_access: buf_params
                    .iter()
                    .map(|b| match ctx.buffers[b].0 {
                        true => Mutability::ReadWrite,
                        false => Mutability::Read,
                    })
                    .collect(),
                buf_params,
                textures: ctx.textures.clone(),
                compare_textures: ctx.compares.get(),
                texture_arrays: ctx.texture_arrays.clone(),
                varyings,
                locals,
                body,
                ret,
                outputs,
            },
            types: self.types.clone(),
            backends: Vec::new(),
        })
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn parse_gfx_params(
        &mut self,
        ctx: &mut GfxCtx,
        is_fragment: bool,
    ) -> Result<(Vec<PendingGfxInput>, Vec<PendingGfxScalar>, Vec<String>), ParseError> {
        self.expect(&Tok::LParen, "`(` after entry name")?;
        let mut inputs = Vec::new();
        let mut scalar_params = Vec::new();
        let mut buf_params = Vec::new();
        while !self.eat(&Tok::RParen) {
            let mut location = None;
            if self.eat(&Tok::At) {
                let a = self.ident()?;
                if a != "location" {
                    return self.err("only @location is supported on parameters");
                }
                self.expect(&Tok::LParen, "`(`")?;
                location = Some(match self.peek() {
                    Some(Tok::Int(v)) => {
                        let v = *v as u32;
                        self.pos += 1;
                        v
                    }
                    _ => return self.err("expected location index"),
                });
                self.expect(&Tok::RParen, "`)`")?;
            }
            let name = self.ident()?;
            self.expect(&Tok::Colon, "`:` after param name")?;
            if let Some(loc) = location {
                let ty = self.parse_any_type()?;
                if ty == self.types.mat4_id() {
                    return self.err("input type must be f32/u32/f32x2/f32x3/f32x4");
                }
                ctx.inputs.insert(name.clone(), ty);
                inputs.push(PendingGfxInput {
                    name,
                    slot: GfxSlot::Location(loc),
                    ty,
                });
            } else if let Some(builtin) = self.peek_builtin_input() {
                self.pos += 1;
                if builtin.in_fragment() != is_fragment {
                    let stage = if is_fragment { "fragment" } else { "vertex" };
                    return self.err(format!(
                        "this builtin input is not available in a {stage} shader"
                    ));
                }
                let ty = match builtin {
                    GfxBuiltin::FragCoord => self.types.vec_id(4),
                    GfxBuiltin::VertexIndex | GfxBuiltin::InstanceIndex => self.types.u32_id(),
                };
                ctx.inputs.insert(name.clone(), ty);
                inputs.push(PendingGfxInput {
                    name,
                    slot: GfxSlot::Builtin(builtin),
                    ty,
                });
            } else if self.eat_kw("textures") {
                if ctx.textures.is_some() {
                    return self.err("only one `textures` parameter is supported");
                }
                ctx.textures = Some(name);
            } else if self.eat_kw("texture_arrays") {
                if ctx.texture_arrays.is_some() {
                    return self.err("only one `texture_arrays` parameter is supported");
                }
                ctx.texture_arrays = Some(name);
            } else if self.eat_kw("device") {
                let writable = self.eat_kw("mut");
                if !self.eat_kw("buffer") {
                    return self.err("expected `buffer`");
                }
                self.expect(&Tok::Lt, "`<`")?;
                let elem = self.parse_scalar_type()?;
                self.expect(&Tok::Gt, "`>`")?;
                let ok = [
                    self.types.f32_id(),
                    self.types.u32_id(),
                    self.types.i32_id(),
                    self.types.u64_id(),
                ];
                if !ok.contains(&elem) {
                    return self.err(
                        "only buffer<f32>, buffer<u32>, buffer<i32> and buffer<u64> are supported",
                    );
                }
                ctx.buffers.insert(name.clone(), (writable, elem));
                buf_params.push(name);
            } else {
                let struct_name = self.ident()?;
                let fields = self
                    .pushes
                    .get(&struct_name)
                    .cloned()
                    .ok_or_else(|| ParseError {
                        msg: format!("unknown type `{struct_name}` (no matching push block)"),
                        at: self.span(),
                    })?;
                if ctx.push_param.is_some() {
                    return self.err("only one push parameter is supported");
                }
                ctx.push_param = Some(name);
                let allowed = [
                    self.types.f32_id(),
                    self.types.u32_id(),
                    self.types.vec_id(2),
                    self.types.vec_id(4),
                    self.types.mat4_id(),
                ];
                for (field, ty) in fields {
                    if !allowed.contains(&ty) {
                        return self.err(format!(
                            "graphics push field `{field}` must be f32/u32/f32x2/f32x4/mat4x4"
                        ));
                    }
                    ctx.scalars.insert(field.clone(), ty);
                    scalar_params.push(PendingGfxScalar { name: field, ty });
                }
            }
            self.eat(&Tok::Comma);
            if self.peek().is_none() {
                return self.err("unterminated parameter list");
            }
        }
        Ok((inputs, scalar_params, buf_params))
    }

    /// Location of a fragment output attachment: its `@location`, else its tuple index.
    ///
    /// Dual-source blend uses sources 0 and 1 of location 0.
    fn fragment_outputs(&mut self, slots: &[types::RetSlot]) -> Result<Vec<GfxOutput>, ParseError> {
        let depths = slots.iter().filter(|slot| slot.3.is_some()).count();
        if depths > 1 {
            return self.err("a fragment writes `@depth` once");
        }
        if let Some(&(ty, location, blend_src, _)) = slots.iter().find(|slot| slot.3.is_some())
            && (ty != self.types.f32_id() || location.is_some() || blend_src != 0)
        {
            return self.err("`@depth` is one `f32` with no location or blend source");
        }
        let mut colors = 0;
        let outputs: Vec<GfxOutput> = slots
            .iter()
            .map(|&(ty, location, blend_src, bound)| {
                let depth = bound.is_some();
                let index = if depth {
                    0
                } else {
                    colors += 1;
                    colors - 1
                };
                GfxOutput {
                    ty,
                    location: location.unwrap_or(index),
                    blend_src,
                    depth,
                    depth_bound: bound.unwrap_or_default(),
                }
            })
            .collect();
        if outputs.iter().any(|o| o.blend_src != 0) {
            let pair = match &outputs[..] {
                [a, b] => (a.location, a.blend_src, b.location, b.blend_src) == (0, 0, 0, 1),
                _ => false,
            };
            if !pair {
                return self.err(
                    "dual-source blending needs two outputs: `@location(0) @blend_src(0)` \
                     then `@location(0) @blend_src(1)`",
                );
            }
        }
        for (i, a) in outputs.iter().enumerate().filter(|(_, a)| !a.depth) {
            let clash = outputs[..i]
                .iter()
                .filter(|b| !b.depth)
                .any(|b| (b.location, b.blend_src) == (a.location, a.blend_src));
            if clash {
                return self.err(format!("two outputs write location {}", a.location));
            }
        }
        Ok(outputs)
    }

    pub(super) fn parse_gfx_body(
        &mut self,
        ctx: &mut GfxCtx,
        expected: usize,
    ) -> Result<(Vec<IrStmt>, Vec<IrExpr>), ParseError> {
        self.expect(&Tok::LBrace, "`{`")?;
        let mut body = Vec::new();
        loop {
            match self.peek() {
                None => return self.err("unterminated block"),
                Some(Tok::RBrace) => {
                    return self.err("vertex/fragment body needs a tail expression");
                }
                _ => {}
            }
            if self.eat_kw("let") {
                body.push(self.parse_gfx_let(ctx)?);
                self.eat(&Tok::Semi);
                continue;
            }
            if self.eat_kw("if") {
                body.push(self.parse_gfx_if(ctx)?);
                continue;
            }
            if self.eat_kw("for") {
                body.push(self.parse_gfx_for(ctx)?);
                continue;
            }
            if self.eat_kw("discard") {
                body.push(self.gfx_discard(ctx)?);
                continue;
            }
            if let Some((kw, op)) = self.eat_atomic_kw() {
                body.push(self.parse_gfx_atomic(ctx, kw, op, None)?.0);
                self.eat(&Tok::Semi);
                continue;
            }
            let tail = if self.peek() == Some(&Tok::LParen) {
                self.parse_gfx_tail(ctx)?
            } else {
                let e = self.parse_g_expr(ctx)?;
                if self.eat(&Tok::Eq) {
                    let rhs = self.parse_g_expr(ctx)?;
                    body.push(self.gfx_assign(ctx, e, rhs)?);
                    self.eat(&Tok::Semi);
                    continue;
                }
                vec![e]
            };
            self.expect(&Tok::RBrace, "`}` after tail expression")?;
            if tail.len() != expected {
                return self.err(format!(
                    "return has {} value(s), expected {expected}",
                    tail.len()
                ));
            }
            return Ok((body, tail));
        }
    }

    fn peek_builtin_input(&self) -> Option<GfxBuiltin> {
        match self.peek() {
            Some(Tok::Ident(name)) => GfxBuiltin::from_name(name),
            _ => None,
        }
    }

    pub(super) fn parse_gfx_tail(&mut self, ctx: &GfxCtx) -> Result<Vec<IrExpr>, ParseError> {
        let save = self.pos;
        self.pos += 1;
        let first = self.parse_g_expr(ctx)?;
        if self.peek() == Some(&Tok::Comma) {
            let mut elems = vec![first];
            while self.eat(&Tok::Comma) {
                if self.peek() == Some(&Tok::RParen) {
                    break;
                }
                elems.push(self.parse_g_expr(ctx)?);
            }
            self.expect(&Tok::RParen, "`)`")?;
            Ok(elems)
        } else {
            self.pos = save;
            Ok(vec![self.parse_g_expr(ctx)?])
        }
    }

    pub(super) fn parse_gfx_stmts(&mut self, ctx: &mut GfxCtx) -> Result<Vec<IrStmt>, ParseError> {
        self.expect(&Tok::LBrace, "`{`")?;
        let outer = ctx.renames.clone();
        let mut stmts = Vec::new();
        loop {
            if self.eat(&Tok::RBrace) {
                break;
            }
            if self.peek().is_none() {
                return self.err("unterminated block");
            }
            if self.eat_kw("let") {
                stmts.push(self.parse_gfx_let(ctx)?);
                self.eat(&Tok::Semi);
                continue;
            }
            if self.eat_kw("if") {
                stmts.push(self.parse_gfx_if(ctx)?);
                continue;
            }
            if self.eat_kw("for") {
                stmts.push(self.parse_gfx_for(ctx)?);
                continue;
            }
            if self.eat_kw("discard") {
                stmts.push(self.gfx_discard(ctx)?);
                continue;
            }
            if let Some((kw, op)) = self.eat_atomic_kw() {
                stmts.push(self.parse_gfx_atomic(ctx, kw, op, None)?.0);
                self.eat(&Tok::Semi);
                continue;
            }
            let e = self.parse_g_expr(ctx)?;
            self.expect(&Tok::Eq, "`=` (block statements must be assignments)")?;
            let rhs = self.parse_g_expr(ctx)?;
            stmts.push(self.gfx_assign(ctx, e, rhs)?);
            self.eat(&Tok::Semi);
        }
        ctx.renames = outer;
        Ok(stmts)
    }

    pub(super) fn parse_gfx_let(&mut self, ctx: &mut GfxCtx) -> Result<IrStmt, ParseError> {
        let name = self.ident()?;
        let annot = if self.eat(&Tok::Colon) {
            Some(self.parse_any_type()?)
        } else {
            None
        };
        self.expect(&Tok::Eq, "`=` in let binding")?;
        if let Some((kw, op)) = self.eat_atomic_kw() {
            let (atomic, elem) = self.parse_gfx_atomic(ctx, kw, op, Some(name.clone()))?;
            if annot.is_some_and(|ty| ty != elem) {
                return self.err(format!("{kw} hands back the buffer's element type"));
            }
            let local = ctx.declare(name, elem);
            return Ok(match atomic {
                IrStmt::Atomic {
                    op,
                    buf,
                    index,
                    value,
                    compare,
                    ..
                } => IrStmt::Atomic {
                    op,
                    buf,
                    index,
                    value,
                    compare,
                    old: Some(local),
                },
                other => other,
            });
        }
        let init = self.parse_g_expr(ctx)?;
        let array = matches!(init, IrExpr::ArrayLit(_));
        if array && annot.is_some() {
            return self.err("an array's type comes from its elements");
        }
        let ty = match annot {
            Some(ty) => ty,
            None => type_of_graphics_expr(&init, &ctx.type_ctx(), &mut self.types),
        };
        // an input keeps its name: a local of the same name was never read over it
        let name = if ctx.inputs.contains_key(&name) {
            ctx.locals.insert(name.clone(), ty);
            ctx.locals_order.push((name.clone(), ty));
            name
        } else {
            ctx.declare(name, ty)
        };
        if array {
            ctx.arrays.insert(name.clone());
        }
        Ok(IrStmt::Let { name, init })
    }

    /// `atomic_*(buffer, index, value)` after its keyword, on a `device mut buffer<u32>` or
    /// `buffer<i32>`; `atomic_compare_exchange` takes `(buffer, index, expected, desired)`. `old`
    /// takes the value from before. Also returns the buffer's element type.
    fn parse_gfx_atomic(
        &mut self,
        ctx: &GfxCtx,
        kw: &str,
        op: AtomicOp,
        old: Option<String>,
    ) -> Result<(IrStmt, TypeId), ParseError> {
        self.expect(&Tok::LParen, "`(` after atomic")?;
        let buf = self.ident()?;
        self.expect(&Tok::Comma, "`,` after atomic buffer")?;
        let index = self.parse_g_expr(ctx)?;
        self.expect(&Tok::Comma, "`,` after atomic index")?;
        let first = self.parse_g_expr(ctx)?;
        let (value, compare) = if op == AtomicOp::CompareExchange {
            self.expect(&Tok::Comma, "`,` after the expected value")?;
            (self.parse_g_expr(ctx)?, Some(first))
        } else {
            (first, None)
        };
        self.expect(&Tok::RParen, "`)` after atomic arguments")?;
        let u32_id = self.types.u32_id();
        let i32_id = self.types.i32_id();
        let u64_id = self.types.u64_id();
        let elem = match ctx.buffers.get(&buf) {
            Some((true, elem)) if [u32_id, i32_id, u64_id].contains(elem) => *elem,
            Some(_) => {
                return self.err(format!(
                    "{kw} in a vertex or fragment shader takes a `device mut buffer<u32>`, `buffer<i32>` or `buffer<u64>`"
                ));
            }
            None => return self.err(format!("`{buf}` is not a device buffer")),
        };
        let (value, compare) = if elem == u64_id {
            (widen_u64_literal(value), compare.map(widen_u64_literal))
        } else {
            (value, compare)
        };
        let type_ctx = ctx.type_ctx();
        let mut operands = vec![&value];
        operands.extend(compare.as_ref());
        for operand in operands {
            if type_of_graphics_expr(operand, &type_ctx, &mut self.types) != elem {
                let want = if elem == u32_id {
                    "u32"
                } else if elem == u64_id {
                    "u64"
                } else {
                    "i32"
                };
                return self.err(format!("{kw} value must be a {want}"));
            }
        }
        let stmt = IrStmt::Atomic {
            op,
            buf,
            index,
            value,
            compare,
            old,
        };
        Ok((stmt, elem))
    }

    fn gfx_discard(&mut self, ctx: &GfxCtx) -> Result<IrStmt, ParseError> {
        if !ctx.is_fragment {
            return self.err("`discard` is only available in fragment shaders");
        }
        self.eat(&Tok::Semi);
        Ok(IrStmt::Discard)
    }

    pub(super) fn parse_gfx_if(&mut self, ctx: &mut GfxCtx) -> Result<IrStmt, ParseError> {
        let cond = self.parse_g_expr(ctx)?;
        let then = self.parse_gfx_stmts(ctx)?;
        let else_ = if !self.eat_kw("else") {
            None
        } else if self.eat_kw("if") {
            Some(vec![self.parse_gfx_if(ctx)?])
        } else {
            Some(self.parse_gfx_stmts(ctx)?)
        };
        Ok(IrStmt::If { cond, then, else_ })
    }

    pub(super) fn parse_gfx_for(&mut self, ctx: &mut GfxCtx) -> Result<IrStmt, ParseError> {
        let var = self.ident()?;
        if !self.eat_kw("in") {
            return self.err("expected `in` in for-loop");
        }
        let lo = self.parse_g_expr(ctx)?;
        self.expect(&Tok::DotDot, "`..` in for-loop range")?;
        let hi = self.parse_g_expr(ctx)?;
        let u32_id = self.types.u32_id();
        let outer = ctx.renames.clone();
        let var = ctx.declare(var, u32_id);
        let body = self.parse_gfx_stmts(ctx)?;
        ctx.renames = outer;
        Ok(IrStmt::For { var, lo, hi, body })
    }

    pub(super) fn gfx_assign(
        &self,
        ctx: &GfxCtx,
        lhs: IrExpr,
        rhs: IrExpr,
    ) -> Result<IrStmt, ParseError> {
        match lhs {
            IrExpr::Local(name) if !ctx.arrays.contains(&name) => {
                Ok(IrStmt::AssignLocal { name, value: rhs })
            }
            IrExpr::BufferLoad { buf, index } => {
                if !ctx.buffers.get(&buf).is_some_and(|(writable, _)| *writable) {
                    return self.err(format!(
                        "`{buf}` is read-only; declare it `device mut buffer`"
                    ));
                }
                Ok(IrStmt::AssignBuffer {
                    buf,
                    index: *index,
                    value: rhs,
                })
            }
            _ => self.err("invalid assignment target; use a local or buf[i]"),
        }
    }
}
