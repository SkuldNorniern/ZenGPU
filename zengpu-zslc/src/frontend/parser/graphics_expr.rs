use super::*;

impl<'a> Parser<'a> {
    pub(super) fn parse_g_expr(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        self.parse_g_or(ctx)
    }

    /// Like `int_bin` in compute: an untyped literal takes the other side's `u64`, and other
    /// `u64` mixes are errors.
    fn g_int_bin(
        &mut self,
        ctx: &GfxCtx,
        op: IrBinOp,
        lhs: IrExpr,
        rhs: IrExpr,
    ) -> Result<IrExpr, ParseError> {
        let tc = ctx.type_ctx();
        let u64_id = self.types.u64_id();
        let lhs_ty = type_of_graphics_expr(&lhs, &tc, &mut self.types);
        let rhs_ty = type_of_graphics_expr(&rhs, &tc, &mut self.types);
        if lhs_ty != u64_id && rhs_ty != u64_id {
            return Ok(bin(op, lhs, rhs));
        }
        let (lhs, rhs) = (widen_u64_literal(lhs), widen_u64_literal(rhs));
        let lhs_ty = type_of_graphics_expr(&lhs, &tc, &mut self.types);
        let rhs_ty = type_of_graphics_expr(&rhs, &tc, &mut self.types);
        if lhs_ty != u64_id || rhs_ty != u64_id {
            return self
                .err("u64 operands must both be u64: write `1u64` or convert with `u64(x)`");
        }
        Ok(bin(op, lhs, rhs))
    }

    pub(super) fn parse_g_or(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        let mut lhs = self.parse_g_and(ctx)?;
        while self.eat(&Tok::OrOr) {
            let rhs = self.parse_g_and(ctx)?;
            lhs = bin(IrBinOp::Or, lhs, rhs);
        }
        Ok(lhs)
    }

    pub(super) fn parse_g_and(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        let mut lhs = self.parse_g_cmp(ctx)?;
        while self.eat(&Tok::AndAnd) {
            let rhs = self.parse_g_cmp(ctx)?;
            lhs = bin(IrBinOp::And, lhs, rhs);
        }
        Ok(lhs)
    }

    pub(super) fn parse_g_cmp(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        let lhs = self.parse_g_bitor(ctx)?;
        let op = match self.peek() {
            Some(Tok::Lt) => IrBinOp::Lt,
            Some(Tok::Le) => IrBinOp::Le,
            Some(Tok::Gt) => IrBinOp::Gt,
            Some(Tok::Ge) => IrBinOp::Ge,
            Some(Tok::EqEq) => IrBinOp::Eq,
            Some(Tok::Ne) => IrBinOp::Ne,
            _ => return Ok(lhs),
        };
        self.pos += 1;
        let rhs = self.parse_g_bitor(ctx)?;
        self.g_int_bin(ctx, op, lhs, rhs)
    }

    pub(super) fn parse_g_bitor(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        let mut lhs = self.parse_g_bitxor(ctx)?;
        while self.eat(&Tok::Pipe) {
            let rhs = self.parse_g_bitxor(ctx)?;
            lhs = self.g_int_bin(ctx, IrBinOp::BitOr, lhs, rhs)?;
        }
        Ok(lhs)
    }

    pub(super) fn parse_g_bitxor(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        let mut lhs = self.parse_g_bitand(ctx)?;
        while self.eat(&Tok::Caret) {
            let rhs = self.parse_g_bitand(ctx)?;
            lhs = self.g_int_bin(ctx, IrBinOp::BitXor, lhs, rhs)?;
        }
        Ok(lhs)
    }

    pub(super) fn parse_g_bitand(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        let mut lhs = self.parse_g_shift(ctx)?;
        while self.eat(&Tok::Amp) {
            let rhs = self.parse_g_shift(ctx)?;
            lhs = self.g_int_bin(ctx, IrBinOp::BitAnd, lhs, rhs)?;
        }
        Ok(lhs)
    }

    pub(super) fn parse_g_shift(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        let mut lhs = self.parse_g_add(ctx)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Shl) => IrBinOp::Shl,
                Some(Tok::Shr) => IrBinOp::Shr,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_g_add(ctx)?;
            lhs = bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    pub(super) fn parse_g_add(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        let mut lhs = self.parse_g_mul(ctx)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Plus) => IrBinOp::Add,
                Some(Tok::Minus) => IrBinOp::Sub,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_g_mul(ctx)?;
            lhs = self.g_int_bin(ctx, op, lhs, rhs)?;
        }
        Ok(lhs)
    }

    pub(super) fn parse_g_mul(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        let mut lhs = self.parse_g_unary(ctx)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Star) => IrBinOp::Mul,
                Some(Tok::Slash) => IrBinOp::Div,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_g_unary(ctx)?;
            lhs = self.g_int_bin(ctx, op, lhs, rhs)?;
        }
        Ok(lhs)
    }

    pub(super) fn parse_g_unary(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        if self.eat(&Tok::Minus) {
            return Ok(IrExpr::Neg(Box::new(self.parse_g_unary(ctx)?)));
        }
        if self.eat(&Tok::Tilde) {
            let inner = self.parse_g_unary(ctx)?;
            let ty = type_of_graphics_expr(&inner, &ctx.type_ctx(), &mut self.types);
            let ones = self.all_ones(ty)?;
            return Ok(bin(IrBinOp::BitXor, inner, ones));
        }
        self.parse_g_primary(ctx)
    }

    pub(super) fn parse_g_primary(&mut self, ctx: &GfxCtx) -> Result<IrExpr, ParseError> {
        match self.peek() {
            Some(Tok::Int(v)) => {
                let v = *v as u32;
                self.pos += 1;
                self.parse_g_postfix(ctx, IrExpr::LitU32(v))
            }
            Some(Tok::U64(v)) => {
                let v = *v;
                self.pos += 1;
                self.parse_g_postfix(ctx, IrExpr::LitU64(v))
            }
            Some(Tok::Float(v)) => {
                let v = *v;
                self.pos += 1;
                self.parse_g_postfix(ctx, IrExpr::LitF32(v))
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let e = self.parse_g_expr(ctx)?;
                self.expect(&Tok::RParen, "`)`")?;
                self.parse_g_postfix(ctx, e)
            }
            Some(Tok::LBracket) => {
                self.pos += 1;
                let mut elems = Vec::new();
                while !self.eat(&Tok::RBracket) {
                    elems.push(self.parse_g_expr(ctx)?);
                    self.eat(&Tok::Comma);
                    if self.peek().is_none() {
                        return self.err("unterminated array");
                    }
                }
                if elems.is_empty() {
                    return self.err("an array needs at least one element");
                }
                Ok(IrExpr::ArrayLit(elems))
            }
            Some(Tok::Ident(_)) => {
                let name = ctx.resolve(self.ident()?);
                let is_value = ctx.inputs.contains_key(&name) || ctx.locals.contains_key(&name);
                if !is_value && self.peek() == Some(&Tok::LParen) {
                    let call = self.parse_g_call(ctx, &name)?;
                    return self.parse_g_postfix(ctx, call);
                }
                if ctx.push_param.as_deref() == Some(name.as_str()) {
                    self.expect(&Tok::Dot, "`.field` on push parameter")?;
                    let field = self.ident()?;
                    if !ctx.scalars.contains_key(&field) {
                        return self.err(format!("push struct has no field `{field}`"));
                    }
                    return self.parse_g_postfix(ctx, IrExpr::ScalarParam(field));
                }
                let plain = ctx.textures.as_deref() == Some(name.as_str());
                if plain || ctx.texture_arrays.as_deref() == Some(name.as_str()) {
                    let sample = self.parse_g_sample(ctx, !plain)?;
                    if matches!(sample, IrExpr::SampleCompare { .. }) {
                        return Ok(sample);
                    }
                    return self.parse_g_postfix(ctx, sample);
                }
                if ctx.buffers.contains_key(&name) {
                    self.expect(&Tok::LBracket, "`[` to index a buffer")?;
                    let index = self.parse_g_expr(ctx)?;
                    self.expect(&Tok::RBracket, "`]`")?;
                    return Ok(IrExpr::BufferLoad {
                        buf: name,
                        index: Box::new(index),
                    });
                }
                let base = if ctx.inputs.contains_key(&name) {
                    IrExpr::Input(name)
                } else if ctx.arrays.contains(&name) {
                    self.expect(&Tok::LBracket, "`[` to index an array")?;
                    let index = self.parse_g_expr(ctx)?;
                    self.expect(&Tok::RBracket, "`]`")?;
                    IrExpr::Index {
                        array: name,
                        index: Box::new(index),
                    }
                } else if ctx.locals.contains_key(&name) {
                    IrExpr::Local(name)
                } else {
                    return self.err(format!("unknown identifier `{name}`"));
                };
                self.parse_g_postfix(ctx, base)
            }
            _ => self.err("expected an expression"),
        }
    }

    /// `arrays` picks the texture-array table: `.sample(uv, layer)`, `.sample_bias(uv, layer, bias)`
    /// and `.sample_level(uv, layer, lod)`. The layer rides as the third coordinate.
    fn parse_g_sample(&mut self, ctx: &GfxCtx, arrays: bool) -> Result<IrExpr, ParseError> {
        self.expect(&Tok::LBracket, "`[` to pick a texture slot")?;
        let index = self.parse_g_expr(ctx)?;
        self.expect(&Tok::RBracket, "`]`")?;
        self.expect(&Tok::Dot, "`.sample(uv)` on a texture")?;
        let method = self.ident()?;
        type Level = fn(Box<IrExpr>) -> MipLevel;
        let (level, compare): (Option<Level>, bool) = match method.as_str() {
            "sample" => (None, false),
            "sample_bias" if !ctx.is_fragment => {
                return self.err(
                    "`.sample_bias` needs a fragment shader; use `.sample_level` in a vertex shader",
                );
            }
            "sample_bias" => (Some(MipLevel::Bias), false),
            "sample_level" => (Some(MipLevel::Exact), false),
            "sample_compare" => (None, true),
            other => {
                return self.err(format!(
                    "unknown texture method `.{other}()`; use `.sample`, `.sample_bias`, `.sample_level` or `.sample_compare`"
                ));
            }
        };
        self.expect(&Tok::LParen, "`(`")?;
        let uv = self.parse_g_expr(ctx)?;
        if compare && arrays {
            return self.err("`.sample_compare` is not available on texture arrays");
        }
        if compare {
            self.expect(&Tok::Comma, "`,` before the depth reference")?;
            let depth = self.parse_g_expr(ctx)?;
            self.eat(&Tok::Comma);
            self.expect(&Tok::RParen, "`)`")?;
            ctx.compares.set(true);
            return Ok(IrExpr::SampleCompare {
                index: Box::new(index),
                uv: Box::new(uv),
                depth: Box::new(depth),
            });
        }
        let uv = if arrays {
            self.expect(&Tok::Comma, "`,` before the layer")?;
            let layer = self.parse_g_expr(ctx)?;
            IrExpr::Construct {
                ty: None,
                dim: 3,
                args: vec![
                    uv,
                    IrExpr::Builtin {
                        func: BuiltinFn::F32,
                        args: vec![layer],
                    },
                ],
            }
        } else {
            uv
        };
        let level = match level {
            Some(level) => {
                self.expect(&Tok::Comma, "`,` before the level or bias")?;
                level(Box::new(self.parse_g_expr(ctx)?))
            }
            None => MipLevel::Auto,
        };
        self.eat(&Tok::Comma);
        self.expect(&Tok::RParen, "`)`")?;
        Ok(IrExpr::Sample {
            index: Box::new(index),
            uv: Box::new(uv),
            level,
        })
    }

    pub(super) fn parse_g_postfix(
        &mut self,
        ctx: &GfxCtx,
        mut base: IrExpr,
    ) -> Result<IrExpr, ParseError> {
        while self.eat(&Tok::Dot) {
            let field = self.ident()?;
            if field == "extend" {
                self.expect(&Tok::LParen, "`(`")?;
                let arg = self.parse_g_expr(ctx)?;
                self.expect(&Tok::RParen, "`)`")?;
                base = IrExpr::Builtin {
                    func: BuiltinFn::Extend,
                    args: vec![base, arg],
                };
            } else {
                let Some(lanes) = swizzle_lanes(&field) else {
                    return self.err(format!(
                        "unknown field `.{field}`; use up to four of x/y/z/w or r/g/b/a"
                    ));
                };
                base = match lanes[..] {
                    [component] => IrExpr::FieldAccess {
                        base: Box::new(base),
                        component,
                    },
                    _ => IrExpr::Swizzle {
                        base: Box::new(base),
                        lanes,
                    },
                };
            }
        }
        Ok(base)
    }

    /// Component-wise builtins splat a scalar argument beside a vector to that vector's width.
    ///
    /// Backends then see matching argument types.
    fn spread_scalar_args(
        &mut self,
        ctx: &GfxCtx,
        func: BuiltinFn,
        args: Vec<IrExpr>,
    ) -> Vec<IrExpr> {
        if !matches!(
            func,
            BuiltinFn::Min
                | BuiltinFn::Max
                | BuiltinFn::Pow
                | BuiltinFn::Atan2
                | BuiltinFn::Clamp
                | BuiltinFn::Mix
                | BuiltinFn::Step
                | BuiltinFn::Smoothstep
        ) {
            return args;
        }
        let tcx = ctx.type_ctx();
        let vecs = [
            (self.types.vec_id(2), 2u8),
            (self.types.vec_id(3), 3),
            (self.types.vec_id(4), 4),
        ];
        let tys: Vec<TypeId> = args
            .iter()
            .map(|a| type_of_graphics_expr(a, &tcx, &mut self.types))
            .collect();
        let width = |ty: TypeId| vecs.iter().find(|(id, _)| *id == ty).map(|&(_, n)| n);
        let Some(dim) = tys.iter().find_map(|&ty| width(ty)) else {
            return args;
        };
        args.into_iter()
            .zip(tys)
            .map(|(a, ty)| match width(ty) {
                Some(_) => a,
                None => IrExpr::Construct {
                    ty: None,
                    dim,
                    args: vec![a],
                },
            })
            .collect()
    }

    pub(super) fn parse_g_call(&mut self, ctx: &GfxCtx, name: &str) -> Result<IrExpr, ParseError> {
        self.expect(&Tok::LParen, "`(`")?;
        let mut args = Vec::new();
        while !self.eat(&Tok::RParen) {
            args.push(self.parse_g_expr(ctx)?);
            self.eat(&Tok::Comma);
            if self.peek().is_none() {
                return self.err("unterminated call arguments");
            }
        }
        match name {
            "bitcast_i32" => {
                self.err("bitcast_i32 is compute-only: graphics i32 values come from buffer<i32>")
            }
            "dot" => {
                if args.len() != 2 {
                    return self.err("dot(a, b) takes exactly 2 args");
                }
                Ok(IrExpr::Builtin {
                    func: BuiltinFn::Dot,
                    args,
                })
            }
            "f32x2" | "f32x3" | "f32x4" => {
                let dim = match name {
                    "f32x2" => 2u8,
                    "f32x3" => 3,
                    _ => 4,
                };
                Ok(IrExpr::Construct {
                    ty: None,
                    dim,
                    args,
                })
            }
            _ => {
                let func = gfx_builtin_from_name(name).ok_or_else(|| ParseError {
                    msg: format!("unknown function `{name}`"),
                    at: self.span(),
                })?;
                if func == BuiltinFn::U64 {
                    if args.len() != 1 {
                        return self.err("u64() takes 1 arg");
                    }
                    let tcx = ctx.type_ctx();
                    let arg = type_of_graphics_expr(&args[0], &tcx, &mut self.types);
                    let ok = [
                        self.types.u32_id(),
                        self.types.i32_id(),
                        self.types.u64_id(),
                    ];
                    if !ok.contains(&arg) {
                        return self.err("u64(x) takes a u32, i32 or u64 value");
                    }
                }
                let args = self.spread_scalar_args(ctx, func, args);
                Ok(IrExpr::Builtin { func, args })
            }
        }
    }
}

/// Lanes picked by a swizzle like `.xy` or `.rgba`, or `None` otherwise.
///
/// Each swizzle uses one naming set (`xyzw` or `rgba`), as in WGSL and GLSL.
fn swizzle_lanes(field: &str) -> Option<Vec<u32>> {
    if field.is_empty() || field.len() > 4 {
        return None;
    }
    let lane = |c: char, set: &str| set.find(c).map(|i| i as u32);
    ["xyzw", "rgba"]
        .iter()
        .find_map(|set| field.chars().map(|c| lane(c, set)).collect())
}
