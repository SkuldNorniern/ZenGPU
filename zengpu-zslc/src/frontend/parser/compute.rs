use super::*;
use crate::ir::Occupancy;

/// Largest private array, in elements.
const MAX_PRIVATE_ARRAY: u32 = 1024;

impl<'a> Parser<'a> {
    /// At least one entry.
    pub(super) fn parse_items(&mut self) -> Result<Vec<Item>, ParseError> {
        if self.eat_kw("module") {
            self.ident()?;
            while self.eat(&Tok::Dot) {
                self.ident()?;
            }
        }

        self.parse_structs()?;
        let mut items: Vec<Item> = Vec::new();
        while items.is_empty() || self.peek().is_some() {
            if self.at_kw("push") {
                self.parse_push_block()?;
            } else if self.at_kw("fn") {
                self.parse_fn_item()?;
            } else if self.at_kw("struct") {
                self.skip_struct();
            } else {
                let item = self.parse_entry()?;
                if items.iter().any(|other| other.name == item.name) {
                    return Err(ParseError {
                        msg: format!("duplicate entry point `{}`", item.name),
                        at: Some(item.at),
                    });
                }
                items.push(item);
            }
        }
        Ok(items)
    }

    fn parse_entry(&mut self) -> Result<Item, ParseError> {
        let mut local_size = [1u32, 1, 1];
        let mut occupancy = Occupancy::default();
        let mut backends: Vec<Backend> = Vec::new();
        while self.eat(&Tok::At) {
            let name = self.ident()?;
            match name.as_str() {
                "workgroup_size" => {
                    self.expect(&Tok::LParen, "`(` after @workgroup_size")?;
                    local_size = self.parse_workgroup_size()?;
                    self.expect(&Tok::RParen, "`)`")?;
                }
                "launch_bounds" => {
                    self.expect(&Tok::LParen, "`(` after @launch_bounds")?;
                    occupancy.max_threads = Some(self.parse_hint_int("@launch_bounds")?);
                    self.expect(&Tok::RParen, "`)` closing @launch_bounds")?;
                }
                "min_blocks" => {
                    self.expect(&Tok::LParen, "`(` after @min_blocks")?;
                    occupancy.min_blocks = Some(self.parse_hint_int("@min_blocks")?);
                    self.expect(&Tok::RParen, "`)` closing @min_blocks")?;
                }
                "cu_mode" => occupancy.cu_mode = true,
                "waves_per_eu" => {
                    self.expect(&Tok::LParen, "`(` after @waves_per_eu")?;
                    let min = self.parse_hint_int("@waves_per_eu")?;
                    let max = if self.eat(&Tok::Comma) {
                        Some(self.parse_hint_int("@waves_per_eu")?)
                    } else {
                        None
                    };
                    if max.is_some_and(|m| m < min) {
                        return self.err("@waves_per_eu max must be >= min");
                    }
                    occupancy.waves_per_eu = Some((min, max));
                    self.expect(&Tok::RParen, "`)` closing @waves_per_eu")?;
                }
                "backends" => {
                    self.expect(&Tok::LParen, "`(` after @backends")?;
                    loop {
                        let b = self.ident()?;
                        let Some(backend) = Backend::from_name(&b) else {
                            return self.err(format!(
                                "unknown backend `{b}` in @backends; expected spirv, hip, cuda or metal"
                            ));
                        };
                        if !backends.contains(&backend) {
                            backends.push(backend);
                        }
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen, "`)` closing @backends")?;
                }
                other => {
                    return self.err_last(format!(
                        "unknown attribute `@{other}`; expected @workgroup_size, @launch_bounds, @waves_per_eu, @min_blocks, @cu_mode or @backends"
                    ));
                }
            }
        }

        if let Some(max) = occupancy.max_threads {
            let threads = local_size.iter().product::<u32>();
            if max < threads {
                return self.err(format!(
                    "@launch_bounds({max}) is smaller than the workgroup size ({threads} threads)"
                ));
            }
        }

        let mut vis = String::new();
        if self.eat_kw("pub") {
            vis.push_str("pub");
            if self.eat(&Tok::LParen) {
                vis = format!("pub({})", self.ident()?);
                self.expect(&Tok::RParen, "`)` after `pub(`")?;
            }
        }
        let stage = match self.peek() {
            Some(Tok::Ident(s)) if ["kernel", "vertex", "fragment"].contains(&s.as_str()) => {
                s.clone()
            }
            _ => return self.err("expected `kernel`, `vertex`, or `fragment`"),
        };
        self.pos += 1;
        let at = self.span().unwrap_or_default();
        let name = self.ident()?;
        let mut structs = Vec::new();
        let shader = if stage == "kernel" {
            let mut m;
            (m, structs) = self.parse_kernel_rest(name.clone(), local_size, occupancy)?;
            m.backends = backends;
            Shader::Compute(m)
        } else {
            let mut m = self.parse_graphics_rest(stage == "fragment")?;
            m.backends = backends;
            Shader::Graphics(m)
        };
        Ok(Item {
            name,
            vis,
            at,
            shader,
            structs,
        })
    }

    pub(super) fn parse_kernel_rest(
        &mut self,
        name: String,
        local_size: [u32; 3],
        occupancy: Occupancy,
    ) -> Result<(Module, Vec<StructUse>), ParseError> {
        let mut ctx = Ctx {
            buffers: HashMap::new(),
            scalars: HashMap::new(),
            bare: HashSet::new(),
            push_param: None,
            id_param: None,
            locals: HashMap::new(),
            locals_order: Vec::new(),
            renames: HashMap::new(),
            shadows: 0,
            shared: HashMap::new(),
            shared_order: Vec::new(),
            textures: HashMap::new(),
            structs: HashMap::new(),
        };
        let params = self.parse_params(&mut ctx)?;
        let body = self.parse_block(&mut ctx)?;
        let mut structs: Vec<_> = ctx
            .structs
            .iter()
            .filter(|(_, symbol)| symbol.kind != StructKind::Local)
            .map(|(name, symbol)| StructUse {
                name: name.clone(),
                of: symbol.def.name.clone(),
                words: symbol.def.words,
            })
            .collect();
        structs.sort_by(|a, b| a.name.cmp(&b.name));

        let params = params
            .into_iter()
            .map(|p| Param {
                name: p.name,
                kind: match p.kind {
                    PendingParamKind::Buffer { elem, mutability } => {
                        ParamKind::Buffer { elem, mutability }
                    }
                    PendingParamKind::Scalar(ty) => ParamKind::Scalar(ty),
                    PendingParamKind::Texture => ParamKind::Texture,
                    PendingParamKind::Image => ParamKind::Image,
                },
            })
            .collect();

        let shared = ctx
            .shared_order
            .iter()
            .map(|name| SharedDecl {
                name: name.clone(),
                elem: ctx.shared[name].elem,
                len: ctx.shared[name].len,
                view_of: ctx.shared[name].view_of.clone(),
            })
            .collect();

        let locals = ctx.locals_order;

        let body: Vec<IrStmt> = body
            .iter()
            .map(|s| resolve_construct_types_stmt(s, &mut self.types))
            .collect();

        let module = Module {
            entry: Entry {
                name,
                kind: EntryKind::Compute {
                    local_size,
                    occupancy,
                },
                params,
                shared,
                locals,
                body,
            },
            types: self.types.clone(),
            backends: Vec::new(),
        };
        Ok((module, structs))
    }

    fn parse_hint_int(&mut self, attr: &str) -> Result<u32, ParseError> {
        match self.peek() {
            Some(Tok::Int(v)) if *v >= 1 && *v <= u32::MAX as u64 => {
                let v = *v as u32;
                self.pos += 1;
                Ok(v)
            }
            _ => self.err(format!("{attr} expects a positive integer")),
        }
    }

    pub(super) fn parse_workgroup_size(&mut self) -> Result<[u32; 3], ParseError> {
        let mut dims = [1u32, 1, 1];
        let mut i = 0;
        loop {
            match self.peek() {
                Some(Tok::Int(v)) => {
                    if i < 3 {
                        dims[i] = *v as u32;
                    }
                    i += 1;
                    self.pos += 1;
                }
                _ => return self.err("expected workgroup size integer"),
            }
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        Ok(dims)
    }

    pub(super) fn parse_push_block(&mut self) -> Result<(), ParseError> {
        self.eat_kw("push");
        let name = self.ident()?;
        self.expect(&Tok::LBrace, "`{` after push name")?;
        let mut fields = Vec::new();
        while !self.eat(&Tok::RBrace) {
            let field = self.ident()?;
            self.expect(&Tok::Colon, "`:` after field name")?;
            let ty = self.parse_any_type()?;
            fields.push((field, ty));
            self.eat(&Tok::Comma);
            if self.peek().is_none() {
                return self.err("unterminated push block");
            }
        }
        self.pushes.insert(name, fields);
        Ok(())
    }

    /// Scalar-only helper: no buffers, shared, global_id or push. May call earlier `fn`s.
    pub(super) fn parse_fn_item(&mut self) -> Result<(), ParseError> {
        self.eat_kw("fn");
        let name = self.ident()?;
        if self.functions.contains_key(&name) || self.pushes.contains_key(&name) {
            return self.err(format!("duplicate symbol `{name}`"));
        }
        self.expect(&Tok::LParen, "`(` after fn name")?;
        let mut ctx = Ctx {
            buffers: HashMap::new(),
            scalars: HashMap::new(),
            bare: HashSet::new(),
            push_param: None,
            id_param: None,
            locals: HashMap::new(),
            locals_order: Vec::new(),
            renames: HashMap::new(),
            shadows: 0,
            shared: HashMap::new(),
            shared_order: Vec::new(),
            textures: HashMap::new(),
            structs: HashMap::new(),
        };
        let mut params = Vec::new();
        while !self.eat(&Tok::RParen) {
            let is_out = self.eat_kw("out");
            let pname = self.ident()?;
            if ctx.locals.contains_key(&pname) {
                return self.err(format!("duplicate parameter `{pname}`"));
            }
            self.expect(&Tok::Colon, "`:` after fn parameter name")?;
            let ty = if self.at_kw("frag") {
                self.parse_frag_type()?
            } else {
                self.parse_scalar_type()?
            };
            ctx.locals.insert(pname.clone(), ty);
            params.push(FnParamDef {
                name: pname,
                is_out,
                ty,
            });
            self.eat(&Tok::Comma);
            if self.peek().is_none() {
                return self.err("unterminated fn parameter list");
            }
        }
        let body = self.parse_block(&mut ctx)?;
        self.functions.insert(
            name,
            FunctionDef {
                params,
                locals: ctx.locals_order,
                body,
            },
        );
        Ok(())
    }

    pub(super) fn parse_params(&mut self, ctx: &mut Ctx) -> Result<Vec<PendingParam>, ParseError> {
        self.expect(&Tok::LParen, "`(` after kernel name")?;
        let mut params = Vec::new();
        while !self.eat(&Tok::RParen) {
            let name = self.ident()?;
            if ctx.bare.contains(&name)
                || ctx.buffers.contains_key(&name)
                || ctx.textures.contains_key(&name)
                || ctx.structs.contains_key(&name)
            {
                return self.err_last(format!("duplicate parameter `{name}`"));
            }
            self.expect(&Tok::Colon, "`:` after param name")?;
            self.parse_param_type(ctx, &name, &mut params)?;
            self.eat(&Tok::Comma);
            if self.peek().is_none() {
                return self.err("unterminated parameter list");
            }
        }
        Ok(params)
    }

    pub(super) fn parse_block(&mut self, ctx: &mut Ctx) -> Result<Vec<IrStmt>, ParseError> {
        self.expect(&Tok::LBrace, "`{`")?;
        let outer = ctx.renames.clone();
        let mut stmts = Vec::new();
        while !self.eat(&Tok::RBrace) {
            if self.peek().is_none() {
                return self.err("unterminated block");
            }
            if self.eat_kw("shared") {
                self.parse_shared(ctx)?;
            } else if self.eat_kw("view") {
                self.parse_view(ctx)?;
            } else {
                stmts.extend(self.parse_stmt(ctx)?);
            }
        }
        ctx.renames = outer;
        Ok(stmts)
    }

    pub(super) fn parse_shared(&mut self, ctx: &mut Ctx) -> Result<(), ParseError> {
        let name = self.ident()?;
        self.expect(&Tok::Colon, "`:` after shared name")?;
        if !self.eat_kw("array") {
            return self.err("shared declarations require `array<T, N>`");
        }
        self.expect(&Tok::Lt, "`<` in array<T, N>")?;
        let def = self.eat_struct();
        let elem = match &def {
            Some(def) => def.word,
            None => self.parse_buffer_elem_type()?,
        };
        if elem == self.types.u64_id() {
            return self.err("shared arrays of u64 are not supported");
        }
        self.expect(&Tok::Comma, "`,` in array<T, N>")?;
        let len = match self.peek() {
            Some(Tok::Int(v)) if *v > 0 && *v <= u32::MAX as u64 => {
                let len = *v as u32;
                self.pos += 1;
                len
            }
            _ => return self.err("shared array length must be a positive u32 literal"),
        };
        self.expect(&Tok::Gt, "`>` in array<T, N>")?;
        let len = match &def {
            Some(def) => len.checked_mul(def.words),
            None => Some(len),
        };
        let Some(len) = len else {
            return self.err("shared array is too large");
        };
        if ctx.shared.contains_key(&name)
            || ctx.buffers.contains_key(&name)
            || ctx.locals.contains_key(&name)
            || ctx.structs.contains_key(&name)
        {
            return self.err(format!("duplicate symbol `{name}`"));
        }
        if let Some(def) = def {
            let kind = StructKind::Shared;
            ctx.structs.insert(name.clone(), StructSymbol { def, kind });
        }
        ctx.shared_order.push(name.clone());
        ctx.shared.insert(
            name.clone(),
            PendingShared {
                elem,
                len,
                view_of: None,
            },
        );
        Ok(())
    }

    /// `view name: array<T> = base` reinterprets `base`'s bytes as `T` (u32, u32x2, u32x4, i32, f32, f16). Length
    /// is base bytes / sizeof(T), which must divide evenly.
    pub(super) fn parse_view(&mut self, ctx: &mut Ctx) -> Result<(), ParseError> {
        let name = self.ident()?;
        self.expect(&Tok::Colon, "`:` after view name")?;
        if !self.eat_kw("array") {
            return self.err("view declarations require `array<T>`");
        }
        self.expect(&Tok::Lt, "`<` in array<T>")?;
        let elem = self.parse_buffer_elem_type()?;
        self.expect(&Tok::Gt, "`>` in array<T>")?;
        self.expect(&Tok::Eq, "`=` in view declaration")?;
        let base = self.ident()?;
        let Some(base_decl) = ctx.shared.get(&base) else {
            return self.err(format!("`{base}` is not a shared array"));
        };
        if base_decl.view_of.is_some() {
            return self.err(format!(
                "`{base}` is a view; views of views are not supported"
            ));
        }
        let (base_elem, base_len) = (base_decl.elem, base_decl.len);
        let Some(base_bytes) = storage_byte_size(&self.types, base_elem) else {
            return self.err(format!(
                "`{base}` has an element type that cannot be viewed"
            ));
        };
        let view_bytes = match u32_vec_lanes(&self.types, elem) {
            Some(lanes) => 4 * u32::from(lanes),
            None if elem == self.types.u32_id() => 4,
            None => match storage_elem(&self.types, elem) {
                Some(StorageElem::F32 | StorageElem::I32) => 4,
                Some(StorageElem::F16) => 2,
                _ => {
                    return self.err(
                        "views are array<u32>, array<u32x2>, array<u32x4>, array<i32>, array<f32> or array<f16>",
                    );
                }
            },
        };
        let total = u64::from(base_len) * u64::from(base_bytes);
        if total % u64::from(view_bytes) != 0 {
            return self.err(format!(
                "view `{name}`: the {total}-byte base `{base}` is not a whole number of {view_bytes}-byte elements"
            ));
        }
        if ctx.shared.contains_key(&name)
            || ctx.buffers.contains_key(&name)
            || ctx.locals.contains_key(&name)
        {
            return self.err(format!("duplicate symbol `{name}`"));
        }
        ctx.shared_order.push(name.clone());
        ctx.shared.insert(
            name,
            PendingShared {
                elem,
                len: (total / u64::from(view_bytes)) as u32,
                view_of: Some(base),
            },
        );
        Ok(())
    }

    pub(super) fn parse_stmt(&mut self, ctx: &mut Ctx) -> Result<Vec<IrStmt>, ParseError> {
        if self.eat_kw("let") {
            if let Some(stmts) = self.parse_struct_let(ctx)? {
                return Ok(stmts);
            }
            return Ok(vec![self.parse_let(ctx)?]);
        }
        if self.eat_kw("if") {
            return self.parse_if(ctx);
        }
        if self.eat_kw("for") {
            return Ok(vec![self.parse_for(ctx)?]);
        }
        if self.eat_kw("barrier") {
            self.expect(&Tok::LParen, "`(` after barrier")?;
            self.expect(&Tok::RParen, "`)` after barrier(")?;
            return Ok(vec![IrStmt::Barrier]);
        }
        if self.eat_kw("shared_barrier") {
            self.expect(&Tok::LParen, "`(` after shared_barrier")?;
            self.expect(&Tok::RParen, "`)` after shared_barrier(")?;
            return Ok(vec![IrStmt::SharedBarrier]);
        }
        if self.eat_kw("device_fence") {
            self.expect(&Tok::LParen, "`(` after device_fence")?;
            self.expect(&Tok::RParen, "`)` after device_fence(")?;
            return Ok(vec![IrStmt::DeviceFence]);
        }
        if self.eat_kw("frag_store") {
            return Ok(vec![self.parse_frag_store(ctx)?]);
        }
        if self.eat_kw("copy_async") {
            return Ok(vec![self.parse_copy_async(ctx)?]);
        }
        if self.eat_kw("copy_async_commit") {
            self.expect(&Tok::LParen, "`(` after copy_async_commit")?;
            self.expect(&Tok::RParen, "`)` after copy_async_commit(")?;
            return Ok(vec![IrStmt::CopyAsyncCommit]);
        }
        if self.eat_kw("copy_async_wait") {
            self.expect(&Tok::LParen, "`(` after copy_async_wait")?;
            let groups = match self.peek() {
                Some(Tok::Int(v)) if *v <= u32::MAX as u64 => *v as u32,
                _ => return self.err("copy_async_wait takes a u32 literal"),
            };
            self.pos += 1;
            self.expect(&Tok::RParen, "`)` after copy_async_wait(N")?;
            return Ok(vec![IrStmt::CopyAsyncWait(groups)]);
        }
        if let Some((kw, op)) = self.eat_atomic_kw() {
            let (buf, index, value, compare, _) = self.parse_atomic(ctx, kw, op)?;
            return Ok(vec![IrStmt::Atomic {
                op,
                buf,
                index,
                value,
                compare,
                old: None,
            }]);
        }

        if let Some(Tok::Ident(name)) = self.peek()
            && let Some(&storage) = ctx.textures.get(name)
            && matches!(self.toks.get(self.pos + 1).map(|t| &t.tok), Some(Tok::Dot))
            && matches!(
                self.toks.get(self.pos + 2).map(|t| &t.tok),
                Some(Tok::Ident(m)) if m == "store"
            )
        {
            let image = name.clone();
            if !storage {
                return self.err(format!(
                    "`{image}` is a texture, which only reads; declare it `image` to store"
                ));
            }
            self.pos += 3;
            let (u, f) = (self.types.u32_id(), self.types.f32_id());
            let args = self.parse_texel_args(ctx, "store", &[u, u, f, f, f, f])?;
            return Ok(vec![IrStmt::ImageStore { image, args }]);
        }
        if let Some(Tok::Ident(name)) = self.peek() {
            let name = name.clone();
            if self.functions.contains_key(&name) {
                return self.parse_fn_call_stmt(&name, ctx);
            }
        }
        if let Some(place) = self.parse_place(ctx)? {
            return self.parse_place_assign(ctx, place);
        }
        let lhs = self.parse_expr(ctx)?;
        if self.eat(&Tok::Eq) {
            let rhs = self.parse_expr(ctx)?;
            let stmt = match lhs {
                IrExpr::Local(name) => {
                    let rhs = match ctx.locals.get(&name).copied() {
                        Some(local_ty) => self.frag_load_for(ctx, rhs, local_ty),
                        None => rhs,
                    };
                    self.check_frag_assign(ctx, &name, &rhs)?;
                    let mut rhs = rhs;
                    if let Some(&local_ty) = ctx.locals.get(&name) {
                        rhs = self.literal_as(rhs, local_ty);
                        let u64_id = self.types.u64_id();
                        let rhs_ty = type_of_compute_expr(&rhs, &ctx.type_ctx(), &mut self.types);
                        if (local_ty == u64_id || rhs_ty == u64_id) && rhs_ty != local_ty {
                            return self
                                .err(format!("assignment to `{name}` must keep its u64 type"));
                        }
                        let f64_id = self.types.f64_id();
                        if (local_ty == f64_id || rhs_ty == f64_id) && rhs_ty != local_ty {
                            return self
                                .err(format!("assignment to `{name}` must keep its f64 type"));
                        }
                        if (u32_vec_lanes(&self.types, local_ty).is_some()
                            || u32_vec_lanes(&self.types, rhs_ty).is_some())
                            && rhs_ty != local_ty
                        {
                            return self.err(format!(
                                "assignment to `{name}` has a different vector type"
                            ));
                        }
                    }
                    IrStmt::AssignLocal { name, value: rhs }
                }
                IrExpr::BufferLoad { buf, index } => {
                    let Some(buffer) = ctx.buffers.get(&buf).copied() else {
                        return self.err(format!("`{buf}` is not a device buffer"));
                    };
                    if !buffer.writable {
                        return self.err(format!(
                            "`{buf}` is read-only; declare it `device mut buffer`"
                        ));
                    }
                    let bf16_id = self.types.bf16_id();
                    let f16_id = self.types.f16_id();
                    let f32_id = self.types.f32_id();
                    let i8_id = self.types.intern(i8_type());
                    let u8_id = self.types.intern(u8_type());
                    let rhs = self.literal_as(rhs, buffer.elem);
                    let expected = if buffer.elem == bf16_id || buffer.elem == f16_id {
                        f32_id
                    } else if buffer.elem == i8_id {
                        self.types.i32_id()
                    } else if buffer.elem == u8_id {
                        self.types.u32_id()
                    } else {
                        buffer.elem
                    };
                    if type_of_compute_expr(&rhs, &ctx.type_ctx(), &mut self.types) != expected {
                        return self.err(format!(
                            "assignment to buffer<{}> has incompatible value type",
                            buffer_elem_name(buffer.elem, &self.types)
                        ));
                    }
                    IrStmt::AssignBuffer {
                        buf,
                        index: *index,
                        value: rhs,
                    }
                }
                IrExpr::SharedLoad { name, index } => {
                    let Some(elem) = ctx.shared.get(&name).map(|d| d.elem) else {
                        return self.err(format!("`{name}` is not a declared shared array"));
                    };
                    let expected = storage_value_type(&mut self.types, elem);
                    let rhs = self.literal_as(rhs, expected);
                    if type_of_compute_expr(&rhs, &ctx.type_ctx(), &mut self.types) != expected {
                        return self.err(format!(
                            "assignment to shared array<{}> has incompatible value type",
                            buffer_elem_name(elem, &self.types)
                        ));
                    }
                    IrStmt::AssignShared {
                        name,
                        index: *index,
                        value: rhs,
                    }
                }
                IrExpr::Index { array, index } => {
                    let elem = ctx
                        .locals
                        .get(&array)
                        .and_then(|&t| private_array(&self.types, t));
                    let Some((elem, _)) = elem else {
                        return self.err(format!("`{array}` is not a private array"));
                    };
                    let rhs = self.literal_as(rhs, elem);
                    if type_of_compute_expr(&rhs, &ctx.type_ctx(), &mut self.types) != elem {
                        return self.err(format!(
                            "assignment to `{array}` has a different element type"
                        ));
                    }
                    IrStmt::AssignIndex {
                        array,
                        index: *index,
                        value: rhs,
                    }
                }
                _ => {
                    return self.err(
                        "invalid assignment target; use a local, buffer[i], shared[i] or array[i]",
                    );
                }
            };
            Ok(vec![stmt])
        } else {
            Ok(vec![IrStmt::Eval(lhs)])
        }
    }

    /// Inlines a user `fn` call at the current statement: `in` args bind to fresh locals, `out`
    /// args alias the caller's local, and the body's locals are renamed fresh.
    pub(super) fn parse_fn_call_stmt(
        &mut self,
        name: &str,
        ctx: &mut Ctx,
    ) -> Result<Vec<IrStmt>, ParseError> {
        self.pos += 1;
        self.expect(&Tok::LParen, "`(` after function name")?;
        let params = self.functions[name].params.clone();
        self.call_counter += 1;
        let call_id = self.call_counter;
        let mut rename: HashMap<String, String> = HashMap::new();
        let mut prelude: Vec<IrStmt> = Vec::new();
        for (index, param) in params.iter().enumerate() {
            if index > 0 {
                self.expect(&Tok::Comma, "`,` between function call arguments")?;
            }
            if param.is_out {
                let arg_name = ctx.resolve(self.ident()?);
                let Some(&arg_ty) = ctx.locals.get(&arg_name) else {
                    return self.err(format!(
                        "`{arg_name}` is not a declared local; `out` arguments must be a pre-declared local variable"
                    ));
                };
                if arg_ty != param.ty {
                    return self.err(format!(
                        "`out` argument `{arg_name}` does not match parameter `{}`'s type",
                        param.name
                    ));
                }
                rename.insert(param.name.clone(), arg_name);
            } else {
                let arg_expr = self.parse_expr(ctx)?;
                let arg_expr = self.literal_as(arg_expr, param.ty);
                if type_of_compute_expr(&arg_expr, &ctx.type_ctx(), &mut self.types) != param.ty {
                    return self.err(format!(
                        "argument for parameter `{}` has the wrong type",
                        param.name
                    ));
                }
                let fresh = format!("__call{call_id}_{}", param.name);
                ctx.locals.insert(fresh.clone(), param.ty);
                ctx.locals_order.push((fresh.clone(), param.ty));
                prelude.push(IrStmt::Let {
                    name: fresh.clone(),
                    init: arg_expr,
                });
                rename.insert(param.name.clone(), fresh);
            }
        }
        self.expect(&Tok::RParen, "`)` after function call arguments")?;

        let def_locals = self.functions[name].locals.clone();
        for (local_name, ty) in &def_locals {
            let fresh = format!("__call{call_id}_{local_name}");
            ctx.locals.insert(fresh.clone(), *ty);
            ctx.locals_order.push((fresh.clone(), *ty));
            rename.insert(local_name.clone(), fresh);
        }

        let inlined: Vec<IrStmt> = self.functions[name]
            .body
            .iter()
            .map(|stmt| rename_stmt(stmt, &rename))
            .collect();
        prelude.extend(inlined);
        Ok(prelude)
    }

    /// `copy_async(shared, dst_index, buffer, src_index[, keep])` after its keyword.
    fn parse_copy_async(&mut self, ctx: &mut Ctx) -> Result<IrStmt, ParseError> {
        self.expect(&Tok::LParen, "`(` after copy_async")?;
        let dst = self.ident()?;
        let Some(dst_elem) = ctx.shared.get(&dst).map(|s| s.elem) else {
            return self.err(format!("copy_async: `{dst}` is not a shared array or view"));
        };
        self.expect(&Tok::Comma, "`,` after copy_async destination")?;
        let dst_index = self.parse_copy_index(ctx)?;
        self.expect(&Tok::Comma, "`,` before copy_async source")?;
        let src = self.ident()?;
        let Some(src_elem) = ctx.buffers.get(&src).map(|b| b.elem) else {
            return self.err(format!("copy_async: `{src}` is not a buffer param"));
        };
        self.expect(&Tok::Comma, "`,` after copy_async source")?;
        let src_index = self.parse_copy_index(ctx)?;
        let keep = if self.eat(&Tok::Comma) {
            let keep = self.parse_expr(ctx)?;
            let bool_id = self.types.bool_id();
            if type_of_compute_expr(&keep, &ctx.type_ctx(), &mut self.types) != bool_id {
                return self.err("copy_async: keep must be a bool expression");
            }
            Some(keep)
        } else {
            None
        };
        self.expect(&Tok::RParen, "`)` after copy_async arguments")?;
        let sized = matches!(storage_byte_size(&self.types, src_elem), Some(4 | 8 | 16));
        if dst_elem != src_elem || !sized {
            return self.err(format!(
                "copy_async: `{dst}` and `{src}` need the same element type of 4, 8 or 16 bytes"
            ));
        }
        Ok(IrStmt::CopyAsync {
            dst,
            dst_index,
            src,
            src_index,
            keep,
        })
    }

    fn parse_copy_index(&mut self, ctx: &mut Ctx) -> Result<IrExpr, ParseError> {
        let index = self.parse_expr(ctx)?;
        let ty = type_of_compute_expr(&index, &ctx.type_ctx(), &mut self.types);
        if ty != self.types.u32_id() && ty != self.types.i32_id() {
            return self.err("copy_async: index must be a u32 or i32 expression");
        }
        Ok(index)
    }

    pub(super) fn eat_atomic_kw(&mut self) -> Option<(&'static str, AtomicOp)> {
        ATOMIC_KWS.into_iter().find(|(kw, _)| self.eat_kw(kw))
    }

    /// `atomic_*(buffer, index, value)` after its keyword. `atomic_compare_exchange` takes
    /// `(buffer, index, expected, desired)`. Returns the buffer, index, operand, expected value,
    /// and the buffer's element type.
    #[allow(clippy::type_complexity)]
    fn parse_atomic(
        &mut self,
        ctx: &mut Ctx,
        kw: &str,
        op: AtomicOp,
    ) -> Result<(String, IrExpr, IrExpr, Option<IrExpr>, TypeId), ParseError> {
        self.expect(&Tok::LParen, "`(` after atomic")?;
        // a struct's field, or a buffer and an index
        let field = match self.parse_place(ctx)? {
            Some(place) => Some(self.atomic_place(&place)?),
            None => None,
        };
        let (buf, index, symbol) = match field {
            Some((buf, index, symbol)) => (buf, index, Some(symbol)),
            None => {
                let buf = self.ident()?;
                self.expect(&Tok::Comma, "`,` after atomic buffer")?;
                let index = self.parse_expr(ctx)?;
                let symbol = ctx.buffers.get(&buf).copied();
                (buf, index, symbol)
            }
        };
        self.expect(&Tok::Comma, "`,` after atomic index")?;
        let first = self.parse_expr(ctx)?;
        let (value, compare) = if op == AtomicOp::CompareExchange {
            self.expect(&Tok::Comma, "`,` after the expected value")?;
            (self.parse_expr(ctx)?, Some(first))
        } else {
            (first, None)
        };
        self.expect(&Tok::RParen, "`)` after atomic arguments")?;
        let Some(buffer) = symbol else {
            return self.err(format!("`{buf}` is not a device buffer"));
        };
        if !buffer.writable {
            return self.err(format!(
                "`{buf}` is not a mutable device buffer; declare it `device mut buffer`"
            ));
        }
        let f32_id = self.types.f32_id();
        let u32_id = self.types.u32_id();
        let i32_id = self.types.i32_id();
        let u64_id = self.types.u64_id();
        let elem_ok = if op == AtomicOp::Add {
            [f32_id, u32_id, i32_id, u64_id].contains(&buffer.elem)
        } else {
            [u32_id, i32_id, u64_id].contains(&buffer.elem)
        };
        if !elem_ok {
            return self.err(if op == AtomicOp::Add {
                "atomic_add requires buffer<f32>, buffer<u32>, buffer<i32> or buffer<u64>"
            } else {
                "this atomic requires buffer<u32>, buffer<i32> or buffer<u64>"
            });
        }
        let (value, compare) = if buffer.elem == u64_id {
            (widen_u64_literal(value), compare.map(widen_u64_literal))
        } else {
            (value, compare)
        };
        let index_ty = type_of_compute_expr(&index, &ctx.type_ctx(), &mut self.types);
        if index_ty != u32_id && index_ty != f32_id {
            return self.err(format!("{kw} index must be a u32- or f32-typed expression"));
        }
        // f32 buffers take f32 values; integer buffers take either integer type, converted.
        let elem = buffer.elem;
        let fits = |ty: TypeId| {
            if elem == f32_id {
                ty == f32_id
            } else if elem == u64_id {
                ty == u64_id
            } else {
                ty == u32_id || ty == i32_id
            }
        };
        let value_ty = type_of_compute_expr(&value, &ctx.type_ctx(), &mut self.types);
        let mut ok = fits(value_ty);
        if let Some(compare) = &compare {
            let cmp_ty = type_of_compute_expr(compare, &ctx.type_ctx(), &mut self.types);
            ok = ok && fits(cmp_ty);
        }

        if !ok {
            return self.err(format!(
                "{kw} value must match the buffer: f32 for buffer<f32>, u64 for buffer<u64>, an integer otherwise"
            ));
        }
        Ok((buf, index, value, compare, buffer.elem))
    }

    pub(super) fn parse_let(&mut self, ctx: &mut Ctx) -> Result<IrStmt, ParseError> {
        let name = self.ident()?;
        if ctx.shared.contains_key(&name) {
            return self.err(format!("`{name}` is already a shared array"));
        }
        let annot = if !self.eat(&Tok::Colon) {
            None
        } else if self.eat_kw("array") {
            let ty = self.parse_private_array_type()?;
            if self.peek() == Some(&Tok::Eq) {
                return self.err("private arrays start zeroed; assign elements after the `let`");
            }
            let name = ctx.declare(name, ty);
            return Ok(IrStmt::Let {
                name,
                init: IrExpr::ArrayLit(Vec::new()),
            });
        } else if self.at_kw("frag") {
            Some(self.parse_frag_type()?)
        } else if self.at_kw("u32x2") || self.at_kw("u32x4") {
            Some(self.parse_buffer_elem_type()?)
        } else {
            Some(self.parse_scalar_type()?)
        };
        self.expect(&Tok::Eq, "`=` in let binding")?;
        if let Some((kw, op)) = self.eat_atomic_kw() {
            let (buf, index, value, compare, elem) = self.parse_atomic(ctx, kw, op)?;
            if annot.is_some_and(|ty| ty != elem) {
                return self.err(format!("{kw} hands back the buffer's element type"));
            }
            let name = ctx.declare(name, elem);
            return Ok(IrStmt::Atomic {
                op,
                buf,
                index,
                value,
                compare,
                old: Some(name),
            });
        }

        let init = self.parse_expr(ctx)?;
        let u64_id = self.types.u64_id();
        let init = match annot {
            Some(ty) => {
                let init = self.literal_as(init, ty);
                self.frag_load_for(ctx, init, ty)
            }
            None => init,
        };
        let is_zero_acc = matches!(
            init,
            IrExpr::Builtin {
                func: BuiltinFn::FragZeroAcc,
                ..
            }
        );
        let ty = match annot {
            Some(ty) => {
                let init_ty = type_of_compute_expr(&init, &ctx.type_ctx(), &mut self.types);
                let is_frag = frag_parts(&self.types, ty).is_some();
                if is_frag && !is_zero_acc && init_ty != ty {
                    return self.err("let initializer does not match the frag annotation");
                }
                if u32_vec_lanes(&self.types, ty).is_some() && init_ty != ty {
                    return self.err("let initializer does not match the vector annotation");
                }
                if ty == u64_id && init_ty != u64_id {
                    return self.err("let initializer must be u64 for a u64 annotation");
                }
                let f64_id = self.types.f64_id();
                if (ty == f64_id || init_ty == f64_id) && init_ty != ty {
                    return self.err("let initializer must be f64 for an f64 annotation");
                }
                ty
            }
            None if is_zero_acc => {
                return self.err("frag_zero_acc() needs a frag<…, acc> annotation on its let");
            }
            None => type_of_compute_expr(&init, &ctx.type_ctx(), &mut self.types),
        };
        let name = ctx.declare(name, ty);
        Ok(IrStmt::Let { name, init })
    }

    /// `<T, N>` after `array` in a `let`: a zeroed private array of f32, u32 or i32.
    fn parse_private_array_type(&mut self) -> Result<TypeId, ParseError> {
        self.expect(&Tok::Lt, "`<` in array<T, N>")?;
        let element = self.parse_scalar_type()?;
        self.expect(&Tok::Comma, "`,` in array<T, N>")?;
        let Some(&Tok::Int(len)) = self.peek() else {
            return self.err("private array length must be a literal");
        };
        self.pos += 1;
        self.expect(&Tok::Gt, "`>` in array<T, N>")?;
        self.private_array_of(element, len.try_into().unwrap_or(u32::MAX))
    }

    pub(super) fn private_array_of(
        &mut self,
        element: TypeId,
        len: u32,
    ) -> Result<TypeId, ParseError> {
        let (f32_id, f64_id, u32_id, i32_id) = (
            self.types.f32_id(),
            self.types.f64_id(),
            self.types.u32_id(),
            self.types.i32_id(),
        );
        if ![f32_id, f64_id, u32_id, i32_id].contains(&element) {
            return self.err("private arrays hold f32, f64, u32 or i32");
        }
        if !(1..=MAX_PRIVATE_ARRAY).contains(&len) {
            return self.err(format!(
                "private arrays hold 1 to {MAX_PRIVATE_ARRAY} elements"
            ));
        }
        Ok(self.types.intern(Type::Array {
            element,
            length: ArrayLen::Const(len),
        }))
    }

    /// Only the taken branch where literals decide the condition. Its locals have names of their
    /// own by now, so it needs no scope.
    pub(super) fn parse_if(&mut self, ctx: &mut Ctx) -> Result<Vec<IrStmt>, ParseError> {
        let cond = self.parse_expr(ctx)?;
        let then = self.parse_block(ctx)?;
        let else_ = if self.eat_kw("else") {
            Some(self.parse_block(ctx)?)
        } else {
            None
        };
        Ok(match decided(&cond) {
            Some(true) => then,
            Some(false) => else_.unwrap_or_default(),
            None => vec![IrStmt::If { cond, then, else_ }],
        })
    }

    pub(super) fn parse_for(&mut self, ctx: &mut Ctx) -> Result<IrStmt, ParseError> {
        let var = self.ident()?;
        if ctx.shared.contains_key(&var) {
            return self.err(format!("`{var}` is already a shared array"));
        }
        if !self.eat_kw("in") {
            return self.err("expected `in` in for-loop");
        }
        let lo = self.parse_expr(ctx)?;
        self.expect(&Tok::DotDot, "`..` in for-loop range")?;
        let hi = self.parse_expr(ctx)?;
        let u32_id = self.types.u32_id();
        let outer = ctx.renames.clone();
        let var = ctx.declare(var, u32_id);
        let body = self.parse_block(ctx)?;
        ctx.renames = outer;
        Ok(IrStmt::For { var, lo, hi, body })
    }
}

/// What `cond` comes to when `u32` literals alone decide it.
fn decided(cond: &IrExpr) -> Option<bool> {
    let IrExpr::Binary { op, lhs, rhs } = cond else {
        return None;
    };
    match op {
        IrBinOp::And => return Some(decided(lhs)? && decided(rhs)?),
        IrBinOp::Or => return Some(decided(lhs)? || decided(rhs)?),
        _ => {}
    }
    let (IrExpr::LitU32(a), IrExpr::LitU32(b)) = (&**lhs, &**rhs) else {
        return None;
    };
    match op {
        IrBinOp::Eq => Some(a == b),
        IrBinOp::Ne => Some(a != b),
        IrBinOp::Lt => Some(a < b),
        IrBinOp::Le => Some(a <= b),
        IrBinOp::Gt => Some(a > b),
        IrBinOp::Ge => Some(a >= b),
        _ => None,
    }
}
