use super::*;
use crate::ir::DepthBound;

/// A fragment output: its type, `@location`, `@blend_src` and whether it is `@depth`.
pub(super) type RetSlot = (TypeId, Option<u32>, u32, Option<DepthBound>);

impl<'a> Parser<'a> {
    pub(super) fn parse_scalar_type(&mut self) -> Result<TypeId, ParseError> {
        let name = self.ident()?;
        match name.as_str() {
            "u32" => Ok(self.types.u32_id()),
            "u64" => Ok(self.types.u64_id()),
            "i32" => Ok(self.types.i32_id()),
            "f32" => Ok(self.types.f32_id()),
            "f64" => Ok(self.types.f64_id()),
            "bool" => Ok(self.types.bool_id()),
            other => self.err(format!(
                "unsupported scalar type `{other}`; use u32, u64, i32, f32, f64, or bool"
            )),
        }
    }

    /// Buffer element type: scalars plus `bf16`, which is storage-only (never a local, param or
    /// push field).
    ///
    /// `u32x2` and `u32x4` are 8- and 16-byte views of a `buffer<u32>`. Allocations must be
    /// whole elements.
    pub(super) fn parse_buffer_elem_type(&mut self) -> Result<TypeId, ParseError> {
        let name = self.ident()?;
        match name.as_str() {
            "u32" => Ok(self.types.u32_id()),
            "u64" => Ok(self.types.u64_id()),
            "i32" => Ok(self.types.i32_id()),
            "f32" => Ok(self.types.f32_id()),
            "f64" => Ok(self.types.f64_id()),
            "bf16" => Ok(self.types.bf16_id()),
            "f16" => Ok(self.types.f16_id()),
            "i8" => Ok(self.types.intern(i8_type())),
            "u8" => Ok(self.types.intern(u8_type())),
            "u32x2" => Ok(self.types.u32_vec_id(2)),
            "u32x4" => Ok(self.types.u32_vec_id(4)),
            other => self.err(format!(
                "unsupported buffer element type `{other}`; use u32, u64, i32, f32, f64, bf16, f16, i8, u8, u32x2, or u32x4"
            )),
        }
    }

    pub(super) fn parse_any_type(&mut self) -> Result<TypeId, ParseError> {
        let name = self.ident()?;
        match name.as_str() {
            "f32" => Ok(self.types.f32_id()),
            "u32" => Ok(self.types.u32_id()),
            "f32x2" => Ok(self.types.vec_id(2)),
            "f32x3" => Ok(self.types.vec_id(3)),
            "f32x4" => Ok(self.types.vec_id(4)),
            "mat4x4" => {
                self.expect(&Tok::Lt, "`<` in mat4x4<…>")?;
                let elem = self.ident()?;
                if elem != "f32" {
                    return self.err("only mat4x4<f32> is supported");
                }
                self.expect(&Tok::Gt, "`>` in mat4x4<…>")?;
                Ok(self.types.mat4_id())
            }
            other => self.err(format!(
                "unsupported type `{other}`; use f32/u32/f32x2/f32x3/f32x4/mat4x4<f32>"
            )),
        }
    }

    fn eat_scalar_param_type(&mut self) -> Option<TypeId> {
        if self.eat_kw("f32") {
            Some(self.types.f32_id())
        } else if self.eat_kw("u32") {
            Some(self.types.u32_id())
        } else if self.eat_kw("i32") {
            Some(self.types.i32_id())
        } else {
            None
        }
    }

    pub(super) fn parse_param_type(
        &mut self,
        ctx: &mut Ctx,
        name: &str,
        params: &mut Vec<PendingParam>,
    ) -> Result<(), ParseError> {
        if self.eat_kw("device") {
            let writable = self.eat_kw("mut");
            if !self.eat_kw("buffer") {
                return self.err("expected `buffer` in device buffer type");
            }
            self.expect(&Tok::Lt, "`<` in buffer<…>")?;
            let def = self.eat_struct();
            let elem = match &def {
                Some(def) => def.word,
                None => self.parse_buffer_elem_type()?,
            };
            self.expect(&Tok::Gt, "`>` in buffer<…>")?;
            if elem == self.types.bool_id() {
                return self.err("buffer<bool> is not supported");
            }
            if let Some(def) = def {
                let kind = StructKind::Buffer { writable };
                ctx.structs
                    .insert(name.to_string(), StructSymbol { def, kind });
            } else {
                ctx.buffers
                    .insert(name.to_string(), BufferSymbol { writable, elem });
            }
            params.push(PendingParam {
                name: name.to_string(),
                kind: PendingParamKind::Buffer {
                    elem,
                    mutability: if writable {
                        Mutability::ReadWrite
                    } else {
                        Mutability::Read
                    },
                },
            });
            Ok(())
        } else if self.at_kw("texture") || self.at_kw("image") {
            let storage = self.eat_kw("image");
            if !storage {
                self.eat_kw("texture");
            }
            if ctx.buffers.contains_key(name) || ctx.textures.contains_key(name) {
                return self.err(format!("duplicate parameter `{name}`"));
            }
            ctx.textures.insert(name.to_string(), storage);
            params.push(PendingParam {
                name: name.to_string(),
                kind: if storage {
                    PendingParamKind::Image
                } else {
                    PendingParamKind::Texture
                },
            });
            Ok(())
        } else if self.eat_kw("uniform") {
            self.err("uniform buffers are not yet supported in compute")
        } else if self.eat_kw("global_id") {
            if ctx.id_param.is_some() {
                return self.err("duplicate global_id parameter");
            }
            ctx.id_param = Some(name.to_string());
            Ok(())
        } else if let Some(ty) = self.eat_scalar_param_type() {
            if ctx.scalars.contains_key(name) {
                return self.err(format!("duplicate parameter `{name}`"));
            }
            ctx.scalars.insert(name.to_string(), ty);
            ctx.bare.insert(name.to_string());
            params.push(PendingParam {
                name: name.to_string(),
                kind: PendingParamKind::Scalar(ty),
            });
            Ok(())
        } else if let Some(def) = self.eat_struct() {
            self.struct_param(ctx, name, def, params)
        } else {
            let struct_name = self.ident()?;
            let Some(fields) = self.pushes.get(&struct_name).cloned() else {
                return self.err_last(format!(
                    "unknown type `{struct_name}` (no struct or push block of that name)"
                ));
            };
            if ctx.push_param.is_some() {
                return self.err("only one push parameter is supported");
            }
            ctx.push_param = Some(name.to_string());
            let u32_id = self.types.u32_id();
            let f32_id = self.types.f32_id();
            for (field, ty) in fields {
                if ty != u32_id && ty != f32_id {
                    return self.err(format!("compute push field `{field}` must be u32 or f32"));
                }
                if ctx.bare.contains(&field) {
                    return self.err(format!("duplicate parameter `{field}`"));
                }
                ctx.scalars.insert(field.clone(), ty);
                params.push(PendingParam {
                    name: field,
                    kind: PendingParamKind::Scalar(ty),
                });
            }
            Ok(())
        }
    }

    /// Keeps `@location(n)` and `@blend_src(n)` for each value.
    pub(super) fn parse_ret_slots(&mut self) -> Result<Vec<RetSlot>, ParseError> {
        let tuple = self.eat(&Tok::LParen);
        let mut out = Vec::new();
        loop {
            let (mut location, mut blend_src, mut depth) = (None, 0, None);
            while self.eat(&Tok::At) {
                let attr = self.ident()?;
                if attr == "depth" {
                    let mut bound = DepthBound::Any;
                    if self.eat(&Tok::LParen) {
                        bound = match self.ident()?.as_str() {
                            "any" => DepthBound::Any,
                            "less" => DepthBound::Less,
                            "greater" => DepthBound::Greater,
                            other => {
                                return self.err(format!(
                                    "`@depth({other})` is not `any`, `less` or `greater`"
                                ));
                            }
                        };
                        self.expect(&Tok::RParen, "`)`")?;
                    }
                    depth = Some(bound);
                    continue;
                }
                self.expect(&Tok::LParen, "`(`")?;
                let value = match self.peek() {
                    Some(Tok::Int(v)) => *v as u32,
                    _ => return self.err("expected an index"),
                };
                self.pos += 1;
                self.expect(&Tok::RParen, "`)`")?;
                match attr.as_str() {
                    "location" => location = Some(value),
                    "blend_src" => blend_src = value,
                    other => return self.err(format!("unknown output attribute `@{other}`")),
                }
            }
            out.push((self.parse_any_type()?, location, blend_src, depth));
            if !tuple || !self.eat(&Tok::Comma) || self.peek() == Some(&Tok::RParen) {
                break;
            }
        }
        if tuple {
            self.expect(&Tok::RParen, "`)`")?;
        }
        Ok(out)
    }

    pub(super) fn parse_ret_types(&mut self) -> Result<Vec<TypeId>, ParseError> {
        if self.eat(&Tok::LParen) {
            let mut v = vec![self.parse_ret_one()?];
            while self.eat(&Tok::Comma) {
                if self.peek() == Some(&Tok::RParen) {
                    break;
                }
                v.push(self.parse_ret_one()?);
            }
            self.expect(&Tok::RParen, "`)`")?;
            Ok(v)
        } else {
            Ok(vec![self.parse_ret_one()?])
        }
    }

    pub(super) fn parse_ret_one(&mut self) -> Result<TypeId, ParseError> {
        if self.eat(&Tok::At) {
            let _attr = self.ident()?;
            self.expect(&Tok::LParen, "`(`")?;
            while !self.eat(&Tok::RParen) {
                if self.peek().is_none() {
                    return self.err("unterminated attribute");
                }
                self.pos += 1;
            }
        }
        self.parse_any_type()
    }
}
