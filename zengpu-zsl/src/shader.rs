//! Lowers one entry point for every backend and writes it as a `ZslShader` literal.

use proc_macro::{Delimiter, Group, Ident, Punct, Spacing, Span, TokenStream, TokenTree};

use zengpu_zslc::backend;
use zengpu_zslc::frontend::lex::lex;
use zengpu_zslc::frontend::params;
use zengpu_zslc::frontend::parser::{Item, Shader, missing_type, parse_items};
use zengpu_zslc::ir::arena::TypeArena;
use zengpu_zslc::ir::layout::LayoutKind;
use zengpu_zslc::ir::reflection::{ModuleReflection, reflect_compute, reflect_graphics};
use zengpu_zslc::ir::types::TypeId;
use zengpu_zslc::ir::{Backend, EntryKind, Mutability};

use crate::source::Source;
use crate::tokens;

/// Why a macro call ends early.
pub enum Stop {
    /// It first needs the Rust type this code asks for.
    Fetch(TokenStream),
    Failed(String, Span),
}

impl From<(String, Span)> for Stop {
    fn from((msg, at): (String, Span)) -> Self {
        Self::Failed(msg, at)
    }
}

/// `name! { zsl name input }`: the macro `ZslType` made for the type `name`.
fn fetch(name: &str, at: Span, zsl: &str, input: TokenStream) -> TokenStream {
    let ident = |text: &str| TokenTree::Ident(Ident::new(text, at));
    let mut args = TokenStream::from_iter([ident(zsl), ident(name)]);
    args.extend(input);
    TokenStream::from_iter([
        ident(name),
        TokenTree::Punct(Punct::new('!', Spacing::Alone)),
        TokenTree::Group(Group::new(Delimiter::Brace, args)),
    ])
}

/// The parsed entry points of a macro call.
pub struct Block {
    pub items: Vec<Item>,
    pub source: Source,
    /// Source text when it declares `const` or `type` parameters, to build variants from.
    pub params: String,
}

impl Block {
    /// `Err` holds the code that comes back to `zsl`, the macro read, with a type it named.
    pub fn parse(input: TokenStream, zsl: &str) -> Result<Self, Stop> {
        let source = Source::new(input.clone());
        if let Some((name, at)) = missing_type(&source.text) {
            return Err(Stop::Fetch(fetch(&name, source.span(at), zsl, input)));
        }
        let written = input.to_string();
        let items = parse_items(&source.text, &[]).map_err(|e| {
            let at = e.at.map_or_else(Span::call_site, |at| source.span(at));
            Stop::Failed(format!("ZSL: {}", e.msg), at)
        })?;
        let declares = lex(&source.text).is_ok_and(|toks| params::declared(&toks));
        Ok(Self {
            items,
            source,
            params: if declares { written } else { String::new() },
        })
    }

    /// The `ZslShader` literal of `item`, with `params` as the source its variants come from.
    pub fn literal(&self, item: &Item, params: &str) -> Result<String, (String, Span)> {
        let params = match item.shader {
            Shader::Compute(_) => params,
            Shader::Graphics(_) => "",
        };
        literal(item, params).map_err(|msg| (msg, self.source.span(item.at)))
    }
}

/// The one entry point in `input` as a value.
pub fn expand(input: TokenStream) -> Result<TokenStream, Stop> {
    let block = Block::parse(input, "zsl_shader")?;
    if let Some(second) = block.items.get(1) {
        return Err(Stop::Failed(
            "ZSL: `zsl_shader!` takes one entry point; `zsl!` takes many".into(),
            block.source.span(second.at),
        ));
    }
    tokens(&block.literal(&block.items[0], &block.params)?)
        .map_err(|msg| Stop::Failed(msg, Span::call_site()))
}

type Outcome<T> = Result<T, String>;

struct Lowered {
    spv: Outcome<Vec<u32>>,
    hip: Outcome<(String, String)>,
    msl: Outcome<String>,
    cuda: Outcome<(String, String)>,
}

impl Lowered {
    fn outcomes(&self) -> [(Backend, Result<(), String>); 4] {
        [
            (
                Backend::Spirv,
                self.spv.as_ref().map(|_| ()).map_err(Clone::clone),
            ),
            (
                Backend::Hip,
                self.hip.as_ref().map(|_| ()).map_err(Clone::clone),
            ),
            (
                Backend::Metal,
                self.msl.as_ref().map(|_| ()).map_err(Clone::clone),
            ),
            (
                Backend::Cuda,
                self.cuda.as_ref().map(|_| ()).map_err(Clone::clone),
            ),
        ]
    }
}

/// Returns an error if a backend named in `@backends` fails to lower, or if all of them do.
fn gate_outcomes(
    required: &[Backend],
    outcomes: &[(Backend, Result<(), String>)],
) -> Result<(), String> {
    for (backend, outcome) in outcomes {
        if let Err(msg) = outcome
            && required.contains(backend)
        {
            return Err(format!(
                "ZSL: @backends requires `{}`, which cannot lower this shader: {msg}",
                backend.name()
            ));
        }
    }
    if outcomes.iter().all(|(_, o)| o.is_err()) {
        let reasons: Vec<String> = outcomes
            .iter()
            .filter_map(|(b, o)| o.as_ref().err().map(|m| format!("{}: {m}", b.name())))
            .collect();
        return Err(format!(
            "ZSL: no enabled backend can lower this shader ({})",
            reasons.join("; ")
        ));
    }
    Ok(())
}

fn not_compiled_in(backend: Backend) -> String {
    format!(
        "the `{0}` backend is not compiled in; enable zengpu-shader's `{0}` feature",
        backend.name()
    )
}

fn lower_all(shader: &Shader) -> Lowered {
    let spv = if cfg!(feature = "spirv") {
        match shader {
            Shader::Compute(m) => backend::spirv::lower_compute(m),
            Shader::Graphics(m) => backend::spirv::lower_graphics(m),
        }
        .map_err(|d| d.message)
    } else {
        Err(not_compiled_in(Backend::Spirv))
    };

    let hip = if cfg!(feature = "hip") {
        match shader {
            Shader::Compute(m) => backend::hip::lower_compute(m)
                .map(|s| (s.source, s.entry))
                .map_err(|d| d.message),
            Shader::Graphics(_) => Err("the hip backend has no graphics lowering".into()),
        }
    } else {
        Err(not_compiled_in(Backend::Hip))
    };

    let msl = if cfg!(feature = "metal") {
        match shader {
            Shader::Compute(m) => backend::msl::lower_compute(m)
                .map(|s| s.source)
                .map_err(|d| d.message),
            Shader::Graphics(m) => backend::msl::lower_graphics(m)
                .map(|s| s.source)
                .map_err(|d| d.message),
        }
    } else {
        Err(not_compiled_in(Backend::Metal))
    };

    let cuda = if cfg!(feature = "cuda") {
        match shader {
            Shader::Compute(m) => backend::cuda::lower_compute(m)
                .map(|s| (s.source, s.entry))
                .map_err(|d| d.message),
            Shader::Graphics(_) => Err("the cuda backend has no graphics lowering".into()),
        }
    } else {
        Err(not_compiled_in(Backend::Cuda))
    };

    Lowered {
        spv,
        hip,
        msl,
        cuda,
    }
}

fn literal(item: &Item, params: &str) -> Result<String, String> {
    let shader = &item.shader;
    let reflection: ModuleReflection = match shader {
        Shader::Compute(m) => reflect_compute(m),
        Shader::Graphics(m) => reflect_graphics(m),
    };
    let types: &TypeArena = match shader {
        Shader::Compute(m) => &m.types,
        Shader::Graphics(m) => &m.types,
    };
    let required: &[Backend] = match shader {
        Shader::Compute(m) => &m.backends,
        Shader::Graphics(m) => &m.backends,
    };

    let lowered = lower_all(shader);
    gate_outcomes(required, &lowered.outcomes())?;

    let mut s = String::new();
    s.push_str("::zengpu_shader::ZslShader { name: ");
    push_str_lit(&mut s, &item.name);
    s.push_str(", spv: ");
    match &lowered.spv {
        Ok(words) => {
            s.push_str("Ok(");
            s.push_str(&words_to_slice_str(words));
            s.push(')');
        }
        Err(msg) => push_err(&mut s, msg),
    }
    let source = |o: &Outcome<(String, String)>| {
        o.as_ref().map(|(src, _)| src.clone()).map_err(Clone::clone)
    };
    for (field, text) in [
        ("hip", &source(&lowered.hip)),
        ("msl", &lowered.msl),
        ("cuda", &source(&lowered.cuda)),
    ] {
        s.push_str(", ");
        s.push_str(field);
        s.push_str(": ");
        match text {
            Ok(src) => {
                s.push_str("Ok(");
                push_str_lit(&mut s, src);
                s.push(')');
            }
            Err(msg) => push_err(&mut s, msg),
        }
    }
    for (field, outcome) in [("hip_entry", &lowered.hip), ("cuda_entry", &lowered.cuda)] {
        s.push_str(", ");
        s.push_str(field);
        s.push_str(": ");
        push_str_lit(&mut s, outcome.as_ref().map_or("", |(_, entry)| entry));
    }
    let block = match shader {
        Shader::Compute(m) => match m.entry.kind {
            EntryKind::Compute { local_size, .. } => local_size,
            _ => return Err("ZSL: entry point without a workgroup size".into()),
        },
        Shader::Graphics(_) => [0; 3],
    };
    s.push_str(&format!(", block: {block:?}, params: "));
    push_str_lit(&mut s, params);
    s.push_str(", reflection: ");
    s.push_str(&reflection_to_slice_str(&reflection, types));
    s.push_str(", buffers: &[");
    for access in &reflection.buffers {
        s.push_str(match access {
            Mutability::Read => "::zengpu_shader::_zsl_priv::BufferAccess::Read,",
            Mutability::ReadWrite => "::zengpu_shader::_zsl_priv::BufferAccess::ReadWrite,",
        });
    }
    s.push(']');
    s.push_str(" }");

    Ok(s)
}

fn push_err(s: &mut String, msg: &str) {
    s.push_str("Err(");
    push_str_lit(s, msg);
    s.push(')');
}

fn words_to_slice_str(words: &[u32]) -> String {
    let mut s = String::with_capacity(words.len() * 12 + 4);
    s.push_str("&[");
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&w.to_string());
        s.push_str("u32");
    }
    s.push(']');
    s
}

/// Variant name for `ty`, printed into generated source. See `reflection_to_slice_str`.
fn scalar_kind_name(ty: TypeId, types: &TypeArena) -> &'static str {
    use zengpu_zslc::ir::types::{FloatFormat, IntWidth, Signedness, Type};
    match types.get(ty) {
        Type::Float {
            format: FloatFormat::F32,
        } => "F32",
        Type::Float {
            format: FloatFormat::F64,
        } => "F64",
        Type::Float {
            format: FloatFormat::F16,
        } => "F16",
        Type::Float {
            format: FloatFormat::Bf16,
        } => "Bf16",
        Type::Int {
            width: IntWidth::W32,
            signedness: Signedness::Unsigned,
        } => "U32",
        Type::Int {
            width: IntWidth::W32,
            signedness: Signedness::Signed,
        } => "I32",
        Type::Int {
            width: IntWidth::W64,
            signedness: Signedness::Unsigned,
        } => "U64",
        Type::Matrix {
            rows: 4,
            columns: 4,
            ..
        } => "Mat4",
        Type::Int {
            width: IntWidth::W8,
            signedness: Signedness::Signed,
        } => "I8",
        Type::Int {
            width: IntWidth::W8,
            signedness: Signedness::Unsigned,
        } => "U8",
        Type::Vector { lanes: 2, .. } => "Vec2",
        Type::Vector { lanes: 4, .. } => "Vec4",
        other => panic!("ZSL: reflection encountered an unsupported push-constant type {other:?}"),
    }
}

fn reflection_to_slice_str(reflection: &ModuleReflection, types: &TypeArena) -> String {
    let mut s = String::from("&[");
    for (i, p) in reflection.params.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("::zengpu_shader::ParamLayout { name: ");
        push_str_lit(&mut s, &p.name);
        s.push_str(", offset: ");
        s.push_str(&p.layout.offset.to_string());
        s.push_str(", size: ");
        s.push_str(&p.layout.size.to_string());
        s.push_str(", kind: ");
        match (&p.layout.kind, p.binding) {
            (LayoutKind::BufferIndex { elem }, Some(binding)) => {
                s.push_str(&format!(
                    "::zengpu_shader::ParamKind::BufferIndex {{ elem: ::zengpu_shader::ScalarKind::{}, binding: {} }}",
                    scalar_kind_name(*elem, types),
                    binding.binding,
                ));
            }
            (LayoutKind::TextureIndex, Some(binding)) => {
                s.push_str(&format!(
                    "::zengpu_shader::ParamKind::TextureIndex {{ binding: {} }}",
                    binding.binding,
                ));
            }
            (LayoutKind::ImageIndex, Some(binding)) => {
                s.push_str(&format!(
                    "::zengpu_shader::ParamKind::ImageIndex {{ binding: {} }}",
                    binding.binding,
                ));
            }
            (LayoutKind::Scalar { ty }, None) => {
                s.push_str(&format!(
                    "::zengpu_shader::ParamKind::Scalar {{ kind: ::zengpu_shader::ScalarKind::{} }}",
                    scalar_kind_name(*ty, types),
                ));
            }
            _ => unreachable!(
                "ZSL: reflection invariant broken: a BufferIndex layout must have a binding, a Scalar layout must not"
            ),
        }
        s.push_str(" }");
    }
    s.push(']');
    s
}

fn push_str_lit(s: &mut String, v: &str) {
    s.push('"');
    for c in v.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c => s.push(c),
        }
    }
    s.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok() -> Result<(), String> {
        Ok(())
    }

    fn err(msg: &str) -> Result<(), String> {
        Err(msg.to_string())
    }

    #[test]
    fn one_lowering_backend_is_enough() {
        let outcomes = [
            (Backend::Spirv, err("frag_get")),
            (Backend::Hip, ok()),
            (Backend::Metal, err("frag_get")),
            (Backend::Cuda, err("frag_get")),
        ];
        assert!(gate_outcomes(&[], &outcomes).is_ok());
    }

    #[test]
    fn required_backend_failure_is_an_error() {
        let outcomes = [
            (Backend::Spirv, err("frag_get")),
            (Backend::Hip, ok()),
            (Backend::Metal, ok()),
            (Backend::Cuda, ok()),
        ];
        let msg = gate_outcomes(&[Backend::Spirv], &outcomes).expect_err("required spirv");
        assert!(msg.contains("`spirv`") && msg.contains("frag_get"), "{msg}");
    }

    #[test]
    fn no_lowering_backend_is_an_error() {
        let outcomes = [
            (Backend::Spirv, err("a")),
            (Backend::Hip, err("b")),
            (Backend::Metal, err("c")),
            (Backend::Cuda, err("d")),
        ];
        let msg = gate_outcomes(&[], &outcomes).expect_err("nothing lowers");
        assert!(msg.contains("hip: b") && msg.contains("cuda: d"), "{msg}");
    }
}
