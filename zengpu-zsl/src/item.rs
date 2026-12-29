//! `zsl!`: a module for each entry point.

use std::collections::{BTreeSet, HashSet};
use std::fmt::Write;

use proc_macro::{Delimiter, Group, Ident, Span, TokenStream, TokenTree};

use zengpu_zslc::frontend::parser::{Item, Shader, StructUse};
use zengpu_zslc::ir::checks::checked;
use zengpu_zslc::ir::items::edge;
use zengpu_zslc::ir::types::{FloatFormat, IntWidth, Signedness, Type, TypeId};
use zengpu_zslc::ir::{Module, Param, ParamKind};

use crate::shader::{Block, Stop};
use crate::tokens;

type Failure = (String, Span);

pub fn expand(input: TokenStream) -> Result<TokenStream, Stop> {
    let block = Block::parse(input, "zsl")?;
    let mut out = TokenStream::new();
    for item in &block.items {
        let at = block.source.span(item.at);
        let failed = |msg: String| (msg, at);
        let mut code = format!(
            "pub const SHADER: ::zengpu_shader::ZslShader = {};",
            block.literal(item, &block.params)?
        );
        if let Shader::Compute(module) = &item.shader {
            let checks = if cfg!(feature = "index-checks") {
                checks(&block, item, module)?
            } else {
                String::new()
            };
            code.push_str(&call(module, &item.structs, &checks).map_err(failed)?);
            code.push_str(&items(&block, item, module)?);
        }
        out.extend(
            tokens(&format!(
                "#[allow(dead_code, missing_docs, unused_variables, private_interfaces, private_bounds, clippy::all)] {} mod",
                item.vis
            ))
            .map_err(failed)?,
        );
        out.extend([
            TokenTree::Ident(ident(&item.name, at).map_err(failed)?),
            TokenTree::Group(Group::new(Delimiter::Brace, tokens(&code).map_err(failed)?)),
        ]);
        let outside = types(&item.name, &item.structs).map_err(failed)?;
        out.extend(tokens(&outside).map_err(failed)?);
    }
    Ok(out)
}

/// Struct types as `kernel` names them, given from outside its module: that cannot see into a
/// function the macro is called in.
fn types(kernel: &str, structs: &[StructUse]) -> Result<String, String> {
    if structs.is_empty() {
        return Ok(String::new());
    }
    let kernel = ident_text(kernel)?;
    let mut list = String::new();
    for name in struct_names(structs) {
        let name = ident_text(name)?;
        let _ = write!(list, "type {name} = {name}; ");
    }
    Ok(format!(
        "impl {kernel}::Types for {kernel}::Def {{ {list} }}"
    ))
}

fn struct_names(structs: &[StructUse]) -> BTreeSet<&str> {
    structs.iter().map(|used| used.of.as_str()).collect()
}

/// The kernel's `Args` and how they bind.
fn call(module: &Module, structs: &[StructUse], checks: &str) -> Result<String, String> {
    let mut fields = String::new();
    // one list for each of the four kinds of binding
    let [mut buffers, mut textures, mut images, mut scalars] = [const { Vec::new() }; 4];
    let mut names = HashSet::new();
    let mut last = None;
    let struct_of = |param: &Param| {
        let name = param.name.split('.').next()?;
        let found = structs.iter().find(|used| used.name == name);
        found.map(|used| used.of.as_str())
    };
    for param in &module.entry.params {
        if !names.insert(&param.name) {
            return Err(format!(
                "ZSL: two params named `{}`; both would be fields of `Args`",
                param.name
            ));
        }
        // one word of a struct param, `p.pos[1]`: the struct is the field, set when its first
        // word comes by
        if let Some((name, word)) = param.name.split_once('.') {
            let name = ident_text(name)?;
            let (field, at) = word.split_at(word.find('[').unwrap_or(word.len()));
            scalars.push(format!(
                "::core::convert::From::from(args.{name}.{}{at})",
                ident_text(field)?
            ));
            if last != Some(name.clone()) {
                let of = struct_of(param).ok_or("ZSL: a struct param without its struct")?;
                let _ = write!(fields, "pub {name}: <Def as Types>::{}, ", ident_text(of)?);
            }
            last = Some(name);
            continue;
        }
        let name = ident_text(&param.name)?;
        let ty = match &param.kind {
            ParamKind::Buffer { elem, .. } => {
                buffers.push(format!("args.{name}.slot(device, \"{}\")?", param.name));
                let item = match struct_of(param) {
                    Some(of) => format!("<Def as Types>::{}", ident_text(of)?),
                    None => element(module, *elem)
                        .ok_or("ZSL: no Rust type for a buffer's elements")?
                        .into(),
                };
                format!("&'a ::zengpu_shader::Buffer<{item}>")
            }
            ParamKind::Scalar(ty) => {
                scalars.push(format!("::core::convert::From::from(args.{name})"));
                element(module, *ty)
                    .ok_or("ZSL: no Rust type for a scalar")?
                    .into()
            }
            ParamKind::Texture => {
                textures.push(format!("args.{name}.slot(device, \"{}\")?", param.name));
                "&'a ::zengpu_shader::Texture".into()
            }
            ParamKind::Image => {
                images.push(format!("args.{name}.slot(device, \"{}\")?", param.name));
                "&'a ::zengpu_shader::Image".into()
            }
            _ => return Err("ZSL: `zsl!` cannot pass this kind of param".into()),
        };
        let _ = write!(fields, "pub {name}: {ty}, ");
    }
    let mut types = String::new();
    if !structs.is_empty() {
        // no more visible than a private struct beside the macro call
        types.push_str("pub(super) trait Types { ");
        for name in struct_names(structs) {
            let _ = write!(types, "type {}: ::core::marker::Copy; ", ident_text(name)?);
        }
        types.push('}');
    }
    let plain = buffers.is_empty() && textures.is_empty() && images.is_empty();
    let lifetime = if plain { "" } else { "<'a>" };
    let elided = if plain { "" } else { "<'_>" };
    Ok(format!(
        "#[derive(Clone, Copy)] pub struct Args{lifetime} {{ {fields} }}
        {types}
        #[doc(hidden)] pub struct Def;
        impl ::zengpu_shader::KernelDef for Def {{
            type Args<'a> = Args{lifetime};
            type Bound = ::zengpu_shader::_zsl_priv::Bound<{}, {}, {}, {}>;
            const SHADER: ::zengpu_shader::ZslShader = SHADER;
            {checks}
            #[inline]
            fn bind(args: &Args{elided}, device: &::zengpu_shader::_zsl_priv::SharedDevice)
                -> ::zengpu_shader::_zsl_priv::Result<Self::Bound>
            {{
                ::core::result::Result::Ok(::zengpu_shader::_zsl_priv::Bound {{
                    buffers: [{}], textures: [{}], images: [{}], scalars: [{}],
                }})
            }}
        }}
        pub type Kernel = ::zengpu_shader::Kernel<Def>;
        pub fn kernel(device: &impl ::zengpu_shader::DeviceRef)
            -> ::zengpu_shader::_zsl_priv::Result<Kernel>
        {{
            Kernel::new(device)
        }}",
        buffers.len(),
        textures.len(),
        images.len(),
        scalars.len(),
        buffers.join(", "),
        textures.join(", "),
        images.join(", "),
        scalars.join(", "),
    ))
}

/// What lets a kernel whose threads work alone run over a number of items.
fn items(block: &Block, item: &Item, module: &Module) -> Result<String, Failure> {
    let Ok(edge) = edge(module) else {
        return Ok(String::new());
    };
    let some = |module: Module| {
        let literal = version(block, item, module)?;
        Ok::<_, Failure>(format!("::core::option::Option::Some({literal})"))
    };
    let none = || "::core::option::Option::None".to_string();
    let has_edge = edge.entry.params.len() != module.entry.params.len();
    let mut consts = String::new();
    if cfg!(feature = "index-checks") {
        let checked = if has_edge {
            some(checked(&edge).0)?
        } else {
            none()
        };
        let _ = write!(
            consts,
            "const CHECKED_EDGE: ::core::option::Option<::zengpu_shader::ZslShader> = {checked};"
        );
    }
    let shader = if has_edge { some(edge)? } else { none() };
    Ok(format!(
        "impl ::zengpu_shader::ItemKernel for Def {{
            const EDGE: ::core::option::Option<::zengpu_shader::ZslShader> = {shader};
            {consts}
        }}"
    ))
}

/// Another version of `item`'s kernel, as a `ZslShader` literal.
fn version(block: &Block, item: &Item, module: Module) -> Result<String, Failure> {
    let version = Item {
        name: item.name.clone(),
        vis: String::new(),
        at: item.at,
        shader: Shader::Compute(module),
        structs: Vec::new(),
    };
    block.literal(&version, "")
}

/// The kernel's checked version, and what its messages need.
fn checks(block: &Block, item: &Item, module: &Module) -> Result<String, Failure> {
    let (checked, found) = checked(module);
    let mut places = String::new();
    for place in found {
        let words = item.structs.iter().find(|used| used.name == place.name);
        let words = words.map_or(1, |used| used.words);
        let len = place.len.map(|len| len / words);
        // a shadowing `let` has a name of its own
        let name = place
            .name
            .strip_prefix("__shadow")
            .map_or(place.name.as_str(), |name| {
                name.split_once('_').map_or(name, |(_, name)| name)
            });
        let _ = write!(
            places,
            "::zengpu_shader::_zsl_priv::CheckedPlace {{
                name: {name:?}, words: {words}, len: ::core::option::Option::{len:?},
            }}, "
        );
    }
    let mut lens = String::new();
    for param in &module.entry.params {
        if matches!(param.kind, ParamKind::Buffer { .. }) {
            let at = || block.source.span(item.at);
            let name = ident_text(&param.name).map_err(|msg| (msg, at()))?;
            let _ = write!(lens, "args.{name}.len(), ");
        }
    }
    let shader = version(block, item, checked)?;
    Ok(format!(
        "const CHECKED: ::zengpu_shader::_zsl_priv::Checked = ::zengpu_shader::_zsl_priv::Checked {{
            shader: {shader}, places: &[{places}],
        }};
        fn lens(args: &Self::Args<'_>) -> ::std::vec::Vec<usize> {{ ::std::vec![{lens}] }}"
    ))
}

/// Rust type of a ZSL scalar or buffer element.
fn element(module: &Module, ty: TypeId) -> Option<&'static str> {
    use IntWidth::{W8, W32, W64};
    use Signedness::{Signed, Unsigned};
    Some(match module.types.get(ty) {
        Type::Float { format } => match format {
            FloatFormat::F32 => "f32",
            FloatFormat::F64 => "f64",
            FloatFormat::F16 => "::zengpu_shader::_zsl_priv::F16",
            FloatFormat::Bf16 => "::zengpu_shader::_zsl_priv::Bf16",
            _ => return None,
        },
        Type::Int { width, signedness } => match (width, signedness) {
            (W8, Signed) => "i8",
            (W8, Unsigned) => "u8",
            (W32, Signed) => "i32",
            (W32, Unsigned) => "u32",
            (W64, Unsigned) => "u64",
            _ => return None,
        },
        Type::Vector { lanes: 2, .. } => "[u32; 2]",
        Type::Vector { lanes: 4, .. } => "[u32; 4]",
        _ => return None,
    })
}

const KEYWORDS: &[&str] = &[
    "abstract", "as", "async", "await", "become", "box", "break", "const", "continue", "do", "dyn",
    "else", "enum", "extern", "false", "final", "fn", "for", "gen", "if", "impl", "in", "let",
    "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub", "ref", "return",
    "static", "struct", "trait", "true", "try", "type", "typeof", "unsafe", "unsized", "use",
    "virtual", "where", "while", "yield",
];

/// `name` as Rust writes it: `r#type` for `type`.
fn ident_text(name: &str) -> Result<String, String> {
    if ["self", "Self", "super", "crate", "_"].contains(&name) {
        return Err(format!("ZSL: `{name}` cannot be a name in Rust"));
    }
    Ok(if KEYWORDS.contains(&name) {
        format!("r#{name}")
    } else {
        name.into()
    })
}

fn ident(name: &str, at: Span) -> Result<Ident, String> {
    Ok(match ident_text(name)?.strip_prefix("r#") {
        Some(raw) => Ident::new_raw(raw, at),
        None => Ident::new(name, at),
    })
}
