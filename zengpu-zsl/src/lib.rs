//! ZSL proc-macro glue over `zengpu-zslc`. Use `zengpu_shader!` or `zengpu`.
//!
//! Legacy forms (`push P { ... }`, `device mut buffer<T>`, `shared name: array<T, N>`, `barrier()`)
//! are deprecated.

extern crate proc_macro;

use proc_macro::{Span, TokenStream};
use std::env;
use std::fs::read_to_string;
use std::path::Path;

mod item;
mod shader;
mod source;

/// Derives `to_scalars()` for a push struct: fields `u32`, `i32` or `f32` only, in declaration
/// order. Result goes to `Bindings::scalars`. Import via `use zengpu_shader::ZslPushConst;`.
#[proc_macro_derive(ZslPushConst)]
pub fn derive_zsl_push_const(input: TokenStream) -> TokenStream {
    match push_const_impl(input) {
        Ok(ts) => ts,
        Err(msg) => compile_error_tokens(&msg, Span::call_site()),
    }
}

/// Hand-rolled derive, no `syn`/`quote`. `ZslMat4` expands to 16 column-major `Scalar::F32`.
#[allow(clippy::unwrap_used)]
fn push_const_impl(input: TokenStream) -> Result<TokenStream, String> {
    use proc_macro::{Delimiter, TokenTree};

    let mut it = input.into_iter();
    let mut name: Option<String> = None;
    let mut fields: Option<proc_macro::Group> = None;
    while let Some(tt) = it.next() {
        if let TokenTree::Ident(id) = &tt
            && id.to_string() == "struct"
        {
            match it.next() {
                Some(TokenTree::Ident(n)) => name = Some(n.to_string()),
                _ => return Err("ZslPushConst: expected a struct name".into()),
            }
            for tt2 in it.by_ref() {
                if let TokenTree::Group(g) = tt2 {
                    if g.delimiter() == Delimiter::Brace {
                        fields = Some(g);
                    }
                    break;
                }
            }
            break;
        }
    }
    let name = name.ok_or("ZslPushConst only supports structs")?;
    let fields = fields.ok_or("ZslPushConst requires a struct with named fields")?;

    let mut exprs: Vec<String> = Vec::new();
    let mut toks = fields.stream().into_iter().peekable();
    loop {
        let fname = match toks.next() {
            Some(TokenTree::Ident(id)) => id.to_string(),
            Some(_) => return Err("ZslPushConst: expected a field name".into()),
            None => break,
        };
        match toks.next() {
            Some(TokenTree::Punct(p)) if p.as_char() == ':' => {}
            _ => return Err("ZslPushConst: expected `:` after field name".into()),
        }
        let mut type_name = String::new();
        while let Some(tt) = toks.peek() {
            if matches!(tt, TokenTree::Punct(p) if p.as_char() == ',') {
                toks.next();
                break;
            }
            let tt = toks.next().unwrap();
            if type_name.is_empty()
                && let TokenTree::Ident(id) = &tt
            {
                type_name = id.to_string();
            }
        }
        match type_name.as_str() {
            "u32" => exprs.push(format!(
                "::zengpu_shader::_zsl_priv::Scalar::U32(self.{fname})"
            )),
            "i32" => exprs.push(format!(
                "::zengpu_shader::_zsl_priv::Scalar::I32(self.{fname})"
            )),
            "f32" => exprs.push(format!(
                "::zengpu_shader::_zsl_priv::Scalar::F32(self.{fname})"
            )),
            "ZslMat4" => {
                for i in 0..16 {
                    exprs.push(format!(
                        "::zengpu_shader::_zsl_priv::Scalar::F32(self.{fname}.0[{i}])"
                    ));
                }
            }
            other => {
                return Err(format!(
                    "ZslPushConst fields must be u32, i32, f32, or ZslMat4; got `{other}`"
                ));
            }
        }
    }

    let n = exprs.len();
    let body = exprs.join(", ");
    let code = format!(
        "impl {name} {{ \
            pub fn to_scalars(&self) -> [::zengpu_shader::_zsl_priv::Scalar; {n}] {{ [{body}] }} \
        }}"
    );
    with_shader_crate(&code)
        .parse()
        .map_err(|_| "ZslPushConst: generated code failed to parse".to_string())
}

/// Native ZSL as Rust items. Each kernel becomes a module of its name with `Args`, `kernel(&device)`
/// and the raw `SHADER`; a vertex or fragment entry gets `SHADER`.
///
/// Kernels of one block share its constants, push blocks and functions. `pub kernel` makes the
/// module public.
///
/// ```ignore
/// zsl! {
///     @workgroup_size(256)
///     kernel scale(src: device buffer<f32>, dst: device mut buffer<f32>, k: f32, id: global_id) {
///         dst[id.x] = src[id.x] * k
///     }
/// }
///
/// let scale = scale::kernel(&device)?;
/// scale.run(src.len(), scale::Args { src: &src, dst: &dst, k: 0.5 })?;
/// ```
#[proc_macro]
pub fn zsl(input: TokenStream) -> TokenStream {
    item::expand(input).unwrap_or_else(|(msg, at)| compile_error_tokens(&msg, at))
}

/// One native ZSL entry point as a `ZslShader` value, for code on the raw HAL.
///
/// It holds SPIR-V (Vulkan), HIP C++ (ROCm), MSL (Metal) and CUDA C++ (NVIDIA), built at compile
/// time from the one source. Pick the form at runtime with `ZslShader::for_backend`.
///
/// ```ignore
/// const SHADER: ZslShader = zsl_shader!(
///     push Push { n: u32, scale: f32 }
///     @workgroup_size(64)
///     kernel scale(p: Push, src: device buffer<f32>, dst: device mut buffer<f32>, id: global_id) {
///         let i = id.x
///         if i < p.n { dst[i] = src[i] * p.scale }
///     }
/// );
/// ```
#[proc_macro]
pub fn zsl_shader(input: TokenStream) -> TokenStream {
    shader::expand(input).unwrap_or_else(|(msg, at)| compile_error_tokens(&msg, at))
}

/// Text of the generated code to tokens.
fn tokens(code: &str) -> Result<TokenStream, String> {
    with_shader_crate(code)
        .parse()
        .map_err(|_| "ZSL: generated code failed to parse".to_string())
}

/// Points generated code at the shader crate as the crate being compiled can name it.
fn with_shader_crate(code: &str) -> String {
    let package = env::var("CARGO_PKG_NAME").unwrap_or_default();
    let manifest = env::var("CARGO_MANIFEST_DIR")
        .ok()
        .and_then(|dir| read_to_string(Path::new(&dir).join("Cargo.toml")).ok());
    let shader_crate = match manifest {
        Some(manifest) => shader_crate_path(&manifest, &package),
        None => "::zengpu_shader",
    };
    code.replace("::zengpu_shader", shader_crate)
}

/// Its own dependency when the manifest names one, otherwise through `zengpu`. Only dependency
/// tables count: a `[patch]` or `[workspace.dependencies]` entry does not make the crate one the
/// caller can name.
fn shader_crate_path(manifest: &str, package: &str) -> &'static str {
    const DIRECT: &str = "::zengpu_shader";
    if package == "zengpu-shader" {
        return DIRECT;
    }
    let is_dependencies = |table: &str| {
        !table.starts_with("workspace")
            && (table == "dependencies"
                || table == "dev-dependencies"
                || table == "build-dependencies"
                || table.ends_with(".dependencies")
                || table.ends_with(".dev-dependencies")
                || table.ends_with(".build-dependencies"))
    };
    // keys before any table header count, as cargo reads them
    let mut in_dependencies = true;
    for line in manifest.lines() {
        let line = line.trim();
        if let Some(table) = line.strip_prefix('[') {
            let table = table.trim_end_matches(']').trim();
            if let Some(parent) = table.strip_suffix(".zengpu-shader")
                && is_dependencies(parent)
            {
                return DIRECT;
            }
            in_dependencies = is_dependencies(table);
            continue;
        }
        let key = line.split('=').next().unwrap_or_default().trim();
        if in_dependencies && (key == "zengpu-shader" || key.starts_with("zengpu-shader.")) {
            return DIRECT;
        }
    }
    "::zengpu::shader"
}

#[allow(clippy::expect_used)]
fn compile_error_tokens(msg: &str, at: Span) -> TokenStream {
    let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
    let tokens: TokenStream = format!("::core::compile_error!{{\"{escaped}\"}}")
        .parse()
        .expect("compile_error invocation must parse");
    tokens
        .into_iter()
        .map(|mut token| {
            token.set_span(at);
            token
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_code_names_the_shader_crate_the_caller_can_reach() {
        let direct = "::zengpu_shader";
        let through = "::zengpu::shader";
        let path = |manifest| shader_crate_path(manifest, "app");
        assert_eq!(path("[dependencies]\nzengpu = \"0.1\"\n"), through);
        assert_eq!(path("[dependencies]\nzengpu-shader = \"0.1\"\n"), direct);
        assert_eq!(path("zengpu-shader.workspace = true\n"), direct);
        assert_eq!(
            path("[dependencies.zengpu-shader]\nversion = \"0.1\"\n"),
            direct
        );
        assert_eq!(path("zengpu-shader-extras = \"1\"\n"), through);
        // a patch or workspace entry is not a dependency of this crate
        let patched =
            "[dependencies]\nzengpu = \"0.1\"\n[patch.crates-io]\nzengpu-shader = \"0.1\"\n";
        assert_eq!(path(patched), through);
        assert_eq!(
            path("[workspace.dependencies]\nzengpu-shader = \"0.1\"\n"),
            through
        );
        assert_eq!(
            path("[target.'cfg(unix)'.dependencies]\nzengpu-shader = \"0.1\"\n"),
            direct
        );
        assert_eq!(
            path("[dev-dependencies]\nzengpu-shader = \"0.1\"\n"),
            direct
        );
        assert_eq!(shader_crate_path("", "zengpu-shader"), direct);
    }
}
