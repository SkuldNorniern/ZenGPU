//! ZSL proc-macro glue over `zengpu-zslc`. Use `zengpu_shader!` or `zengpu`.
//!
//! Legacy forms (`push P { ... }`, `device mut buffer<T>`, `shared name: array<T, N>`, `barrier()`)
//! are deprecated.

extern crate proc_macro;

use proc_macro::{Span, TokenStream};
use std::env;
use std::fs::read_to_string;
use std::path::Path;

mod derive;
mod item;
mod shader;
mod source;

use shader::Stop;

/// A `#[repr(C)]` struct of numbers as a ZSL type. `zsl!` takes it by name as a param,
/// `p: Settings`, and as the element of a buffer or shared array, `buffer<Particle>`. The name must
/// be in scope there, as in Rust.
///
/// Fields are `f32`, `u32`, `i32`, `f64` or `u64`, and arrays of them, without padding. It becomes
/// `Pod`, and unless a field has 8 bytes gets `to_scalars()`, its values for `Bindings::scalars` of
/// the raw HAL.
///
/// ```ignore
/// #[repr(C)]
/// #[derive(Clone, Copy, ZslType)]
/// struct Particle {
///     pos: [f32; 3],
///     hits: u32,
/// }
///
/// zsl! {
///     @workgroup_size(64)
///     kernel fall(all: device mut buffer<Particle>, dt: f32, id: global_id) {
///         let p = all[id.x]
///         p.pos[1] = p.pos[1] - 9.8 * dt
///         if p.pos[1] < 0.0 { p.hits = p.hits + 1 }
///         all[id.x] = p
///     }
/// }
/// ```
#[proc_macro_derive(ZslType)]
pub fn derive_zsl_type(input: TokenStream) -> TokenStream {
    derive::expand(input).unwrap_or_else(|(msg, at)| compile_error_tokens(&msg, at))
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
    finish(item::expand(input))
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
    finish(shader::expand(input))
}

fn finish(expanded: Result<TokenStream, Stop>) -> TokenStream {
    match expanded {
        Ok(tokens) | Err(Stop::Fetch(tokens)) => tokens,
        Err(Stop::Failed(msg, at)) => compile_error_tokens(&msg, at),
    }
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
