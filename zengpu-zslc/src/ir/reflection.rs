//! `ModuleReflection`: push-constant layout and bindless table assignment of a compiled entry
//! point, in declaration order.
//!
//! Computed from an already-built module, not at proc-macro time.

use std::collections::HashMap;

use crate::ir::binding::{self, BindingInfo};
use crate::ir::layout::{self, LayoutInfo};
use crate::ir::{EntryKind, GraphicsModule, Module, Mutability};

/// push-constant layout, plus the bindless SSBO table for buffer params.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamReflection {
    pub name: String,
    pub layout: LayoutInfo,
    /// `Some` for buffer params (their table), `None` for scalars.
    pub binding: Option<BindingInfo>,
}

/// params in declaration order, buffers first, then scalars.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleReflection {
    pub params: Vec<ParamReflection>,
    /// Hints that SPIR-V cannot express (`@waves_per_eu`, `@min_blocks`, `@cu_mode`), which SPIR-V
    /// drops. Empty if there are none.
    pub spirv_ignored_hints: Vec<&'static str>,
    /// Writability of each buffer param, in declaration order.
    pub buffers: Vec<Mutability>,
}

fn merge(
    layouts: Vec<(String, LayoutInfo)>,
    bindings: Vec<(String, BindingInfo)>,
    buffers: Vec<Mutability>,
) -> ModuleReflection {
    let mut bindings: HashMap<String, BindingInfo> = bindings.into_iter().collect();
    let params = layouts
        .into_iter()
        .map(|(name, layout)| {
            let binding = bindings.remove(&name);
            ParamReflection {
                name,
                layout,
                binding,
            }
        })
        .collect();
    ModuleReflection {
        params,
        spirv_ignored_hints: Vec::new(),
        buffers,
    }
}

pub fn reflect_compute(module: &Module) -> ModuleReflection {
    let mut reflection = merge(
        layout::compute_layout(module),
        binding::compute_bindings(module),
        module.buffer_access(),
    );
    let EntryKind::Compute { occupancy, .. } = module.entry.kind;
    if occupancy.waves_per_eu.is_some() {
        reflection.spirv_ignored_hints.push("waves_per_eu");
    }
    if occupancy.min_blocks.is_some() {
        reflection.spirv_ignored_hints.push("min_blocks");
    }
    if occupancy.cu_mode {
        reflection.spirv_ignored_hints.push("cu_mode");
    }
    reflection
}

pub fn reflect_graphics(module: &GraphicsModule) -> ModuleReflection {
    merge(
        layout::graphics_layout(module),
        binding::graphics_bindings(module),
        module.entry.buf_access.clone(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::parser::{Shader, parse_zsl};

    fn compile(src: &str) -> Module {
        match parse_zsl(src).expect("parse") {
            Shader::Compute(m) => m,
            Shader::Graphics(_) => panic!("expected compute"),
        }
    }

    #[test]
    fn scalar_params_have_layout_but_no_binding() {
        let src = r#"
            push P { n: u32, alpha: f32 }
            @workgroup_size(64)
            kernel saxpy(push: P, x: device buffer<f32>, y: device mut buffer<f32>, id: global_id) {
                let i = id.x
                if i < push.n {
                    y[i] = push.alpha * x[i] + y[i]
                }
            }
        "#;
        let module = compile(src);
        let reflection = reflect_compute(&module);
        let names: Vec<&str> = reflection.params.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["x", "y", "n", "alpha"]);
        assert!(reflection.params[0].binding.is_some());
        assert!(reflection.params[1].binding.is_some());
        assert!(reflection.params[2].binding.is_none());
        assert!(reflection.params[3].binding.is_none());
        assert_eq!(
            reflection.buffers,
            [Mutability::Read, Mutability::ReadWrite]
        );
    }
}
