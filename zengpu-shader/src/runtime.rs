//! ZSL compiled at runtime. Kernels whose shape comes from the device (tile sizes, element types,
//! row counts) are kernels with parameters, or ZSL text where the structure itself changes.
//! Either is lowered only for the backend that runs it.

use zengpu_hal::{
    BackendPreference, BufferAccess, ComputePipelineDesc, DType, GpuDevice, GpuError,
    PipelineHandle, Result as HalResult, ShaderDesc, ShaderHandle,
};
use zengpu_zslc::backend::{cuda, hip, msl, spirv};
use zengpu_zslc::frontend::diagnostic::Diagnostic;
use zengpu_zslc::frontend::params::Value;
use zengpu_zslc::frontend::parser::{Shader, parse_compute, parse_items};
use zengpu_zslc::ir::{EntryKind, Module, Mutability};

use crate::ZslShader;

/// A value for a kernel's `const` or `type` parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ZslValue {
    U32(u32),
    F32(f32),
    Type(DType),
}

impl From<u32> for ZslValue {
    fn from(value: u32) -> Self {
        ZslValue::U32(value)
    }
}

impl From<f32> for ZslValue {
    fn from(value: f32) -> Self {
        ZslValue::F32(value)
    }
}

impl From<DType> for ZslValue {
    fn from(value: DType) -> Self {
        ZslValue::Type(value)
    }
}

/// A kernel with parameters changed, from [`ZslShader::with`]. Nothing compiles until
/// [`Self::create`] or [`Self::compute_pipeline`], and each call compiles again: keep the
/// pipeline.
#[derive(Debug, Clone)]
pub struct ZslVariant<'a> {
    name: &'static str,
    source: &'static str,
    values: Vec<(&'a str, ZslValue)>,
}

impl ZslShader {
    /// The kernel with its `const` or `type` parameter `name` set to `value`. A wrong name or kind
    /// is an error when the variant compiles.
    pub fn with<'a>(&self, name: &'a str, value: impl Into<ZslValue>) -> ZslVariant<'a> {
        ZslVariant {
            name: self.name,
            source: self.params,
            values: vec![(name, value.into())],
        }
    }
}

impl<'a> ZslVariant<'a> {
    /// The last value set for a name counts.
    pub fn with(mut self, name: &'a str, value: impl Into<ZslValue>) -> Self {
        self.values.push((name, value.into()));
        self
    }

    /// The shader and its entry point, as [`create_zsl`].
    pub fn create(&self, device: &dyn GpuDevice) -> HalResult<(ShaderHandle, String)> {
        create(device, self.source, &self.parse()?)
    }

    /// The kernel as a pipeline ready to dispatch on `device`, as [`create_zsl_pipeline`].
    pub fn compute_pipeline(&self, device: &dyn GpuDevice) -> HalResult<PipelineHandle> {
        pipeline(device, self.source, &self.parse()?)
    }

    fn parse(&self) -> HalResult<Module> {
        if self.source.is_empty() {
            return Err(GpuError::ShaderCompile(
                "zsl: not a kernel with `const` or `type` parameters".into(),
            ));
        }
        let values = self
            .values
            .iter()
            .map(|&(name, value)| Ok((name, lower(value)?)))
            .collect::<HalResult<Vec<_>>>()?;
        parse_items(self.source, &values)
            .map_err(|e| failed(self.source, &e.msg, e.at))?
            .into_iter()
            .find(|item| item.name == self.name)
            .and_then(|item| match item.shader {
                Shader::Compute(module) => Some(module),
                Shader::Graphics(_) => None,
            })
            .ok_or_else(|| GpuError::ShaderCompile(format!("zsl: no kernel `{}`", self.name)))
    }
}

fn lower(value: ZslValue) -> HalResult<Value> {
    let name = match value {
        ZslValue::U32(v) => return Ok(Value::U32(v)),
        ZslValue::F32(v) => return Ok(Value::F32(v)),
        ZslValue::Type(dtype) => match dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::F64 => "f64",
            DType::I8 => "i8",
            DType::I32 => "i32",
            DType::U8 => "u8",
            DType::U32 => "u32",
            DType::U64 => "u64",
            DType::I16 | DType::I64 | DType::U16 | DType::Bool => {
                return Err(GpuError::ShaderCompile(format!(
                    "zsl: no type for {dtype:?}"
                )));
            }
        },
    };
    Ok(Value::Type(name.into()))
}

/// Lowers the compute kernel in `src` for `device` and creates the shader. Returns it with its
/// entry point. Parse and lowering failures are [`GpuError::ShaderCompile`].
pub fn create_zsl(device: &dyn GpuDevice, src: &str) -> HalResult<(ShaderHandle, String)> {
    create(device, src, &parse(src)?)
}

/// The compute kernel in `src` as a pipeline ready to dispatch on `device`, with its own entry
/// point and workgroup size. Destroy it with [`GpuDevice::destroy_pipeline`]; no shader is left
/// behind.
pub fn create_zsl_pipeline(device: &dyn GpuDevice, src: &str) -> HalResult<PipelineHandle> {
    pipeline(device, src, &parse(src)?)
}

fn pipeline(device: &dyn GpuDevice, src: &str, module: &Module) -> HalResult<PipelineHandle> {
    let EntryKind::Compute { local_size, .. } = module.entry.kind else {
        return Err(GpuError::ShaderCompile("zsl: not a compute kernel".into()));
    };
    let (shader, entry) = create(device, src, module)?;
    let pipeline = device.create_compute_pipeline(ComputePipelineDesc {
        shader,
        entry: &entry,
        block: local_size,
    });
    device.destroy_shader(shader);
    pipeline
}

fn parse(src: &str) -> HalResult<Module> {
    parse_compute(src).map_err(|e| failed(src, &e.msg, e.at))
}

/// `msg` with the line and column of byte `at`, and that line of the source.
fn failed(src: &str, msg: &str, at: Option<usize>) -> GpuError {
    let place = at.and_then(|at| src.get(..at)).map(|before| {
        let start = before.rfind('\n').map_or(0, |end| end + 1);
        let line = src[start..].lines().next().unwrap_or_default();
        let row = before.matches('\n').count() + 1;
        let column = before[start..].chars().count() + 1;
        format!(" at {row}:{column}\n{line}")
    });
    GpuError::ShaderCompile(format!("zsl: {msg}{}", place.unwrap_or_default()))
}

fn create(device: &dyn GpuDevice, src: &str, module: &Module) -> HalResult<(ShaderHandle, String)> {
    let lowering = |d: Diagnostic| failed(src, &d.message, d.span);
    let buffers: Vec<_> = module
        .buffer_access()
        .into_iter()
        .map(|access| match access {
            Mutability::Read => BufferAccess::Read,
            Mutability::ReadWrite => BufferAccess::ReadWrite,
        })
        .collect();
    let create = |desc: ShaderDesc<'_>| device.create_shader(desc.with_buffers(&buffers));
    match device.backend() {
        BackendPreference::OpenGl => Err(GpuError::Unsupported(
            "OpenGL shader lowering is not implemented".into(),
        )),
        BackendPreference::Hip => {
            let s = hip::lower_compute(module).map_err(lowering)?;
            Ok((create(ShaderDesc::hip(&s.source))?, s.entry))
        }
        BackendPreference::Cuda => {
            let s = cuda::lower_compute(module).map_err(lowering)?;
            Ok((create(ShaderDesc::cuda_src(&s.source))?, s.entry))
        }
        BackendPreference::Metal => {
            let s = msl::lower_compute(module).map_err(lowering)?;
            Ok((create(ShaderDesc::msl(&s.source))?, s.entry.to_string()))
        }
        _ => {
            let words = spirv::lower_compute(module).map_err(lowering)?;
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            Ok((create(ShaderDesc::spirv(&bytes))?, "main".to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use zengpu_cpu::CpuDevice;
    use zengpu_hal::{GpuDevice, GpuError};

    use super::create_zsl;

    const SCALE: &str = "push P { n: u32, k: f32 }
        @workgroup_size(64)
        kernel scale(x: device mut buffer<f32>, p: P, id: global_id) {
            if id.x < p.n { x[id.x] = x[id.x] * p.k }
        }";

    #[test]
    fn text_kernel_becomes_shader_and_bad_text_is_compile_error() {
        let d = CpuDevice::new();
        let (shader, entry) = create_zsl(&d, SCALE).unwrap();
        assert_eq!(entry, "main");
        d.destroy_shader(shader);
        let bad = create_zsl(&d, &SCALE.replace("p.k", "p.missing"));
        assert!(matches!(bad, Err(GpuError::ShaderCompile(_))), "{bad:?}");
    }

    #[test]
    fn a_parse_error_names_the_line_and_column() {
        let bad = "@workgroup_size(64)\nkernel k(id global_id) {}";
        let Err(GpuError::ShaderCompile(message)) = create_zsl(&CpuDevice::new(), bad) else {
            panic!("parsed");
        };
        assert!(
            message.ends_with(" at 2:13\nkernel k(id global_id) {}"),
            "{message}"
        );
    }
}
