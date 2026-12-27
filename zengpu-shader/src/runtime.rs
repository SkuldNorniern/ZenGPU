//! ZSL compiled at runtime. Kernels whose shape comes from the device (tile sizes, element types,
//! row counts) are written as ZSL text and lowered only for the backend that runs them.

use zengpu_hal::{
    BackendPreference, ComputePipelineDesc, GpuDevice, GpuError, PipelineHandle,
    Result as HalResult, ShaderDesc, ShaderHandle,
};
use zengpu_zslc::backend::{cuda, hip, msl, spirv};
use zengpu_zslc::frontend::diagnostic::Diagnostic;
use zengpu_zslc::frontend::parser::parse_compute;
use zengpu_zslc::ir::{EntryKind, Module};

/// Lowers the compute kernel in `src` for `device` and creates the shader. Returns it with its
/// entry point. Parse and lowering failures are [`GpuError::ShaderCompile`].
pub fn create_zsl(device: &dyn GpuDevice, src: &str) -> HalResult<(ShaderHandle, String)> {
    create(device, src, &parse(src)?)
}

/// The compute kernel in `src` as a pipeline ready to dispatch on `device`, with its own entry
/// point and workgroup size. Destroy it with [`GpuDevice::destroy_pipeline`]; no shader is left
/// behind.
pub fn create_zsl_pipeline(device: &dyn GpuDevice, src: &str) -> HalResult<PipelineHandle> {
    let module = parse(src)?;
    let EntryKind::Compute { local_size, .. } = module.entry.kind else {
        return Err(GpuError::ShaderCompile("zsl: not a compute kernel".into()));
    };
    let (shader, entry) = create(device, src, &module)?;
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
    match device.backend() {
        BackendPreference::OpenGl => Err(GpuError::Unsupported(
            "OpenGL shader lowering is not implemented".into(),
        )),
        BackendPreference::Hip => {
            let s = hip::lower_compute(module).map_err(lowering)?;
            Ok((device.create_shader(ShaderDesc::hip(&s.source))?, s.entry))
        }
        BackendPreference::Cuda => {
            let s = cuda::lower_compute(module).map_err(lowering)?;
            Ok((
                device.create_shader(ShaderDesc::cuda_src(&s.source))?,
                s.entry,
            ))
        }
        BackendPreference::Metal => {
            let s = msl::lower_compute(module).map_err(lowering)?;
            Ok((
                device.create_shader(ShaderDesc::msl(&s.source))?,
                s.entry.to_string(),
            ))
        }
        _ => {
            let words = spirv::lower_compute(module).map_err(lowering)?;
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            Ok((
                device.create_shader(ShaderDesc::spirv(&bytes))?,
                "main".to_string(),
            ))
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
