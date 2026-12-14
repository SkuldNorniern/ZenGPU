//! ZSL compiled at runtime. Kernels whose shape comes from the device (tile sizes, element types,
//! row counts) are written as ZSL text and lowered only for the backend that runs them.

use zengpu_hal::{
    BackendPreference, GpuDevice, GpuError, Result as HalResult, ShaderDesc, ShaderHandle,
};
use zengpu_zslc::backend::{cuda, hip, msl, spirv};
use zengpu_zslc::frontend::diagnostic::Diagnostic;
use zengpu_zslc::frontend::parser::parse_compute;

/// Lowers the compute kernel in `src` for `device` and creates the shader. Returns it with its
/// entry point. Parse and lowering failures are [`GpuError::ShaderCompile`].
pub fn create_zsl(device: &dyn GpuDevice, src: &str) -> HalResult<(ShaderHandle, String)> {
    let module = parse_compute(src)
        .map_err(|e| GpuError::ShaderCompile(format!("zsl parse: {} (at {:?})", e.msg, e.at)))?;
    let lowering = |d: Diagnostic| GpuError::ShaderCompile(format!("zsl lowering: {}", d.message));
    match device.backend() {
        BackendPreference::OpenGl => Err(GpuError::Unsupported(
            "OpenGL shader lowering is not implemented".into(),
        )),
        BackendPreference::Hip => {
            let s = hip::lower_compute(&module).map_err(lowering)?;
            Ok((device.create_shader(ShaderDesc::hip(&s.source))?, s.entry))
        }
        BackendPreference::Cuda => {
            let s = cuda::lower_compute(&module).map_err(lowering)?;
            Ok((
                device.create_shader(ShaderDesc::cuda_src(&s.source))?,
                s.entry,
            ))
        }
        BackendPreference::Metal => {
            let s = msl::lower_compute(&module).map_err(lowering)?;
            Ok((
                device.create_shader(ShaderDesc::msl(&s.source))?,
                s.entry.to_string(),
            ))
        }
        _ => {
            let words = spirv::lower_compute(&module).map_err(lowering)?;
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
}
