use zengpu_hal::{AdapterInfo, GpuInstance};

/// A backend with at least one usable device at runtime.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BackendAvailability {
    /// Short identifier matching the Cargo feature name: `"vulkan"`, `"cuda"`, `"metal"`, `"hip"`,
    /// `"cpu"`.
    pub name: &'static str,
    /// Adapters the backend sees. Never empty: empty backends are dropped.
    pub adapters: Vec<AdapterInfo>,
}

/// Probes every backend enabled at compile time and returns those with at least one device at
/// runtime.
///
/// Only compiled-in features are checked. A build with only `--features cuda` never probes Vulkan.
/// The list is in probe order: Metal (on macOS), Vulkan, CUDA, HIP, CPU. The native backend
/// comes first.
///
/// # Example
///
/// ```no_run
/// for b in zengpu::detect_backends() {
///     println!("{}: {} device(s)", b.name, b.adapters.len());
///     for a in &b.adapters {
///         println!("  - {}", a.name);
///     }
/// }
/// ```
pub fn detect_backends() -> Vec<BackendAvailability> {
    let mut out = Vec::new();
    probe_all(&mut out);
    out
}

fn push_if_nonempty(
    out: &mut Vec<BackendAvailability>,
    name: &'static str,
    inst: &dyn GpuInstance,
) {
    let adapters: Vec<AdapterInfo> = inst
        .enumerate_adapters()
        .into_iter()
        .map(|a| a.info().clone())
        .collect();
    if !adapters.is_empty() {
        out.push(BackendAvailability { name, adapters });
    }
}

fn probe_all(out: &mut Vec<BackendAvailability>) {
    #[cfg(feature = "metal")]
    {
        let inst = zengpu_metal::MetalInstance::new();
        push_if_nonempty(out, "metal", &inst);
    }

    #[cfg(feature = "vulkan")]
    {
        if let Ok(inst) = zengpu_vulkan::VulkanInstance::new() {
            push_if_nonempty(out, "vulkan", &inst);
        }
    }

    #[cfg(feature = "cuda")]
    {
        let inst = zengpu_cuda::CudaInstance::new();
        push_if_nonempty(out, "cuda", &inst);
    }

    #[cfg(feature = "hip")]
    {
        if let Ok(inst) = zengpu_hip::HipInstance::new() {
            push_if_nonempty(out, "hip", &inst);
        }
    }

    #[cfg(feature = "cpu")]
    {
        let inst = zengpu_cpu::CpuInstance;
        push_if_nonempty(out, "cpu", &inst);
    }
}
