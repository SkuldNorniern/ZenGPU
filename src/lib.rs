//! ZenGPU: a native-first GPU runtime for Rust (graphics + general compute).
//!
//! # Cargo features
//!
//! | Feature   | Default | Description |
//! |-----------|---------|-------------|
//! | `vulkan`  | yes     | Vulkan 1.2+ backend (graphics + compute). |
//! | `metal`   | yes     | Metal backend (macOS, graphics + compute); finds nothing elsewhere. |
//! | `compute` | yes     | Device arrays, pooled allocation, elementwise kernels. |
//! | `video`   | yes     | All video codecs: `h264`, `vp9`, `av1`. Each alone leaves the others out. |
//! | `cuda`    | no      | CUDA Driver API backend (NVIDIA, compute only). |
//! | `cpu`     | no      | CPU reference backend for conformance tests. |
//! | `hip`     | no      | HIP/ROCm backend (AMD, compute only). |
//! | `zsl-runtime` | no  | Kernels built at runtime: kernels with parameters changed, or ZSL text. |
//!
//! # Backends
//!
//! [`native`] is Metal on macOS, Vulkan elsewhere. One [`zsl_shader!`] serves both
//! through [`native::shader`].
//! Use [`Device::as_vulkan`] for swapchain and frame-graph work, and `Device::as_cpu` for the
//! CPU conformance oracle.
//! Sub-crates are re-exported under [`vulkan`], [`compute`], `cpu`, `cuda`,
//! [`metal`], `hip`.
//!
//! ```no_run
//! use zengpu::{AdapterRequest, Buffer, Instance, zsl};
//!
//! zsl! {
//!     @workgroup_size(256)
//!     kernel double(x: device mut buffer<f32>, id: global_id) {
//!         x[id.x] = x[id.x] * 2.0
//!     }
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // the backends to look at
//! let instance = Instance::builder().vulkan().build();
//! let adapter = instance
//!     .request_adapter(AdapterRequest::default())
//!     .ok_or("no suitable GPU")?;
//! let device = adapter.open_default()?;
//!
//! let double = double::kernel(&device)?;
//! let x = Buffer::from_slice(&device, &[1.0, 2.0, 3.0])?;
//! double.run(x.len(), double::Args { x: &x })?;
//! assert_eq!(x.read()?, [2.0, 4.0, 6.0]);
//! # Ok(())
//! # }
//! ```

mod adapter;
mod detect;
mod device;
mod instance;
// Nothing starts it yet.
#[allow(dead_code)]
mod log;
#[cfg(any(
    feature = "vulkan",
    all(any(target_os = "macos", target_os = "ios"), feature = "metal")
))]
pub mod native;

pub use adapter::Adapter;
pub use detect::{BackendAvailability, detect_backends};
pub use device::Device;
pub use instance::{Instance, InstanceBuilder};

pub use zengpu_hal as hal;

pub use zengpu_shader as shader;

/// ZSL for every backend, compiled at build time. The language: [`zengpu_shader`].
pub use zengpu_shader::{zsl, zsl_shader};

pub use zengpu_shader::{
    Batch, Buffer, Count, DeviceRef, ItemKernel, Kernel, KernelDef, ZslShader,
};

pub use zengpu_hal::*;

#[cfg(feature = "compute")]
pub use zengpu_compute::{BufferPool, BufferPoolStats, DeviceArray, ElementwiseKernels};

/// Concrete Vulkan types for windowed, backend-aware code. Most code needs only [`Instance`].
#[cfg(feature = "vulkan")]
pub use zengpu_vulkan::{BeginFrame, DeviceContext, Swapchain, VulkanDevice, VulkanInstance};

/// Vulkan backend (1.2+, graphics + compute). Most code: use [`Device::as_vulkan`].
#[cfg(feature = "vulkan")]
pub use zengpu_vulkan as vulkan;

/// CPU reference backend for conformance tests.
#[cfg(feature = "cpu")]
pub use zengpu_cpu as cpu;

/// Device arrays, pooled allocation, elementwise ops and ZSL kernels for small ops.
#[cfg(feature = "compute")]
pub use zengpu_compute as compute;

/// CUDA Driver API compute backend (NVIDIA GPUs, compute HAL only).
#[cfg(feature = "cuda")]
pub use zengpu_cuda as cuda;

/// Apple Metal backend (macOS/iOS, graphics + compute).
#[cfg(feature = "metal")]
pub use zengpu_metal as metal;

/// AMD ROCm/HIP compute backend.
#[cfg(feature = "hip")]
pub use zengpu_hip as hip;
