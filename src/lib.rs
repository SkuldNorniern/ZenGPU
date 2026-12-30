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
//! | `index-checks` | no | For debugging: a kernel that leaves a buffer is an error that says where. |
//!
//! # Easy and raw
//!
//! The names here are the easy layer: a [`Device`], what lives on it ([`Buffer`], [`Texture`],
//! [`Image`]) and kernels called by name, one by one or in a [`Batch`]. All of it frees itself,
//! and keeps in order with the GPU by itself.
//!
//! ```no_run
//! use zengpu::{Buffer, Device, zsl};
//!
//! zsl! {
//!     @workgroup_size(256)
//!     kernel double(x: device mut buffer<f32>, id: global_id) {
//!         x[id.x] = x[id.x] * 2.0
//!     }
//! }
//!
//! # fn main() -> zengpu::Result<()> {
//! let device = Device::open()?;
//! let double = double::kernel(&device)?;
//! let x = Buffer::from_slice(&device, &[1.0, 2.0, 3.0])?;
//! double.run(x.len(), double::Args { x: &x })?;
//! assert_eq!(x.read()?, [2.0, 4.0, 6.0]);
//! # Ok(())
//! # }
//! ```
//!
//! [`hal`] is the raw layer it stands on: plain handles, op lists, queues, memory kinds, video.
//! [`Device::raw`] gives the raw device, and each easy type its `handle()`, so the two mix.
//! [`shader`] has raw shaders and the ZSL language.
//!
//! [`SharedRing`] passes frames to another process. For other shapes than a ring, raw devices share
//! single textures and timelines.
//!
//! # Backends
//!
//! [`Device::open`] takes the first GPU it finds, [`Device::open_on`] one of a backend you name,
//! and [`Instance`] lists them all.
//!
//! [`native`] draws: it is Metal on macOS, Vulkan elsewhere, with raw types. Each backend is its
//! own module too: [`vulkan`], [`metal`], `cuda`, `hip`, `cpu`.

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
mod shared;

pub use adapter::Adapter;
pub use detect::{BackendAvailability, detect_backends};
pub use device::Device;
pub use instance::{Instance, InstanceBuilder};
pub use shared::{SharedFrame, SharedRing, SharedRingExport, SharedRingReader};

/// The raw layer: devices as traits, plain handles, op lists.
pub use zengpu_hal as hal;

/// ZSL, the shader language, and raw shaders in it.
pub use zengpu_shader as shader;

/// Kernels for every backend, compiled at build time. The language: [`shader`].
pub use zengpu_shader::{ZslType, zsl};

pub use zengpu_shader::{
    Batch, Buffer, Count, DeviceRef, Image, ItemKernel, Kernel, KernelDef, Sampler, Texture,
};

pub use zengpu_hal::{
    AdapterInfo, AdapterRequest, AddressMode, BackendPreference, Bf16, BorderColor, CompareFn,
    ComputeCaps, DType, DeviceLimits, DeviceRequest, DeviceType, F16, Features, FilterMode, Format,
    FormatCaps, GpuError, HalCapabilities, MemoryBudget, Pod, Point, PowerPreference, Queue,
    Reduction, Result, SamplerDesc, SurfaceError, UsageError, WaitPolicy,
};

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
