//! Native ZSL, compiled for all backends at build time.
//!
//! [`zsl!`] turns each kernel into a module. Its `Args` names what the kernel takes, and `run`
//! takes the number of items:
//!
//! ```
//! use zengpu_shader::{Buffer, DeviceRef, zsl};
//! # use zengpu_shader::_zsl_priv::Result;
//!
//! zsl! {
//!     @workgroup_size(256)
//!     kernel scale(src: device buffer<f32>, dst: device mut buffer<f32>, k: f32, id: global_id) {
//!         dst[id.x] = src[id.x] * k
//!     }
//! }
//!
//! fn halve(device: &impl DeviceRef, values: &[f32]) -> Result<Vec<f32>> {
//!     let scale = scale::kernel(device)?;
//!     let src = Buffer::from_slice(device, values)?;
//!     let dst = Buffer::new(device, values.len())?;
//!     scale.run(values.len(), scale::Args { src: &src, dst: &dst, k: 0.5 })?;
//!     dst.read()
//! }
//! ```
//!
//! [`Kernel`] has the calls, and [`Batch`] puts many of them in one submit. A kernel whose threads
//! share memory or wait for each other takes workgroups, with `run_groups`.
//!
//! # Raw shaders
//!
//! [`zsl_shader!`] gives one entry point as a [`ZslShader`] for code on the raw HAL, and
//! `scale::SHADER` above is the same thing. It holds SPIR-V (Vulkan), HIP C++ (ROCm), MSL (Metal)
//! and CUDA C++ (NVIDIA). Pick one at runtime with [`ZslShader::for_backend`].
//!
//! Each backend lowers independently. A failed lowering is an `Err` field with its diagnostic, not
//! a build failure. `@backends(hip, cuda)` before the entry point makes the listed backends a hard
//! build error.
//!
//! [`ZslShader::into_compiled`] gives a [`CompiledModule`]. A missing backend returns
//! [`BackendUnavailable`], never a substituted artifact.
//!
//! # Index checks
//!
//! With the `index-checks` feature the kernels of [`zsl!`] check what they index: buffers, and
//! shared and private arrays. A call then waits, and is an error that names the first thread to
//! leave one, as `` kernel `fall`: `all[1007]` is past its 1000, in thread [7, 0, 0] ``. Such a read
//! gets the last element, and such a write does nothing. It is for debugging: it costs a wait for
//! each call and a compare for each access, and nothing at all when off.
//!
//! Not checked: [`Kernel::pipeline`] and [`ZslShader`] on the raw HAL, matrix tiles, `copy_async`,
//! `load_u32_at`, and an array field of a struct in a buffer, whose neighbours are in range too.
//!
//! # Language
//!
//! Compute, vertex and fragment entry points take bindless buffers and push constants, and use vectors,
//! matrices, `if`, `for`, shared memory, atomics, and subgroup and workgroup reductions. Graphics adds
//! swizzles, constant arrays, `vertex_index`, `frag_coord`, texture sampling, `discard` and dual-source
//! output. There are no modules or recursion. Clip space has +y up and depth 0 to 1
//! on every backend. `frag_coord`, viewports, scissors and textures count y from the top.
//!
//! A block holds any number of entry points, `push` blocks and `fn`s, in any order, except that a
//! `fn` or `push` block comes before its first use. A kernel takes scalars one by one, as
//! `k: f32`, `n: u32` or `i: i32`, as a struct, or as a `push` block, whose fields join the others
//! in `Args`.
//! `pub kernel` makes the module public.
//!
//! ## Structs
//!
//! A Rust struct with [`ZslType`] is a type here too, by its Rust name:
//!
//! ```
//! use zengpu_shader::{ZslType, zsl};
//!
//! #[repr(C)]
//! #[derive(Clone, Copy, ZslType)]
//! struct Particle {
//!     pos: [f32; 3],
//!     hits: u32,
//! }
//!
//! #[repr(C)]
//! #[derive(Clone, Copy, ZslType)]
//! struct Step {
//!     by: [f32; 3],
//! }
//!
//! zsl! {
//!     @workgroup_size(64)
//!     kernel fall(all: device mut buffer<Particle>, step: Step, id: global_id) {
//!         let p = all[id.x]
//!         p.pos[1] = p.pos[1] + step.by[1]
//!         all[id.x] = p
//!         if p.pos[1] < 0.0 { all[id.x].hits = p.hits + 1 }
//!     }
//! }
//! ```
//!
//! `Args` then has `all: &Buffer<Particle>` and `step: Step`. Shared arrays take structs, `let p:
//! Particle` starts one zeroed, and an atomic takes a field, as `atomic_add(all[i].hits, 1)`. A
//! read of one field loads that field alone. Vertex and fragment entry points take none yet, nor do
//! `fn` params.
//!
//! In ZSL text, without Rust types, it is `struct Particle { pos: array<f32, 3>, hits: u32 }`.
//!
//! ## Kernel parameters
//!
//! `const` and `type` lines ahead of everything else give a kernel values to vary:
//!
//! ```text
//! const TILE: u32 = 64
//! const CELLS: u32 = TILE * TILE
//! type T = f32
//! @workgroup_size(TILE)
//! kernel fill(out: device mut buffer<T>, id: global_id) { ... }
//! ```
//!
//! They are literals and type names by the time the kernel compiles, so they also work in attributes
//! and array lengths. An `if` they decide keeps only its branch, though both must type check, so a
//! switch costs nothing on the gpu. A constant is `u32` or `f32`. The build checks the
//! defaults. With the `runtime` feature, `FILL.with("TILE", 128).with("T", DType::Bf16)` builds the
//! kernel with other values, and constants made from them follow.
//!
//! ## Views and aliasing
//!
//! `view v: array<u32x4> = s` in a kernel reads the shared array `s` as `u32`, `u32x2` or `u32x4`
//! elements. Vulkan needs `VK_KHR_workgroup_memory_explicit_layout` for it.
//!
//! One buffer may be bound to two params of different element types. Backends do not track that, so put
//! a `barrier()` between a write through one and a read through the other.
//!
//! ## Cooperative matrices
//!
//! Tiles are `frag<T, 16, 16, a>` and `frag<T, 16, 16, b>` with `f16`, `bf16`, `f32` or `i8`. Floats
//! accumulate into `frag<f32, 16, 16, acc>`, `i8` into `frag<i32, 16, 16, acc>`:
//!
//! ```text
//! let fa: frag<bf16, 16, 16, a> = frag_load_a(a, 0, 16)
//! let fb: frag<bf16, 16, 16, b> = frag_load_b(b, 0, 16)
//! let acc: frag<f32, 16, 16, acc> = mma(fa, fb, frag_zero_acc())
//! frag_store(out, 0, 16, acc)
//! ```
//!
//! `bf16` tiles run on HIP gfx12 wave32 and CUDA sm_80 or newer; SPIR-V and MSL refuse them. Their
//! elements are read as `f32`, and `frag_set` rounds to nearest even. There is no `bf16` accumulator.
//!
//! ## `f64`
//!
//! A scalar, local, shared and buffer element type in compute, on HIP, CUDA, and Vulkan with
//! `Features::FLOAT64`. Metal refuses it. A plain literal such as `1.5` takes `f64` next to an `f64`
//! value, at full precision, so one kernel text serves `type T = f32` and `f64`. Anything else is
//! converted explicitly, as in `f64(x)` or `f32(x)`. `workgroup_reduce_*` takes `f64`. Push constants,
//! atomics and subgroup reductions do not.
//!
//! It works with arithmetic, comparisons, `fma`, `abs`, `sign`, `min`, `max`, `clamp`, `mix`, `floor`,
//! `ceil`, `fract`, `round_even`, `sqrt`, `rsqrt`, `exp`, `log`, `pow` and `tanh`. Vulkan computes the
//! last four in software, within a few ulp, and refuses the trigonometric ones.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::slice;

use zengpu_hal::{
    BackendPreference, BufferAccess, ComputePipelineDesc, GpuDevice, GpuError, MathMode,
    PipelineHandle, Result as HalResult, ShaderDesc, ShaderHandle,
};

#[cfg(test)]
extern crate self as zengpu_shader;

mod batch;
mod buffer;
#[cfg(feature = "index-checks")]
mod checks;
mod device;
mod kernel;
#[cfg(feature = "runtime")]
mod runtime;
mod texture;
#[cfg(feature = "runtime")]
pub use runtime::{ZslValue, ZslVariant, create_zsl, create_zsl_pipeline};

pub use batch::Batch;
pub use buffer::Buffer;
pub use device::{DeviceRef, finish};
pub use kernel::{Count, ItemKernel, Kernel, KernelDef};
pub use texture::{Image, Sampler, Texture};

/// Buffer element kind in `ZslShader` reflection. Own copy: `zengpu-zsl` is a proc-macro crate and
/// exports no types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScalarKind {
    F32,
    U32,
    I32,
    /// A `buffer<u64>` element, 8 bytes; needs `Features::ATOMIC_U64`.
    U64,
    /// A `buffer<f64>` element, 8 bytes; needs `Features::FLOAT64` on Vulkan.
    F64,
    /// A `buffer<f16>` element (buffers only; packed two per word on Vulkan).
    F16,
    /// A `buffer<bf16>` element (buffers only; packed two per word on Vulkan).
    Bf16,
    /// Buffers only; packed four per `u32` word on Vulkan.
    I8,
    /// Buffers only; packed four per `u32` word on Vulkan.
    U8,
    /// A graphics push-constant `mat4x4<f32>`. Never a buffer element.
    Mat4,
    /// A graphics push-constant `f32x2` param.
    Vec2,
    /// A graphics push-constant `f32x4` param.
    Vec4,
}

/// What one push-constant-block member actually holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParamKind {
    /// Buffer param: the push member is a `u32` slot in the table for `binding`, not `elem`.
    /// `binding` is an `SSBO_BINDING_*` in zengpu-vulkan.
    BufferIndex { elem: ScalarKind, binding: u32 },
    /// A `u32` slot in the sampled-texture table at `binding`.
    TextureIndex { binding: u32 },
    /// A `u32` slot in the storage-image table at `binding`.
    ImageIndex { binding: u32 },
    /// A push-constant scalar, stored as its declared type.
    Scalar { kind: ScalarKind },
}

/// Push-constant layout of one param in a `const ZslShader`.
#[derive(Debug, Clone, Copy)]
pub struct ParamLayout {
    pub name: &'static str,
    pub offset: u32,
    /// Size in bytes (4 for a bindless index/scalar; 64 for `mat4x4<f32>`).
    pub size: u32,
    pub kind: ParamKind,
}

/// All backends for one ZSL shader, from `zsl_shader!`. A field is `Err` if the target has no output (not
/// expressible, or its feature is off). Use `for_backend` at runtime.
pub struct ZslShader {
    /// Name of the kernel or entry point.
    pub name: &'static str,
    /// SPIR-V words for Vulkan (and any other SPIR-V consumer).
    pub spv: Result<&'static [u32], &'static str>,
    /// HIP C++ source for AMD ROCm (compiled at runtime via hipRTC).
    pub hip: Result<&'static str, &'static str>,
    /// Metal Shading Language source for Apple Metal.
    pub msl: Result<&'static str, &'static str>,
    /// CUDA C++ source for NVIDIA CUDA (compiled at runtime via NVRTC).
    pub cuda: Result<&'static str, &'static str>,
    /// HIP kernel symbol, `zsl_<name>` for `kernel <name>`.
    pub hip_entry: &'static str,
    /// CUDA kernel symbol, `zsl_<name>` for `kernel <name>`.
    pub cuda_entry: &'static str,
    /// `@workgroup_size` of a kernel, zeros for graphics.
    pub block: [u32; 3],
    /// Source of a kernel that declares `const` or `type` parameters, else empty.
    #[doc(hidden)]
    pub params: &'static str,
    /// Push-constant layout and binding metadata. Compute: buffer params, then scalars. Graphics:
    /// scalars, then buffer params.
    pub reflection: &'static [ParamLayout],
    /// What it does with each `buffer` param, in declaration order.
    pub buffers: &'static [BufferAccess],
}

impl ZslShader {
    /// Falls back to SPIR-V for backends other than HIP, Metal or CUDA.
    pub fn for_backend(
        &self,
        backend: BackendPreference,
    ) -> HalResult<(ShaderDesc<'_>, &'static str)> {
        let (desc, entry) = match backend {
            BackendPreference::OpenGl => {
                return Err(GpuError::Unsupported(
                    "OpenGL shader lowering is not implemented".into(),
                ));
            }
            BackendPreference::Hip => (ShaderDesc::hip(self.hip_src()?), self.hip_entry),
            BackendPreference::Metal => (ShaderDesc::msl(self.msl_src()?), "zsl_main"),
            BackendPreference::Cuda => (ShaderDesc::cuda_src(self.cuda_src()?), self.cuda_entry),
            _ => (self.spirv_desc()?, "main"),
        };
        Ok((desc.with_buffers(self.buffers), entry))
    }

    /// `Err` if there is no artifact, or its feature is off.
    pub fn create(&self, device: &dyn GpuDevice) -> HalResult<(ShaderHandle, &'static str)> {
        let (desc, entry) = self.for_backend(device.backend())?;
        Ok((device.create_shader(desc)?, entry))
    }

    /// [`Self::create`] with `math`: [`MathMode::Precise`] for results to check against the CPU
    /// backend, or math that relies on inf, NaN or signed zeros.
    pub fn create_with_math(
        &self,
        device: &dyn GpuDevice,
        math: MathMode,
    ) -> HalResult<(ShaderHandle, &'static str)> {
        let (desc, entry) = self.for_backend(device.backend())?;
        Ok((device.create_shader(desc.with_math(math))?, entry))
    }

    /// The kernel as a pipeline ready to dispatch on `device`, with its own entry point and
    /// workgroup size. Destroy it with [`GpuDevice::destroy_pipeline`]; no shader is left behind.
    pub fn compute_pipeline(&self, device: &dyn GpuDevice) -> HalResult<PipelineHandle> {
        if self.block.contains(&0) {
            return Err(GpuError::PipelineCreation(
                "zsl: a graphics shader has no compute pipeline".into(),
            ));
        }
        let (shader, entry) = self.create(device)?;
        let pipeline = device.create_compute_pipeline(ComputePipelineDesc {
            shader,
            entry,
            block: self.block,
        });
        device.destroy_shader(shader);
        pipeline
    }

    /// Convenience: SPIR-V [`ShaderDesc`] for Vulkan-only callers.
    pub fn spirv_desc(&self) -> HalResult<ShaderDesc<'_>> {
        let words = self.spirv_words()?;
        let bytes = unsafe { slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
        Ok(ShaderDesc::spirv(bytes).with_buffers(self.buffers))
    }

    pub fn spirv_words(&self) -> HalResult<&'static [u32]> {
        self.spv.map_err(|msg| unavailable(BackendId::Spirv, msg))
    }

    pub fn hip_src(&self) -> HalResult<&'static str> {
        self.hip.map_err(|msg| unavailable(BackendId::Hip, msg))
    }

    pub fn msl_src(&self) -> HalResult<&'static str> {
        self.msl.map_err(|msg| unavailable(BackendId::Metal, msg))
    }

    pub fn cuda_src(&self) -> HalResult<&'static str> {
        self.cuda.map_err(|msg| unavailable(BackendId::Cuda, msg))
    }
}

fn unavailable(backend: BackendId, msg: &str) -> GpuError {
    GpuError::ShaderCompile(format!(
        "zsl: no {} artifact for this shader: {msg}",
        backend.name()
    ))
}

/// ZSL lowering target. Variants are ordered so `CompiledModule::artifacts` iterates stably; the
/// order carries no other meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BackendId {
    Spirv,
    Hip,
    Cuda,
    Metal,
    Dx,
}

impl BackendId {
    /// Name in `@backends(...)` and diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            BackendId::Spirv => "spirv",
            BackendId::Hip => "hip",
            BackendId::Cuda => "cuda",
            BackendId::Metal => "metal",
            BackendId::Dx => "dx",
        }
    }

    /// Cargo feature for this backend's emitter, named in `BackendUnavailable`.
    pub fn required_cargo_feature(self) -> &'static str {
        match self {
            BackendId::Spirv => "spirv",
            BackendId::Hip => "hip",
            BackendId::Cuda => "cuda",
            BackendId::Metal => "metal",
            BackendId::Dx => "dx",
        }
    }
}

/// Output of one backend. `DxHlsl` and `Dxil` are placeholders that no emitter produces.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum BackendArtifact {
    /// SPIR-V words for Vulkan (and any other SPIR-V consumer).
    Spirv(Vec<u32>),
    /// HIP C++ source for AMD ROCm (compiled at runtime via hipRTC).
    HipSource(String),
    /// CUDA C++ source for NVIDIA CUDA (compiled at runtime via NVRTC).
    CudaSource(String),
    /// Metal Shading Language source for Apple Metal.
    MetalSource(String),
    /// HLSL source for DirectX. Placeholder, no emitter.
    DxHlsl(String),
    /// DXIL for DirectX 12. Placeholder, no emitter.
    Dxil(Vec<u8>),
}

/// No artifact for the requested backend: feature off, or nothing for this stage (graphics has no
/// HIP). Never substitutes another backend's artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendUnavailable {
    pub backend: BackendId,
    pub required_cargo_feature: &'static str,
}

impl Display for BackendUnavailable {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "no {:?} artifact available (enable the \"{}\" cargo feature, and confirm this shader targets that backend)",
            self.backend, self.required_cargo_feature
        )
    }
}

impl Error for BackendUnavailable {}

/// Any set of backend artifacts for one ZSL module. Unlike the fixed fields of `ZslShader`, adding
/// a backend needs no caller changes.
#[derive(Debug, Clone, Default)]
pub struct CompiledModule {
    pub artifacts: BTreeMap<BackendId, BackendArtifact>,
}

impl CompiledModule {
    /// Returns the artifact for `backend`. Never substitutes another backend's output. Ask for a
    /// fallback explicitly.
    pub fn artifact(&self, backend: BackendId) -> Result<&BackendArtifact, BackendUnavailable> {
        self.artifacts
            .get(&backend)
            .ok_or_else(|| BackendUnavailable {
                backend,
                required_cargo_feature: backend.required_cargo_feature(),
            })
    }
}

impl ZslShader {
    /// `Err` fields have no artifact. `artifact()` reports `BackendUnavailable`.
    pub fn into_compiled(&self) -> CompiledModule {
        let mut artifacts = BTreeMap::new();
        if let Ok(words) = self.spv {
            artifacts.insert(BackendId::Spirv, BackendArtifact::Spirv(words.to_vec()));
        }
        if let Ok(src) = self.hip {
            artifacts.insert(BackendId::Hip, BackendArtifact::HipSource(src.to_string()));
        }
        if let Ok(src) = self.cuda {
            artifacts.insert(
                BackendId::Cuda,
                BackendArtifact::CudaSource(src.to_string()),
            );
        }
        if let Ok(src) = self.msl {
            artifacts.insert(
                BackendId::Metal,
                BackendArtifact::MetalSource(src.to_string()),
            );
        }
        CompiledModule { artifacts }
    }
}

pub use zengpu_zsl::{ZslType, zsl, zsl_shader};

/// For code the macros generate. Semver-exempt; do not use directly.
#[doc(hidden)]
pub mod _zsl_priv {
    #[cfg(feature = "index-checks")]
    pub use super::checks::{Checked, CheckedPlace};
    pub use super::device::SharedDevice;
    pub use super::kernel::{Bind, Bound};
    pub use zengpu_hal::{Bf16, BufferAccess, F16, Pod, Result, Scalar};
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod zsl_native_tests {
    //! Native ZSL syntax through the macros (no syn/quote in the pipeline).

    use crate::{ZslShader, zsl_shader};
    use zengpu_cpu::CpuDevice;
    use zengpu_hal::{BackendPreference, GpuDevice, GpuError};

    const SPIRV_MAGIC: u32 = 0x0723_0203;

    #[test]
    fn only_a_kernel_becomes_a_compute_pipeline() {
        const KERNEL: ZslShader = zsl_shader!(
            @workgroup_size(8, 4)
            kernel clear(x: device mut buffer<f32>, id: global_id) { x[id.x] = 0.0 }
        );
        const FRAGMENT: ZslShader = zsl_shader!(
            fragment fs(@location(0) color: f32x3) -> f32x4 { color.extend(1.0) }
        );
        let device = CpuDevice::new();
        assert_eq!(KERNEL.block, [8, 4, 1]);
        device.destroy_pipeline(KERNEL.compute_pipeline(&device).unwrap());
        assert!(matches!(
            FRAGMENT.compute_pipeline(&device),
            Err(GpuError::PipelineCreation(_))
        ));
    }

    #[test]
    fn native_saxpy_compiles_to_spirv() {
        const SHADER: ZslShader = zsl_shader!(
            push SaxpyPush { n: u32, alpha: f32 }
            @workgroup_size(256)
            kernel saxpy(
                push: SaxpyPush,
                x: device buffer<f32>,
                y: device mut buffer<f32>,
                id: global_id,
            ) {
                let i = id.x
                if i < push.n {
                    y[i] = push.alpha * x[i] + y[i]
                }
            }
        );
        assert!(!SHADER.spv.unwrap().is_empty());
        assert_eq!(SHADER.spv.unwrap()[0], SPIRV_MAGIC, "valid SPIR-V header");
        assert!(
            matches!(
                SHADER.for_backend(BackendPreference::OpenGl),
                Err(GpuError::Unsupported(_))
            ),
            "the OpenGL placeholder must not silently receive Vulkan SPIR-V"
        );
        #[cfg(feature = "hip")]
        {
            assert_eq!(SHADER.hip_entry, "zsl_saxpy");
            assert!(SHADER.hip.unwrap().contains("void zsl_saxpy("));
            let (_, entry) = SHADER.for_backend(BackendPreference::Hip).unwrap();
            assert_eq!(entry, "zsl_saxpy");
        }
    }

    #[test]
    fn native_vertex_fragment_and_module_forms_compile() {
        const MVP: ZslShader = zsl_shader!(
            push Mvp { mvp: mat4x4<f32> }
            vertex vs(@location(0) pos: f32x3, m: Mvp) -> f32x4 {
                m.mvp * pos.extend(1.0)
            }
        );
        const VARYING: ZslShader = zsl_shader!(
            vertex vs(@location(0) pos: f32x4, @location(1) uv: f32x2) -> (f32x4, f32x2) {
                (pos, uv)
            }
        );
        const FRAGMENT: ZslShader = zsl_shader!(
            fragment fs(@location(0) color: f32x4) -> f32x4 {
                color * 0.5
            }
        );
        const COPY: ZslShader = zsl_shader!(
            module zengpu.examples.copy
            @workgroup_size(64)
            kernel copy(
                src: device buffer<f32>,
                dst: device mut buffer<f32>,
                id: global_id,
            ) {
                let i = id.x
                dst[i] = src[i]
            }
        );
        for shader in [MVP, VARYING, FRAGMENT, COPY] {
            assert_eq!(shader.spv.unwrap()[0], SPIRV_MAGIC, "valid SPIR-V header");
        }
    }
}

#[cfg(test)]
mod struct_tests {
    use zengpu_hal::Scalar;

    use crate::{Buffer, ZslShader, ZslType, zsl, zsl_shader};

    #[repr(C)]
    #[derive(Clone, Copy, ZslType)]
    pub struct Settings {
        len: u32,
        r#type: i32,
        turn: [[f32; 2]; 2],
    }

    #[test]
    fn scalars_come_in_memory_order() {
        let settings = Settings {
            len: 1024,
            r#type: -7,
            turn: [[1.0, 2.0], [3.0, 4.0]],
        };
        let expected = [
            Scalar::U32(1024),
            Scalar::I32(-7),
            Scalar::F32(1.0),
            Scalar::F32(2.0),
            Scalar::F32(3.0),
            Scalar::F32(4.0),
        ];
        assert_eq!(settings.to_scalars(), expected);
    }

    // a type of the same name as one further out
    mod inner {
        use crate::{ZslType, zsl};

        #[repr(C)]
        #[derive(Clone, Copy, ZslType)]
        pub struct Settings {
            pub scale: f32,
        }

        zsl! {
            const N: u32 = 4
            @workgroup_size(N)
            pub kernel fill(x: device mut buffer<f32>, s: Settings, id: global_id) {
                x[id.x] = s.scale
            }
        }

        #[test]
        fn the_nearest_type_counts() {
            assert_eq!(fill::SHADER.reflection.len(), 2);
            assert_eq!(Settings { scale: 1.0 }.to_scalars().len(), 1);
        }
    }

    #[test]
    fn types_and_kernels_of_a_function_fit_together() {
        #[repr(C)]
        #[derive(Clone, Copy, ZslType)]
        struct Local {
            scale: f32,
        }
        zsl! {
            kernel fill(x: device mut buffer<Local>, s: Local) { x[0] = s x[1].scale = 0.0 }
        }
        let args = |x| fill::Args {
            x,
            s: Local { scale: 1.0 },
        };
        let _: fn(&'static Buffer<Local>) -> fill::Args<'static> = args;
        // from another module, where the kernel is public
        let args = |x| inner::fill::Args {
            x,
            s: inner::Settings { scale: 1.0 },
        };
        let _: fn(&'static Buffer<f32>) -> inner::fill::Args<'static> = args;
    }

    #[test]
    fn a_raw_shader_takes_them_too() {
        const SHADER: ZslShader = zsl_shader!(
            @workgroup_size(4)
            kernel fill(x: device mut buffer<f32>, s: Settings, id: global_id) {
                x[id.x] = s.turn[1][0]
            }
        );
        let names: Vec<_> = SHADER.reflection.iter().map(|p| p.name).collect();
        assert_eq!(names[..4], ["x", "s.len", "s.type", "s.turn[0][0]"]);
    }
}
