//! Plain descriptor data with no backend types.

use crate::error::{GpuError, Result, UsageError};
use crate::handle::{ShaderHandle, TextureHandle};
use crate::types::{BufferUsage, Format, MemoryUsage, PresentMode, TextureUsage};

/// The default is empty, unused and on the GPU: set `size` and `usage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferDesc {
    /// Size in bytes.
    pub size: u64,
    pub usage: BufferUsage,
    pub memory: MemoryUsage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TexDim {
    /// A flat image. `array_layers > 1` makes a 2D array.
    #[default]
    D2,
    /// A volume. `TextureDesc::depth` is the slice count.
    D3,
    /// Six square layers (+X, -X, +Y, -Y, +Z, -Z). `array_layers` must be `6`.
    Cube,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureDesc {
    pub width: u32,
    pub height: u32,
    /// Depth slices for [`TexDim::D3`]. Must be `1` for `D2` and `Cube`.
    pub depth: u32,
    pub format: Format,
    pub usage: TextureUsage,
    /// MSAA sample count. `1` means no multisampling.
    pub samples: u32,
    pub dimension: TexDim,
    /// Mip levels, including the base level. `1` means no mip chain.
    pub mip_levels: u32,
    /// Array layer count. `1` means a single non-array texture. Must be `6` for [`TexDim::Cube`].
    pub array_layers: u32,
}

/// The default is one 1x1 `Rgba8Unorm` 2D texel with no usage, one sample, mip and layer.
impl Default for TextureDesc {
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            depth: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::default(),
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        }
    }
}

impl TextureDesc {
    /// Whether `GpuDevice::create_shared_texture` takes it, format and usage aside. Checked at
    /// creation on every backend.
    pub fn check_shared(&self) -> Result<()> {
        let one = [self.depth, self.samples, self.mip_levels, self.array_layers] == [1; 4];
        if self.dimension != TexDim::D2 || !one {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                "a shared texture is 2D with one sample, one level and one layer".into(),
            )));
        }
        Ok(())
    }

    /// Packed depth/stencil textures cannot be copied. Checked at creation on every backend.
    pub fn check_transfer(&self) -> Result<()> {
        let copy = TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST;
        if self.format.is_packed_depth_stencil() && self.usage.bits() & copy.bits() != 0 {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                "packed depth/stencil textures cannot be copied; read depth through a shader"
                    .into(),
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub enum ShaderSource<'a> {
    /// SPIR-V words as raw bytes. The length must be a multiple of 4.
    Spirv(&'a [u8]),
    /// Null-terminated PTX assembly (CUDA Driver API format).
    Ptx(&'a [u8]),
    /// Metal Shading Language source as UTF-8 bytes.
    Msl(&'a [u8]),
    /// HIP C++ kernel source as UTF-8 bytes, compiled at runtime via hipRTC.
    Hip(&'a [u8]),
    /// CUDA C++ kernel source as UTF-8 bytes, compiled at runtime via NVRTC.
    CudaSrc(&'a [u8]),
}

/// How freely a backend may rewrite a shader's float math.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MathMode {
    /// The backend's usual: Metal compiles with fast math, which may reassociate and fuse, drop
    /// the sign of zeros, assume no inf or NaN, and divide approximately. Vulkan, CUDA and HIP
    /// compile as they do in `Precise`, apart from drivers that relax on their own (MoltenVK).
    #[default]
    Fast,
    /// IEEE 754 as written, the reference the CPU backend gives: inf, NaN and signed zeros kept,
    /// correctly rounded division. Slower where the backend has a fast mode.
    Precise,
}

/// What a shader does with a buffer it is bound to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferAccess {
    Read,
    /// Writes it, or may.
    ReadWrite,
}

#[derive(Debug, Clone, Copy)]
pub struct ShaderDesc<'a> {
    pub source: ShaderSource<'a>,
    pub math: MathMode,
    /// One per `buffer` param, in the order of [`crate::Bindings::buffers`]. Work that only reads
    /// the same buffers may then run side by side. `None`, or a buffer past the end, counts as
    /// written. ZSL shaders fill it in.
    pub buffers: Option<&'a [BufferAccess]>,
}

impl<'a> ShaderDesc<'a> {
    pub fn spirv(bytes: &'a [u8]) -> Self {
        Self {
            source: ShaderSource::Spirv(bytes),
            math: MathMode::Fast,
            buffers: None,
        }
    }
    pub fn ptx(bytes: &'a [u8]) -> Self {
        Self {
            source: ShaderSource::Ptx(bytes),
            math: MathMode::Fast,
            buffers: None,
        }
    }
    pub fn msl(source: &'a str) -> Self {
        Self {
            source: ShaderSource::Msl(source.as_bytes()),
            math: MathMode::Fast,
            buffers: None,
        }
    }
    pub fn hip(source: &'a str) -> Self {
        Self {
            source: ShaderSource::Hip(source.as_bytes()),
            math: MathMode::Fast,
            buffers: None,
        }
    }
    pub fn cuda_src(source: &'a str) -> Self {
        Self {
            source: ShaderSource::CudaSrc(source.as_bytes()),
            math: MathMode::Fast,
            buffers: None,
        }
    }

    /// This shader with what it does to each of its buffers. A buffer called
    /// [`BufferAccess::Read`] that the shader writes is a data race.
    pub fn with_buffers(self, buffers: &'a [BufferAccess]) -> Self {
        Self {
            buffers: Some(buffers),
            ..self
        }
    }

    /// This shader with `math`.
    pub fn with_math(self, math: MathMode) -> Self {
        Self { math, ..self }
    }
}

/// Thread-block dimensions for backends that need them at creation (CUDA, HIP). `[0, 0, 0]` means
/// the backend default. Vulkan ignores this, since the block size is in SPIR-V `LocalSizeX/Y/Z`.
#[derive(Debug, Clone, Copy)]
pub struct ComputePipelineDesc<'a> {
    pub shader: ShaderHandle,
    pub entry: &'a str,
    /// Thread-block dimensions. `[0, 0, 0]` means the backend default.
    pub block: [u32; 3],
}

/// Tuning requests a backend may ignore. Results never depend on them, only speed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ComputePipelineHints {
    /// lanes per subgroup, e.g. 64 for wave64 on RDNA (drivers often default to wave32). Ignored
    /// outside the device range.
    pub subgroup_size: Option<u32>,
    /// Keeps the driver resource report for [`crate::GpuDevice::pipeline_stats`]. Ignored where it is
    /// always reported.
    pub capture_stats: bool,
}

/// Unreported fields are zero, and `waves_per_simd` is `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct PipelineStats {
    /// Vector registers per lane.
    pub vgprs: u32,
    /// Scalar registers per wave.
    pub sgprs: u32,
    /// Private (spill / stack) bytes per lane. Non-zero means spilling.
    pub scratch_bytes: u32,
    pub lds_bytes: u32,
    pub max_threads: u32,
    /// Waves resident per SIMD at this register use, when the driver says.
    pub waves_per_simd: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterMode {
    #[default]
    Nearest,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AddressMode {
    #[default]
    ClampToEdge,
    Repeat,
    MirrorRepeat,
    /// Outside the texture reads `SamplerDesc::border`.
    ClampToBorder,
}

/// Border color for clamp-to-border. The three presets need no extra device feature on any backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BorderColor {
    #[default]
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
}

/// How a sampler combines the texels of its footprint. `Min` and `Max` need
/// [`Features::SAMPLER_MINMAX`](crate::Features::SAMPLER_MINMAX) and ignore `anisotropy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reduction {
    #[default]
    Average,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDesc {
    pub min_filter: FilterMode,
    pub mag_filter: FilterMode,
    pub mip_filter: FilterMode,
    pub address: AddressMode,
    /// Maximum anisotropic samples. `1` disables it. Clamped to the device maximum, and ignored
    /// where unsupported.
    pub anisotropy: u8,
    pub lod_min: f32,
    pub lod_max: f32,
    /// `None` for a normal sampler. Set this for shadow-map PCF.
    pub compare: Option<CompareFn>,
    /// Used only by [`AddressMode::ClampToBorder`].
    pub border: BorderColor,
    pub reduction: Reduction,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mip_filter: FilterMode::Linear,
            address: AddressMode::ClampToEdge,
            anisotropy: 1,
            lod_min: 0.0,
            lod_max: 1000.0,
            compare: None,
            border: BorderColor::TransparentBlack,
            reduction: Reduction::Average,
        }
    }
}

impl SamplerDesc {
    /// The default without filtering.
    pub fn nearest() -> Self {
        Self {
            min_filter: FilterMode::Nearest,
            mag_filter: FilterMode::Nearest,
            mip_filter: FilterMode::Nearest,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrimitiveTopology {
    #[default]
    TriangleList,
    TriangleStrip,
    LineList,
    PointList,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexFormat {
    Float16x2,
    Float16x4,
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Snorm8x4,
    Unorm16x2,
    Unorm16x4,
    Sint32x2,
    Sint32x3,
    Sint32x4,
    Uint32,
    Uint8x4Unorm,
}

impl VertexFormat {
    /// Size of one attribute in bytes.
    pub const fn size_bytes(self) -> u32 {
        match self {
            VertexFormat::Float16x2
            | VertexFormat::Float32
            | VertexFormat::Snorm8x4
            | VertexFormat::Unorm16x2
            | VertexFormat::Uint32
            | VertexFormat::Uint8x4Unorm => 4,
            VertexFormat::Float16x4
            | VertexFormat::Float32x2
            | VertexFormat::Unorm16x4
            | VertexFormat::Sint32x2 => 8,
            VertexFormat::Float32x3 | VertexFormat::Sint32x3 => 12,
            VertexFormat::Float32x4 | VertexFormat::Sint32x4 => 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexAttribute {
    pub location: u32,
    /// Byte offset within the vertex.
    pub offset: u32,
    pub format: VertexFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StepMode {
    #[default]
    Vertex,
    Instance,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VertexLayout<'a> {
    /// Bytes between consecutive vertices.
    pub stride: u32,
    pub attributes: &'a [VertexAttribute],
    pub step_mode: StepMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Opaque,
    AlphaBlend,
    /// Second color output used as the source factor. Needs the feature reported
    /// by `GraphicsDevice::supports_dual_source_blending`.
    DualSourceAlpha,
}

/// The default replaces: `One`, `Zero`, `Add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlendComponent {
    pub src_factor: BlendFactor,
    pub dst_factor: BlendFactor,
    pub op: BlendOp,
}

/// Portable subset: only the factors every backend can express.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    Src1Color,
    OneMinusSrc1Color,
    Src1Alpha,
    OneMinusSrc1Alpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

/// `None` in `ColorTargetState::blend` means an opaque write.
/// The default replaces color and alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlendState {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

impl BlendState {
    pub const ALPHA_BLEND: Self = Self {
        color: BlendComponent {
            src_factor: BlendFactor::SrcAlpha,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
    };

    /// Dual-source blend factor. Needs `GraphicsDevice::supports_dual_source_blending`.
    pub const DUAL_SOURCE_ALPHA: Self = Self {
        color: BlendComponent {
            src_factor: BlendFactor::Src1Color,
            dst_factor: BlendFactor::OneMinusSrc1Color,
            op: BlendOp::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::Src1Alpha,
            dst_factor: BlendFactor::OneMinusSrc1Alpha,
            op: BlendOp::Add,
        },
    };
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ColorTargetState {
    pub format: Format,
    pub blend: Option<BlendState>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CullMode {
    #[default]
    None,
    Front,
    Back,
}

/// The turn of a front triangle's corners, as seen on screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrontFace {
    #[default]
    Ccw,
    Cw,
}

/// `Line` and `Point` need `GraphicsDevice::supports_non_solid_fill` (Vulkan `fillModeNonSolid`).
/// Pipeline creation fails without it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PolygonMode {
    #[default]
    Fill,
    Line,
    Point,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RasterState {
    pub cull: CullMode,
    pub front_face: FrontFace,
    pub polygon: PolygonMode,
}

/// The default is `Less`. For reverse-Z, use `Greater` with a `1.0` depth clear.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompareFn {
    Never,
    #[default]
    Less,
    Equal,
    LessEqual,
    Greater,
    GreaterEqual,
    NotEqual,
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DepthState {
    pub test: bool,
    pub write: bool,
    /// Used only when `test` is `true`.
    pub compare: CompareFn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilOp {
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
    IncrementWrap,
    DecrementWrap,
}

/// The default always passes and keeps the value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilFaceState {
    pub compare: CompareFn,
    pub fail_op: StencilOp,
    pub depth_fail_op: StencilOp,
    pub pass_op: StencilOp,
}

/// The default keeps every value, with all mask bits set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilState {
    pub front: StencilFaceState,
    pub back: StencilFaceState,
    pub read_mask: u32,
    pub write_mask: u32,
}

impl Default for BlendComponent {
    fn default() -> Self {
        Self {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::Zero,
            op: BlendOp::Add,
        }
    }
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self {
            compare: CompareFn::Always,
            fail_op: StencilOp::Keep,
            depth_fail_op: StencilOp::Keep,
            pass_op: StencilOp::Keep,
        }
    }
}

impl Default for StencilState {
    fn default() -> Self {
        Self {
            front: StencilFaceState::default(),
            back: StencilFaceState::default(),
            read_mask: 0xff,
            write_mask: 0xff,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GraphicsPipelineDesc<'a> {
    pub vertex_shader: ShaderHandle,
    pub fragment_shader: ShaderHandle,
    /// One layout per vertex buffer, indexed by buffer binding (see
    /// `RenderCommands::set_vertex_buffer`). An empty list means no vertex buffers. For mixed
    /// per-vertex and per-instance data, list both, with differing `step_mode`.
    pub vertex_layouts: &'a [VertexLayout<'a>],
    pub topology: PrimitiveTopology,
    pub color_targets: &'a [ColorTargetState],
    pub depth_format: Option<Format>,
    pub depth: DepthState,
    pub stencil: Option<StencilState>,
    pub raster: RasterState,
    /// MSAA sample count. `1` means no multisampling.
    pub samples: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SurfaceConfig {
    pub format: Format,
    pub width: u32,
    pub height: u32,
    pub present_mode: PresentMode,
}

/// A rectangle in texels of one mip level of one layer (or cube face).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextureRegion {
    pub mip_level: u32,
    pub layer: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl TextureRegion {
    pub const fn rect(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            mip_level: 0,
            layer: 0,
            x,
            y,
            width,
            height,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TextureWrite<'a> {
    pub texture: TextureHandle,
    pub region: TextureRegion,
    /// Texel rows, top row first, `bytes_per_row` apart.
    pub data: &'a [u8],
    /// Bytes from one row to the next. Must be at least the region's width in bytes.
    pub bytes_per_row: u32,
}

/// One region to read back, for `read_textures`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct TextureRead {
    pub texture: TextureHandle,
    pub region: TextureRegion,
}

impl TextureRead {
    pub const fn new(texture: TextureHandle, region: TextureRegion) -> Self {
        Self { texture, region }
    }
}

#[cfg(test)]
mod tests {
    use super::{TexDim, TextureDesc};
    use crate::error::{GpuError, UsageError};
    use crate::types::{Format, TextureUsage};

    fn desc(format: Format, usage: TextureUsage) -> TextureDesc {
        TextureDesc {
            width: 4,
            height: 4,
            depth: 1,
            format,
            usage,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    #[test]
    fn packed_depth_stencil_rejects_transfer() {
        for usage in [
            TextureUsage::TRANSFER_SRC,
            TextureUsage::TRANSFER_DST,
            TextureUsage::DEPTH_STENCIL | TextureUsage::TRANSFER_SRC,
        ] {
            let err = desc(Format::Depth24PlusStencil8, usage)
                .check_transfer()
                .unwrap_err();
            assert!(
                matches!(err, GpuError::InvalidUsage(UsageError::BindingMismatch(_))),
                "{usage:?}: {err:?}"
            );
        }
    }

    #[test]
    fn packed_depth_stencil_without_transfer_is_ok() {
        let usage = TextureUsage::DEPTH_STENCIL | TextureUsage::SAMPLED;
        assert!(
            desc(Format::Depth24PlusStencil8, usage)
                .check_transfer()
                .is_ok()
        );
    }

    #[test]
    fn depth32_float_allows_transfer() {
        for usage in [
            TextureUsage::TRANSFER_SRC,
            TextureUsage::TRANSFER_DST,
            TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST,
        ] {
            assert!(desc(Format::Depth32Float, usage).check_transfer().is_ok());
        }
    }
}
