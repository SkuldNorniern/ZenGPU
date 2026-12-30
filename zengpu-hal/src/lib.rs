//! ZenGPU HAL: backend-independent core with no GPU and no backend dependencies.
//! - [`GpuError`]: structured errors.
//! - [`SlotMap`] and typed handles: use-after-free detection.
//! - Backend selection, memory and usage classes, feature flags, formats, dtypes.
//!
//! Build descriptors that have a default with `..Default::default()`, so fields added later
//! keep the code building. Info the device reports is `non_exhaustive`, read-only for apps.
//!
//! Backends outside ZenGPU may implement the traits here. Methods added later always come with a
//! default, so such a backend keeps building.

#![deny(unsafe_code)]

mod adapter;
mod bytes;
mod caps;
mod codec;
mod command;
mod desc;
mod device;
mod error;
mod graphics;
mod half;
mod handle;
mod in_flight;
mod owned;
mod point;
mod readback;
mod request;
mod shared;
mod surface;
mod timing;
mod transfer;
mod types;
mod video;

pub use adapter::{AdapterInfo, DeviceType, GpuAdapter, GpuInstance};
pub use bytes::{Pod, as_bytes, as_bytes_mut};
pub use caps::{ComputeCaps, ElemType, MmaShape};
pub use codec::{ImageCodec, ImageCodecCaps, ImageDecodeRequest, ImageEncodeRequest};
pub use command::{
    Bindings, BufferCopyOp, CheckedBindings, DispatchOp, IndirectDispatchOp, Op, PeerCopyOp, Scalar,
};
pub use device::GpuDevice;
pub use graphics::{
    Acquire, ColorAttachment, DepthAttachment, Frame, GraphicsDevice, LoadOp, RenderCommands,
    RenderPassDesc, Surface, Target, ViewportScissor,
};
pub use half::{Bf16, F16};
pub use point::{Point, Queue, Timeline, Timelines};
pub use readback::{
    CompletedReadback, GpuReadback, GpuTextureReadback, Pending, Readback, TextureReadback,
};
pub use request::{
    AdapterRequest, DeviceLimits, DeviceRequest, FormatCaps, HalCapabilities, MemoryBudget,
    ReadbackStats, TransferCaps, UploadStats,
};
#[cfg(target_vendor = "apple")]
pub use shared::XpcObject;
pub use shared::{GpuId, OsHandle, SharedTexture, SharedTextureInfo, SharedTimeline};
pub use surface::WindowHandles;
pub use timing::{BatchTimes, TimedBatch, TimingDetail};
pub use transfer::{GpuHostBuffer, HostBuffer, HostTransfer};
pub use zen_window_handle as window_handle;

pub use desc::{
    AddressMode, BlendComponent, BlendFactor, BlendMode, BlendOp, BlendState, BorderColor,
    BufferAccess, BufferDesc, ColorTargetState, CompareFn, ComputePipelineDesc,
    ComputePipelineHints, CullMode, DepthState, FilterMode, FrontFace, GraphicsPipelineDesc,
    MathMode, PipelineStats, PolygonMode, PrimitiveTopology, RasterState, Reduction, SamplerDesc,
    ShaderDesc, ShaderSource, StencilFaceState, StencilOp, StencilState, StepMode, SurfaceConfig,
    TexDim, TextureDesc, TextureRead, TextureRegion, TextureWrite, VertexAttribute, VertexFormat,
    VertexLayout,
};
pub use error::{GpuError, Result, SurfaceError, UsageError};
pub use handle::{
    BufferHandle, Handle, PipelineHandle, QueryPoolHandle, SamplerHandle, ShaderHandle,
    SharedTimelineHandle, SlotMap, TargetHandle, TextureHandle, VideoDecoderHandle, marker,
};
pub use in_flight::InFlight;
pub use owned::Owned;
pub use types::{
    BackendPreference, BufferUsage, DType, Features, Format, IndexFormat, MemoryUsage,
    PowerPreference, PresentMode, Rect, TextureUsage, Viewport, WaitPolicy,
};
pub use video::{VideoCodec, VideoDecodeCaps, VideoInfo, VideoMatrix, VideoPlanes, VideoTransfer};
