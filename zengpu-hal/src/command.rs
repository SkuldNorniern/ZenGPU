//! Command-recording value types, consumed by backends when recording a dispatch or draw.

use crate::device::GpuDevice;
use crate::error::{GpuError, Result, UsageError};
use crate::handle::{BufferHandle, PipelineHandle, QueryPoolHandle, TextureHandle};
use crate::types::{BufferUsage, TextureUsage};

/// Scalar arguments, kept push-constant sized.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    U32(u32),
    I32(i32),
    F32(f32),
}

impl From<u32> for Scalar {
    fn from(value: u32) -> Self {
        Self::U32(value)
    }
}

impl From<i32> for Scalar {
    fn from(value: i32) -> Self {
        Self::I32(value)
    }
}

impl From<f32> for Scalar {
    fn from(value: f32) -> Self {
        Self::F32(value)
    }
}

/// Resources are referenced by slot index ([`crate::Handle::index`]), not by a per-pipeline
/// descriptor slot. That keeps the compiler ABI stable as kernels gain arguments. A slot has no
/// generation, so a destroyed resource can't be detected here. [`CheckedBindings`] is the
/// checked path for app code.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bindings<'a> {
    /// Bindless buffer indices, in `buffer` param declaration order. A graphics draw reads them
    /// positionally: entry `i` is the `i`th buffer param of each stage.
    ///
    /// A kernel's have to be all it touches. Kernels that share nothing one of them writes may
    /// run side by side, so one that finds a buffer another way, as by a slot in a scalar, races.
    pub buffers: &'a [u32],
    /// Sampled-texture table indices, in `texture` param declaration order.
    pub textures: &'a [u32],
    /// One per `image` param, in declaration order. Textures made with
    /// [`crate::TextureUsage::STORAGE`] sit at their own [`crate::Handle::index`].
    pub images: &'a [u32],
    pub scalars: &'a [Scalar],
}

/// [`Bindings`] built from full handles, so owner and generation are checked before any slot
/// reaches a shader.
///
/// [`Self::check`] validates against a device. [`RenderCommands::bind_checked`] validates against
/// the command list's own device, and again at submit.
///
/// ```
/// # use zengpu_hal::{BufferHandle, CheckedBindings, GpuDevice, PipelineHandle, Result};
/// # fn example(
/// #     device: &dyn GpuDevice, pipeline: PipelineHandle, x: BufferHandle, y: BufferHandle,
/// # ) -> Result<()> {
/// let bindings = CheckedBindings::new().buffer(x).buffer(y).scalar(1024u32).scalar(0.5f32);
/// device.dispatch(pipeline, bindings.check(device)?, [16, 1, 1])?;
/// # Ok(())
/// # }
/// ```
///
/// [`RenderCommands::bind_checked`]: crate::RenderCommands::bind_checked
#[derive(Debug, Clone, Default)]
pub struct CheckedBindings {
    buffers: Vec<BufferHandle>,
    textures: Vec<TextureHandle>,
    images: Vec<TextureHandle>,
    scalars: Vec<Scalar>,
    buffer_slots: Vec<u32>,
    texture_slots: Vec<u32>,
    image_slots: Vec<u32>,
}

impl CheckedBindings {
    pub fn new() -> Self {
        Self::default()
    }

    /// Next buffer param. Needs `STORAGE` usage.
    pub fn buffer(mut self, buffer: BufferHandle) -> Self {
        self.buffer_slots.push(buffer.index());
        self.buffers.push(buffer);
        self
    }

    /// Next sampled-texture param. Needs `SAMPLED` usage.
    pub fn texture(mut self, texture: TextureHandle) -> Self {
        self.texture_slots.push(texture.index());
        self.textures.push(texture);
        self
    }

    /// Next storage-image param. Needs `STORAGE` usage.
    pub fn image(mut self, image: TextureHandle) -> Self {
        self.image_slots.push(image.index());
        self.images.push(image);
        self
    }

    /// Next push constant, in the order the push struct declares them.
    pub fn scalar(mut self, scalar: impl Into<Scalar>) -> Self {
        self.scalars.push(scalar.into());
        self
    }

    /// The next push constants at once, e.g. `to_scalars()` of a `ZslType` struct.
    pub fn push_constants(mut self, scalars: &[Scalar]) -> Self {
        self.scalars.extend_from_slice(scalars);
        self
    }

    pub fn buffers(&self) -> &[BufferHandle] {
        &self.buffers
    }

    pub fn textures(&self) -> &[TextureHandle] {
        &self.textures
    }

    pub fn images(&self) -> &[TextureHandle] {
        &self.images
    }

    pub fn scalars(&self) -> &[Scalar] {
        &self.scalars
    }

    /// The slots with no validation. For backends that checked the handles themselves.
    pub fn unchecked(&self) -> Bindings<'_> {
        Bindings {
            buffers: &self.buffer_slots,
            textures: &self.texture_slots,
            images: &self.image_slots,
            scalars: &self.scalars,
        }
    }

    /// Fails for a handle that is stale or from another device, or lacks the usage its
    /// position needs. A device that cannot report texture usage fails every texture.
    pub fn check(&self, device: &dyn GpuDevice) -> Result<Bindings<'_>> {
        for &buffer in &self.buffers {
            match device.buffer_usage(buffer) {
                Ok(usage) => need(
                    usage.contains(BufferUsage::STORAGE),
                    "bound buffer",
                    "STORAGE",
                )?,
                // the size query still checks owner and generation
                Err(GpuError::Unsupported(_)) => {
                    device.buffer_size(buffer)?;
                }
                Err(error) => return Err(error),
            }
        }
        for &texture in &self.textures {
            let usage = device.texture_usage(texture)?;
            need(
                usage.contains(TextureUsage::SAMPLED),
                "bound texture",
                "SAMPLED",
            )?;
        }
        for &image in &self.images {
            let usage = device.texture_usage(image)?;
            need(
                usage.contains(TextureUsage::STORAGE),
                "bound image",
                "STORAGE",
            )?;
        }
        Ok(self.unchecked())
    }
}

fn need(held: bool, resource: &'static str, needed: &'static str) -> Result<()> {
    if held {
        Ok(())
    } else {
        Err(GpuError::InvalidUsage(UsageError::MissingUsage {
            resource,
            needed,
        }))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DispatchOp<'a> {
    pub pipeline: PipelineHandle,
    pub bindings: Bindings<'a>,
    pub grid: [u32; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct BufferCopyOp {
    pub src: BufferHandle,
    pub src_offset: u64,
    pub dst: BufferHandle,
    pub dst_offset: u64,
    pub len: u64,
}

impl BufferCopyOp {
    /// `len` bytes from the start of `src` to the start of `dst`.
    pub fn new(src: BufferHandle, dst: BufferHandle, len: u64) -> Self {
        Self {
            src,
            src_offset: 0,
            dst,
            dst_offset: 0,
            len,
        }
    }
}

/// A copy of `len` bytes between buffers of two devices of one backend.
#[derive(Debug, Clone, Copy)]
pub struct PeerCopyOp {
    /// On the device that runs the copy.
    pub dst: BufferHandle,
    pub dst_offset: u64,
    /// On the other device.
    pub src: BufferHandle,
    pub src_offset: u64,
    pub len: u64,
}

impl PeerCopyOp {
    /// `len` bytes from the start of `src` to the start of `dst`.
    pub fn new(src: BufferHandle, dst: BufferHandle, len: u64) -> Self {
        Self {
            dst,
            dst_offset: 0,
            src,
            src_offset: 0,
            len,
        }
    }
}

/// A dispatch whose group counts the GPU wrote: three `u32` (x, y, z) at `offset` in `args`,
/// a buffer with `INDIRECT` usage. `offset` is a multiple of 4.
#[derive(Debug, Clone, Copy)]
pub struct IndirectDispatchOp<'a> {
    pub pipeline: PipelineHandle,
    pub bindings: Bindings<'a>,
    pub args: BufferHandle,
    pub offset: u64,
}

/// One step of a `GpuDevice::submit`.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Op<'a> {
    Copy(BufferCopyOp),
    Dispatch(DispatchOp<'a>),
    /// Group counts from an earlier op in the same batch are seen.
    DispatchIndirect(IndirectDispatchOp<'a>),
    /// Writes the timestamp at `index` of `pool` once the ops before it finish. Backends without
    /// timestamps skip it, as they skip [`RenderCommands::write_timestamp`](crate::RenderCommands).
    Timestamp {
        pool: QueryPoolHandle,
        index: u32,
    },
}

impl<'a> From<DispatchOp<'a>> for Op<'a> {
    fn from(op: DispatchOp<'a>) -> Self {
        Self::Dispatch(op)
    }
}

impl<'a> From<IndirectDispatchOp<'a>> for Op<'a> {
    fn from(op: IndirectDispatchOp<'a>) -> Self {
        Self::DispatchIndirect(op)
    }
}

impl From<BufferCopyOp> for Op<'_> {
    fn from(op: BufferCopyOp) -> Self {
        Self::Copy(op)
    }
}
