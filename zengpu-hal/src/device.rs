//! Backend-independent device trait. Object-safe: `Box<dyn GpuDevice>` or `Arc<dyn GpuDevice>`
//! select at runtime.

use core::any::Any;
use core::ptr::NonNull;
use core::time::Duration;

use crate::caps::ComputeCaps;
use crate::codec::{ImageCodec, ImageCodecCaps, ImageDecodeRequest, ImageEncodeRequest};
use crate::command::{Bindings, BufferCopyOp, ComputeOp, DispatchOp, PeerCopyOp};
use crate::desc::{
    BufferDesc, ComputePipelineDesc, ComputePipelineHints, PipelineStats, SamplerDesc, ShaderDesc,
    TextureDesc, TextureRead, TextureRegion, TextureWrite,
};
use crate::error::{GpuError, Result};
use crate::handle::{
    BufferHandle, PipelineHandle, QueryPoolHandle, SamplerHandle, ShaderHandle, TextureHandle,
    VideoDecoderHandle,
};
use crate::request::{DeviceLimits, FormatCaps, HalCapabilities, MemoryBudget, ReadbackStats};
use crate::submission::{
    CompletedReadback, CompletedSubmission, Fence, GpuFence, QueueTicket, ReadSubmission,
    Submission, SubmissionStatus, TextureReadback,
};
use crate::types::{BackendPreference, BufferUsage, Features, Format, TextureUsage};
use crate::video::{VideoCodec, VideoDecodeCaps, VideoInfo, VideoPlanes};
use crate::{HostBuffer, HostTransfer, MemoryUsage};

/// `Send + Sync`, so worker threads can allocate and upload concurrently.
pub trait GpuDevice: Send + Sync {
    /// Returns the backend device for backend-specific calls, e.g. a Vulkan swapchain
    /// from a `VulkanDevice`.
    fn as_any(&self) -> &dyn Any;

    fn capabilities(&self) -> HalCapabilities;

    /// `Auto` means the backend did not say, so callers fall back to SPIR-V.
    fn backend(&self) -> BackendPreference {
        BackendPreference::Auto
    }

    fn limits(&self) -> DeviceLimits {
        DeviceLimits::default()
    }

    /// The default claims scalar work only. Backends report what they checked.
    fn compute_caps(&self) -> ComputeCaps {
        ComputeCaps::scalar_only()
    }

    /// What textures of `format` can do here. The default claims nothing.
    fn format_caps(&self, format: Format) -> FormatCaps {
        let _ = format;
        FormatCaps::default()
    }

    /// `None` when the backend cannot report a budget.
    fn memory_budget(&self) -> Option<MemoryBudget> {
        None
    }

    /// Actual GPU still-image codec support for this format. Existing backends
    /// claim none; CPU codec availability must not set these flags.
    fn image_codec_caps(&self, _codec: ImageCodec) -> ImageCodecCaps {
        ImageCodecCaps::default()
    }

    /// Queues bounded image decoding without waiting for GPU completion. Check
    /// `image_codec_caps` first. An implementing backend must stage borrowed
    /// encoded bytes before returning and retain resources until completion.
    /// The default refuses; it never invokes a CPU decoder.
    fn decode_image(&self, _cycle_id: u64, _request: ImageDecodeRequest<'_>) -> Result<Submission> {
        Err(GpuError::Unsupported("GPU image decoding".into()))
    }

    /// Queues bounded image encoding. Poll the returned readback before taking
    /// its compressed bytes. `into_bytes`/`read_into` can wait, as for any other
    /// readback; starting this operation must not wait for GPU completion.
    /// The default refuses; it never invokes a CPU encoder.
    fn encode_image(&self, _cycle_id: u64, _request: ImageEncodeRequest) -> Result<ReadSubmission> {
        Err(GpuError::Unsupported("GPU image encoding".into()))
    }

    /// What the video unit decodes of `codec`, `None` when it does not. Needs a device opened with
    /// [`Features::VIDEO_DECODE`].
    fn video_decode_caps(&self, _codec: VideoCodec) -> Option<VideoDecodeCaps> {
        None
    }

    /// A decoder for one stream. It keeps the pictures later ones are predicted from.
    ///
    /// `units` tells the format of the stream, and decodes nothing yet: for H.264 its parameter
    /// sets, as NAL units without start codes or lengths, for VP9 its first packet, for AV1 the same
    /// after the sequence header, when a container keeps that apart.
    fn create_video_decoder(
        &self,
        _codec: VideoCodec,
        _units: &[&[u8]],
    ) -> Result<VideoDecoderHandle> {
        Err(GpuError::UnsupportedFeatures(Features::VIDEO_DECODE))
    }

    /// The size and colours of what `decoder` decodes.
    fn video_info(&self, _decoder: VideoDecoderHandle) -> Result<VideoInfo> {
        Err(GpuError::UnsupportedFeatures(Features::VIDEO_DECODE))
    }

    /// Decodes one picture into `planes`. Later work on this device sees it. `units` are all of its
    /// NAL units for H.264, in decoding order, pictures too, and one packet for VP9 and AV1.
    ///
    /// A picture the hardware fails on may be told only by a later call.
    ///
    /// Units may bring a new size. This then fails with
    /// `GpuError::InvalidUsage` for textures of another size: read [`video_info`](Self::video_info)
    /// again and decode the same units into new ones.
    ///
    /// A stream starts at a key frame, as does decoding after [`GpuError::Video`].
    fn decode_video(
        &self,
        _decoder: VideoDecoderHandle,
        _units: &[&[u8]],
        _planes: VideoPlanes,
    ) -> Result<Submission> {
        Err(GpuError::UnsupportedFeatures(Features::VIDEO_DECODE))
    }

    /// Has `decoder` wait for a key frame, for a jump to another place in its stream.
    fn reset_video_decoder(&self, _decoder: VideoDecoderHandle) -> Result<()> {
        Err(GpuError::UnsupportedFeatures(Features::VIDEO_DECODE))
    }

    /// Waits for the decoder's work and frees it. Decoded textures stay.
    fn destroy_video_decoder(&self, _decoder: VideoDecoderHandle) {}

    /// Releases idle, rebuildable backend caches without waiting for GPU work.
    /// Live resources, pending submissions and caller reservations remain valid.
    /// Returns released buffer capacities in bytes, not driver allocation sizes.
    /// Backends without such caches return zero.
    fn trim_memory(&self) -> u64 {
        0
    }

    /// The handle is generational. Contents are unspecified, so write every byte before reading it.
    fn create_buffer(&self, desc: BufferDesc) -> Result<BufferHandle>;

    /// Validates the handle and returns its byte capacity. No transfer or GPU wait happens.
    fn buffer_size(&self, _buffer: BufferHandle) -> Result<u64> {
        Err(GpuError::Unsupported("buffer size query".into()))
    }

    /// Validates the handle and returns the usage it was created with. No transfer or GPU wait
    /// happens. The default returns `GpuError::Unsupported`.
    fn buffer_usage(&self, _buffer: BufferHandle) -> Result<BufferUsage> {
        Err(GpuError::Unsupported("buffer usage query".into()))
    }

    /// Validates the handle and returns the usage the texture was created with. No transfer or
    /// GPU wait happens. The default returns `GpuError::Unsupported`.
    fn texture_usage(&self, _texture: TextureHandle) -> Result<TextureUsage> {
        Err(GpuError::Unsupported("texture usage query".into()))
    }

    /// Whether submitted work that is not finished still uses `buffer`, so a write would fail.
    /// Never blocks. The default returns `false`.
    fn buffer_busy(&self, _buffer: BufferHandle) -> bool {
        false
    }

    /// Address and length of `buffer` in host memory, for a buffer the CPU can read in place, such
    /// as one of `MemoryUsage::Host`. It stays valid until the buffer is destroyed. Reading it
    /// races with device work that writes the buffer, so the caller waits for that work first.
    /// The default returns `None`.
    fn host_address(&self, _buffer: BufferHandle) -> Option<(NonNull<u8>, usize)> {
        None
    }

    /// A buffer of this device over `len` bytes of host memory at `ptr`, which another device of
    /// the same backend gave from `host_address` of a `MemoryUsage::Host` buffer, so both devices
    /// read and write one allocation. Destroying it leaves the memory to its owner. The default
    /// returns `GpuError::Unsupported`.
    ///
    /// # Safety
    ///
    /// `ptr` and `len` come from such a `host_address`, and the owner's buffer outlives the
    /// returned one and every submission that uses it.
    #[allow(unsafe_code)]
    unsafe fn adopt_host(
        &self,
        _ptr: NonNull<u8>,
        _len: usize,
        _usage: BufferUsage,
    ) -> Result<BufferHandle> {
        Err(GpuError::Unsupported(
            "adopting host memory of another device".into(),
        ))
    }

    /// Copies `data` into `buffer` and returns once it is visible to later work. Waits only for
    /// pending submissions that use `buffer`, never for unrelated work.
    fn write_buffer(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()>;

    /// Requires `BufferUsage::READBACK`. Waits only for pending writes to `buffer`, never for
    /// unrelated work.
    fn read_buffer(&self, buffer: BufferHandle, offset: u64, len: u64) -> Result<Vec<u8>>;

    /// Allocates zeroed caller-owned host storage, pinned when supported (`is_pinned`).
    /// The default allocates ordinary host memory; uploads/downloads then run synchronously.
    fn allocate_host_buffer(&self, size: usize) -> Result<HostBuffer> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| GpuError::OutOfMemory(MemoryUsage::Readback))?;
        bytes.resize(size, 0);
        Ok(Box::new(bytes))
    }

    /// Uploads the whole host allocation at `offset`. HIP queues on a nonblocking copy lane
    /// after a main-compute event and earlier accesses to `buffer`, without a host wait.
    /// Subsequent compute using `buffer` waits for this upload. Other backends may block.
    /// Take the original allocation back through `HostTransfer::into_host` before reusing it.
    fn upload(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        host: HostBuffer,
    ) -> Result<HostTransfer> {
        self.write_buffer(buffer, offset, host.as_bytes())?;
        Ok(HostTransfer::new(
            Box::new(CompletedSubmission::new(cycle_id)),
            host,
        ))
    }

    /// Downloads into the whole caller-provided host allocation. Requires `READBACK`.
    /// Ordering and ownership follow `upload`; read the bytes after `into_host` returns.
    fn download(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        mut host: HostBuffer,
    ) -> Result<HostTransfer> {
        self.read_buffer_into(buffer, offset, host.as_bytes_mut())?;
        Ok(HostTransfer::new(
            Box::new(CompletedSubmission::new(cycle_id)),
            host,
        ))
    }

    /// Starts an async write of `data` into `buffer`. Returns before the copy finishes. `data` is
    /// copied on return, so the caller can reuse it. Earlier submissions using `buffer` finish
    /// first. It is allowed while others are pending, so poll the handle.
    ///
    /// The default calls `write_buffer` and returns a completed handle.
    fn submit_write_buffer(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<Submission> {
        self.write_buffer(buffer, offset, data)?;
        Ok(Box::new(CompletedSubmission::new(cycle_id)))
    }

    /// Starts an async read of `buffer`. Requires `READBACK`. The read observes every earlier write
    /// to `buffer`. Take the bytes via `into_bytes` or `read_into`, which wait if needed.
    ///
    /// The default calls `read_buffer` and returns a completed handle.
    fn submit_read_buffer(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        len: u64,
    ) -> Result<ReadSubmission> {
        let bytes = self.read_buffer(buffer, offset, len)?;
        Ok(Box::new(CompletedReadback::new(cycle_id, bytes)))
    }

    /// Starts an async read into `dst` from `offset`. Requires `READBACK`, and the range is
    /// `offset..offset + dst.len()`.
    ///
    /// Real-time backends copy straight into `dst`. The default goes through `read_buffer`.
    fn read_buffer_into(&self, buffer: BufferHandle, offset: u64, dst: &mut [u8]) -> Result<()> {
        let bytes = self.read_buffer(buffer, offset, dst.len() as u64)?;
        dst.copy_from_slice(&bytes);
        Ok(())
    }

    /// Copies a range from `src` to `dst`, synchronously. Bytes are visible to later ops on return.
    /// `src` needs `TRANSFER_SRC` and `dst` needs `TRANSFER_DST`. Same-buffer copies are rejected.
    /// A zero length is a no-op after validation.
    fn copy_buffer(
        &self,
        _src: BufferHandle,
        _src_offset: u64,
        _dst: BufferHandle,
        _dst_offset: u64,
        _len: u64,
    ) -> Result<()> {
        Err(GpuError::Unsupported("buffer copy".into()))
    }

    /// Copies mip 0, layer 0 of a texture into `buffer` at byte 0, synchronously. `buffer` needs
    /// `TRANSFER_DST`, or `READBACK` for host reads.
    ///
    /// The default returns `GpuError::Unsupported`.
    fn copy_texture_to_buffer(&self, _texture: TextureHandle, _buffer: BufferHandle) -> Result<()> {
        Err(GpuError::Unsupported("texture-to-buffer copy".into()))
    }

    /// Backend device ordinal, when the backend exposes one.
    fn device_ordinal(&self) -> Option<u32> {
        None
    }

    /// Whether direct device-to-device copies from `peer_ordinal` are usable.
    fn can_peer(&self, _peer_ordinal: u32) -> bool {
        false
    }

    /// The default returns an error, since multi-device copies are not supported.
    fn copy_from_peer(
        &self,
        _dst: BufferHandle,
        _src_device: &dyn GpuDevice,
        _src: BufferHandle,
        _bytes: u64,
    ) -> Result<()> {
        Err(GpuError::Unsupported("peer device copy".into()))
    }

    /// Marks the end of the compute work queued so far. Transfers queued with `submit_write_buffer`
    /// or `submit_read_buffer` are not covered. The default returns `GpuError::Unsupported`.
    fn signal_fence(&self) -> Result<Fence> {
        Err(GpuError::Unsupported("device fence".into()))
    }

    /// Makes compute work queued after this call wait on the GPU for `fence`, which may come from
    /// another device of the same backend. The default returns `GpuError::Unsupported`.
    fn wait_fence(&self, _fence: &dyn GpuFence) -> Result<()> {
        Err(GpuError::Unsupported("device fence".into()))
    }

    /// A stale handle is a no-op.
    fn destroy_buffer(&self, buffer: BufferHandle);

    fn create_texture(&self, desc: TextureDesc) -> Result<TextureHandle>;

    /// Creates `descs` in order, all or none: on error nothing is left behind. Backends may share
    /// setup work across the batch. The default calls `create_texture` for each.
    fn create_textures(&self, descs: &[TextureDesc]) -> Result<Vec<TextureHandle>> {
        let mut made = Vec::with_capacity(descs.len());
        for &desc in descs {
            match self.create_texture(desc) {
                Ok(texture) => made.push(texture),
                Err(e) => {
                    for texture in made {
                        self.destroy_texture(texture);
                    }
                    return Err(e);
                }
            }
        }
        Ok(made)
    }

    /// Uploads tightly packed pixels in the texture's creation format (RGBA8 is 4 bytes per pixel).
    /// Blocks until done.
    fn upload_texture_data(&self, texture: TextureHandle, data: &[u8]) -> Result<()>;

    /// Replaces one whole mip of one layer (or cube face). For a sub-rectangle, use
    /// `write_textures` (check `TransferCaps::texture_region_write`). `upload_texture_data` only
    /// targets mip 0, layer 0.
    ///
    /// The default returns `GpuError::UnsupportedFeatures`.
    fn upload_texture_data_region(
        &self,
        _texture: TextureHandle,
        _mip_level: u32,
        _layer: u32,
        _data: &[u8],
    ) -> Result<()> {
        Err(GpuError::UnsupportedFeatures(Features::GRAPHICS))
    }

    /// Writes each of `writes` into its region and keeps the rest of the texture. This is one
    /// submission. It returns once `data` is copied out, before the GPU has seen it. Later work
    /// sees the texels. Check `TransferCaps::texture_region_write`, since the default refuses.
    fn write_textures(&self, _writes: &[TextureWrite<'_>]) -> Result<Submission> {
        Err(GpuError::Unsupported("texture region write".into()))
    }

    /// Like `write_textures`, but the copy may wait in a queue and share one submission with the
    /// writes queued after it. `data` is copied out before returning. Work submitted through the
    /// device later sees the texels; a swapchain present does not flush, so call
    /// `flush_texture_writes` before presenting a frame that samples them. The default writes at
    /// once.
    fn queue_texture_writes(&self, writes: &[TextureWrite<'_>]) -> Result<()> {
        self.write_textures(writes).map(drop)
    }

    /// Submits the writes queued by `queue_texture_writes`. `None` when nothing was waiting.
    fn flush_texture_writes(&self) -> Result<Option<Submission>> {
        Ok(None)
    }

    /// Upload counters, see [`crate::UploadStats`].
    fn upload_stats(&self) -> crate::UploadStats {
        crate::UploadStats::default()
    }

    /// Reads every region of `reads` in one submission, without a buffer or a wait per region.
    /// Returns before the GPU is done. Queued texture writes and work submitted earlier are seen;
    /// for `submit_compute_async` work, wait for its ticket first. Regions may overlap. Each
    /// texture needs `TRANSFER_SRC`.
    ///
    /// Fails without submitting on an empty list, a bad region, a missing usage flag or a
    /// compressed or packed depth format. Also fails when staging cannot be allocated. The default
    /// returns `GpuError::Unsupported`.
    ///
    /// ```rust,no_run
    /// # use zengpu_hal::{GpuDevice, Result, TextureHandle, TextureRead, TextureRegion};
    /// # fn example(dev: &dyn GpuDevice, tiles: &[TextureHandle]) -> Result<()> {
    /// let reads: Vec<_> = tiles
    ///     .iter()
    ///     .map(|&tile| TextureRead::new(tile, TextureRegion::rect(0, 0, 256, 256)))
    ///     .collect();
    /// let pixels = dev.read_textures(&reads)?;
    /// for index in 0..pixels.region_count() {
    ///     let _bytes: &[u8] = pixels.bytes(index)?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    fn read_textures(&self, _reads: &[TextureRead]) -> Result<TextureReadback> {
        Err(GpuError::Unsupported("batched texture readback".into()))
    }

    /// `read_textures` counters, see [`ReadbackStats`].
    fn readback_stats(&self) -> ReadbackStats {
        ReadbackStats::default()
    }

    /// Copies rows of `buffer` (from `offset`, `bytes_per_row` apart) into `region`. `buffer` needs
    /// `TRANSFER_SRC`. Later work sees the copy. Check `TransferCaps::buffer_texture_copy`, since
    /// the default refuses.
    fn copy_buffer_to_texture(
        &self,
        _buffer: BufferHandle,
        _offset: u64,
        _bytes_per_row: u32,
        _texture: TextureHandle,
        _region: TextureRegion,
    ) -> Result<Submission> {
        Err(GpuError::Unsupported("buffer-to-texture copy".into()))
    }

    /// Copies `region` of `texture` into `buffer`, starting `offset` bytes
    /// in, rows `bytes_per_row` apart, on the device. `buffer` needs
    /// [`crate::BufferUsage::TRANSFER_DST`], and
    /// [`crate::BufferUsage::READBACK`] to be read on the host once the
    /// submission completes.
    ///
    /// Reading back without stalling a frame:
    ///
    /// 1. Create the buffer once, with `READBACK | TRANSFER_DST`, and reuse it.
    /// 2. Call this and keep the returned [`Submission`]. Do not wait on it.
    /// 3. Each frame, `poll` it. Polling never blocks.
    /// 4. When it reports `Complete`, `read_buffer_into` a caller-owned slice.
    ///    Reading before completion fails rather than waiting.
    ///
    /// Drop the submission only after it completes: on Vulkan, dropping a
    /// pending one waits for the GPU. Metal does not wait on drop; it keeps the
    /// command buffer alive until the GPU finishes.
    ///
    /// ```rust,no_run
    /// # use zengpu_hal::{BufferDesc, BufferHandle, BufferUsage, GpuDevice, MemoryUsage};
    /// # use zengpu_hal::{Result, Submission, SubmissionStatus, TextureHandle, TextureRegion};
    /// # fn example(dev: &dyn GpuDevice, tex: TextureHandle) -> Result<()> {
    /// let buf = dev.create_buffer(BufferDesc {
    ///     size: 256 * 256 * 4,
    ///     usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
    ///     memory: MemoryUsage::Readback,
    /// })?;
    /// // Allocated once, outside the frame loop.
    /// let mut pixels = vec![0u8; 256 * 256 * 4];
    /// let mut copy: Option<Submission> =
    ///     Some(dev.copy_texture_region_to_buffer(tex, TextureRegion::rect(0, 0, 256, 256), buf, 0, 1024)?);
    /// // Once per frame, after this frame's own work is submitted:
    /// if let Some(sub) = &copy {
    ///     if sub.poll()? == SubmissionStatus::Complete {
    ///         dev.read_buffer_into(buf, 0, &mut pixels)?;
    ///         copy = None;
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Check [`crate::TransferCaps::buffer_texture_copy`]: the default
    /// refuses.
    fn copy_texture_region_to_buffer(
        &self,
        _texture: TextureHandle,
        _region: TextureRegion,
        _buffer: BufferHandle,
        _offset: u64,
        _bytes_per_row: u32,
    ) -> Result<Submission> {
        Err(GpuError::Unsupported(
            "texture-to-buffer region copy".into(),
        ))
    }

    /// Copies layers `0..layers` of every mip level `src` and `dst` share, on the device. Both
    /// need the same format and size; `src` needs `TRANSFER_SRC`, `dst` `TRANSFER_DST`, and
    /// they must be different textures. Later work sees the copy.
    ///
    /// This is how a layered texture grows: create a bigger one, copy the old layers over, destroy
    /// the old one. The default refuses.
    fn copy_texture_layers(
        &self,
        _src: TextureHandle,
        _dst: TextureHandle,
        _layers: u32,
    ) -> Result<Submission> {
        Err(GpuError::Unsupported("texture layer copy".into()))
    }

    /// Fills the mip chain by blitting each level from the previous one at half size. Needs
    /// `mip_levels > 1` and `TRANSFER_SRC | TRANSFER_DST`.
    ///
    /// The default returns `GpuError::UnsupportedFeatures`.
    fn generate_mipmaps(&self, _texture: TextureHandle) -> Result<()> {
        Err(GpuError::UnsupportedFeatures(Features::GRAPHICS))
    }

    /// A slot for `Bindings::images` that writes mip `level` of a `STORAGE` texture. Level 0 is
    /// the texture's own slot. Lives until the texture is destroyed.
    ///
    /// Errors for a stale handle, a texture without `STORAGE`, or `level >= mip_levels`.
    /// The default returns `UnsupportedFeatures`.
    fn storage_level(&self, _texture: TextureHandle, _level: u32) -> Result<u32> {
        Err(GpuError::UnsupportedFeatures(Features::COMPUTE))
    }

    /// Frees the `storage_level` slots of mips above 0, so the texture stops using them. A later
    /// `storage_level` call recreates them. A stale handle is a no-op.
    ///
    /// Nothing in flight may reference those slots, as with `destroy_buffer`. The default does
    /// nothing, which is valid: releasing is only a way to reclaim slots.
    fn release_storage_levels(&self, _texture: TextureHandle) -> Result<()> {
        Ok(())
    }

    /// As `storage_level`, for one `layer` of a `STORAGE` 2D array: a slot that writes mip `level`
    /// of that layer. Layer 0 of level 0 is the texture's own slot. The others live until
    /// `release_storage_layer` or the texture is destroyed.
    ///
    /// Errors as `storage_level` does, and for `layer >= array_layers`. The default returns
    /// `UnsupportedFeatures`, as for a device without layer views.
    fn storage_layer_level(
        &self,
        _texture: TextureHandle,
        _layer: u32,
        _level: u32,
    ) -> Result<u32> {
        Err(GpuError::UnsupportedFeatures(Features::COMPUTE))
    }

    /// Frees the `storage_layer_level` and `storage_level` slots of one `layer`, as
    /// `release_storage_levels` does for all of them. A stale handle is a no-op, and so is the
    /// default.
    fn release_storage_layer(&self, _texture: TextureHandle, _layer: u32) -> Result<()> {
        Ok(())
    }

    /// Nothing may still reference the image, as with `destroy_buffer`. A stale handle is a no-op.
    fn destroy_texture(&self, texture: TextureHandle);

    fn create_sampler(&self, desc: SamplerDesc) -> Result<SamplerHandle>;

    fn destroy_sampler(&self, sampler: SamplerHandle);

    /// When `false`, `create_sampler` treats any anisotropy as `1` instead of failing. This is a
    /// quality setting, not a hard requirement.
    fn supports_anisotropic_filtering(&self) -> bool {
        false
    }

    /// Whether the device is lost: reset, removed, or hung. A lost device never recovers. Every
    /// handle is dead, and calls fail with `GpuError::DeviceLost`. To recover, drop it, open a
    /// fresh device, and re-create resources from host copies. The check is cheap enough to poll
    /// once a frame. The default is `false`.
    fn is_lost(&self) -> bool {
        false
    }

    /// What is known of why the device was lost, a line each: the last debug labels the gpu
    /// reached and the driver's own words, as far as it has them. `None` while it is not lost.
    fn loss_report(&self) -> Option<String> {
        None
    }

    /// The default returns `UnsupportedFeatures`, since there is no compute.
    fn create_shader(&self, desc: ShaderDesc<'_>) -> Result<ShaderHandle> {
        let _ = desc;
        Err(GpuError::UnsupportedFeatures(Features::COMPUTE))
    }

    fn destroy_shader(&self, _shader: ShaderHandle) {}

    fn create_compute_pipeline(&self, desc: ComputePipelineDesc<'_>) -> Result<PipelineHandle> {
        let _ = desc;
        Err(GpuError::UnsupportedFeatures(Features::COMPUTE))
    }

    /// Same as `create_compute_pipeline`. `hints` is applied where supported and ignored elsewhere.
    fn create_compute_pipeline_with(
        &self,
        desc: ComputePipelineDesc<'_>,
        hints: ComputePipelineHints,
    ) -> Result<PipelineHandle> {
        let _ = hints;
        self.create_compute_pipeline(desc)
    }

    fn destroy_pipeline(&self, _pipeline: PipelineHandle) {}

    /// `None` when unreported, or when `ComputePipelineHints::capture_stats` is not set on backends
    /// that need it.
    fn pipeline_stats(&self, _pipeline: PipelineHandle) -> Option<PipelineStats> {
        None
    }

    /// Dispatches a compute kernel and blocks until the GPU work completes. `submit` is the
    /// pollable, bounded version.
    ///
    /// `bindings.buffers` are bindless SSBO slots, read with `nonuniformEXT`. `bindings.scalars`
    /// become push constants, packed after the buffer indices. `grid` is the number of workgroups
    /// per axis.
    fn dispatch(
        &self,
        _pipeline: PipelineHandle,
        _bindings: Bindings<'_>,
        _grid: [u32; 3],
    ) -> Result<()> {
        Err(GpuError::UnsupportedFeatures(Features::COMPUTE))
    }

    /// Dispatches a batch of ops as one submission that blocks once, instead of one per op. Chained
    /// kernels (e.g. `relu(add(a, b))`) should use this instead of a `dispatch` loop.
    ///
    /// The default calls `dispatch` per op, so unimplemented backends stay correct.
    fn dispatch_batch(&self, ops: &[DispatchOp<'_>]) -> Result<()> {
        for op in ops {
            self.dispatch(op.pipeline, op.bindings, op.grid)?;
        }
        Ok(())
    }

    /// Starts a dispatch and returns its submission. `cycle_id` is opaque backend metadata, used to
    /// reject late completions.
    ///
    /// The default dispatches synchronously and returns a completed handle.
    fn submit(
        &self,
        cycle_id: u64,
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<Submission> {
        self.submit_batch(
            cycle_id,
            &[DispatchOp {
                pipeline,
                bindings,
                grid,
            }],
        )
    }

    /// Starts a batch of dispatches as one submission and returns it. Keep the handle and all
    /// referenced resources until it completes.
    ///
    /// The default has no async submission and runs synchronously.
    fn submit_batch(&self, cycle_id: u64, ops: &[DispatchOp<'_>]) -> Result<Submission> {
        self.dispatch_batch(ops)?;
        Ok(Box::new(CompletedSubmission::new(cycle_id)))
    }

    /// Runs a mixed batch of ordered copies and dispatches as one unit, so later ops see
    /// earlier writes.
    ///
    /// There is no native mixing, so the default runs synchronously.
    fn submit_compute_ops(&self, cycle_id: u64, ops: &[ComputeOp<'_>]) -> Result<Submission> {
        for op in ops {
            match op {
                ComputeOp::CopyBuffer(copy) => self.copy_buffer(
                    copy.src,
                    copy.src_offset,
                    copy.dst,
                    copy.dst_offset,
                    copy.len,
                )?,
                ComputeOp::Dispatch(dispatch) => {
                    self.dispatch(dispatch.pipeline, dispatch.bindings, dispatch.grid)?
                }
                ComputeOp::DispatchIndirect(_) => {
                    return Err(crate::GpuError::Unsupported(
                        "indirect dispatch on this backend".into(),
                    ));
                }
                ComputeOp::Timestamp { .. } => {}
            }
        }
        Ok(Box::new(CompletedSubmission::new(cycle_id)))
    }

    /// Runs `ops` on the async compute queue once each `waits` ticket completes. Returns the
    /// submission and a ticket for its completion point, which later calls can wait on.
    ///
    /// The default runs synchronously, so the ticket is already complete.
    fn submit_compute_async(
        &self,
        cycle_id: u64,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)> {
        let submission = self.submit_compute_ops_after(cycle_id, ops, waits)?;
        Ok((submission, QueueTicket::COMPLETE))
    }

    /// Like `submit_compute_ops`, but starts after each `waits` ticket completes.
    ///
    /// The default blocks on the host for each ticket first.
    fn submit_compute_ops_after(
        &self,
        cycle_id: u64,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<Submission> {
        for &ticket in waits {
            self.wait_ticket(ticket, Duration::MAX)?;
        }
        self.submit_compute_ops(cycle_id, ops)
    }

    /// Records completion of compute work queued on the main queue so far. Use `poll_ticket`
    /// for a nonblocking check, `wait_ticket` for a host wait, or pass to `submit_compute_async`
    /// for a GPU wait. Independent async compute and copy lanes are not covered.
    /// The default has no async main queue and returns `QueueTicket::COMPLETE`.
    fn signal_ticket(&self) -> Result<QueueTicket> {
        Ok(QueueTicket::COMPLETE)
    }

    /// Checks a ticket without blocking. The default reports complete.
    fn poll_ticket(&self, _ticket: QueueTicket) -> Result<SubmissionStatus> {
        Ok(SubmissionStatus::Complete)
    }

    /// Blocks until the ticket completes, or returns `GpuError::Timeout` when `timeout` expires.
    fn wait_ticket(&self, _ticket: QueueTicket, _timeout: Duration) -> Result<()> {
        Ok(())
    }

    /// Copies buffers on a copy queue that runs beside compute, after each `waits` ticket of this
    /// device completes on the GPU. Returns the submission and a ticket for its completion,
    /// which compute (`submit_compute_ops_after`, `submit_compute_async`) can wait on without the
    /// host. Buffers the copy touches are ordered against queued compute by their accesses.
    ///
    /// The default returns `GpuError::Unsupported`.
    fn submit_copy_async(
        &self,
        _cycle_id: u64,
        _copies: &[BufferCopyOp],
        _waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)> {
        Err(GpuError::Unsupported("async copy queue".into()))
    }

    /// Pulls `copy.len` bytes from `copy.src` on `src_device` into `copy.dst` on the copy queue,
    /// without a host wait. The copy runs after queued work that writes `src` and before later work that writes
    /// it, on either device. Later compute here that touches `dst` follows the copy; `waits` are
    /// tickets of this device. The ticket is valid on this device only.
    ///
    /// The default returns `GpuError::Unsupported`.
    fn submit_copy_from_peer(
        &self,
        _cycle_id: u64,
        _copy: PeerCopyOp,
        _src_device: &dyn GpuDevice,
        _waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)> {
        Err(GpuError::Unsupported("async peer copy".into()))
    }

    /// A pool of `count` device timestamps for `ComputeOp::Timestamp`. Ticks are in units of
    /// `limits().timestamp_period_ns` nanoseconds; only differences between timestamps of one
    /// pool carry meaning.
    ///
    /// The default returns `GpuError::Unsupported`.
    fn create_timestamp_pool(&self, _count: u32) -> Result<QueryPoolHandle> {
        Err(GpuError::Unsupported("device timestamps".into()))
    }

    /// Frees `pool` once the GPU is done with work that wrote to it. A stale handle is ignored.
    fn destroy_timestamp_pool(&self, _pool: QueryPoolHandle) {}

    /// A timestamp pool that is read only after work writing every index has completed, which
    /// lets a backend skip the setup of `create_timestamp_pool`. Fails as it does. Used by
    /// `submit_batch_timed`.
    fn create_batch_timestamps(&self, count: u32) -> Result<QueryPoolHandle> {
        self.create_timestamp_pool(count)
    }

    /// Low bits of a timestamp that count. Differences wrap at this width.
    fn timestamp_valid_bits(&self) -> u32 {
        64
    }

    /// Every timestamp of `pool` in ticks, or `None` while the GPU has not written them all.
    /// Never waits.
    fn read_timestamp_pool(&self, _pool: QueryPoolHandle) -> Result<Option<Vec<u64>>> {
        Err(GpuError::Unsupported("device timestamps".into()))
    }
}
