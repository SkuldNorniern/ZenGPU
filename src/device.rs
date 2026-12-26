use core::any::Any;
use core::time::Duration;
use std::fmt::{Debug, Formatter, Result as FmtResult};

use zengpu_hal::{
    BackendPreference, Bindings, BufferCopyOp, BufferDesc, BufferHandle, BufferUsage, ComputeCaps,
    ComputeOp, ComputePipelineDesc, ComputePipelineHints, DeviceLimits, DispatchOp, Fence, Format,
    FormatCaps, GpuDevice, GpuFence, HalCapabilities, HostBuffer, HostTransfer, ImageCodec,
    ImageCodecCaps, ImageDecodeRequest, ImageEncodeRequest, MemoryBudget, PeerCopyOp,
    PipelineHandle, PipelineStats, QueryPoolHandle, QueueTicket, ReadSubmission, ReadbackStats,
    Result, SamplerDesc, SamplerHandle, ShaderDesc, ShaderHandle, Submission, SubmissionStatus,
    TextureDesc, TextureHandle, TextureRead, TextureReadback, TextureRegion, TextureUsage,
    TextureWrite, TimedBatch, TimingDetail, UploadStats, VideoCodec, VideoDecodeCaps,
    VideoDecoderHandle, VideoInfo, VideoPlanes,
};

impl Debug for Device {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("Device")
            .field("capabilities", &self.inner.capabilities())
            .finish_non_exhaustive()
    }
}

/// Logical GPU (or CPU) device from any enabled backend. Proxies [`GpuDevice`] methods, so the HAL
/// trait need not be imported.
///
/// Backend-specific work: use the `as_*` downcasts.
pub struct Device {
    pub(crate) inner: Box<dyn GpuDevice>,
}

impl Device {
    pub fn compute_caps(&self) -> ComputeCaps {
        self.inner.compute_caps()
    }

    pub fn pipeline_stats(&self, pipeline: PipelineHandle) -> Option<PipelineStats> {
        self.inner.pipeline_stats(pipeline)
    }

    /// Releases idle backend caches without waiting for pending GPU work.
    pub fn trim_memory(&self) -> u64 {
        self.inner.trim_memory()
    }
    pub fn image_codec_caps(&self, codec: ImageCodec) -> ImageCodecCaps {
        self.inner.image_codec_caps(codec)
    }

    /// Optional async GPU decode. Existing backends return `Unsupported`.
    pub fn decode_image(
        &self,
        cycle_id: u64,
        request: ImageDecodeRequest<'_>,
    ) -> Result<Submission> {
        self.inner.decode_image(cycle_id, request)
    }

    /// Optional async GPU encode and readback. Existing backends return `Unsupported`.
    pub fn encode_image(
        &self,
        cycle_id: u64,
        request: ImageEncodeRequest,
    ) -> Result<ReadSubmission> {
        self.inner.encode_image(cycle_id, request)
    }

    /// See [`GpuDevice::video_decode_caps`].
    pub fn video_decode_caps(&self, codec: VideoCodec) -> Option<VideoDecodeCaps> {
        self.inner.video_decode_caps(codec)
    }

    /// See [`GpuDevice::create_video_decoder`].
    pub fn create_video_decoder(
        &self,
        codec: VideoCodec,
        units: &[&[u8]],
    ) -> Result<VideoDecoderHandle> {
        self.inner.create_video_decoder(codec, units)
    }

    pub fn video_info(&self, decoder: VideoDecoderHandle) -> Result<VideoInfo> {
        self.inner.video_info(decoder)
    }

    /// Decodes one picture into two textures. See [`GpuDevice::decode_video`].
    pub fn decode_video(
        &self,
        decoder: VideoDecoderHandle,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        self.inner.decode_video(decoder, units, planes)
    }

    /// Has `decoder` wait for a key frame.
    pub fn reset_video_decoder(&self, decoder: VideoDecoderHandle) -> Result<()> {
        self.inner.reset_video_decoder(decoder)
    }

    pub fn destroy_video_decoder(&self, decoder: VideoDecoderHandle) {
        self.inner.destroy_video_decoder(decoder)
    }

    pub fn capabilities(&self) -> HalCapabilities {
        self.inner.capabilities()
    }

    pub fn limits(&self) -> DeviceLimits {
        self.inner.limits()
    }

    /// What is known of why the device was lost, see [`GpuDevice::loss_report`].
    pub fn loss_report(&self) -> Option<String> {
        self.inner.loss_report()
    }

    /// Whether the device is lost; see [`GpuDevice::is_lost`] for how to recover.
    pub fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    pub fn create_buffer(&self, desc: BufferDesc) -> Result<BufferHandle> {
        self.inner.create_buffer(desc)
    }

    pub fn buffer_size(&self, buffer: BufferHandle) -> Result<u64> {
        self.inner.buffer_size(buffer)
    }

    pub fn buffer_usage(&self, buffer: BufferHandle) -> Result<BufferUsage> {
        self.inner.buffer_usage(buffer)
    }

    pub fn texture_usage(&self, texture: TextureHandle) -> Result<TextureUsage> {
        self.inner.texture_usage(texture)
    }

    /// Whether unfinished submitted work still uses `buffer`. Never blocks.
    pub fn buffer_busy(&self, buffer: BufferHandle) -> bool {
        self.inner.buffer_busy(buffer)
    }

    pub fn write_buffer(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.inner.write_buffer(buffer, offset, data)
    }

    pub fn read_buffer(&self, buffer: BufferHandle, offset: u64, len: u64) -> Result<Vec<u8>> {
        self.inner.read_buffer(buffer, offset, len)
    }

    /// Queues an upload into `buffer` on the asynchronous path. Wait on the returned `Submission`.
    pub fn submit_write_buffer(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<Submission> {
        self.inner
            .submit_write_buffer(cycle_id, buffer, offset, data)
    }

    /// Queues a readback from `buffer` on the asynchronous path. Read the bytes from the returned
    /// `ReadSubmission` once it completes.
    pub fn submit_read_buffer(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        len: u64,
    ) -> Result<ReadSubmission> {
        self.inner.submit_read_buffer(cycle_id, buffer, offset, len)
    }

    pub fn allocate_host_buffer(&self, size: usize) -> Result<HostBuffer> {
        self.inner.allocate_host_buffer(size)
    }

    pub fn upload(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        host: HostBuffer,
    ) -> Result<HostTransfer> {
        self.inner.upload(cycle_id, buffer, offset, host)
    }

    pub fn download(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        host: HostBuffer,
    ) -> Result<HostTransfer> {
        self.inner.download(cycle_id, buffer, offset, host)
    }

    pub fn read_buffer_into(
        &self,
        buffer: BufferHandle,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        self.inner.read_buffer_into(buffer, offset, dst)
    }

    pub fn copy_buffer(
        &self,
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        len: u64,
    ) -> Result<()> {
        self.inner
            .copy_buffer(src, src_offset, dst, dst_offset, len)
    }

    pub fn destroy_buffer(&self, buffer: BufferHandle) {
        self.inner.destroy_buffer(buffer)
    }

    pub fn create_texture(&self, desc: TextureDesc) -> Result<TextureHandle> {
        self.inner.create_texture(desc)
    }

    /// Creates `descs` in order, all or none. Cheaper than one `create_texture` per texture when
    /// several are `STORAGE`.
    pub fn create_textures(&self, descs: &[TextureDesc]) -> Result<Vec<TextureHandle>> {
        self.inner.create_textures(descs)
    }

    pub fn upload_texture_data(&self, texture: TextureHandle, data: &[u8]) -> Result<()> {
        self.inner.upload_texture_data(texture, data)
    }

    /// Non-blocking texture rect write from host memory. Check
    /// [`TransferCaps::texture_region_write`](crate::hal::TransferCaps) first.
    pub fn write_textures(&self, writes: &[TextureWrite<'_>]) -> Result<Submission> {
        self.inner.write_textures(writes)
    }

    /// `write_textures` that may share one submission with the writes queued after it. Work
    /// submitted through the device sees the texels; call [`Self::flush_texture_writes`] before
    /// presenting a frame that samples them.
    pub fn queue_texture_writes(&self, writes: &[TextureWrite<'_>]) -> Result<()> {
        self.inner.queue_texture_writes(writes)
    }

    /// Submits the queued texture writes. `None` when none were waiting.
    pub fn flush_texture_writes(&self) -> Result<Option<Submission>> {
        self.inner.flush_texture_writes()
    }

    /// Submission and staging counters since the device opened.
    pub fn upload_stats(&self) -> UploadStats {
        self.inner.upload_stats()
    }

    /// Reads many texture regions in one submission; see [`GpuDevice::read_textures`].
    pub fn read_textures(&self, reads: &[TextureRead]) -> Result<TextureReadback> {
        self.inner.read_textures(reads)
    }

    /// `read_textures` counters since the device opened.
    pub fn readback_stats(&self) -> ReadbackStats {
        self.inner.readback_stats()
    }

    /// `submit_batch` with GPU times; see [`TimedBatch`]. Fails as `submit_batch` does.
    pub fn submit_batch_timed(
        &self,
        cycle_id: u64,
        ops: &[DispatchOp<'_>],
        detail: TimingDetail,
    ) -> Result<TimedBatch<'_>> {
        self.inner.submit_batch_timed(cycle_id, ops, detail)
    }

    pub fn copy_buffer_to_texture(
        &self,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
        texture: TextureHandle,
        region: TextureRegion,
    ) -> Result<Submission> {
        self.inner
            .copy_buffer_to_texture(buffer, offset, bytes_per_row, texture, region)
    }

    pub fn copy_texture_region_to_buffer(
        &self,
        texture: TextureHandle,
        region: TextureRegion,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
    ) -> Result<Submission> {
        self.inner
            .copy_texture_region_to_buffer(texture, region, buffer, offset, bytes_per_row)
    }

    /// Copies layers `0..layers` of every shared mip from `src` to `dst`; see
    /// [`GpuDevice::copy_texture_layers`].
    pub fn copy_texture_layers(
        &self,
        src: TextureHandle,
        dst: TextureHandle,
        layers: u32,
    ) -> Result<Submission> {
        self.inner.copy_texture_layers(src, dst, layers)
    }

    pub fn destroy_texture(&self, texture: TextureHandle) {
        self.inner.destroy_texture(texture)
    }

    pub fn create_sampler(&self, desc: SamplerDesc) -> Result<SamplerHandle> {
        self.inner.create_sampler(desc)
    }

    pub fn destroy_sampler(&self, sampler: SamplerHandle) {
        self.inner.destroy_sampler(sampler)
    }

    pub fn create_shader(&self, desc: ShaderDesc<'_>) -> Result<ShaderHandle> {
        self.inner.create_shader(desc)
    }

    pub fn destroy_shader(&self, shader: ShaderHandle) {
        self.inner.destroy_shader(shader)
    }

    pub fn create_compute_pipeline(&self, desc: ComputePipelineDesc<'_>) -> Result<PipelineHandle> {
        self.inner.create_compute_pipeline(desc)
    }

    pub fn destroy_pipeline(&self, pipeline: PipelineHandle) {
        self.inner.destroy_pipeline(pipeline)
    }

    pub fn dispatch(
        &self,
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<()> {
        self.inner.dispatch(pipeline, bindings, grid)
    }

    pub fn submit(
        &self,
        cycle_id: u64,
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<Submission> {
        self.inner.submit(cycle_id, pipeline, bindings, grid)
    }

    pub fn submit_batch(&self, cycle_id: u64, ops: &[DispatchOp<'_>]) -> Result<Submission> {
        self.inner.submit_batch(cycle_id, ops)
    }

    pub fn submit_compute_ops(&self, cycle_id: u64, ops: &[ComputeOp<'_>]) -> Result<Submission> {
        self.inner.submit_compute_ops(cycle_id, ops)
    }

    pub fn submit_compute_async(
        &self,
        cycle_id: u64,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)> {
        self.inner.submit_compute_async(cycle_id, ops, waits)
    }

    pub fn submit_compute_ops_after(
        &self,
        cycle_id: u64,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<Submission> {
        self.inner.submit_compute_ops_after(cycle_id, ops, waits)
    }

    pub fn signal_ticket(&self) -> Result<QueueTicket> {
        self.inner.signal_ticket()
    }

    pub fn poll_ticket(&self, ticket: QueueTicket) -> Result<SubmissionStatus> {
        self.inner.poll_ticket(ticket)
    }

    pub fn wait_ticket(&self, ticket: QueueTicket, timeout: Duration) -> Result<()> {
        self.inner.wait_ticket(ticket, timeout)
    }

    /// Underlying [`zengpu_hal::GpuDevice`] trait object, for compute/BLAS APIs taking
    /// `&dyn GpuDevice`.
    pub fn as_dyn(&self) -> &dyn GpuDevice {
        &*self.inner
    }

    /// `VulkanDevice` for swapchain, frame-graph, render passes. `None` if not Vulkan.
    #[cfg(feature = "vulkan")]
    pub fn as_vulkan(&self) -> Option<&zengpu_vulkan::VulkanDevice> {
        self.inner.as_any().downcast_ref()
    }

    /// `CpuDevice` for `register_kernel`. `None` if not CPU.
    #[cfg(feature = "cpu")]
    pub fn as_cpu(&self) -> Option<&zengpu_cpu::CpuDevice> {
        self.inner.as_any().downcast_ref()
    }

    /// `CudaDevice`, or `None` if not CUDA.
    #[cfg(feature = "cuda")]
    pub fn as_cuda(&self) -> Option<&zengpu_cuda::CudaDevice> {
        self.inner.as_any().downcast_ref()
    }

    /// `MetalDevice`, or `None` if not Metal.
    #[cfg(feature = "metal")]
    pub fn as_metal(&self) -> Option<&zengpu_metal::MetalDevice> {
        self.inner.as_any().downcast_ref()
    }

    /// `HipDevice`, or `None` if not HIP.
    #[cfg(feature = "hip")]
    pub fn as_hip(&self) -> Option<&zengpu_hip::HipDevice> {
        self.inner.as_any().downcast_ref()
    }
}

/// Lets `&Device` coerce to `&dyn GpuDevice`.
///
/// Inherent methods with the same name win for direct calls. The trait methods apply only when the
/// trait is in scope.
impl GpuDevice for Device {
    fn compute_caps(&self) -> ComputeCaps {
        self.inner.compute_caps()
    }

    fn pipeline_stats(&self, pipeline: PipelineHandle) -> Option<PipelineStats> {
        self.inner.pipeline_stats(pipeline)
    }

    fn trim_memory(&self) -> u64 {
        self.inner.trim_memory()
    }
    fn image_codec_caps(&self, codec: ImageCodec) -> ImageCodecCaps {
        self.inner.image_codec_caps(codec)
    }

    fn decode_image(&self, cycle_id: u64, request: ImageDecodeRequest<'_>) -> Result<Submission> {
        self.inner.decode_image(cycle_id, request)
    }

    fn encode_image(&self, cycle_id: u64, request: ImageEncodeRequest) -> Result<ReadSubmission> {
        self.inner.encode_image(cycle_id, request)
    }

    fn video_decode_caps(&self, codec: VideoCodec) -> Option<VideoDecodeCaps> {
        self.inner.video_decode_caps(codec)
    }

    fn create_video_decoder(
        &self,
        codec: VideoCodec,
        units: &[&[u8]],
    ) -> Result<VideoDecoderHandle> {
        self.inner.create_video_decoder(codec, units)
    }

    fn video_info(&self, decoder: VideoDecoderHandle) -> Result<VideoInfo> {
        self.inner.video_info(decoder)
    }

    fn decode_video(
        &self,
        decoder: VideoDecoderHandle,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        self.inner.decode_video(decoder, units, planes)
    }

    fn reset_video_decoder(&self, decoder: VideoDecoderHandle) -> Result<()> {
        self.inner.reset_video_decoder(decoder)
    }

    fn destroy_video_decoder(&self, decoder: VideoDecoderHandle) {
        self.inner.destroy_video_decoder(decoder)
    }

    fn backend(&self) -> BackendPreference {
        self.inner.backend()
    }

    fn as_any(&self) -> &dyn Any {
        self.inner.as_any()
    }

    fn capabilities(&self) -> HalCapabilities {
        self.inner.capabilities()
    }

    fn limits(&self) -> DeviceLimits {
        self.inner.limits()
    }

    fn create_buffer(&self, desc: BufferDesc) -> Result<BufferHandle> {
        self.inner.create_buffer(desc)
    }

    fn buffer_size(&self, buffer: BufferHandle) -> Result<u64> {
        self.inner.buffer_size(buffer)
    }

    fn buffer_usage(&self, buffer: BufferHandle) -> Result<BufferUsage> {
        self.inner.buffer_usage(buffer)
    }

    fn texture_usage(&self, texture: TextureHandle) -> Result<TextureUsage> {
        self.inner.texture_usage(texture)
    }

    fn buffer_busy(&self, buffer: BufferHandle) -> bool {
        self.inner.buffer_busy(buffer)
    }

    fn write_buffer(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.inner.write_buffer(buffer, offset, data)
    }

    fn read_buffer(&self, buffer: BufferHandle, offset: u64, len: u64) -> Result<Vec<u8>> {
        self.inner.read_buffer(buffer, offset, len)
    }

    /// Queues an upload into `buffer` on the asynchronous path. Wait on the returned `Submission`.
    fn submit_write_buffer(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<Submission> {
        self.inner
            .submit_write_buffer(cycle_id, buffer, offset, data)
    }

    /// Queues a readback from `buffer` on the asynchronous path. Read the bytes from the returned
    /// `ReadSubmission` once it completes.
    fn submit_read_buffer(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        len: u64,
    ) -> Result<ReadSubmission> {
        self.inner.submit_read_buffer(cycle_id, buffer, offset, len)
    }

    fn allocate_host_buffer(&self, size: usize) -> Result<HostBuffer> {
        self.inner.allocate_host_buffer(size)
    }

    fn upload(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        host: HostBuffer,
    ) -> Result<HostTransfer> {
        self.inner.upload(cycle_id, buffer, offset, host)
    }

    fn download(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        host: HostBuffer,
    ) -> Result<HostTransfer> {
        self.inner.download(cycle_id, buffer, offset, host)
    }

    fn read_buffer_into(&self, buffer: BufferHandle, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.inner.read_buffer_into(buffer, offset, dst)
    }

    fn copy_buffer(
        &self,
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        len: u64,
    ) -> Result<()> {
        self.inner
            .copy_buffer(src, src_offset, dst, dst_offset, len)
    }

    fn destroy_buffer(&self, buffer: BufferHandle) {
        self.inner.destroy_buffer(buffer)
    }

    fn create_texture(&self, desc: TextureDesc) -> Result<TextureHandle> {
        self.inner.create_texture(desc)
    }

    fn create_textures(&self, descs: &[TextureDesc]) -> Result<Vec<TextureHandle>> {
        self.inner.create_textures(descs)
    }

    fn upload_texture_data(&self, texture: TextureHandle, data: &[u8]) -> Result<()> {
        self.inner.upload_texture_data(texture, data)
    }

    fn destroy_texture(&self, texture: TextureHandle) {
        self.inner.destroy_texture(texture)
    }

    fn create_sampler(&self, desc: SamplerDesc) -> Result<SamplerHandle> {
        self.inner.create_sampler(desc)
    }

    fn destroy_sampler(&self, sampler: SamplerHandle) {
        self.inner.destroy_sampler(sampler)
    }

    fn create_shader(&self, desc: ShaderDesc<'_>) -> Result<ShaderHandle> {
        self.inner.create_shader(desc)
    }

    fn destroy_shader(&self, shader: ShaderHandle) {
        self.inner.destroy_shader(shader)
    }

    fn create_compute_pipeline(&self, desc: ComputePipelineDesc<'_>) -> Result<PipelineHandle> {
        self.inner.create_compute_pipeline(desc)
    }

    fn create_compute_pipeline_with(
        &self,
        desc: ComputePipelineDesc<'_>,
        hints: ComputePipelineHints,
    ) -> Result<PipelineHandle> {
        self.inner.create_compute_pipeline_with(desc, hints)
    }

    fn destroy_pipeline(&self, pipeline: PipelineHandle) {
        self.inner.destroy_pipeline(pipeline)
    }

    fn dispatch(
        &self,
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<()> {
        self.inner.dispatch(pipeline, bindings, grid)
    }

    fn submit(
        &self,
        cycle_id: u64,
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<Submission> {
        self.inner.submit(cycle_id, pipeline, bindings, grid)
    }

    fn submit_batch(&self, cycle_id: u64, ops: &[DispatchOp<'_>]) -> Result<Submission> {
        self.inner.submit_batch(cycle_id, ops)
    }

    fn submit_compute_async(
        &self,
        cycle_id: u64,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)> {
        self.inner.submit_compute_async(cycle_id, ops, waits)
    }

    fn submit_compute_ops_after(
        &self,
        cycle_id: u64,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<Submission> {
        self.inner.submit_compute_ops_after(cycle_id, ops, waits)
    }

    fn signal_ticket(&self) -> Result<QueueTicket> {
        self.inner.signal_ticket()
    }

    fn poll_ticket(&self, ticket: QueueTicket) -> Result<SubmissionStatus> {
        self.inner.poll_ticket(ticket)
    }

    fn wait_ticket(&self, ticket: QueueTicket, timeout: Duration) -> Result<()> {
        self.inner.wait_ticket(ticket, timeout)
    }

    fn submit_copy_async(
        &self,
        cycle_id: u64,
        copies: &[BufferCopyOp],
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)> {
        self.inner.submit_copy_async(cycle_id, copies, waits)
    }

    fn submit_copy_from_peer(
        &self,
        cycle_id: u64,
        copy: PeerCopyOp,
        src_device: &dyn GpuDevice,
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)> {
        self.inner
            .submit_copy_from_peer(cycle_id, copy, src_device, waits)
    }

    fn create_timestamp_pool(&self, count: u32) -> Result<QueryPoolHandle> {
        self.inner.create_timestamp_pool(count)
    }

    fn destroy_timestamp_pool(&self, pool: QueryPoolHandle) {
        self.inner.destroy_timestamp_pool(pool)
    }

    fn create_batch_timestamps(&self, count: u32) -> Result<QueryPoolHandle> {
        self.inner.create_batch_timestamps(count)
    }

    fn timestamp_valid_bits(&self) -> u32 {
        self.inner.timestamp_valid_bits()
    }

    fn read_timestamp_pool(&self, pool: QueryPoolHandle) -> Result<Option<Vec<u64>>> {
        self.inner.read_timestamp_pool(pool)
    }

    fn submit_compute_ops(&self, cycle_id: u64, ops: &[ComputeOp<'_>]) -> Result<Submission> {
        self.inner.submit_compute_ops(cycle_id, ops)
    }

    fn dispatch_batch(&self, ops: &[DispatchOp<'_>]) -> Result<()> {
        self.inner.dispatch_batch(ops)
    }

    fn format_caps(&self, format: Format) -> FormatCaps {
        self.inner.format_caps(format)
    }

    fn memory_budget(&self) -> Option<MemoryBudget> {
        self.inner.memory_budget()
    }

    fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    fn loss_report(&self) -> Option<String> {
        self.inner.loss_report()
    }

    fn device_ordinal(&self) -> Option<u32> {
        self.inner.device_ordinal()
    }

    fn can_peer(&self, peer_ordinal: u32) -> bool {
        self.inner.can_peer(peer_ordinal)
    }

    fn copy_from_peer(
        &self,
        dst: BufferHandle,
        src_device: &dyn GpuDevice,
        src: BufferHandle,
        bytes: u64,
    ) -> Result<()> {
        self.inner.copy_from_peer(dst, src_device, src, bytes)
    }

    fn signal_fence(&self) -> Result<Fence> {
        self.inner.signal_fence()
    }

    fn wait_fence(&self, fence: &dyn GpuFence) -> Result<()> {
        self.inner.wait_fence(fence)
    }

    fn copy_texture_to_buffer(&self, texture: TextureHandle, buffer: BufferHandle) -> Result<()> {
        self.inner.copy_texture_to_buffer(texture, buffer)
    }

    fn upload_texture_data_region(
        &self,
        texture: TextureHandle,
        mip_level: u32,
        layer: u32,
        data: &[u8],
    ) -> Result<()> {
        self.inner
            .upload_texture_data_region(texture, mip_level, layer, data)
    }

    fn write_textures(&self, writes: &[TextureWrite<'_>]) -> Result<Submission> {
        self.inner.write_textures(writes)
    }

    fn queue_texture_writes(&self, writes: &[TextureWrite<'_>]) -> Result<()> {
        self.inner.queue_texture_writes(writes)
    }

    fn flush_texture_writes(&self) -> Result<Option<Submission>> {
        self.inner.flush_texture_writes()
    }

    fn upload_stats(&self) -> UploadStats {
        self.inner.upload_stats()
    }

    fn read_textures(&self, reads: &[TextureRead]) -> Result<TextureReadback> {
        self.inner.read_textures(reads)
    }

    fn readback_stats(&self) -> ReadbackStats {
        self.inner.readback_stats()
    }

    fn copy_buffer_to_texture(
        &self,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
        texture: TextureHandle,
        region: TextureRegion,
    ) -> Result<Submission> {
        self.inner
            .copy_buffer_to_texture(buffer, offset, bytes_per_row, texture, region)
    }

    fn copy_texture_region_to_buffer(
        &self,
        texture: TextureHandle,
        region: TextureRegion,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
    ) -> Result<Submission> {
        self.inner
            .copy_texture_region_to_buffer(texture, region, buffer, offset, bytes_per_row)
    }

    fn copy_texture_layers(
        &self,
        src: TextureHandle,
        dst: TextureHandle,
        layers: u32,
    ) -> Result<Submission> {
        self.inner.copy_texture_layers(src, dst, layers)
    }

    fn generate_mipmaps(&self, texture: TextureHandle) -> Result<()> {
        self.inner.generate_mipmaps(texture)
    }

    fn storage_level(&self, texture: TextureHandle, level: u32) -> Result<u32> {
        self.inner.storage_level(texture, level)
    }

    fn release_storage_levels(&self, texture: TextureHandle) -> Result<()> {
        self.inner.release_storage_levels(texture)
    }

    fn storage_layer_level(&self, texture: TextureHandle, layer: u32, level: u32) -> Result<u32> {
        self.inner.storage_layer_level(texture, layer, level)
    }

    fn release_storage_layer(&self, texture: TextureHandle, layer: u32) -> Result<()> {
        self.inner.release_storage_layer(texture, layer)
    }

    fn supports_anisotropic_filtering(&self) -> bool {
        self.inner.supports_anisotropic_filtering()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zengpu_hal::{CompletedReadback, CompletedSubmission, GpuError, SlotMap, marker};

    struct AsyncOnly;

    fn unsupported<T>() -> Result<T> {
        Err(GpuError::Unsupported(
            "unexpected synchronous fallback".into(),
        ))
    }

    impl GpuDevice for AsyncOnly {
        fn compute_caps(&self) -> ComputeCaps {
            let mut caps = ComputeCaps::scalar_only();
            caps.subgroup_sizes = (32, 64);
            caps.default_subgroup = 32;
            caps.shared_bytes = 32 << 10;
            caps.max_workgroup = 256;
            caps
        }
        fn pipeline_stats(&self, pipeline: PipelineHandle) -> Option<PipelineStats> {
            (pipeline.index() == 7).then_some(PipelineStats {
                vgprs: 24,
                max_threads: 256,
                ..Default::default()
            })
        }
        fn trim_memory(&self) -> u64 {
            4096
        }
        fn image_codec_caps(&self, codec: ImageCodec) -> ImageCodecCaps {
            let mut caps = ImageCodecCaps::default();
            caps.decode = codec == ImageCodec::Png;
            caps.encode = codec == ImageCodec::Png;
            caps
        }
        fn decode_image(&self, cycle: u64, request: ImageDecodeRequest<'_>) -> Result<Submission> {
            assert_eq!(request.codec, ImageCodec::Png);
            assert_eq!(request.encoded, b"encoded");
            assert_eq!(request.destination.index(), 3);
            assert_eq!(request.max_decoded_bytes, 64);
            Ok(Box::new(CompletedSubmission::new(cycle)))
        }
        fn encode_image(&self, cycle: u64, request: ImageEncodeRequest) -> Result<ReadSubmission> {
            assert_eq!(request.codec, ImageCodec::Png);
            assert_eq!(request.source.index(), 4);
            assert_eq!(request.max_encoded_bytes, 16);
            Ok(Box::new(CompletedReadback::new(cycle, vec![1, 2, 3])))
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn capabilities(&self) -> HalCapabilities {
            HalCapabilities::compute_only()
        }
        fn create_buffer(&self, _: BufferDesc) -> Result<BufferHandle> {
            unsupported()
        }
        fn buffer_size(&self, _: BufferHandle) -> Result<u64> {
            Ok(64)
        }
        fn write_buffer(&self, _: BufferHandle, _: u64, _: &[u8]) -> Result<()> {
            unsupported()
        }
        fn read_buffer(&self, _: BufferHandle, _: u64, _: u64) -> Result<Vec<u8>> {
            unsupported()
        }
        fn destroy_buffer(&self, _: BufferHandle) {}
        fn create_texture(&self, _: TextureDesc) -> Result<TextureHandle> {
            unsupported()
        }
        fn upload_texture_data(&self, _: TextureHandle, _: &[u8]) -> Result<()> {
            unsupported()
        }
        fn destroy_texture(&self, _: TextureHandle) {}
        fn create_sampler(&self, _: SamplerDesc) -> Result<SamplerHandle> {
            unsupported()
        }
        fn destroy_sampler(&self, _: SamplerHandle) {}
        fn allocate_host_buffer(&self, size: usize) -> Result<HostBuffer> {
            Ok(Box::new(vec![9; size]))
        }
        fn upload(
            &self,
            cycle: u64,
            _: BufferHandle,
            offset: u64,
            host: HostBuffer,
        ) -> Result<HostTransfer> {
            assert_eq!(offset, 3);
            assert_eq!(host.as_bytes(), [1, 2]);
            Ok(HostTransfer::new(
                Box::new(CompletedSubmission::new(cycle)),
                host,
            ))
        }
        fn download(
            &self,
            cycle: u64,
            _: BufferHandle,
            offset: u64,
            mut host: HostBuffer,
        ) -> Result<HostTransfer> {
            assert_eq!(offset, 5);
            host.as_bytes_mut().copy_from_slice(&[4, 5]);
            Ok(HostTransfer::new(
                Box::new(CompletedSubmission::new(cycle)),
                host,
            ))
        }
        fn submit_compute_async(
            &self,
            cycle: u64,
            _: &[ComputeOp<'_>],
            waits: &[QueueTicket],
        ) -> Result<(Submission, QueueTicket)> {
            assert_eq!(waits, [QueueTicket::new(19)]);
            Ok((
                Box::new(CompletedSubmission::new(cycle)),
                QueueTicket::new(19),
            ))
        }
        fn submit_compute_ops_after(
            &self,
            cycle: u64,
            _: &[ComputeOp<'_>],
            waits: &[QueueTicket],
        ) -> Result<Submission> {
            assert_eq!(waits, [QueueTicket::new(19)]);
            Ok(Box::new(CompletedSubmission::new(cycle)))
        }
        fn signal_ticket(&self) -> Result<QueueTicket> {
            Ok(QueueTicket::new(19))
        }
        fn poll_ticket(&self, ticket: QueueTicket) -> Result<SubmissionStatus> {
            assert_eq!(ticket, QueueTicket::new(19));
            Ok(SubmissionStatus::Pending)
        }
        fn wait_ticket(&self, ticket: QueueTicket, _: Duration) -> Result<()> {
            assert_eq!(ticket, QueueTicket::new(19));
            Err(GpuError::Timeout)
        }
        fn submit_write_buffer(
            &self,
            cycle: u64,
            _: BufferHandle,
            offset: u64,
            data: &[u8],
        ) -> Result<Submission> {
            assert_eq!(offset, 3);
            assert_eq!(data, [1, 2]);
            Ok(Box::new(CompletedSubmission::new(cycle)))
        }
        fn submit_read_buffer(
            &self,
            cycle: u64,
            _: BufferHandle,
            offset: u64,
            len: u64,
        ) -> Result<ReadSubmission> {
            assert_eq!((offset, len), (5, 2));
            Ok(Box::new(CompletedReadback::new(cycle, vec![4, 5])))
        }
    }

    #[test]
    fn public_and_hal_devices_preserve_host_transfers_and_queue_tickets() {
        let device = Device {
            inner: Box::new(AsyncOnly),
        };
        let buffer = BufferHandle::from_parts(0, 0);
        let mut host = device.allocate_host_buffer(2).unwrap();
        assert_eq!(host.as_bytes(), [9, 9]);
        host.as_bytes_mut().copy_from_slice(&[1, 2]);
        let host = device
            .upload(11, buffer, 3, host)
            .unwrap()
            .into_host()
            .unwrap();
        let host = device
            .download(12, buffer, 5, host)
            .unwrap()
            .into_host()
            .unwrap();
        assert_eq!(host.as_bytes(), [4, 5]);
        let ticket = device.signal_ticket().unwrap();
        assert_eq!(
            device.poll_ticket(ticket).unwrap(),
            SubmissionStatus::Pending
        );
        assert!(matches!(
            device.wait_ticket(ticket, Duration::ZERO),
            Err(GpuError::Timeout)
        ));
        assert_eq!(
            device.submit_compute_async(13, &[], &[ticket]).unwrap().1,
            ticket
        );
        assert_eq!(
            device
                .submit_compute_ops_after(14, &[], &[ticket])
                .unwrap()
                .cycle_id(),
            14
        );
        let hal: &dyn GpuDevice = &device;
        let mut host = hal.allocate_host_buffer(2).unwrap();
        host.as_bytes_mut().copy_from_slice(&[1, 2]);
        let host = hal
            .upload(15, buffer, 3, host)
            .unwrap()
            .into_host()
            .unwrap();
        let host = hal
            .download(16, buffer, 5, host)
            .unwrap()
            .into_host()
            .unwrap();
        assert_eq!(host.as_bytes(), [4, 5]);
        assert_eq!(hal.signal_ticket().unwrap(), ticket);
        assert_eq!(hal.poll_ticket(ticket).unwrap(), SubmissionStatus::Pending);
        assert!(matches!(
            hal.wait_ticket(ticket, Duration::ZERO),
            Err(GpuError::Timeout)
        ));
        assert_eq!(
            hal.submit_compute_async(17, &[], &[ticket]).unwrap().1,
            ticket
        );
        assert_eq!(
            hal.submit_compute_ops_after(18, &[], &[ticket])
                .unwrap()
                .cycle_id(),
            18
        );
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn host_transfers_fall_back_to_synchronous_copies() {
        use crate::Instance;
        use zengpu_hal::{AdapterRequest, MemoryUsage};
        let device = Instance::builder()
            .cpu()
            .build()
            .request_adapter(AdapterRequest::default())
            .unwrap()
            .open_default()
            .unwrap();
        let buf = device
            .create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let mut host = device.allocate_host_buffer(4).unwrap();
        assert!(!host.is_pinned());
        host.as_bytes_mut().copy_from_slice(&[1, 2, 3, 4]);
        let upload = device.upload(0, buf, 8, host).unwrap();
        assert_eq!(upload.poll().unwrap(), SubmissionStatus::Complete);
        let mut host = upload.into_host().unwrap();
        host.as_bytes_mut().fill(0);
        let download = device.download(0, buf, 8, host).unwrap();
        assert_eq!(download.poll().unwrap(), SubmissionStatus::Complete);
        assert_eq!(download.into_host().unwrap().as_bytes(), [1, 2, 3, 4]);
        assert!(device.upload(0, buf, 13, Box::new(vec![0; 4])).is_err());
        device.destroy_buffer(buf);
    }

    #[test]
    fn public_devices_preserve_backend_capabilities_statistics_and_trimming() {
        let device = Device {
            inner: Box::new(AsyncOnly),
        };
        let pipeline = PipelineHandle::from_parts(7, 0);
        let expected_caps = AsyncOnly.compute_caps();
        let expected_stats = AsyncOnly.pipeline_stats(pipeline);
        assert_eq!(device.compute_caps(), expected_caps);
        assert_eq!(device.pipeline_stats(pipeline), expected_stats);
        assert_eq!(device.trim_memory(), 4096);
        let hal: &dyn GpuDevice = &device;
        assert_eq!(hal.compute_caps(), expected_caps);
        assert_eq!(hal.pipeline_stats(pipeline), expected_stats);
        assert_eq!(hal.trim_memory(), 4096);
    }

    #[test]
    fn public_and_hal_devices_preserve_async_codec_overrides() {
        let device = Device {
            inner: Box::new(AsyncOnly),
        };
        let decode = ImageDecodeRequest::new(
            ImageCodec::Png,
            b"encoded",
            TextureHandle::from_parts(3, 0),
            64,
        );
        let encode = ImageEncodeRequest::new(ImageCodec::Png, TextureHandle::from_parts(4, 0), 16);
        assert!(device.image_codec_caps(ImageCodec::Png).decode);
        assert!(!device.image_codec_caps(ImageCodec::Jpeg).encode);
        assert_eq!(device.decode_image(1, decode).unwrap().cycle_id(), 1);
        let read = device.encode_image(2, encode).unwrap();
        assert_eq!(read.cycle_id(), 2);
        assert_eq!(read.into_bytes().unwrap(), [1, 2, 3]);
        let hal: &dyn GpuDevice = &device;
        assert!(hal.image_codec_caps(ImageCodec::Png).encode);
        assert_eq!(hal.decode_image(3, decode).unwrap().cycle_id(), 3);
        let read = hal.encode_image(4, encode).unwrap();
        assert_eq!(read.cycle_id(), 4);
        assert_eq!(read.into_bytes().unwrap(), [1, 2, 3]);
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_devices_do_not_advertise_or_emulate_gpu_codecs() {
        use crate::Instance;
        use zengpu_hal::AdapterRequest;
        let device = Instance::builder()
            .cpu()
            .build()
            .request_adapter(AdapterRequest::default())
            .unwrap()
            .open_default()
            .unwrap();
        for codec in [
            ImageCodec::Png,
            ImageCodec::Jpeg,
            ImageCodec::WebP,
            ImageCodec::Avif,
            ImageCodec::Bmp,
        ] {
            assert_eq!(device.image_codec_caps(codec), ImageCodecCaps::default());
            let texture = TextureHandle::from_parts(0, 0);
            assert!(matches!(
                device.decode_image(1, ImageDecodeRequest::new(codec, b"image", texture, 64)),
                Err(GpuError::Unsupported(_))
            ));
            assert!(matches!(
                device.encode_image(2, ImageEncodeRequest::new(codec, texture, 64)),
                Err(GpuError::Unsupported(_))
            ));
        }
    }

    #[test]
    fn public_device_preserves_async_backend_overrides() {
        let device = Device {
            inner: Box::new(AsyncOnly),
        };
        let mut buffers = SlotMap::<marker::Buffer, ()>::new();
        let buffer = buffers.insert(());
        assert_eq!(device.buffer_size(buffer).expect("capacity"), 64);
        assert_eq!(
            device
                .submit_write_buffer(7, buffer, 3, &[1, 2])
                .expect("async upload")
                .cycle_id(),
            7
        );
        let read = device
            .submit_read_buffer(8, buffer, 5, 2)
            .expect("async read");
        assert_eq!(read.cycle_id(), 8);
        assert_eq!(read.into_bytes().expect("bytes"), [4, 5]);
        let hal: &dyn GpuDevice = &device;
        assert_eq!(hal.buffer_size(buffer).expect("HAL capacity"), 64);
        assert_eq!(
            hal.submit_write_buffer(9, buffer, 3, &[1, 2])
                .expect("HAL async upload")
                .cycle_id(),
            9
        );
        let read = hal
            .submit_read_buffer(10, buffer, 5, 2)
            .expect("HAL async read");
        assert_eq!(read.cycle_id(), 10);
        assert_eq!(read.into_bytes().expect("HAL bytes"), [4, 5]);
    }
}
