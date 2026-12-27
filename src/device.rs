use core::any::Any;
use core::ptr::NonNull;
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
    /// `submit_batch` with GPU times; see [`TimedBatch`]. Fails as `submit_batch` does.
    pub fn submit_batch_timed(
        &self,
        cycle_id: u64,
        ops: &[DispatchOp<'_>],
        detail: TimingDetail,
    ) -> Result<TimedBatch<'_>> {
        self.inner.submit_batch_timed(cycle_id, ops, detail)
    }

    /// See [`GpuDevice::adopt_host`].
    ///
    /// # Safety
    ///
    /// As for [`GpuDevice::adopt_host`].
    pub unsafe fn adopt_host(
        &self,
        ptr: NonNull<u8>,
        len: usize,
        usage: BufferUsage,
    ) -> Result<BufferHandle> {
        // SAFETY: the caller upholds the same contract.
        unsafe { self.inner.adopt_host(ptr, len, usage) }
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

/// Writes every method twice: inherent, so no trait import is needed, and for [`GpuDevice`], so
/// `&Device` coerces to `&dyn GpuDevice`. The lint catches a trait method missing from the list,
/// which would answer with the trait's default and not the backend.
macro_rules! forward {
    ($(fn $name:ident(&self $(, $arg:ident: $ty:ty)* $(,)?) $(-> $ret:ty)?;)*) => {
        impl Device {
            $(
                #[doc = concat!("See [`GpuDevice::", stringify!($name), "`].")]
                pub fn $name(&self $(, $arg: $ty)*) $(-> $ret)? {
                    self.inner.$name($($arg),*)
                }
            )*
        }

        #[deny(clippy::missing_trait_methods)]
        impl GpuDevice for Device {
            fn as_any(&self) -> &dyn Any {
                self.inner.as_any()
            }

            unsafe fn adopt_host(
                &self,
                ptr: NonNull<u8>,
                len: usize,
                usage: BufferUsage,
            ) -> Result<BufferHandle> {
                // SAFETY: the caller upholds the same contract.
                unsafe { self.inner.adopt_host(ptr, len, usage) }
            }

            $(
                fn $name(&self $(, $arg: $ty)*) $(-> $ret)? {
                    self.inner.$name($($arg),*)
                }
            )*
        }
    };
}

forward! {
    fn capabilities(&self) -> HalCapabilities;
    fn backend(&self) -> BackendPreference;
    fn limits(&self) -> DeviceLimits;
    fn compute_caps(&self) -> ComputeCaps;
    fn format_caps(&self, format: Format) -> FormatCaps;
    fn memory_budget(&self) -> Option<MemoryBudget>;
    fn image_codec_caps(&self, codec: ImageCodec) -> ImageCodecCaps;
    fn decode_image(&self, cycle_id: u64, request: ImageDecodeRequest<'_>) -> Result<Submission>;
    fn encode_image(&self, cycle_id: u64, request: ImageEncodeRequest) -> Result<ReadSubmission>;
    fn video_decode_caps(&self, codec: VideoCodec) -> Option<VideoDecodeCaps>;
    fn create_video_decoder(
        &self,
        codec: VideoCodec,
        units: &[&[u8]],
    ) -> Result<VideoDecoderHandle>;
    fn video_info(&self, decoder: VideoDecoderHandle) -> Result<VideoInfo>;
    fn decode_video(
        &self,
        decoder: VideoDecoderHandle,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission>;
    fn reset_video_decoder(&self, decoder: VideoDecoderHandle) -> Result<()>;
    fn destroy_video_decoder(&self, decoder: VideoDecoderHandle);
    fn trim_memory(&self) -> u64;
    fn create_buffer(&self, desc: BufferDesc) -> Result<BufferHandle>;
    fn buffer_size(&self, buffer: BufferHandle) -> Result<u64>;
    fn buffer_usage(&self, buffer: BufferHandle) -> Result<BufferUsage>;
    fn texture_usage(&self, texture: TextureHandle) -> Result<TextureUsage>;
    fn buffer_busy(&self, buffer: BufferHandle) -> bool;
    fn host_address(&self, buffer: BufferHandle) -> Option<(NonNull<u8>, usize)>;
    fn write_buffer(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()>;
    fn read_buffer(&self, buffer: BufferHandle, offset: u64, len: u64) -> Result<Vec<u8>>;
    fn allocate_host_buffer(&self, size: usize) -> Result<HostBuffer>;
    fn upload(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        host: HostBuffer,
    ) -> Result<HostTransfer>;
    fn download(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        host: HostBuffer,
    ) -> Result<HostTransfer>;
    fn submit_write_buffer(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<Submission>;
    fn submit_read_buffer(
        &self,
        cycle_id: u64,
        buffer: BufferHandle,
        offset: u64,
        len: u64,
    ) -> Result<ReadSubmission>;
    fn read_buffer_into(&self, buffer: BufferHandle, offset: u64, dst: &mut [u8]) -> Result<()>;
    fn copy_buffer(
        &self,
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        len: u64,
    ) -> Result<()>;
    fn copy_texture_to_buffer(&self, texture: TextureHandle, buffer: BufferHandle) -> Result<()>;
    fn device_ordinal(&self) -> Option<u32>;
    fn can_peer(&self, peer_ordinal: u32) -> bool;
    fn copy_from_peer(
        &self,
        dst: BufferHandle,
        src_device: &dyn GpuDevice,
        src: BufferHandle,
        bytes: u64,
    ) -> Result<()>;
    fn signal_fence(&self) -> Result<Fence>;
    fn wait_fence(&self, fence: &dyn GpuFence) -> Result<()>;
    fn destroy_buffer(&self, buffer: BufferHandle);
    fn create_texture(&self, desc: TextureDesc) -> Result<TextureHandle>;
    fn create_textures(&self, descs: &[TextureDesc]) -> Result<Vec<TextureHandle>>;
    fn upload_texture_data(&self, texture: TextureHandle, data: &[u8]) -> Result<()>;
    fn upload_texture_data_region(
        &self,
        texture: TextureHandle,
        mip_level: u32,
        layer: u32,
        data: &[u8],
    ) -> Result<()>;
    fn write_textures(&self, writes: &[TextureWrite<'_>]) -> Result<Submission>;
    fn queue_texture_writes(&self, writes: &[TextureWrite<'_>]) -> Result<()>;
    fn flush_texture_writes(&self) -> Result<Option<Submission>>;
    fn upload_stats(&self) -> UploadStats;
    fn read_textures(&self, reads: &[TextureRead]) -> Result<TextureReadback>;
    fn readback_stats(&self) -> ReadbackStats;
    fn copy_buffer_to_texture(
        &self,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
        texture: TextureHandle,
        region: TextureRegion,
    ) -> Result<Submission>;
    fn copy_texture_region_to_buffer(
        &self,
        texture: TextureHandle,
        region: TextureRegion,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
    ) -> Result<Submission>;
    fn copy_texture_layers(
        &self,
        src: TextureHandle,
        dst: TextureHandle,
        layers: u32,
    ) -> Result<Submission>;
    fn generate_mipmaps(&self, texture: TextureHandle) -> Result<()>;
    fn storage_level(&self, texture: TextureHandle, level: u32) -> Result<u32>;
    fn release_storage_levels(&self, texture: TextureHandle) -> Result<()>;
    fn storage_layer_level(&self, texture: TextureHandle, layer: u32, level: u32) -> Result<u32>;
    fn release_storage_layer(&self, texture: TextureHandle, layer: u32) -> Result<()>;
    fn destroy_texture(&self, texture: TextureHandle);
    fn create_sampler(&self, desc: SamplerDesc) -> Result<SamplerHandle>;
    fn destroy_sampler(&self, sampler: SamplerHandle);
    fn supports_anisotropic_filtering(&self) -> bool;
    fn is_lost(&self) -> bool;
    fn loss_report(&self) -> Option<String>;
    fn create_shader(&self, desc: ShaderDesc<'_>) -> Result<ShaderHandle>;
    fn destroy_shader(&self, shader: ShaderHandle);
    fn create_compute_pipeline(&self, desc: ComputePipelineDesc<'_>) -> Result<PipelineHandle>;
    fn create_compute_pipeline_with(
        &self,
        desc: ComputePipelineDesc<'_>,
        hints: ComputePipelineHints,
    ) -> Result<PipelineHandle>;
    fn destroy_pipeline(&self, pipeline: PipelineHandle);
    fn pipeline_stats(&self, pipeline: PipelineHandle) -> Option<PipelineStats>;
    fn dispatch(
        &self,
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<()>;
    fn dispatch_batch(&self, ops: &[DispatchOp<'_>]) -> Result<()>;
    fn submit(
        &self,
        cycle_id: u64,
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<Submission>;
    fn submit_batch(&self, cycle_id: u64, ops: &[DispatchOp<'_>]) -> Result<Submission>;
    fn submit_compute_ops(&self, cycle_id: u64, ops: &[ComputeOp<'_>]) -> Result<Submission>;
    fn submit_compute_async(
        &self,
        cycle_id: u64,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)>;
    fn submit_compute_ops_after(
        &self,
        cycle_id: u64,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<Submission>;
    fn signal_ticket(&self) -> Result<QueueTicket>;
    fn poll_ticket(&self, ticket: QueueTicket) -> Result<SubmissionStatus>;
    fn wait_ticket(&self, ticket: QueueTicket, timeout: Duration) -> Result<()>;
    fn submit_copy_async(
        &self,
        cycle_id: u64,
        copies: &[BufferCopyOp],
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)>;
    fn submit_copy_from_peer(
        &self,
        cycle_id: u64,
        copy: PeerCopyOp,
        src_device: &dyn GpuDevice,
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)>;
    fn create_timestamp_pool(&self, count: u32) -> Result<QueryPoolHandle>;
    fn destroy_timestamp_pool(&self, pool: QueryPoolHandle);
    fn create_batch_timestamps(&self, count: u32) -> Result<QueryPoolHandle>;
    fn timestamp_valid_bits(&self) -> u32;
    fn read_timestamp_pool(&self, pool: QueryPoolHandle) -> Result<Option<Vec<u64>>>;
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
            let mut stats = PipelineStats::default();
            stats.vgprs = 24;
            stats.max_threads = 256;
            (pipeline.index() == 7).then_some(stats)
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
