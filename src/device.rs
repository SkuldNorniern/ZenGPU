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
        ops: &[DispatchOp<'_>],
        detail: TimingDetail,
    ) -> Result<TimedBatch<'_>> {
        self.inner.submit_batch_timed(ops, detail)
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
    fn decode_image(&self, request: ImageDecodeRequest<'_>) -> Result<Submission>;
    fn encode_image(&self, request: ImageEncodeRequest) -> Result<ReadSubmission>;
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
        buffer: BufferHandle,
        offset: u64,
        host: HostBuffer,
    ) -> Result<HostTransfer>;
    fn download(
        &self,
        buffer: BufferHandle,
        offset: u64,
        host: HostBuffer,
    ) -> Result<HostTransfer>;
    fn submit_write_buffer(
        &self,
        buffer: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<Submission>;
    fn submit_read_buffer(
        &self,
        buffer: BufferHandle,
        offset: u64,
        len: u64,
    ) -> Result<ReadSubmission>;
    fn read_buffer_into(&self, buffer: BufferHandle, offset: u64, dst: &mut [u8]) -> Result<()>;
    fn copy_buffer(&self, copy: BufferCopyOp) -> Result<()>;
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
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<Submission>;
    fn submit_batch(&self, ops: &[DispatchOp<'_>]) -> Result<Submission>;
    fn submit_compute_ops(&self, ops: &[ComputeOp<'_>]) -> Result<Submission>;
    fn submit_compute_async(
        &self,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)>;
    fn submit_compute_ops_after(
        &self,
        ops: &[ComputeOp<'_>],
        waits: &[QueueTicket],
    ) -> Result<Submission>;
    fn signal_ticket(&self) -> Result<QueueTicket>;
    fn poll_ticket(&self, ticket: QueueTicket) -> Result<SubmissionStatus>;
    fn wait_ticket(&self, ticket: QueueTicket, timeout: Duration) -> Result<()>;
    fn submit_copy_async(
        &self,
        copies: &[BufferCopyOp],
        waits: &[QueueTicket],
    ) -> Result<(Submission, QueueTicket)>;
    fn submit_copy_from_peer(
        &self,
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
        fn decode_image(&self, request: ImageDecodeRequest<'_>) -> Result<Submission> {
            assert_eq!(request.codec, ImageCodec::Png);
            assert_eq!(request.encoded, b"encoded");
            assert_eq!(request.destination.index(), 3);
            assert_eq!(request.max_decoded_bytes, 64);
            Ok(Box::new(CompletedSubmission))
        }
        fn encode_image(&self, request: ImageEncodeRequest) -> Result<ReadSubmission> {
            assert_eq!(request.codec, ImageCodec::Png);
            assert_eq!(request.source.index(), 4);
            assert_eq!(request.max_encoded_bytes, 16);
            Ok(Box::new(CompletedReadback::new(vec![1, 2, 3])))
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
        fn upload(&self, _: BufferHandle, offset: u64, host: HostBuffer) -> Result<HostTransfer> {
            assert_eq!(offset, 3);
            assert_eq!(host.as_bytes(), [1, 2]);
            Ok(HostTransfer::new(Box::new(CompletedSubmission), host))
        }
        fn download(
            &self,
            _: BufferHandle,
            offset: u64,
            mut host: HostBuffer,
        ) -> Result<HostTransfer> {
            assert_eq!(offset, 5);
            host.as_bytes_mut().copy_from_slice(&[4, 5]);
            Ok(HostTransfer::new(Box::new(CompletedSubmission), host))
        }
        fn submit_compute_async(
            &self,
            _: &[ComputeOp<'_>],
            waits: &[QueueTicket],
        ) -> Result<(Submission, QueueTicket)> {
            assert_eq!(waits, [QueueTicket::new(19)]);
            Ok((Box::new(CompletedSubmission), QueueTicket::new(19)))
        }
        fn submit_compute_ops_after(
            &self,
            _: &[ComputeOp<'_>],
            waits: &[QueueTicket],
        ) -> Result<Submission> {
            assert_eq!(waits, [QueueTicket::new(19)]);
            Ok(Box::new(CompletedSubmission))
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
            _: BufferHandle,
            offset: u64,
            data: &[u8],
        ) -> Result<Submission> {
            assert_eq!(offset, 3);
            assert_eq!(data, [1, 2]);
            Ok(Box::new(CompletedSubmission))
        }
        fn submit_read_buffer(
            &self,
            _: BufferHandle,
            offset: u64,
            len: u64,
        ) -> Result<ReadSubmission> {
            assert_eq!((offset, len), (5, 2));
            Ok(Box::new(CompletedReadback::new(vec![4, 5])))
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
        let host = device.upload(buffer, 3, host).unwrap().into_host().unwrap();
        let host = device
            .download(buffer, 5, host)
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
            device.submit_compute_async(&[], &[ticket]).unwrap().1,
            ticket
        );
        device.submit_compute_ops_after(&[], &[ticket]).unwrap();
        let hal: &dyn GpuDevice = &device;
        let mut host = hal.allocate_host_buffer(2).unwrap();
        host.as_bytes_mut().copy_from_slice(&[1, 2]);
        let host = hal.upload(buffer, 3, host).unwrap().into_host().unwrap();
        let host = hal.download(buffer, 5, host).unwrap().into_host().unwrap();
        assert_eq!(host.as_bytes(), [4, 5]);
        assert_eq!(hal.signal_ticket().unwrap(), ticket);
        assert_eq!(hal.poll_ticket(ticket).unwrap(), SubmissionStatus::Pending);
        assert!(matches!(
            hal.wait_ticket(ticket, Duration::ZERO),
            Err(GpuError::Timeout)
        ));
        assert_eq!(hal.submit_compute_async(&[], &[ticket]).unwrap().1, ticket);
        hal.submit_compute_ops_after(&[], &[ticket]).unwrap();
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
        let upload = device.upload(buf, 8, host).unwrap();
        assert_eq!(upload.poll().unwrap(), SubmissionStatus::Complete);
        let mut host = upload.into_host().unwrap();
        host.as_bytes_mut().fill(0);
        let download = device.download(buf, 8, host).unwrap();
        assert_eq!(download.poll().unwrap(), SubmissionStatus::Complete);
        assert_eq!(download.into_host().unwrap().as_bytes(), [1, 2, 3, 4]);
        assert!(device.upload(buf, 13, Box::new(vec![0; 4])).is_err());
        device.destroy_buffer(buf);
    }

    /// The grid counts workgroups, so every element written means the kernel's own size was used.
    #[cfg(all(feature = "vulkan", feature = "zsl-runtime"))]
    #[test]
    fn a_kernel_from_text_runs_with_its_own_workgroup_size() {
        use crate::{Instance, shader::create_zsl_pipeline};
        use zengpu_hal::{AdapterRequest, MemoryUsage};
        const FILL: &str = "@workgroup_size(16)
            kernel fill(out: device mut buffer<u32>, id: global_id) { out[id.x] = id.x + 1 }";
        let instance = Instance::builder().vulkan().build();
        let Some(adapter) = instance.request_adapter(AdapterRequest::default()) else {
            return;
        };
        let device = adapter.open_default().unwrap();
        let out = device
            .create_buffer(BufferDesc {
                size: 128,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        let fill = create_zsl_pipeline(&device, FILL).unwrap();
        let bindings = Bindings {
            buffers: &[out.index()],
            ..Default::default()
        };
        device.dispatch(fill, bindings, [2, 1, 1]).unwrap();
        let want: Vec<u8> = (1..=32u32).flat_map(u32::to_ne_bytes).collect();
        assert_eq!(device.read_buffer(out, 0, 128).unwrap(), want);
        assert!(matches!(
            create_zsl_pipeline(&device, &FILL.replace("id.x + 1", "missing")),
            Err(GpuError::ShaderCompile(_))
        ));
        device.destroy_pipeline(fill);
        device.destroy_buffer(out);
    }

    /// Both the workgroup size and what is written come from the parameters.
    #[cfg(all(feature = "vulkan", feature = "zsl-runtime"))]
    #[test]
    fn a_kernel_runs_with_changed_parameters() {
        use crate::{
            Instance,
            shader::{ZslShader, zsl},
        };
        use zengpu_hal::{AdapterRequest, DType, MemoryUsage};
        const FILL: ZslShader = zsl!(
            const ROWS: u32 = 4
            const CELLS: u32 = ROWS * 2
            const BASE: f32 = 1.0
            type T = f32
            @workgroup_size(CELLS)
            kernel fill(out: device mut buffer<T>, id: global_id) {
                out[id.x] = T(BASE + f32(id.x))
            }
        );
        let instance = Instance::builder().vulkan().build();
        let Some(adapter) = instance.request_adapter(AdapterRequest::default()) else {
            return;
        };
        let device = adapter.open_default().unwrap();
        let run = |pipeline: PipelineHandle| {
            let out = device
                .create_buffer(BufferDesc {
                    size: 64,
                    usage: BufferUsage::STORAGE | BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                    memory: MemoryUsage::Readback,
                })
                .unwrap();
            device.write_buffer(out, 0, &[0; 64]).unwrap();
            let bindings = Bindings {
                buffers: &[out.index()],
                ..Default::default()
            };
            device.dispatch(pipeline, bindings, [1, 1, 1]).unwrap();
            let bytes = device.read_buffer(out, 0, 64).unwrap();
            device.destroy_pipeline(pipeline);
            device.destroy_buffer(out);
            bytes
        };
        let padded = |mut bytes: Vec<u8>| {
            bytes.resize(64, 0);
            bytes
        };
        let floats = (0..8)
            .flat_map(|i| (1.0 + i as f32).to_ne_bytes())
            .collect();
        assert_eq!(run(FILL.compute_pipeline(&device).unwrap()), padded(floats));
        let variant = FILL
            .with("ROWS", 6)
            .with("BASE", -2.0)
            .with("T", DType::I32);
        let ints = (0..12).flat_map(|i: i32| (i - 2).to_ne_bytes()).collect();
        assert_eq!(
            run(variant.compute_pipeline(&device).unwrap()),
            padded(ints)
        );
        for wrong in [FILL.with("COLS", 1), FILL.with("ROWS", 1.0)] {
            assert!(matches!(
                wrong.compute_pipeline(&device),
                Err(GpuError::ShaderCompile(_))
            ));
        }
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
        device.decode_image(decode).unwrap();
        let read = device.encode_image(encode).unwrap();
        assert_eq!(read.into_bytes().unwrap(), [1, 2, 3]);
        let hal: &dyn GpuDevice = &device;
        assert!(hal.image_codec_caps(ImageCodec::Png).encode);
        hal.decode_image(decode).unwrap();
        let read = hal.encode_image(encode).unwrap();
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
                device.decode_image(ImageDecodeRequest::new(codec, b"image", texture, 64)),
                Err(GpuError::Unsupported(_))
            ));
            assert!(matches!(
                device.encode_image(ImageEncodeRequest::new(codec, texture, 64)),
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
        device
            .submit_write_buffer(buffer, 3, &[1, 2])
            .expect("async upload");
        let read = device.submit_read_buffer(buffer, 5, 2).expect("async read");
        assert_eq!(read.into_bytes().expect("bytes"), [4, 5]);
        let hal: &dyn GpuDevice = &device;
        assert_eq!(hal.buffer_size(buffer).expect("HAL capacity"), 64);
        hal.submit_write_buffer(buffer, 3, &[1, 2])
            .expect("HAL async upload");
        let read = hal
            .submit_read_buffer(buffer, 5, 2)
            .expect("HAL async read");
        assert_eq!(read.into_bytes().expect("HAL bytes"), [4, 5]);
    }
}
