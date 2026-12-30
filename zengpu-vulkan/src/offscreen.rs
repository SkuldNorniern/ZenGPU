use std::sync::{Arc, Mutex};

use ash::vk;
use zengpu_hal::{
    Format, GpuDevice, GpuError, Result, SlotMap, TargetHandle, TextureDesc, TextureHandle,
    TextureUsage, marker,
};

use crate::VulkanDevice;
use crate::device::{VulkanDeviceInner, VulkanRenderTarget, VulkanTexture};

/// Fixed-size device-local color image, usable as a render target and a sampled texture. No raw
/// Vulkan types are public.
///
/// Render into `target_handle()` with `sample_after: true`, then bind `texture_handle()`. Drop it
/// before its `VulkanDevice`.
pub struct OffscreenTarget {
    inner: Arc<VulkanDeviceInner>,
    textures: Arc<Mutex<SlotMap<marker::Texture, VulkanTexture>>>,
    render_targets: Arc<Mutex<SlotMap<marker::RenderTarget, VulkanRenderTarget>>>,
    texture: TextureHandle,
    target: TargetHandle,
    format: Format,
    extent: vk::Extent2D,
}

unsafe impl Send for OffscreenTarget {}
unsafe impl Sync for OffscreenTarget {}

impl OffscreenTarget {
    /// Device-local render target. Starts in `UNDEFINED`: the first writing pass transitions
    /// it to `COLOR_ATTACHMENT_OPTIMAL`.
    pub fn new(device: &VulkanDevice, format: Format, width: u32, height: u32) -> Result<Self> {
        let texture = device.create_texture(TextureDesc {
            width,
            height,
            depth: 1,
            format,
            usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
            samples: 1,
            dimension: zengpu_hal::TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        })?;
        let target = device.register_color_target(texture).ok_or_else(|| {
            device.destroy_texture(texture);
            GpuError::Backend("register_color_target: stale texture handle".to_string())
        })?;
        Ok(Self {
            inner: Arc::clone(&device.inner),
            textures: Arc::clone(&device.textures),
            render_targets: Arc::clone(&device.render_targets),
            texture,
            target,
            format,
            extent: vk::Extent2D { width, height },
        })
    }

    pub fn format(&self) -> Format {
        self.format
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.extent.width, self.extent.height)
    }

    pub fn target_handle(&self) -> TargetHandle {
        self.target
    }

    /// Sampling handle: pass to `bind_texture` for a bindless slot.
    pub fn texture_handle(&self) -> TextureHandle {
        self.texture
    }

    /// Recreate at a new size. Handles from before this call (`texture_handle`, `target_handle`)
    /// are stale.
    pub fn resize(&mut self, device: &VulkanDevice, width: u32, height: u32) -> Result<()> {
        *self = Self::new(device, self.format, width, height)?;
        Ok(())
    }

    /// Crate-internal: frame-graph barrier tracking.
    pub(crate) fn image(&self) -> vk::Image {
        self.textures
            .lock()
            .unwrap()
            .get(self.texture)
            .map(|t| t.image)
            .unwrap_or(vk::Image::null())
    }
}

impl Drop for OffscreenTarget {
    fn drop(&mut self) {
        self.render_targets.lock().unwrap().remove(self.target);
        if let Some(tex) = self.textures.lock().unwrap().remove(self.texture) {
            unsafe { tex.destroy(&self.inner.device) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VulkanInstance;
    use zengpu_hal::DeviceRequest;

    #[test]
    fn offscreen_target_resize() {
        let _guard = crate::test_gpu_lock();
        let Ok(inst) = VulkanInstance::new() else {
            return;
        };
        let Some(adapter) = inst.request_vulkan_adapter() else {
            return;
        };
        let Ok(device) = adapter.open_headless(DeviceRequest::default()) else {
            return;
        };

        let mut target = OffscreenTarget::new(&device, Format::Rgba8Unorm, 64, 32).unwrap();
        target.resize(&device, 128, 96).unwrap();
        assert_eq!(target.extent(), (128, 96));
        assert_eq!(target.format(), Format::Rgba8Unorm);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod zsl_parity_tests {
    //! Runs the same ZSL shaders and checks the same expected pixels as the `zengpu-metal`
    //! graphics tests.

    use crate::{OffscreenTarget, VulkanDevice, VulkanInstance};
    use std::{ops::Range, time::Duration};
    use zengpu_hal::{
        Bindings, BufferDesc, BufferUsage, ColorAttachment, ColorTargetState, CullMode, DepthState,
        DeviceRequest, DispatchOp, Format, FrontFace, GpuDevice, GraphicsDevice,
        GraphicsPipelineDesc, LoadOp, MemoryUsage, Op, PipelineHandle, Point, PrimitiveTopology,
        Queue, RasterState, RenderCommands, RenderPassDesc, SamplerDesc, Scalar, TexDim,
        TextureDesc, TextureHandle, TextureRegion, TextureUsage, TextureWrite, Viewport,
        ViewportScissor,
    };
    use zengpu_shader::{ZslShader, zsl_shader};

    fn open() -> Option<VulkanDevice> {
        VulkanInstance::new_with_surface()
            .ok()?
            .request_graphics_adapter()?
            .open_graphics(DeviceRequest::default())
            .ok()
    }

    fn pipeline(dev: &VulkanDevice, vs: &ZslShader, fs: &ZslShader) -> PipelineHandle {
        raster_pipeline(dev, vs, fs, RasterState::default())
    }

    fn raster_pipeline(
        dev: &VulkanDevice,
        vs: &ZslShader,
        fs: &ZslShader,
        raster: RasterState,
    ) -> PipelineHandle {
        let v = dev
            .create_shader(vs.spirv_desc().unwrap())
            .expect("vertex shader");
        let f = dev
            .create_shader(fs.spirv_desc().unwrap())
            .expect("fragment shader");
        dev.create_graphics_pipeline(GraphicsPipelineDesc {
            vertex_shader: v,
            fragment_shader: f,
            vertex_layouts: &[],
            topology: PrimitiveTopology::TriangleList,
            color_targets: &[ColorTargetState {
                format: Format::Rgba8Unorm,
                blend: None,
            }],
            depth_format: None,
            depth: DepthState::default(),
            stencil: None,
            raster,
            samples: 1,
        })
        .expect("pipeline")
    }

    fn draw(
        dev: &VulkanDevice,
        target: &OffscreenTarget,
        p: PipelineHandle,
        bindings: Bindings<'_>,
    ) -> Vec<[u8; 4]> {
        draw_ranges(dev, target, p, bindings, 0..6, 0..1)
    }

    fn draw_ranges(
        dev: &VulkanDevice,
        target: &OffscreenTarget,
        p: PipelineHandle,
        bindings: Bindings<'_>,
        vertices: Range<u32>,
        instances: Range<u32>,
    ) -> Vec<[u8; 4]> {
        let (w, h) = target.extent();
        let mut cmd = dev.create_command_list().expect("list");
        cmd.begin_render_pass(&RenderPassDesc {
            color: &[ColorAttachment {
                target: target.target_handle(),
                load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
                store: true,
                sample_after: false,
            }],
            depth: None,
        });
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(ViewportScissor {
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: w as f32,
                height: h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: None,
        });
        cmd.bind(bindings);
        cmd.draw(vertices, instances);
        cmd.end_render_pass();
        dev.run_list(cmd).expect("submit");
        let len = u64::from(w * h * 4);
        let buf = dev
            .create_buffer(BufferDesc {
                size: len,
                usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Readback,
            })
            .expect("readback buffer");
        dev.copy_offscreen_to_buffer(target, buf).expect("copy");
        let raw = dev.read_buffer(buf, 0, len).expect("read");
        raw.as_chunks::<4>().0.to_vec()
    }

    #[test]
    fn a_batch_writes_what_a_list_drew_from_only_after_the_draws() {
        let _guard = crate::test_gpu_lock();
        const QUAD_VS: ZslShader = zsl_shader!(
            vertex vs(vi: vertex_index) -> f32x4 {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                f32x4(corner * 2.0 - 1.0, 0.0, 1.0)
            }
        );
        const SLOW_FS: ZslShader = zsl_shader!(
            fragment fs(shade: device buffer<f32>) -> f32x4 {
                let low = 1.0
                for i in 0..4000 { low = min(low, shade[i & 63]) }
                f32x4(low, 0.0, 0.0, 1.0)
            }
        );
        const FILL: ZslShader = zsl_shader!(
            push P { value: f32 }
            @workgroup_size(64)
            kernel fill(out: device mut buffer<f32>, p: P, id: global_id) { out[id.x] = p.value }
        );
        let Some(dev) = open() else { return };
        const SIZE: u32 = 256;
        let target = OffscreenTarget::new(&dev, Format::Rgba8Unorm, SIZE, SIZE).expect("target");
        let p = pipeline(&dev, &QUAD_VS, &SLOW_FS);
        let fill = FILL.compute_pipeline(&dev).expect("kernel");
        let shade = dev
            .create_buffer(BufferDesc {
                size: 256,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::GpuOnly,
            })
            .expect("buffer");
        let slots = [shade.index()];
        let set = |value: f32| {
            let scalars = [Scalar::F32(value)];
            let op = Op::Dispatch(DispatchOp {
                pipeline: fill,
                bindings: Bindings {
                    buffers: &slots,
                    scalars: &scalars,
                    ..Default::default()
                },
                grid: [1, 1, 1],
            });
            dev.submit(Queue::Main, &[op], &[]).expect("fill")
        };
        set(1.0);
        let mut cmd = dev.create_command_list().expect("list");
        cmd.begin_render_pass(&RenderPassDesc {
            color: &[ColorAttachment {
                target: target.target_handle(),
                load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
                store: true,
                sample_after: false,
            }],
            depth: None,
        });
        cmd.set_pipeline(p);
        cmd.bind(Bindings {
            buffers: &slots,
            ..Default::default()
        });
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        dev.submit_list(cmd, &[]).expect("submit");
        let done = set(0.0);
        dev.wait(done, Duration::from_secs(10)).expect("wait");
        let len = u64::from(SIZE * SIZE * 4);
        let buf = dev
            .create_buffer(BufferDesc {
                size: len,
                usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Readback,
            })
            .expect("readback buffer");
        dev.copy_offscreen_to_buffer(&target, buf).expect("copy");
        let raw = dev.read_buffer(buf, 0, len).expect("read");
        assert!(raw.as_chunks::<4>().0.iter().all(|p| p[0] == 255));
        dev.destroy_buffer(buf);
        dev.destroy_buffer(shade);
        dev.destroy_pipeline(p);
        dev.destroy_pipeline(fill);
    }

    #[test]
    fn submitted_work_runs_in_order_without_waiting() {
        let _guard = crate::test_gpu_lock();
        const QUAD_VS: ZslShader = zsl_shader!(
            vertex vs(vi: vertex_index) -> f32x4 {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                f32x4(corner * 2.0 - 1.0, 0.0, 1.0)
            }
        );
        const COLOR_FS: ZslShader = zsl_shader!(
            push P { r: f32, g: f32 }
            fragment fs(c: P) -> f32x4 { f32x4(c.r, c.g, 0.0, 1.0) }
        );
        let Some(dev) = open() else { return };
        let target = OffscreenTarget::new(&dev, Format::Rgba8Unorm, 4, 4).expect("target");
        let p = pipeline(&dev, &QUAD_VS, &COLOR_FS);
        let fill = |r: f32, g: f32| {
            let mut cmd = dev.create_command_list().expect("list");
            cmd.begin_render_pass(&RenderPassDesc {
                color: &[ColorAttachment {
                    target: target.target_handle(),
                    load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
                    store: true,
                    sample_after: false,
                }],
                depth: None,
            });
            cmd.set_pipeline(p);
            cmd.set_viewport_scissor(ViewportScissor {
                viewport: Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: 4.0,
                    height: 4.0,
                    min_depth: 0.0,
                    max_depth: 1.0,
                },
                scissor: None,
            });
            cmd.bind(Bindings {
                scalars: &[Scalar::F32(r), Scalar::F32(g)],
                ..Default::default()
            });
            cmd.draw(0..6, 0..1);
            cmd.end_render_pass();
            dev.submit_list(cmd, &[]).expect("submit")
        };
        let points: Vec<Point> = (0..8).map(|_| fill(1.0, 0.0)).collect();
        assert!(points.is_sorted_by_key(|point| point.value()));
        dev.wait(points[3], Duration::from_secs(10)).expect("wait");
        assert!(dev.is_done(points[0]).expect("done"));
        assert!(dev.queues.open_count() <= 4);
        fill(0.0, 1.0);
        // the copy goes on the queue after them, so it sees the last one
        let buf = dev
            .create_buffer(BufferDesc {
                size: 64,
                usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Readback,
            })
            .expect("readback buffer");
        dev.copy_offscreen_to_buffer(&target, buf).expect("copy");
        let raw = dev.read_buffer(buf, 0, 64).expect("read");
        assert!(
            raw.as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 255, 0, 255]),
            "{raw:?}"
        );
        dev.wait_idle().expect("idle");
        assert_eq!(dev.queues.open_count(), 0);
        fill(1.0, 1.0);
        dev.wait_idle().expect("idle");
        fill(1.0, 1.0);
        // the earlier one was done, the next submit took it back
        assert_eq!(dev.queues.open_count(), 1);
        dev.destroy_buffer(buf);
    }

    const RED_FS: ZslShader = zsl_shader!(
        fragment fs() -> f32x4 { f32x4(1.0, 0.0, 0.0, 1.0) }
    );

    #[test]
    fn reversed_draw_ranges_draw_nothing() {
        let _guard = crate::test_gpu_lock();
        const FULL: ZslShader = zsl_shader!(
            vertex vs(vi: vertex_index) -> f32x4 {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                f32x4(corner * 2.0 - 1.0, 0.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let target = OffscreenTarget::new(&dev, Format::Rgba8Unorm, 4, 4).expect("target");
        let p = pipeline(&dev, &FULL, &RED_FS);
        let (lo, hi) = (0, 6);
        for (vertices, instances) in [(hi..lo, 0..1), (lo..hi, hi..lo)] {
            let px = draw_ranges(&dev, &target, p, Bindings::default(), vertices, instances);
            assert!(px.iter().all(|p| *p == [0, 0, 0, 255]), "{px:?}");
        }
    }

    #[test]
    fn clip_space_y_points_up() {
        let _guard = crate::test_gpu_lock();
        const TOP_HALF: ZslShader = zsl_shader!(
            vertex vs(vi: vertex_index) -> f32x4 {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                f32x4(corner.x * 2.0 - 1.0, corner.y, 0.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let target = OffscreenTarget::new(&dev, Format::Rgba8Unorm, 4, 4).expect("target");
        let p = pipeline(&dev, &TOP_HALF, &RED_FS);
        let px = draw(&dev, &target, p, Bindings::default());
        for (i, p) in px.iter().enumerate() {
            let want = if i / 4 < 2 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 0, 255]
            };
            assert_eq!(*p, want, "pixel {i} (row {})", i / 4);
        }
    }

    #[test]
    fn front_faces_are_told_by_their_turn_on_screen() {
        let _guard = crate::test_gpu_lock();
        // bottom left, bottom right, top left
        const COUNTER_CLOCKWISE: ZslShader = zsl_shader!(
            vertex vs(vi: vertex_index) -> f32x4 {
                f32x4(f32(vi & 1) * 4.0 - 1.0, f32(vi >> 1) * 4.0 - 1.0, 0.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let target = OffscreenTarget::new(&dev, Format::Rgba8Unorm, 4, 4).expect("target");
        for (front_face, want) in [
            (FrontFace::Ccw, [255, 0, 0, 255]),
            (FrontFace::Cw, [0, 0, 0, 255]),
        ] {
            let raster = RasterState {
                cull: CullMode::Back,
                front_face,
                ..Default::default()
            };
            let p = raster_pipeline(&dev, &COUNTER_CLOCKWISE, &RED_FS, raster);
            let px = draw_ranges(&dev, &target, p, Bindings::default(), 0..3, 0..1);
            assert!(px.iter().all(|p| *p == want), "{front_face:?}: {px:?}");
        }
    }

    #[test]
    fn scalars_come_before_buffer_indices_in_the_push_block() {
        let _guard = crate::test_gpu_lock();
        const FROM_BUFFER_VS: ZslShader = zsl_shader!(
            push P { other: u32 }
            vertex vs(vi: vertex_index, b: device buffer<f32>, c: P) -> (f32x4, f32x3) {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                (f32x4(corner * 2.0 - 1.0, 0.0, 1.0), f32x3(b[0], f32(c.other), b[1]))
            }
        );
        const COLOR_FS: ZslShader = zsl_shader!(
            fragment fs(@location(0) color: f32x3) -> f32x4 { color.extend(1.0) }
        );
        let Some(dev) = open() else { return };
        let filled = |values: [f32; 2]| {
            let buffer = dev
                .create_buffer(BufferDesc {
                    size: 8,
                    usage: BufferUsage::STORAGE,
                    memory: MemoryUsage::Upload,
                })
                .expect("buffer");
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            dev.write_buffer(buffer, 0, &bytes).expect("write");
            buffer
        };
        let (wrong, right) = (filled([0.0, 0.0]), filled([1.0, 1.0]));
        let target = OffscreenTarget::new(&dev, Format::Rgba8Unorm, 4, 4).expect("target");
        let p = pipeline(&dev, &FROM_BUFFER_VS, &COLOR_FS);
        // the scalar is the other buffer's slot, so mixing the two up reads it, valid but wrong
        let px = draw(
            &dev,
            &target,
            p,
            Bindings {
                buffers: &[right.index()],
                scalars: &[Scalar::U32(wrong.index())],
                ..Default::default()
            },
        );
        let green = (wrong.index() as f32).min(1.0);
        let want = [255, (green * 255.0) as u8, 255, 255];
        assert!(px.iter().all(|p| *p == want), "{px:?} {want:?}");
    }

    #[test]
    fn stages_read_their_own_buffers_and_shared_scalars() {
        let _guard = crate::test_gpu_lock();
        // buffer slot 0 is `a` in the vertex stage and `b` in the fragment stage, slot 1 is `k`
        const BUFFERS_VS: ZslShader = zsl_shader!(
            push P { scale: f32, tint: f32 }
            vertex vs(vi: vertex_index, a: device buffer<f32>, p: P) -> (f32x4, f32x3) {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                (f32x4(corner * 2.0 - 1.0, 0.0, 1.0), f32x3(a[0] * p.scale, 0.0, 0.0))
            }
        );
        const BUFFERS_FS: ZslShader = zsl_shader!(
            push P { scale: f32, tint: f32 }
            fragment fs(@location(0) v: f32x3, b: device buffer<u32>, k: device buffer<f32>, p: P) -> f32x4 {
                f32x4(v.x, f32(b[1]) * 0.1, k[0] * p.tint, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let upload = |bytes: Vec<u8>| {
            let buffer = dev
                .create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    usage: BufferUsage::STORAGE,
                    memory: MemoryUsage::Upload,
                })
                .expect("buffer");
            dev.write_buffer(buffer, 0, &bytes).expect("write");
            buffer
        };
        // a[0] = 1.0 as f32, b[1] = 5 as u32, k[0] = 0.5
        let x = upload([1.0f32.to_le_bytes(), 5u32.to_le_bytes()].concat());
        let y = upload(0.5f32.to_le_bytes().to_vec());
        let target = OffscreenTarget::new(&dev, Format::Rgba8Unorm, 4, 4).expect("target");
        let p = pipeline(&dev, &BUFFERS_VS, &BUFFERS_FS);
        // scale 0.5 gives red 0.5, tint 0.75 gives blue 0.5 * 0.75
        let px = draw(
            &dev,
            &target,
            p,
            Bindings {
                buffers: &[x.index(), y.index()],
                scalars: &[Scalar::F32(0.5), Scalar::F32(0.75)],
                ..Default::default()
            },
        );
        let want: [u8; 4] = [128, 128, 96, 255];
        for px in &px {
            let close = px
                .iter()
                .zip(want)
                .all(|(a, b)| (i32::from(*a) - i32::from(b)).abs() <= 2);
            assert!(close, "{px:?} {want:?}");
        }
    }

    #[test]
    fn texture_indices_follow_scalars_in_the_push_block() {
        let _guard = crate::test_gpu_lock();
        const QUAD_VS: ZslShader = zsl_shader!(
            vertex vs(vi: vertex_index) -> (f32x4, f32x2) {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                (f32x4(corner * f32x2(2.0, -2.0) + f32x2(-1.0, 1.0), 0.0, 1.0), corner)
            }
        );
        const TINTED_FS: ZslShader = zsl_shader!(
            push P { tint: f32x2, slot: u32 }
            fragment fs(@location(0) uv: f32x2, tex: textures, p: P) -> f32x4 {
                tex[p.slot].sample(uv) * f32x4(p.tint.x, p.tint.y, 1.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let src: TextureHandle = dev
            .create_texture(TextureDesc {
                width: 1,
                height: 1,
                depth: 1,
                format: Format::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .expect("texture");
        dev.upload_texture_data(src, &[255, 255, 255, 255])
            .expect("upload");
        let sampler = dev.create_sampler(SamplerDesc::default()).expect("sampler");
        let slot = dev.bind_texture(src, sampler).expect("slot");
        let target = OffscreenTarget::new(&dev, Format::Rgba8Unorm, 2, 2).expect("target");
        let p = pipeline(&dev, &QUAD_VS, &TINTED_FS);
        let scalars = [Scalar::F32(1.0), Scalar::F32(0.0)];
        let px = draw(
            &dev,
            &target,
            p,
            Bindings {
                buffers: &[],
                textures: &[slot],
                images: &[],
                scalars: &scalars,
            },
        );
        assert!(px.iter().all(|p| *p == [255, 0, 255, 255]), "{px:?}");
    }

    const LAYER_SIZE: u32 = 4;

    fn copyable() -> TextureUsage {
        TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST | TextureUsage::TRANSFER_SRC
    }

    fn layer_texture(dev: &VulkanDevice, layers: u32, usage: TextureUsage) -> TextureHandle {
        dev.create_texture(TextureDesc {
            width: LAYER_SIZE,
            height: LAYER_SIZE,
            depth: 1,
            format: Format::Rgba8Unorm,
            usage,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: layers,
        })
        .expect("array texture")
    }

    fn layer_color(layer: u32) -> [u8; 4] {
        let l = layer as u8;
        [l * 15 + 10, 250 - l * 10, l * 7, 255]
    }

    /// Queues one flat-colour write per layer and sends them.
    fn write_layers(dev: &VulkanDevice, texture: TextureHandle, layers: Range<u32>) {
        let texels: Vec<Vec<u8>> = layers
            .clone()
            .map(|l| layer_color(l).repeat((LAYER_SIZE * LAYER_SIZE) as usize))
            .collect();
        for (layer, data) in layers.zip(&texels) {
            dev.queue_texture_writes(&[TextureWrite {
                texture,
                region: TextureRegion {
                    layer,
                    ..TextureRegion::rect(0, 0, LAYER_SIZE, LAYER_SIZE)
                },
                data,
                bytes_per_row: LAYER_SIZE * 4,
            }])
            .expect("queue");
        }
        let sent = dev.flush_texture_writes().expect("flush");
        dev.wait(sent, Duration::from_secs(5)).expect("sent");
    }

    fn read_layer(dev: &VulkanDevice, texture: TextureHandle, layer: u32) -> Vec<u8> {
        let len = u64::from(LAYER_SIZE * LAYER_SIZE * 4);
        let buf = dev
            .create_buffer(BufferDesc {
                size: len,
                usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Readback,
            })
            .expect("readback buffer");
        dev.wait(
            dev.copy_texture_region_to_buffer(
                texture,
                TextureRegion {
                    layer,
                    ..TextureRegion::rect(0, 0, LAYER_SIZE, LAYER_SIZE)
                },
                buf,
                0,
                LAYER_SIZE * 4,
            )
            .expect("copy"),
            Duration::from_secs(5),
        )
        .expect("done");
        let bytes = dev.read_buffer(buf, 0, len).expect("read");
        dev.destroy_buffer(buf);
        bytes
    }

    #[test]
    fn every_layer_keeps_its_own_texels_and_a_bigger_array_takes_them_over() {
        let _guard = crate::test_gpu_lock();
        let Some(dev) = open() else { return };
        let max = dev.limits().max_texture_array_layers;
        // 256 is the Vulkan minimum for maxImageArrayLayers; 0 means no array table.
        assert!(max == 0 || max >= 256, "{max}");
        let small = layer_texture(&dev, 8, copyable());
        write_layers(&dev, small, 0..8);
        for layer in 0..8 {
            let want = layer_color(layer).repeat((LAYER_SIZE * LAYER_SIZE) as usize);
            assert_eq!(read_layer(&dev, small, layer), want, "layer {layer}");
        }
        let big = layer_texture(&dev, 16, copyable());
        dev.wait(
            dev.copy_texture_layers(small, big, 8).expect("copy"),
            Duration::from_secs(5),
        )
        .expect("copied");
        write_layers(&dev, big, 8..16);
        for layer in 0..16 {
            let want = layer_color(layer).repeat((LAYER_SIZE * LAYER_SIZE) as usize);
            assert_eq!(read_layer(&dev, big, layer), want, "grown layer {layer}");
        }
        for (src, dst, layers) in [(small, small, 1), (small, big, 9), (small, big, 0)] {
            assert!(dev.copy_texture_layers(src, dst, layers).is_err());
        }
        dev.destroy_texture(small);
        dev.destroy_texture(big);
    }

    #[test]
    fn the_array_table_samples_the_layer_the_shader_names() {
        let _guard = crate::test_gpu_lock();
        const QUAD_VS: ZslShader = zsl_shader!(
            vertex vs(vi: vertex_index) -> (f32x4, f32x2) {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                (f32x4(corner * f32x2(2.0, -2.0) + f32x2(-1.0, 1.0), 0.0, 1.0), corner)
            }
        );
        const LAYER_FS: ZslShader = zsl_shader!(
            push P { slot: u32, layer: u32 }
            fragment fs(@location(0) uv: f32x2, arr: texture_arrays, p: P) -> f32x4 {
                arr[p.slot].sample(uv, p.layer)
            }
        );
        let Some(dev) = open() else { return };
        if dev.limits().max_texture_array_layers == 0 {
            return;
        }
        let array = layer_texture(&dev, 6, copyable());
        write_layers(&dev, array, 0..6);
        let sampler = dev.create_sampler(SamplerDesc::default()).expect("sampler");
        let slot = dev.bind_texture_array(array, sampler).expect("slot");
        let target = OffscreenTarget::new(&dev, Format::Rgba8Unorm, 2, 2).expect("target");
        let p = pipeline(&dev, &QUAD_VS, &LAYER_FS);
        // out of order, so a layer read from the wrong place shows
        for layer in [3, 0, 5, 1] {
            let scalars = [Scalar::U32(slot), Scalar::U32(layer)];
            let px = draw(
                &dev,
                &target,
                p,
                Bindings {
                    scalars: &scalars,
                    ..Default::default()
                },
            );
            assert!(
                px.iter().all(|p| *p == layer_color(layer)),
                "{layer}: {px:?}"
            );
        }
    }

    #[test]
    fn array_slots_belong_to_arrays_and_free_with_them() {
        let _guard = crate::test_gpu_lock();
        let Some(dev) = open() else { return };
        if dev.limits().max_texture_array_layers == 0 {
            return;
        }
        let sampler = dev.create_sampler(SamplerDesc::default()).expect("sampler");
        let other = dev.create_sampler(SamplerDesc::default()).expect("sampler");
        let a = layer_texture(&dev, 4, copyable());
        let b = layer_texture(&dev, 4, copyable());
        let flat = layer_texture(&dev, 1, copyable());
        let unsampled = layer_texture(&dev, 4, TextureUsage::RENDER_TARGET);
        let slot_a = dev.bind_texture_array(a, sampler).expect("slot a");
        let slot_b = dev.bind_texture_array(b, sampler).expect("slot b");
        assert_ne!(slot_a, slot_b);
        assert_eq!(dev.bind_texture_array(a, sampler), Some(slot_a), "cached");
        assert_eq!(
            dev.bind_texture_array(a, other),
            Some(slot_a),
            "new sampler"
        );
        assert!(dev.bind_texture_array(flat, sampler).is_none(), "one layer");
        assert!(
            dev.bind_texture_array(unsampled, sampler).is_none(),
            "no SAMPLED"
        );
        assert!(
            dev.bind_texture(a, sampler).is_none(),
            "arrays are not sampler2D"
        );
        assert!(dev.bind_texture(flat, sampler).is_some());
        dev.destroy_texture(a);
        dev.wait_idle().expect("idle");
        let c = layer_texture(&dev, 4, copyable());
        assert_eq!(
            dev.bind_texture_array(c, sampler),
            Some(slot_a),
            "slot reused"
        );
    }
}
