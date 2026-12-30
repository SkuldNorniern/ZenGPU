use std::{
    any::Any,
    collections::HashMap,
    ffi::{CStr, CString, c_char, c_void},
    fs,
    io::ErrorKind,
    mem,
    ops::Range,
    path::PathBuf,
    ptr::{copy_nonoverlapping, null, null_mut},
    slice::from_raw_parts_mut,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use ash::{Device, amd, ext, khr, nv, vk};
use zengpu_hal::{
    Bindings, BufferAccess, BufferDesc, BufferHandle, BufferUsage, CompareFn, ComputePipelineDesc,
    DeviceLimits, DeviceRequest, DispatchOp, Features, FilterMode, Format, GpuDevice, GpuError,
    GraphicsDevice, GraphicsPipelineDesc, HalCapabilities, Handle, MemoryBudget, MemoryUsage, Op,
    Pending, PipelineHandle, Point, PolygonMode, QueryPoolHandle, Queue, Result, SamplerDesc,
    SamplerHandle, Scalar, ShaderDesc, ShaderHandle, ShaderSource, SlotMap, SurfaceConfig, TexDim,
    TextureDesc, TextureHandle, TextureUsage, Timeline, UsageError, WindowHandles, marker,
};

mod buffer_transfer;
mod compute;
mod cooperative;
mod dispatch;
pub(crate) use dispatch::push_constants;
mod bindless;
pub(crate) mod format;
mod graphics;
mod hal_impl;
mod lifetime;
mod loss;
mod memory;
mod open;
mod readback;
mod resources;
mod shared;
mod stand_in;
mod submission;
mod transfer;
// with no codec on, the decode path is never reached
#[cfg_attr(
    not(any(feature = "h264", feature = "vp9", feature = "av1")),
    allow(dead_code, unused_imports)
)]
mod video;

use bindless::*;
pub(crate) use bindless::{LevelSlots, kernel_textures};
use lifetime::*;
pub(crate) use lifetime::{ListRef, VulkanLifetimeState};
#[cfg(test)]
use open::SHARED_QUEUES_ONLY;
pub(crate) use open::{physical_device_limits, queue_family};
use shared::{Crossing, SharedSemaphore, Sharing};
use stand_in::{StandIn, Tables};
use submission::*;
pub(crate) use submission::{Handoff, Lane, Queues};

use format::*;

use crate::barrier::{self, At, Part};
use crate::command_list::{COLOR_SUBRESOURCE, CmdListPool, VulkanCommandList};
use crate::instance::{VulkanShared, lifecycle};
use crate::order::{Drawn, Key, Order, Scope, Surface, Use};
use crate::surface::VulkanSurface;
use crate::swapchain::{DeviceContext, map_vk_err};

/// The one depth format pipelines are made for.
pub(crate) const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

/// Keep compute's push-constant ABI at the 128-byte Vulkan minimum, so conforming devices are
/// not rejected.
const COMPUTE_PUSH_CONSTANT_BYTES: usize = 128;

/// Compute or graphics pipeline. Both share one `PipelineHandle` slotmap.
pub(crate) enum VulkanPipeline {
    Compute {
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        buffers: Access,
    },
    Graphics {
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        /// Size of the layout's push-constant range; binds never push past it.
        push_bytes: u32,
        /// A stage may write a buffer or an image.
        writes: bool,
    },
}

/// What a shader does with each buffer bound to it. `None` when it did not say.
pub(crate) type Access = Option<Arc<[BufferAccess]>>;

/// The buffer uses of a kernel bound to `slots`.
pub(crate) fn kernel_buffers(access: &Access, slots: &[u32], uses: &mut Vec<Use>) {
    let known = access.as_deref().unwrap_or_default();
    uses.extend(slots.iter().enumerate().map(|(i, &slot)| Use {
        key: Key::Buffer(slot),
        scope: Scope::Compute,
        write: known.get(i) != Some(&BufferAccess::Read),
    }));
}

pub(crate) struct VulkanShader {
    pub module: vk::ShaderModule,
    /// Uses cooperative matrices.
    pub coop: bool,
    /// Size of its push block.
    pub push_bytes: u32,
    pub buffers: Access,
}

impl VulkanPipeline {
    pub(crate) fn handles(&self) -> (vk::Pipeline, vk::PipelineLayout) {
        match *self {
            VulkanPipeline::Compute {
                layout, pipeline, ..
            }
            | VulkanPipeline::Graphics {
                layout, pipeline, ..
            } => (pipeline, layout),
        }
    }
}

/// The swapchain image behind a frame.
pub(crate) struct FrameImage {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub extent: vk::Extent2D,
    /// `UNDEFINED` until it was shown once, then where the screen reads it.
    pub layout: vk::ImageLayout,
}

impl FrameImage {
    pub(crate) fn drawn(&self) -> Drawn {
        Drawn {
            part: Part {
                image: self.image,
                range: COLOR_SUBRESOURCE,
                rest: vk::ImageLayout::PRESENT_SRC_KHR,
            },
            surface: Surface::Frame,
            read: false,
        }
    }
}

pub(crate) struct VulkanQueryPool {
    pub pool: vk::QueryPool,
    pub count: u32,
}

/// Shared device state. `Arc`, so swapchains hold a ref.
pub(crate) struct VulkanDeviceInner {
    pub shared: Arc<VulkanShared>,
    pub device: Device,
    pub physical: vk::PhysicalDevice,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub budget_enabled: bool,
    pub swapchain_enabled: bool,
    pub queue_family: u32,
    pub queue: vk::Queue,
    /// Queue needs external sync: every submit or present on `queue` holds this mutex.
    pub queue_lock: Mutex<()>,
    /// Reaches the value of each point on `queue`.
    pub timeline: vk::Semaphore,
    /// Async compute queue, if the GPU has a family for one.
    pub async_lane: Option<AsyncLane>,
    /// Video decode queue, when the device was asked for it.
    pub video_lane: Option<video::VideoLane>,
    /// Families that use shared resources. Two or more means CONCURRENT sharing.
    pub shared_families: Vec<u32>,
    /// Set once the device is seen lost; it never comes back.
    pub lost: AtomicBool,
    /// Unsignalled fence, whose status is the one thing that reports device loss.
    pub probe: vk::Fence,
    pub features: Features,
    pub limits: DeviceLimits,
    pub graphics: bool,
    pub dual_src_blend: bool,
    pub fill_mode_non_solid: bool,
    pub sampler_anisotropy: bool,
    /// `multiDrawIndirect` and `drawIndirectFirstInstance` on: one indirect call runs many draws.
    pub multi_draw_indirect: bool,
    pub max_sampler_anisotropy: f32,
    /// `textureCompressionBC` on: the BC block formats may be created.
    pub texture_compression_bc: bool,
    /// `textureCompressionASTC_LDR` on: the ASTC block formats may be created.
    pub texture_compression_astc: bool,
    /// `Depth24PlusStencil8` here: `D24_UNORM_S8_UINT` if present, else `D32_SFLOAT_S8_UINT`. AMD
    /// exposes no D24S8. "24 plus" allows the wider depth.
    pub depth24_stencil8: vk::Format,
    /// `(min, max)` subgroup sizes a compute pipeline may require (`VK_EXT_subgroup_size_control`).
    pub compute_subgroup_sizes: Option<(u32, u32)>,
    pub compute_full_subgroups: bool,
    pub coop_matrix: bool,
    /// bfloat16 cooperative matrices are enabled.
    pub coop_bf16: bool,
    /// `VK_KHR_pipeline_executable_properties` enabled: stats-capture pipelines report
    /// resource use.
    pub pipeline_executable_info: bool,
    /// `VK_KHR_dynamic_rendering` loader: `cmd_begin_rendering`/`cmd_end_rendering`, no
    /// `vk::RenderPass` or `vk::Framebuffer`.
    pub dynamic_rendering: khr::dynamic_rendering::Device,
    /// `VK_KHR_synchronization2` commands, if the driver has it.
    pub sync2: Option<khr::synchronization2::Device>,
    /// `VK_EXT_debug_utils` commands, if the instance enabled it.
    pub debug_utils: Option<ext::debug_utils::Device>,
    pub(crate) marks: loss::Marks,
    /// `VK_KHR_draw_indirect_count` commands, when the driver has it and graphics is on.
    pub draw_indirect_count: Option<khr::draw_indirect_count::Device>,
    pub image_rules: barrier::ImageRules,
    /// When the device was asked for [`Features::SHARED_IMAGES`].
    pub sharing: Option<Sharing>,
}

unsafe impl Send for VulkanDeviceInner {}
unsafe impl Sync for VulkanDeviceInner {}

impl VulkanDeviceInner {
    /// Queue of `lane`, the lock it submits under, and its timeline.
    pub(crate) fn lane(&self, lane: Lane) -> (vk::Queue, &Mutex<()>, vk::Semaphore) {
        match (lane, &self.async_lane) {
            (Lane::Async, Some(own)) => (own.queue, &own.lock, own.timeline),
            _ => (self.queue, &self.queue_lock, self.timeline),
        }
    }

    /// Sharing mode for buffers and images. CONCURRENT once more than one family uses them.
    pub(crate) fn sharing(&self) -> (vk::SharingMode, &[u32]) {
        if self.shared_families.len() > 1 {
            (vk::SharingMode::CONCURRENT, &self.shared_families)
        } else {
            (vk::SharingMode::EXCLUSIVE, &[])
        }
    }
}

impl VulkanDeviceInner {
    pub(crate) fn vk_format(&self, format: zengpu_hal::Format) -> vk::Format {
        match format {
            zengpu_hal::Format::Depth24PlusStencil8 => self.depth24_stencil8,
            other => hal_format_to_vk(other),
        }
    }

    /// Device-local heap sizes with the driver's budget and usage. `None` without
    /// `VK_EXT_memory_budget`.
    pub(crate) fn memory_budget(&self) -> Option<MemoryBudget> {
        if !self.budget_enabled {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let (count, heaps) = {
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            unsafe {
                self.shared
                    .instance
                    .get_physical_device_memory_properties2(self.physical, &mut props);
            }
            (
                props.memory_properties.memory_heap_count as usize,
                props.memory_properties.memory_heaps,
            )
        };
        let mut out = MemoryBudget::default();
        for (i, heap) in heaps.iter().enumerate().take(count) {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                out.device_local = out.device_local.saturating_add(heap.size);
                out.budget = out.budget.saturating_add(budget.heap_budget[i]);
                out.usage = out.usage.saturating_add(budget.heap_usage[i]);
            }
        }
        Some(out)
    }

    pub(crate) fn is_lost(&self) -> bool {
        if self.lost.load(Ordering::Acquire) {
            return true;
        }
        let status = unsafe { self.device.get_fence_status(self.probe) };
        let lost = matches!(status, Err(vk::Result::ERROR_DEVICE_LOST));
        if lost {
            self.lost.store(true, Ordering::Release);
        }
        lost
    }

    pub(crate) fn loss_report(&self) -> Option<String> {
        if !self.is_lost() {
            return None;
        }
        let _queue = self.queue_lock.lock().unwrap();
        // SAFETY: the device is lost and the queue is held
        Some(unsafe { self.marks.report(self.queue) })
    }
}

impl Drop for VulkanDeviceInner {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_fence(self.probe, None);
            self.device.destroy_semaphore(self.timeline, None);
            if let Some(own) = &self.async_lane {
                self.device.destroy_semaphore(own.timeline, None);
            }
            self.marks.free(&self.device);
            let _lifecycle = lifecycle();
            self.device.destroy_device(None);
        }
    }
}

pub(crate) struct VulkanBuffer {
    pub buffer: vk::Buffer,
    pub _allocation: memory::Allocation,
    pub size: u64,
    pub usage: BufferUsage,
    pub mapped: *mut u8,
    /// Host memory the host reads at memory speed, for `MemoryUsage::Host`.
    pub cached: bool,
}

unsafe impl Send for VulkanBuffer {}
unsafe impl Sync for VulkanBuffer {}

impl VulkanBuffer {
    /// # Safety
    /// The gpu is done with the buffer.
    unsafe fn destroy(self, device: &Device) {
        // before `_allocation` drops and its span is free again
        unsafe { device.destroy_buffer(self.buffer, None) };
    }
}

pub(crate) struct VulkanTexture {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub _allocation: memory::Allocation,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub usage: vk::ImageUsageFlags,
    /// All aspects `format` has.
    pub aspects: vk::ImageAspectFlags,
    pub hal_format: Format,
    /// Layout between operations, see [`barrier::Part`].
    pub resting: vk::ImageLayout,
    /// Mip 0 view for the storage-image table, when `view` has more levels than a storage
    /// descriptor takes. Else null.
    pub storage_view: vk::ImageView,
    /// Views passes draw through, by level and layer, made on first use.
    pub draw_views: Vec<(u32, u32, vk::ImageView)>,
    /// Single-level views from `storage_level`, for mips above 0.
    pub level_views: Vec<LevelView>,
    /// Last sampler written to this texture's sampled descriptor, including its generation.
    pub bound_sampler: Option<SamplerHandle>,
    /// Slot in the texture-array table, once `bind_texture_array` gave one, and the sampler
    /// last written there.
    pub array_binding: Option<ArrayBinding>,
    /// The view is `TYPE_2D_ARRAY`, so only the array table can sample it.
    pub array_view: bool,
    /// Another device can use it too.
    pub crossing: Option<Box<Crossing>>,
}

/// A texture's entry in the texture-array table. `destroy` frees the slot.
pub(crate) struct ArrayBinding {
    pub slot: u32,
    pub sampler: SamplerHandle,
    pub free: Arc<Mutex<Vec<u32>>>,
}

/// One mip of one array layer of a `STORAGE` texture, bound at `slot` in the storage-image table.
pub(crate) struct LevelView {
    pub level: u32,
    pub layer: u32,
    pub view: vk::ImageView,
    pub slot: u32,
}

impl VulkanTexture {
    /// Size of one mip level.
    pub(crate) fn level_extent(&self, level: u32) -> vk::Extent3D {
        let half = |side: u32| side.checked_shr(level).unwrap_or(0).max(1);
        vk::Extent3D {
            width: half(self.extent.width),
            height: half(self.extent.height),
            depth: half(self.depth),
        }
    }

    /// What a pass needs to draw into one level of one layer.
    pub(crate) fn draw_view(
        &mut self,
        device: &Device,
        level: u32,
        layer: u32,
    ) -> Result<vk::ImageView> {
        if self.mip_levels == 1 && self.array_layers == 1 {
            return Ok(self.view);
        }
        let made = self.draw_views.iter();
        if let Some(&(.., view)) = made.clone().find(|(m, l, _)| (*m, *l) == (level, layer)) {
            return Ok(view);
        }
        let info = vk::ImageViewCreateInfo {
            image: self.image,
            view_type: vk::ImageViewType::TYPE_2D,
            format: self.format,
            subresource_range: self.part(level..level + 1, layer..layer + 1).range,
            ..Default::default()
        };
        let view = unsafe { device.create_image_view(&info, None) }
            .map_err(|e| map_vk_err("vkCreateImageView", e))?;
        self.draw_views.push((level, layer, view));
        Ok(view)
    }

    /// Some levels and layers of it, all aspects.
    pub(crate) fn part(&self, levels: Range<u32>, layers: Range<u32>) -> Part {
        Part {
            image: self.image,
            range: vk::ImageSubresourceRange {
                aspect_mask: self.aspects,
                base_mip_level: levels.start,
                level_count: levels.len() as u32,
                base_array_layer: layers.start,
                layer_count: layers.len() as u32,
            },
            rest: self.resting,
        }
    }

    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        if let Some(binding) = &self.array_binding {
            binding.free.lock().unwrap().push(binding.slot);
        }
        unsafe {
            if self.storage_view != vk::ImageView::null() {
                device.destroy_image_view(self.storage_view, None);
            }
            for level in &self.level_views {
                device.destroy_image_view(level.view, None);
            }
            for &(_, _, view) in &self.draw_views {
                device.destroy_image_view(view, None);
            }
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
        }
    }
}

unsafe impl Send for VulkanTexture {}
unsafe impl Sync for VulkanTexture {}

/// Vulkan logical device.
///
/// Drop every surface and command list from this device before the device. Debug
/// builds panic on a violation. Release builds silently destroy shared resources under survivors.
pub struct VulkanDevice {
    pub(crate) inner: Arc<VulkanDeviceInner>,
    pub(crate) buffers: Arc<Mutex<SlotMap<marker::Buffer, VulkanBuffer>>>,
    pub(crate) textures: Arc<Mutex<SlotMap<marker::Texture, VulkanTexture>>>,
    samplers: Mutex<SlotMap<marker::Sampler, vk::Sampler>>,
    /// What `set_sampler` takes by itself: nearest, linear.
    default_samplers: [OnceLock<SamplerHandle>; 2],
    shaders: Mutex<SlotMap<marker::Shader, VulkanShader>>,
    pub(crate) pipelines: Arc<Mutex<SlotMap<marker::Pipeline, VulkanPipeline>>>,
    /// The images of every open surface.
    pub(crate) frames: Arc<Mutex<SlotMap<marker::RenderTarget, FrameImage>>>,
    pub(crate) query_pools: Arc<Mutex<SlotMap<marker::QueryPool, VulkanQueryPool>>>,
    bindless: BindlessState,
    /// In the slots of `bindless` nothing is bound to.
    stand_in: StandIn,
    pipeline_cache: vk::PipelineCache,
    pipeline_cache_path: Option<PathBuf>,
    pub(crate) queues: Arc<Queues>,
    /// Staging of `read_textures`.
    read_pool: Arc<readback::ReadPool>,
    /// Reused for host-visible uploads.
    staging: Mutex<transfer::StagingRing>,
    /// Texture writes waiting for `flush_texture_writes`.
    queued: Mutex<transfer::QueuedWrites>,
    /// Held while one thread submits them.
    flushing: Mutex<()>,
    image_memory: Mutex<memory::Pool>,
    buffer_memory: Mutex<memory::Pool>,
    /// See `UploadStats::write_waits`.
    write_waits: AtomicU64,
    transfer_slots: Mutex<Option<dispatch::TransferSlots>>,
    video_decoders: video::Decoders,
    shared_timelines: Mutex<SlotMap<marker::SharedTimeline, SharedSemaphore>>,
}

unsafe impl Send for VulkanDevice {}
unsafe impl Sync for VulkanDevice {}

impl VulkanDevice {
    /// Marks the device lost as a driver reset would: `is_lost` reports it, surface acquire and
    /// present fail with `DeviceLost`. For testing recovery without hanging a GPU. No way back.
    pub fn simulate_loss(&self) {
        self.inner.lost.store(true, Ordering::Release);
    }

    /// Looks what the GPU has reached first. Does not block.
    pub(crate) fn slot_busy(&self, index: u32) -> bool {
        let _ = self.queues.settle_reached();
        let used = self.queues.lifetime.lock().unwrap().last_use(index);
        !used.reached_by(self.queues.done())
    }

    pub(crate) fn collect_garbage(&self) {
        let done = self.queues.done();
        let ready = self.queues.lifetime.lock().unwrap().take_ready(done);
        if ready.is_empty() {
            return;
        }
        destroy_deferred_vulkan(
            &self.inner,
            &self.buffers,
            &self.textures,
            &self.samplers,
            &self.pipelines,
            (&*self.bindless.level_slots, &self.stand_in),
            ready,
        );
    }

    /// Texture slots in the shared bindless budget, capped by `MAX_BINDLESS_TEXTURES`.
    pub fn bindless_texture_capacity(&self) -> u32 {
        self.bindless.texture_capacity
    }

    /// Texture slots in use from the shared budget; compare with `MAX_BINDLESS_TEXTURES`.
    pub fn bindless_texture_used(&self) -> u32 {
        self.bindless
            .bound_textures
            .lock()
            .unwrap()
            .iter()
            .filter(|&&bound| bound)
            .count() as u32
    }

    /// Storage-buffer slots in the shared bindless budget, capped by `MAX_BINDLESS_BUFFERS`.
    pub fn bindless_buffer_capacity(&self) -> u32 {
        self.bindless.buffer_capacity
    }

    /// Storage-buffer slots in use; compare with `MAX_BINDLESS_BUFFERS`.
    pub fn bindless_buffer_used(&self) -> u32 {
        let buffers = self.buffers.lock().unwrap();
        (0..self.bindless.buffer_capacity)
            .filter_map(|index| buffers.get_by_slot_index(index))
            .filter(|buffer| buffer.usage.contains(BufferUsage::STORAGE))
            .count() as u32
    }

    /// Waits for the GPU to finish every timestamp in `pool`. Error for a stale handle.
    pub fn resolve_query_pool(&self, pool: QueryPoolHandle) -> Result<Vec<u64>> {
        let query_pools = self.query_pools.lock().unwrap();
        let query_pool = query_pools
            .get(pool)
            .ok_or_else(|| GpuError::Backend("stale query pool handle".to_string()))?;
        let mut timestamps = vec![0; query_pool.count as usize];
        unsafe {
            self.inner
                .device
                .get_query_pool_results(
                    query_pool.pool,
                    0,
                    &mut timestamps,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
                .map_err(|e| GpuError::Backend(format!("vkGetQueryPoolResults: {e}")))?;
        }
        Ok(timestamps)
    }
}

pub(crate) fn stale<K, V>(handle: Handle<K>, map: &SlotMap<K, V>) -> GpuError {
    GpuError::InvalidUsage(UsageError::StaleHandle {
        index: handle.index(),
        expected_gen: handle.generation(),
        actual_gen: map.generation_at(handle.index()).unwrap_or(u32::MAX),
    })
}

/// The usage a texture was created with, read back from its image flags. A depth attachment
/// reads back as `DEPTH_STENCIL`.
pub(crate) fn hal_texture_usage(usage: vk::ImageUsageFlags) -> TextureUsage {
    let flags = [
        (vk::ImageUsageFlags::SAMPLED, TextureUsage::SAMPLED),
        (vk::ImageUsageFlags::STORAGE, TextureUsage::STORAGE),
        (
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            TextureUsage::RENDER_TARGET,
        ),
        (
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            TextureUsage::DEPTH_STENCIL,
        ),
        (
            vk::ImageUsageFlags::TRANSFER_SRC,
            TextureUsage::TRANSFER_SRC,
        ),
        (
            vk::ImageUsageFlags::TRANSFER_DST,
            TextureUsage::TRANSFER_DST,
        ),
    ];
    flags
        .into_iter()
        .filter(|(flag, _)| usage.contains(*flag))
        .fold(TextureUsage::empty(), |all, (_, hal)| all | hal)
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        let _ = self.queues.wait_idle();
        // nothing runs on a lost device either
        self.queues.settle_all();
        self.destroy_video_decoders();
        // destroyed while work ran: idle now, so free them before the device goes
        self.collect_garbage();
        for pool in [&mut self.image_memory, &mut self.buffer_memory] {
            if let Ok(pool) = pool.get_mut() {
                pool.release_all();
            }
        }
        if let Some(slots) = self.transfer_slots.get_mut().ok().and_then(Option::take) {
            slots.destroy(&self.inner.device);
        }
        #[cfg(debug_assertions)]
        {
            let mut outstanding = Vec::new();
            if Arc::strong_count(&self.inner) > 5 {
                outstanding.push("inner");
            }
            if Arc::strong_count(&self.buffers) > 1 {
                outstanding.push("buffers");
            }
            if Arc::strong_count(&self.textures) > 1 {
                outstanding.push("textures");
            }
            if Arc::strong_count(&self.pipelines) > 1 {
                outstanding.push("pipelines");
            }
            if Arc::strong_count(&self.frames) > 1 {
                outstanding.push("frames");
            }
            if Arc::strong_count(&self.query_pools) > 1 {
                outstanding.push("query_pools");
            }
            if Arc::strong_count(&self.queues) > 1 {
                outstanding.push("queues");
            }
            if !outstanding.is_empty() {
                panic!(
                    "VulkanDevice dropped with outstanding shared owners of {}: drop surfaces and command lists before dropping the device",
                    outstanding.join(", ")
                );
            }
        }

        let mut buffers = self.buffers.lock().unwrap();
        for buf in buffers.drain() {
            unsafe { buf.destroy(&self.inner.device) };
        }
        let mut textures = self.textures.lock().unwrap();
        for tex in textures.drain() {
            unsafe { tex.destroy(&self.inner.device) };
        }
        for line in self.shared_timelines.lock().unwrap().drain() {
            unsafe { self.inner.device.destroy_semaphore(line.semaphore, None) };
        }
        let mut samplers = self.samplers.lock().unwrap();
        for s in samplers.drain() {
            unsafe { self.inner.device.destroy_sampler(s, None) };
        }
        let mut shaders = self.shaders.lock().unwrap();
        for VulkanShader { module: m, .. } in shaders.drain() {
            unsafe {
                self.inner.device.destroy_shader_module(m, None);
            }
        }
        let mut pipelines = self.pipelines.lock().unwrap();
        for p in pipelines.drain() {
            let (pipeline, layout) = p.handles();
            unsafe {
                self.inner.device.destroy_pipeline(pipeline, None);
                self.inner.device.destroy_pipeline_layout(layout, None);
            }
        }
        let mut query_pools = self.query_pools.lock().unwrap();
        for query_pool in query_pools.drain() {
            unsafe { self.inner.device.destroy_query_pool(query_pool.pool, None) };
        }
        unsafe {
            if let Some(path) = &self.pipeline_cache_path {
                match self
                    .inner
                    .device
                    .get_pipeline_cache_data(self.pipeline_cache)
                {
                    Ok(data) => {
                        if let Err(e) = fs::write(path, data) {
                            log::warn!(
                                "[zengpu-vulkan] failed to persist pipeline cache {}: {e}",
                                path.display()
                            );
                        }
                    }
                    Err(e) => log::warn!(
                        "[zengpu-vulkan] failed to retrieve pipeline cache data for {}: {e}",
                        path.display()
                    ),
                }
            }
            self.inner
                .device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            self.inner
                .device
                .destroy_descriptor_pool(self.bindless.pool, None);
            self.inner
                .device
                .destroy_descriptor_set_layout(self.bindless.layout, None);
            self.stand_in.destroy();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::mem::size_of_val;
    use std::num::NonZeroIsize;
    use std::slice::from_raw_parts;
    use std::sync::MutexGuard;
    use std::thread::spawn;
    use std::{env, ops::Deref, process};

    use super::*;
    use crate::instance::VulkanInstance;
    use zengpu_hal::{
        AdapterRequest, Bindings, BlendState, ColorAttachment, ColorTargetState, DepthState,
        DeviceRequest, FilterMode, Format, GpuInstance, GraphicsDevice, GraphicsPipelineDesc,
        LoadOp, PipelineHandle, PrimitiveTopology, RasterState, RenderCommands, RenderPassDesc,
        SamplerDesc, Scalar, Target, TexDim, TextureHandle, TextureRegion, Viewport,
        ViewportScissor,
    };

    fn run_ops(dev: &dyn GpuDevice, ops: &[Op<'_>]) {
        let done = dev.submit(Queue::Main, ops, &[]).unwrap();
        dev.wait(done, Duration::from_secs(30)).unwrap();
    }

    /// Shift counts mask to the width, and a literal shifted into a u64 store is a u64 shift.
    #[test]
    fn shifts_mask_the_count_and_widen_literals() {
        use zengpu_shader::{ZslShader, zsl_shader};
        const SHIFTS: ZslShader = zsl_shader!(
            @workgroup_size(1)
            kernel shifts(src: device buffer<u32>, out: device mut buffer<u32>, wide: device mut buffer<u64>, id: global_id) {
                let x = src[0]
                out[0] = x << 33
                out[1] = x >> 33
                wide[0] = 1u64 << 40
                wide[1] = 1 << 40
            }
        );
        let Some(dev) = try_device() else {
            return;
        };
        if !dev.capabilities().features.contains(Features::ATOMIC_U64) {
            // buffer<u64> needs shaderInt64: MoltenVK on M1 has none
            return;
        }
        let shader = dev.create_shader(SHIFTS.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [1, 1, 1],
            })
            .unwrap();
        let buffer = |size: u64| {
            dev.create_buffer(BufferDesc {
                size,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::Upload,
            })
            .unwrap()
        };
        let (src, out, wide) = (buffer(4), buffer(8), buffer(16));
        dev.write_buffer(src, 0, &8u32.to_le_bytes()).unwrap();
        let bound = [src.index(), out.index(), wide.index()];
        let ops = [Op::Dispatch(DispatchOp {
            pipeline,
            bindings: Bindings {
                buffers: &bound,
                ..Default::default()
            },
            grid: [1, 1, 1],
        })];
        run_ops(&*dev, &ops);
        let words = |bytes: Vec<u8>| -> Vec<u64> {
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect()
        };
        // 8 << 33 masks to 8 << 1; 8 >> 33 masks to 8 >> 1
        let got_out: Vec<u32> = dev
            .read_buffer(out, 0, 8)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(got_out, [16, 4]);
        assert_eq!(
            words(dev.read_buffer(wide, 0, 16).unwrap()),
            [1 << 40, 1 << 40]
        );
    }

    struct TestDevice {
        dev: Box<dyn GpuDevice>,
        _guard: MutexGuard<'static, ()>,
    }

    impl Deref for TestDevice {
        type Target = dyn GpuDevice;

        fn deref(&self) -> &Self::Target {
            self.dev.as_ref()
        }
    }

    fn try_device() -> Option<TestDevice> {
        let guard = crate::test_gpu_lock();
        let inst = VulkanInstance::new().ok()?;
        let adapter = inst.request_adapter(AdapterRequest::default())?;
        let dev = adapter.open(DeviceRequest::default()).ok()?;
        Some(TestDevice { dev, _guard: guard })
    }

    fn has_mma(dev: &dyn GpuDevice, input: zengpu_hal::DType) -> bool {
        dev.compute_caps()
            .mma
            .iter()
            .any(|s| (s.m, s.n, s.k, s.subgroup) == (16, 16, 16, 32) && s.a == input)
    }

    /// Keep exercising f16 on devices whose integer matrix unit uses a different K.
    fn mixed_or_float_shader(
        dev: &dyn GpuDevice,
        mixed: &zengpu_shader::ZslShader,
        float: &zengpu_shader::ZslShader,
    ) -> (ShaderHandle, bool) {
        let int8 = has_mma(dev, zengpu_hal::DType::I8);
        let chosen = if int8 {
            mixed
        } else {
            assert!(
                matches!(dev.create_shader(mixed.spirv_desc().unwrap()),
                    Err(GpuError::Unsupported(message)) if message.contains("cooperative matrix")
                ),
                "unsupported integer matrix shape must be rejected before driver use"
            );
            float
        };
        (
            dev.create_shader(chosen.spirv_desc().unwrap()).unwrap(),
            int8,
        )
    }

    #[test]
    fn cooperative_pipelines_reject_incompatible_subgroups() {
        use zengpu_shader::{ZslShader, zsl_shader};
        const MATRIX: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel matrix(a: device buffer<f16>, b: device buffer<f16>, out: device mut buffer<f32>) {
                let fa: frag<f16, 16, 16, a> = frag_load_a(a, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b(b, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_zero_acc()
                frag_store(out, 0, 16, mma(fa, fb, acc))
            }
        );
        let Some(dev) = try_device() else { return };
        if !has_mma(&*dev, zengpu_hal::DType::F16) {
            return;
        }
        let shader = dev.create_shader(MATRIX.spirv_desc().unwrap()).unwrap();
        let desc = ComputePipelineDesc {
            shader,
            entry: "main",
            block: [32, 1, 1],
        };
        assert!(matches!(
            dev.create_compute_pipeline_with(
                desc,
                zengpu_hal::ComputePipelineHints {
                    subgroup_size: Some(64),
                    ..Default::default()
                }
            ),
            Err(GpuError::Unsupported(_))
        ));
        assert!(matches!(
            dev.create_compute_pipeline(ComputePipelineDesc {
                block: [16, 1, 1],
                ..desc
            }),
            Err(GpuError::PipelineCreation(_))
        ));
        let pipeline = dev.create_compute_pipeline(desc).unwrap();
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
    }

    #[test]
    fn invalid_texture_mips_return_errors_without_poisoning_the_device() {
        use zengpu_hal::TextureWrite;
        let Some(dev) = try_device() else { return };
        let tex = dev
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
            .unwrap();
        for mip_level in [1, 32, u32::MAX] {
            let mut region = TextureRegion::rect(0, 0, 1, 1);
            region.mip_level = mip_level;
            assert!(
                dev.write_textures(&[TextureWrite {
                    texture: tex,
                    region,
                    data: &[0; 4],
                    bytes_per_row: 4,
                }])
                .is_err()
            );
        }
        dev.upload_texture_data(tex, &[0; 4]).unwrap();
        dev.destroy_texture(tex);
    }

    #[test]
    fn headless_devices_reject_surfaces_before_touching_native_handles() {
        let _guard = crate::test_gpu_lock();
        let Ok(instance) = VulkanInstance::new_with_surface() else {
            return;
        };
        let Some(adapter) = instance.request_graphics_adapter() else {
            return;
        };
        let Ok(device) = adapter.open_headless(DeviceRequest::default()) else {
            return;
        };
        let handles = zengpu_hal::WindowHandles::from_raw(
            zen_window_handle::WindowHandle::Win32(zen_window_handle::Win32WindowHandle {
                hwnd: NonZeroIsize::new(1).unwrap(),
                hinstance: None,
            }),
            zen_window_handle::DisplayHandle::Windows,
        );
        let outcome = device.create_surface(
            &handles,
            zengpu_hal::SurfaceConfig {
                width: 64,
                height: 64,
                format: Format::Bgra8Unorm,
                present_mode: zengpu_hal::PresentMode::Fifo,
            },
        );
        assert!(matches!(outcome, Err(GpuError::Backend(message))
            if message.contains("open_with_surface")));
        device.wait_idle().expect("device remains usable");
    }

    #[test]
    fn fresh_texture_batch_preserves_disjoint_regions_and_orders_overlapping_writes() {
        use zengpu_hal::TextureWrite;
        let Some(dev) = try_device() else { return };
        let tex = dev
            .create_texture(TextureDesc {
                width: 4,
                height: 2,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                ..tex_desc(TexDim::D2)
            })
            .unwrap();
        let red = [255u8, 0, 0, 255].repeat(4);
        let green = [0u8, 255, 0, 255].repeat(4);
        let blue = [0u8, 0, 255, 255];
        let writes = [
            TextureWrite {
                texture: tex,
                region: TextureRegion::rect(0, 0, 2, 2),
                data: &red,
                bytes_per_row: 8,
            },
            TextureWrite {
                texture: tex,
                region: TextureRegion::rect(2, 0, 2, 2),
                data: &green,
                bytes_per_row: 8,
            },
            TextureWrite {
                texture: tex,
                region: TextureRegion::rect(1, 1, 1, 1),
                data: &blue,
                bytes_per_row: 4,
            },
        ];
        dev.wait(dev.write_textures(&writes).unwrap(), Duration::from_secs(5))
            .unwrap();
        let out = dev.create_buffer(rw_desc(32)).unwrap();
        dev.wait(
            dev.copy_texture_region_to_buffer(tex, TextureRegion::rect(0, 0, 4, 2), out, 0, 16)
                .unwrap(),
            Duration::from_secs(5),
        )
        .unwrap();
        let got = dev.read_buffer(out, 0, 32).unwrap();
        for (i, pixel) in got.as_chunks::<4>().0.iter().enumerate() {
            let expected = if i == 5 {
                &blue[..]
            } else if i % 4 < 2 {
                &red[..4]
            } else {
                &green[..4]
            };
            assert_eq!(pixel, expected, "pixel {i}");
        }
        dev.destroy_buffer(out);
        dev.destroy_texture(tex);
    }

    #[test]
    fn texture_regions_round_trip_without_touching_the_rest() {
        let Some(dev) = try_device() else {
            return;
        };
        if !dev.capabilities().transfers.texture_region_write {
            return;
        }
        let tex = dev
            .create_texture(TextureDesc {
                width: 4,
                height: 4,
                depth: 1,
                format: zengpu_hal::Format::Rgba8Unorm,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        let red = [255u8, 0, 0, 255];
        let green = [0u8, 255, 0, 255];
        let blue = [0u8, 0, 255, 255];
        dev.upload_texture_data(tex, &red.repeat(16)).unwrap();
        let mut wide = Vec::new();
        for _ in 0..2 {
            wide.extend_from_slice(&green.repeat(2));
            wide.extend_from_slice(&[9, 9, 9, 9]);
        }
        let write = zengpu_hal::TextureWrite {
            texture: tex,
            region: zengpu_hal::TextureRegion::rect(1, 1, 2, 2),
            data: &wide,
            bytes_per_row: 12,
        };
        let wrote = dev.write_textures(&[write]).unwrap();
        let src = dev
            .create_buffer(BufferDesc {
                size: 4,
                usage: BufferUsage::TRANSFER_SRC,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        dev.write_buffer(src, 0, &blue).unwrap();
        let copied = dev
            .copy_buffer_to_texture(src, 0, 4, tex, zengpu_hal::TextureRegion::rect(0, 0, 1, 1))
            .unwrap();
        let out = dev.create_buffer(rw_desc(64)).unwrap();
        let read = dev
            .copy_texture_region_to_buffer(
                tex,
                zengpu_hal::TextureRegion::rect(0, 0, 4, 4),
                out,
                0,
                16,
            )
            .unwrap();
        dev.wait(read, Duration::from_secs(5)).unwrap();
        dev.wait(wrote, Duration::from_secs(5)).unwrap();
        dev.wait(copied, Duration::from_secs(5)).unwrap();
        let px = dev.read_buffer(out, 0, 64).unwrap();
        let at = |x: usize, y: usize| {
            [
                px[(y * 4 + x) * 4],
                px[(y * 4 + x) * 4 + 1],
                px[(y * 4 + x) * 4 + 2],
                px[(y * 4 + x) * 4 + 3],
            ]
        };
        assert_eq!(at(0, 0), blue);
        for (x, y) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
            assert_eq!(at(x, y), green, "({x}, {y}) is in the tile");
        }
        for (x, y) in [(3, 0), (0, 3), (3, 3), (3, 1), (1, 3)] {
            assert_eq!(at(x, y), red, "({x}, {y}) kept its texel");
        }
        let outside = zengpu_hal::TextureWrite {
            region: zengpu_hal::TextureRegion::rect(3, 3, 2, 2),
            ..write
        };
        assert!(dev.write_textures(&[outside]).is_err());
        dev.destroy_buffer(src);
        dev.destroy_buffer(out);
        dev.destroy_texture(tex);
    }

    #[test]
    fn readback_polls_while_frames_keep_going() {
        let Some(dev) = try_device() else {
            return;
        };
        if !dev.capabilities().transfers.buffer_texture_copy {
            return;
        }
        let desc = |width, height| TextureDesc {
            width,
            height,
            depth: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        };
        let tex = dev.create_texture(desc(256, 256)).unwrap();
        let scratch = dev.create_texture(desc(16, 16)).unwrap();
        let pixels: Vec<u8> = (0..256 * 256u32).flat_map(|i| i.to_le_bytes()).collect();
        dev.upload_texture_data(tex, &pixels).unwrap();
        let tile = vec![0x7f; 16 * 16 * 4];
        let out = dev
            .create_buffer(rw_desc(u64::try_from(pixels.len()).unwrap()))
            .unwrap();

        let read = dev
            .copy_texture_region_to_buffer(
                tex,
                zengpu_hal::TextureRegion::rect(0, 0, 256, 256),
                out,
                0,
                256 * 4,
            )
            .unwrap();
        let mut frame_work: Vec<Point> = Vec::new();
        let mut done = dev.is_done(read).unwrap();
        let mut frames = 0;
        while !done {
            frames += 1;
            assert!(frames < 100_000, "readback still pending");
            frame_work.push(
                dev.write_textures(&[zengpu_hal::TextureWrite {
                    texture: scratch,
                    region: zengpu_hal::TextureRegion::rect(0, 0, 16, 16),
                    data: &tile,
                    bytes_per_row: 64,
                }])
                .unwrap(),
            );
            frame_work.retain(|&point| !dev.is_done(point).unwrap());
            done = dev.is_done(read).unwrap();
        }
        let mut back = vec![0u8; pixels.len()];
        dev.read_buffer_into(out, 0, &mut back).unwrap();
        assert!(back == pixels, "readback bytes differ from the upload");
        for work in frame_work {
            dev.wait(work, Duration::from_secs(5)).unwrap();
        }
        dev.destroy_buffer(out);
        dev.destroy_texture(scratch);
        dev.destroy_texture(tex);
    }

    #[test]
    fn a_simulated_loss_sticks() {
        let _guard = crate::test_gpu_lock();
        let Some(dev) = VulkanInstance::new()
            .ok()
            .and_then(|i| i.request_vulkan_adapter())
            .and_then(|a| a.open_headless(DeviceRequest::default()).ok())
        else {
            return;
        };
        assert!(!GpuDevice::is_lost(&dev));
        dev.simulate_loss();
        assert!(GpuDevice::is_lost(&dev));
    }

    /// Unmappable buffers, through staging: across chunk boundaries and at odd offsets.
    #[test]
    fn gpu_only_buffer_round_trips_through_staging() {
        let Some(dev) = try_device() else {
            return;
        };
        let size = (40u64 << 20) + 12;
        let buf = dev
            .create_buffer(BufferDesc {
                size,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let data: Vec<u8> = (0..size).map(|i| (i % 253) as u8).collect();
        dev.write_buffer(buf, 0, &data).unwrap();
        assert_eq!(dev.read_buffer(buf, 0, size).unwrap(), data);
        dev.write_buffer(buf, 7, &[1, 2, 3]).unwrap();
        let mut window = [0u8; 5];
        dev.read_buffer_into(buf, 6, &mut window).unwrap();
        assert_eq!(window, [data[6], 1, 2, 3, data[10]]);
        let inline: Vec<u8> = (0..64).map(|i| 200 - i).collect();
        dev.write_buffer(buf, 4096, &inline).unwrap();
        assert_eq!(dev.read_buffer(buf, 4092, 72).unwrap()[4..68], inline[..]);
        assert!(dev.read_buffer(buf, size - 2, 4).is_err(), "past the end");
        dev.destroy_buffer(buf);
    }

    /// Without ReBAR a large `CpuToGpu` buffer must still be made in host memory, not fail on the
    /// small aperture.
    #[test]
    fn large_cpu_to_gpu_buffer_survives_small_bar() {
        let Some(dev) = try_device() else {
            return;
        };
        let size = 64u64 << 20;
        let buf = dev
            .create_buffer(BufferDesc {
                size,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::CpuToGpu,
            })
            .unwrap();
        let data: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        dev.write_buffer(buf, 0, &data).unwrap();
        let mut back = vec![0u8; 4096];
        dev.read_buffer_into(buf, size - 4096, &mut back).unwrap();
        assert_eq!(&back[..], &data[data.len() - 4096..]);
        dev.destroy_buffer(buf);
    }

    /// AMD has no D24S8: `Depth24PlusStencil8` must still be creatable, backed by D32S8.
    #[test]
    fn depth24_plus_stencil8_is_creatable_everywhere() {
        let Some(dev) = try_device() else {
            return;
        };
        let backing = dev
            .as_any()
            .downcast_ref::<VulkanDevice>()
            .unwrap()
            .inner
            .depth24_stencil8;
        assert!(
            backing == vk::Format::D24_UNORM_S8_UINT || backing == vk::Format::D32_SFLOAT_S8_UINT,
            "{backing:?}"
        );
        for format in [Format::Depth24PlusStencil8, Format::Depth32Float] {
            for usage in [
                TextureUsage::RENDER_TARGET,
                TextureUsage::DEPTH_STENCIL,
                TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            ] {
                let tex = dev
                    .create_texture(TextureDesc {
                        width: 64,
                        height: 64,
                        depth: 1,
                        format,
                        usage,
                        samples: 1,
                        dimension: TexDim::D2,
                        mip_levels: 1,
                        array_layers: 1,
                    })
                    .unwrap();
                dev.destroy_texture(tex);
            }
        }
        assert!(matches!(
            dev.create_texture(TextureDesc {
                width: 64,
                height: 64,
                depth: 1,
                format: Format::Rgba8Unorm,
                usage: TextureUsage::DEPTH_STENCIL,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            }),
            Err(GpuError::InvalidUsage(_))
        ));
        assert_eq!(
            crate::from_vk_format(backing),
            Some(zengpu_hal::Format::Depth24PlusStencil8)
        );
    }

    /// Mandatory color formats: sampled and drawn into.
    #[test]
    fn colour_formats_report_their_uses() {
        let Some(dev) = try_device() else {
            return;
        };
        for &format in zengpu_hal::Format::ALL {
            let caps = dev.format_caps(format);
            if format.is_depth_stencil() {
                assert!(caps.render_target, "{format:?} as depth");
                continue;
            }
            if format.is_compressed() {
                continue;
            }
            assert!(caps.sampled && caps.render_target, "{format:?}: {caps:?}");
        }
        let half = dev.format_caps(zengpu_hal::Format::Rgba16Float);
        assert!(
            half.filterable && half.blendable && half.storage,
            "{half:?}"
        );
    }

    /// Upload, region write and readback keep every byte, at each format's texel size.
    #[test]
    fn colour_formats_round_trip_through_region_writes() {
        let Some(dev) = try_device() else {
            return;
        };
        if !dev.capabilities().transfers.buffer_texture_copy {
            return;
        }
        for &format in zengpu_hal::Format::ALL {
            if format.is_depth_stencil()
                || format.is_compressed()
                || !dev.format_caps(format).sampled
            {
                continue;
            }
            round_trip(&*dev, format);
        }
    }

    fn round_trip(dev: &dyn GpuDevice, format: zengpu_hal::Format) {
        const SIZE: u32 = 8;
        let texel = format.bytes_per_texel();
        let row = SIZE * texel;
        let tex = dev
            .create_texture(TextureDesc {
                width: SIZE,
                height: SIZE,
                depth: 1,
                format,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_DST
                    | TextureUsage::TRANSFER_SRC,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        let base: Vec<u8> = (0..row * SIZE).map(|i| (i % 0x61) as u8).collect();
        dev.upload_texture_data(tex, &base).unwrap();
        let patch = vec![0x3Cu8; (4 * 4 * texel) as usize];
        let write = zengpu_hal::TextureWrite {
            texture: tex,
            region: zengpu_hal::TextureRegion::rect(2, 2, 4, 4),
            data: &patch,
            bytes_per_row: 4 * texel,
        };
        dev.wait(
            dev.write_textures(&[write]).unwrap(),
            Duration::from_secs(5),
        )
        .unwrap();
        let size = u64::from(row * SIZE);
        let out = dev.create_buffer(rw_desc(size)).unwrap();
        dev.wait(
            dev.copy_texture_region_to_buffer(
                tex,
                zengpu_hal::TextureRegion::rect(0, 0, SIZE, SIZE),
                out,
                0,
                row,
            )
            .unwrap(),
            Duration::from_secs(5),
        )
        .unwrap();
        let got = dev.read_buffer(out, 0, size).unwrap();
        for y in 0..SIZE {
            for x in 0..SIZE {
                let at = ((y * row + x * texel) as usize)..((y * row + (x + 1) * texel) as usize);
                let inside = (2..6).contains(&x) && (2..6).contains(&y);
                let want: &[u8] = if inside {
                    &patch[..texel as usize]
                } else {
                    &base[at.clone()]
                };
                assert_eq!(&got[at], want, "{format:?} at ({x}, {y})");
            }
        }
        dev.destroy_buffer(out);
        dev.destroy_texture(tex);
    }

    const CLEAR: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
    const TEXELS: [[f32; 4]; 2] = [[0.25, 0.5, 0.75, 1.0], [1.0, 0.75, 0.5, 0.25]];

    const QUAD_VS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
        vertex vs(vi: vertex_index) -> (f32x4, f32x2) {
            let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
            (f32x4(corner * f32x2(2.0, -2.0) + f32x2(-1.0, 1.0), 0.0, 1.0), corner)
        }
    );
    const HALF_RED_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
        fragment fs() -> f32x4 { f32x4(1.0, 0.0, 0.0, 0.5) }
    );
    const SAMPLE_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
        push P { slot: u32 }
        fragment fs(@location(0) uv: f32x2, tex: textures, p: P) -> f32x4 {
            tex[p.slot].sample(uv)
        }
    );
    const COMPARE_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
        push P { slot: u32, dref: f32 }
        fragment fs(@location(0) uv: f32x2, tex: textures, p: P) -> f32x4 {
            f32x4(tex[p.slot].sample_compare(uv, p.dref), 0.0, 0.0, 1.0)
        }
    );
    const DEPTH_VS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
        push P { z: f32 }
        vertex vs(vi: vertex_index, p: P) -> f32x4 {
            let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
            f32x4(corner * 2.0 - 1.0, p.z, 1.0)
        }
    );

    #[derive(Clone, Copy)]
    enum Lane {
        Unorm8,
        Unorm16,
        Half,
        Float,
    }

    /// Formats whose texels these helpers encode and decode. Block formats and the packed
    /// 11/11/10 format get their own checks.
    fn has_codec(format: Format) -> bool {
        !format.is_depth_stencil() && !format.is_compressed() && format != Format::R11G11B10Float
    }

    fn lane(format: Format) -> Lane {
        match format {
            Format::Rgba8Unorm
            | Format::Rgba8UnormSrgb
            | Format::Bgra8Unorm
            | Format::Bgra8UnormSrgb
            | Format::R8Unorm
            | Format::Rg8Unorm => Lane::Unorm8,
            Format::Rgba16Unorm | Format::R16Unorm | Format::Rg16Unorm => Lane::Unorm16,
            Format::Rgba16Float | Format::R16Float | Format::Rg16Float => Lane::Half,
            _ => Lane::Float,
        }
    }

    fn lane_bytes(lane: Lane) -> usize {
        match lane {
            Lane::Unorm8 => 1,
            Lane::Unorm16 | Lane::Half => 2,
            Lane::Float => 4,
        }
    }

    /// Stored channels: 1 for red-only formats, else 4.
    fn channels(format: Format) -> usize {
        usize::try_from(format.bytes_per_texel()).unwrap() / lane_bytes(lane(format))
    }

    /// Max absolute readback error for `format`.
    fn tolerance(format: Format) -> f32 {
        match lane(format) {
            Lane::Unorm8 => 2.0 / 255.0,
            Lane::Unorm16 => 1e-4,
            Lane::Half => 1e-3,
            Lane::Float => 1e-6,
        }
    }

    fn is_srgb(format: Format) -> bool {
        matches!(format, Format::Rgba8UnormSrgb | Format::Bgra8UnormSrgb)
    }

    fn is_bgra(format: Format) -> bool {
        matches!(format, Format::Bgra8Unorm | Format::Bgra8UnormSrgb)
    }

    fn half_to_f32(bits: u16) -> f32 {
        let exp = i32::from((bits >> 10) & 0x1f);
        let frac = f32::from(bits & 0x3ff);
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        if exp == 0 {
            sign * frac * 2f32.powi(-24)
        } else {
            sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15)
        }
    }

    /// f16 bits by truncating the mantissa: exact for normal test values.
    fn f32_to_half(v: f32) -> u16 {
        if v == 0.0 {
            return 0;
        }
        let bits = v.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let exp = ((bits >> 23) & 0xff) + 15 - 127;
        let frac = (bits >> 13) & 0x3ff;
        u16::try_from(sign | (exp << 10) | frac).unwrap()
    }

    fn srgb_to_linear(c: f32) -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }

    fn linear_to_srgb(c: f32) -> f32 {
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }

    fn decode_lane(lane: Lane, bytes: &[u8]) -> f32 {
        match lane {
            Lane::Unorm8 => f32::from(bytes[0]) / 255.0,
            Lane::Unorm16 => f32::from(u16::from_le_bytes(bytes.try_into().unwrap())) / 65535.0,
            Lane::Half => half_to_f32(u16::from_le_bytes(bytes.try_into().unwrap())),
            Lane::Float => f32::from_le_bytes(bytes.try_into().unwrap()),
        }
    }

    fn nearest_level(c: f32, max: u16) -> u16 {
        let dist = |level: u16| (f32::from(level) / f32::from(max) - c).abs();
        (0..=max)
            .min_by(|a, b| dist(*a).total_cmp(&dist(*b)))
            .unwrap()
    }

    fn encode_lane(lane: Lane, c: f32) -> Vec<u8> {
        match lane {
            Lane::Unorm8 => vec![u8::try_from(nearest_level(c, 255)).unwrap()],
            Lane::Unorm16 => nearest_level(c, 65535).to_le_bytes().to_vec(),
            Lane::Half => f32_to_half(c).to_le_bytes().to_vec(),
            Lane::Float => c.to_le_bytes().to_vec(),
        }
    }

    /// Linear RGBA of one texel. One-channel formats give (r, 0, 0, 1).
    fn decode(format: Format, texel: &[u8]) -> [f32; 4] {
        let lane = lane(format);
        let mut out = [0.0, 0.0, 0.0, 1.0];
        for (i, bytes) in texel.chunks_exact(lane_bytes(lane)).enumerate() {
            out[i] = decode_lane(lane, bytes);
        }
        if is_bgra(format) {
            out.swap(0, 2);
        }
        if is_srgb(format) {
            for c in &mut out[..3] {
                *c = srgb_to_linear(*c);
            }
        }
        out
    }

    fn encode(format: Format, rgba: [f32; 4]) -> Vec<u8> {
        let order = if is_bgra(format) {
            [2, 1, 0, 3]
        } else {
            [0, 1, 2, 3]
        };
        (0..channels(format))
            .flat_map(|i| {
                let mut c = rgba[order[i]];
                if is_srgb(format) && i < 3 {
                    c = linear_to_srgb(c);
                }
                encode_lane(lane(format), c)
            })
            .collect()
    }

    fn assert_texels(format: Format, got: &[[f32; 4]], want: &[[f32; 4]]) {
        let tol = tolerance(format);
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            for c in 0..channels(format) {
                assert!(
                    (g[c] - w[c]).abs() <= tol,
                    "{format:?} texel {i} channel {c}: got {g:?}, want {w:?}"
                );
            }
        }
    }

    fn render_target(device: &VulkanDevice, format: Format, w: u32, h: u32) -> TextureHandle {
        device
            .create_texture(TextureDesc {
                width: w,
                height: h,
                depth: 1,
                format,
                usage: TextureUsage::RENDER_TARGET
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap()
    }

    fn read_texels(
        device: &VulkanDevice,
        tex: TextureHandle,
        format: Format,
        w: u32,
        h: u32,
    ) -> Vec<[f32; 4]> {
        let row = w * format.bytes_per_texel();
        let len = u64::from(row * h);
        let buf = device.create_buffer(rw_desc(len)).unwrap();
        device
            .wait(
                device
                    .copy_texture_region_to_buffer(
                        tex,
                        TextureRegion::rect(0, 0, w, h),
                        buf,
                        0,
                        row,
                    )
                    .unwrap(),
                Duration::from_secs(5),
            )
            .unwrap();
        let raw = device.read_buffer(buf, 0, len).unwrap();
        device.destroy_buffer(buf);
        let texel = usize::try_from(format.bytes_per_texel()).unwrap();
        raw.chunks_exact(texel).map(|t| decode(format, t)).collect()
    }

    fn quad_pipeline(
        device: &VulkanDevice,
        fs: &zengpu_shader::ZslShader,
        format: Format,
        blend: Option<BlendState>,
    ) -> PipelineHandle {
        let vs_shader = device.create_shader(QUAD_VS.spirv_desc().unwrap()).unwrap();
        let fs_shader = device.create_shader(fs.spirv_desc().unwrap()).unwrap();
        let pipeline = device
            .create_graphics_pipeline(GraphicsPipelineDesc {
                vertex_shader: vs_shader,
                fragment_shader: fs_shader,
                vertex_layouts: &[],
                topology: PrimitiveTopology::TriangleList,
                color_targets: &[ColorTargetState { format, blend }],
                depth_format: None,
                depth: DepthState::default(),
                stencil: None,
                raster: RasterState::default(),
                samples: 1,
            })
            .unwrap();
        device.destroy_shader(vs_shader);
        device.destroy_shader(fs_shader);
        pipeline
    }

    fn draw_quad(
        device: &VulkanDevice,
        target: TextureHandle,
        load: LoadOp,
        pipeline: PipelineHandle,
        scalars: &[Scalar],
        (w, h): (u16, u16),
    ) {
        let mut cmd = device.create_command_list().unwrap();
        let color = [ColorAttachment {
            target: target.into(),
            load,
            store: true,
        }];
        cmd.begin_render_pass(&RenderPassDesc {
            color: &color,
            depth: None,
        });
        cmd.set_pipeline(pipeline);
        cmd.set_viewport_scissor(ViewportScissor {
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: f32::from(w),
                height: f32::from(h),
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: None,
        });
        cmd.bind(Bindings {
            scalars,
            ..Default::default()
        });
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        device.run_list(cmd).unwrap();
    }

    fn clear_round_trip(device: &VulkanDevice, format: Format) {
        let tex = render_target(device, format, 2, 2);
        let mut cmd = device.create_command_list().unwrap();
        let color = [ColorAttachment {
            target: tex.into(),
            load: LoadOp::Clear(CLEAR),
            store: true,
        }];
        cmd.begin_render_pass(&RenderPassDesc {
            color: &color,
            depth: None,
        });
        cmd.end_render_pass();
        device.run_list(cmd).unwrap();
        let got = read_texels(device, tex, format, 2, 2);
        assert_texels(format, &got, &[CLEAR; 4]);
        device.destroy_texture(tex);
    }

    fn blend_round_trip(device: &VulkanDevice, format: Format) {
        let tex = render_target(device, format, 2, 2);
        let pipeline = quad_pipeline(device, &HALF_RED_FS, format, Some(BlendState::ALPHA_BLEND));
        draw_quad(
            device,
            tex,
            LoadOp::clear_rgb(0.0, 0.0, 1.0),
            pipeline,
            &[],
            (2, 2),
        );
        let got = read_texels(device, tex, format, 2, 2);
        assert_texels(format, &got, &[[0.5, 0.0, 0.5, 1.0]; 4]);
        device.destroy_pipeline(pipeline);
        device.destroy_texture(tex);
    }

    fn sample_round_trip(device: &VulkanDevice, format: Format) {
        let src = device
            .create_texture(TextureDesc {
                width: 2,
                height: 1,
                depth: 1,
                format,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        let bytes: Vec<u8> = TEXELS.iter().flat_map(|t| encode(format, *t)).collect();
        device.upload_texture_data(src, &bytes).unwrap();
        let sampler = device
            .create_sampler(SamplerDesc {
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                mip_filter: FilterMode::Nearest,
                ..SamplerDesc::default()
            })
            .unwrap();
        let slot = device.bind_texture(src, sampler).unwrap();
        assert_eq!(device.bind_texture(src, sampler), Some(slot), "cached bind");

        let out_format = Format::Rgba32Float;
        let out = render_target(device, out_format, 2, 1);
        let pipeline = quad_pipeline(device, &SAMPLE_FS, out_format, None);
        draw_quad(
            device,
            out,
            LoadOp::Clear([0.0; 4]),
            pipeline,
            &[Scalar::U32(slot)],
            (2, 1),
        );
        let got = read_texels(device, out, out_format, 2, 1);
        assert_texels(format, &got, &TEXELS);
        device.destroy_pipeline(pipeline);
        device.destroy_texture(out);
        device.destroy_sampler(sampler);
        device.destroy_texture(src);
    }

    #[test]
    fn sampled_descriptor_cache_validates_handles_and_rebinds_reused_slots() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let texture = device.create_texture(tex_desc(TexDim::D2)).unwrap();
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        let slot = device.bind_texture(texture, sampler).unwrap();
        assert_eq!(device.bind_texture(texture, sampler), Some(slot));
        assert_eq!(
            device
                .textures
                .lock()
                .unwrap()
                .get(texture)
                .unwrap()
                .bound_sampler,
            Some(sampler)
        );
        device.destroy_sampler(sampler);
        assert_eq!(
            device.bind_texture(texture, sampler),
            None,
            "stale cached sampler"
        );
        let next_sampler = device
            .create_sampler(SamplerDesc {
                min_filter: FilterMode::Nearest,
                ..SamplerDesc::default()
            })
            .unwrap();
        assert_ne!(next_sampler, sampler);
        assert_eq!(device.bind_texture(texture, next_sampler), Some(slot));
        assert_eq!(
            device
                .textures
                .lock()
                .unwrap()
                .get(texture)
                .unwrap()
                .bound_sampler,
            Some(next_sampler)
        );
        device.destroy_texture(texture);
        assert_eq!(device.bind_texture(texture, next_sampler), None);
        let next_texture = device.create_texture(tex_desc(TexDim::D2)).unwrap();
        assert_eq!(next_texture.index(), texture.index(), "exercise slot reuse");
        assert!(
            device
                .textures
                .lock()
                .unwrap()
                .get(next_texture)
                .unwrap()
                .bound_sampler
                .is_none()
        );
        assert!(device.bind_texture(next_texture, next_sampler).is_some());
        device.destroy_texture(next_texture);
        device.destroy_sampler(next_sampler);
    }

    fn vulkan(dev: &TestDevice) -> &VulkanDevice {
        dev.dev
            .as_any()
            .downcast_ref::<VulkanDevice>()
            .expect("vulkan device")
    }

    #[test]
    fn colour_formats_clear_to_their_value() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        for &format in Format::ALL {
            if has_codec(format) && device.format_caps(format).render_target {
                clear_round_trip(device, format);
            }
        }
    }

    fn clear_attachment(target: TextureHandle) -> ColorAttachment {
        ColorAttachment {
            target: target.into(),
            load: LoadOp::Clear(CLEAR),
            store: true,
        }
    }

    #[test]
    fn too_many_color_attachments_fail_the_list() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let made: Vec<_> = (0..5)
            .map(|_| render_target(device, Format::Rgba8Unorm, 2, 2))
            .collect();
        let color: Vec<_> = made.iter().copied().map(clear_attachment).collect();
        let mut cmd = device.create_command_list().unwrap();
        cmd.begin_render_pass(&RenderPassDesc {
            color: &color,
            depth: None,
        });
        cmd.end_render_pass();
        assert!(device.run_list(cmd).is_err());
        for tex in made {
            device.destroy_texture(tex);
        }
    }

    #[test]
    fn commands_out_of_place_fail_the_list() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const NOOP: ZslShader = zsl_shader!(
            @workgroup_size(1)
            kernel noop(id: global_id) {}
        );
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let shader = device.create_shader(NOOP.spirv_desc().unwrap()).unwrap();
        let kernel = device
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [1, 1, 1],
            })
            .unwrap();
        let pool = device.create_query_pool(2).unwrap();
        let tex = render_target(device, Format::Rgba8Unorm, 2, 2);
        type Record<'a> = &'a dyn Fn(&mut VulkanCommandList);
        let check = |what: &str, in_pass: bool, record: Record<'_>| {
            let mut cmd = device.create_command_list().unwrap();
            if in_pass {
                cmd.begin_render_pass(&RenderPassDesc {
                    color: &[clear_attachment(tex)],
                    depth: None,
                });
            }
            record(&mut cmd);
            if in_pass {
                cmd.end_render_pass();
            }
            let submitted = device.run_list(cmd);
            assert!(
                matches!(
                    submitted,
                    Err(GpuError::InvalidUsage(UsageError::Recording(_)))
                ),
                "{what}: {submitted:?}"
            );
        };
        check("draw outside a pass", false, &|cmd| cmd.draw(0..3, 0..1));
        check("end without a pass", false, &|cmd| cmd.end_render_pass());
        check("pass left open", false, &|cmd| {
            cmd.begin_render_pass(&RenderPassDesc {
                color: &[clear_attachment(tex)],
                depth: None,
            });
        });
        check("draw without a pipeline", true, &|cmd| cmd.draw(0..3, 0..1));
        check("bind without a pipeline", true, &|cmd| {
            cmd.bind(Bindings::default());
        });
        check("dispatch in a pass", true, &|cmd| {
            cmd.dispatch(kernel, Bindings::default(), [1, 1, 1]);
        });
        check("reset in a pass", true, &|cmd| {
            cmd.reset_queries(pool, 0, 2);
        });
        check("reset past the pool", false, &|cmd| {
            cmd.reset_queries(pool, 1, 5);
        });
        check("timestamp past the pool", false, &|cmd| {
            cmd.write_timestamp(pool, 2);
        });
        device.destroy_pipeline(kernel);
        device.destroy_shader(shader);
        device.destroy_query_pool(pool);
        device.destroy_texture(tex);
    }

    #[test]
    fn attachments_of_different_sizes_fail_the_list() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let a = render_target(device, Format::Rgba8Unorm, 2, 2);
        let b = render_target(device, Format::Rgba8Unorm, 4, 4);
        let color = [clear_attachment(a), clear_attachment(b)];
        let mut cmd = device.create_command_list().unwrap();
        cmd.begin_render_pass(&RenderPassDesc {
            color: &color,
            depth: None,
        });
        cmd.end_render_pass();
        assert!(device.run_list(cmd).is_err());
        device.destroy_texture(a);
        device.destroy_texture(b);
    }

    #[test]
    fn nested_render_pass_fails_the_list() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let tex = render_target(device, Format::Rgba8Unorm, 2, 2);
        let color = [clear_attachment(tex)];
        let desc = RenderPassDesc {
            color: &color,
            depth: None,
        };
        let mut cmd = device.create_command_list().unwrap();
        cmd.begin_render_pass(&desc);
        cmd.begin_render_pass(&desc);
        cmd.end_render_pass();
        assert!(device.run_list(cmd).is_err());
        device.destroy_texture(tex);
    }

    fn clear_pass(device: &VulkanDevice, target: TextureHandle, load: LoadOp) -> VulkanCommandList {
        let mut cmd = device.create_command_list().unwrap();
        cmd.begin_render_pass(&RenderPassDesc {
            color: &[ColorAttachment {
                target: target.into(),
                load,
                store: true,
            }],
            depth: None,
        });
        cmd.end_render_pass();
        cmd
    }

    #[test]
    fn a_dropped_list_leaves_no_trace_on_its_target() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba8Unorm;
        let tex = render_target(device, format, 2, 2);
        drop(clear_pass(device, tex, LoadOp::Clear([1.0, 0.0, 0.0, 1.0])));
        device
            .run_list(clear_pass(device, tex, LoadOp::Clear(CLEAR)))
            .unwrap();
        assert_texels(format, &read_texels(device, tex, format, 2, 2), &[CLEAR; 4]);
        device.destroy_texture(tex);
    }

    #[test]
    fn lists_run_in_submit_order_whatever_order_they_were_recorded_in() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba8Unorm;
        let tex = render_target(device, format, 2, 2);
        let a = clear_pass(device, tex, LoadOp::Clear(CLEAR));
        let b = clear_pass(device, tex, LoadOp::Clear([0.0, 1.0, 0.0, 1.0]));
        device.run_list(b).unwrap();
        device.run_list(a).unwrap();
        assert_texels(format, &read_texels(device, tex, format, 2, 2), &[CLEAR; 4]);
        device.destroy_texture(tex);
    }

    /// Two lists recorded before either runs, both first using a never-drawn target: B's Load keeps
    /// what A cleared.
    #[test]
    fn load_on_a_never_drawn_target_keeps_the_earlier_lists_content() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba8Unorm;
        let tex = device
            .create_texture(TextureDesc {
                width: 2,
                height: 2,
                depth: 1,
                format,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        let a = clear_pass(device, tex, LoadOp::Clear(CLEAR));
        let b = clear_pass(device, tex, LoadOp::Load);
        device.run_list(a).unwrap();
        device.run_list(b).unwrap();
        assert_texels(format, &read_texels(device, tex, format, 2, 2), &[CLEAR; 4]);
        device.destroy_texture(tex);
    }

    #[test]
    fn passes_draw_into_one_level_of_one_layer() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba8Unorm;
        let tex = device
            .create_texture(TextureDesc {
                width: 4,
                height: 4,
                format,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                mip_levels: 2,
                array_layers: 2,
                ..tex_desc(TexDim::D2)
            })
            .unwrap();
        let parts = [
            (0, 0, [1.0, 0.0, 0.0, 1.0]),
            (1, 0, [0.0, 1.0, 0.0, 1.0]),
            (0, 1, [0.0, 0.0, 1.0, 1.0]),
            (1, 1, [1.0, 1.0, 0.0, 1.0]),
        ];
        let mut list = device.create_command_list().unwrap();
        for (level, layer, color) in parts {
            list.begin_render_pass(&RenderPassDesc {
                color: &[ColorAttachment {
                    target: Target::texture(tex, level, layer),
                    load: LoadOp::Clear(color),
                    store: true,
                }],
                depth: None,
            });
            list.end_render_pass();
        }
        device.run_list(list).unwrap();
        for (mip_level, layer, color) in parts {
            let side = 4 >> mip_level;
            let row = side * 4;
            let out = device
                .create_buffer(rw_desc(u64::from(row * side)))
                .unwrap();
            let region = TextureRegion {
                mip_level,
                layer,
                ..TextureRegion::rect(0, 0, side, side)
            };
            let copied = device
                .copy_texture_region_to_buffer(tex, region, out, 0, row)
                .unwrap();
            device.wait(copied, Duration::from_secs(5)).unwrap();
            let raw = device.read_buffer(out, 0, u64::from(row * side)).unwrap();
            let got: Vec<_> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|t| decode(format, t))
                .collect();
            assert_texels(format, &got, &vec![color; (side * side) as usize]);
            device.destroy_buffer(out);
        }
        device.destroy_texture(tex);
    }

    /// Each pass samples what the one before it drew, in one list.
    #[test]
    fn a_pass_samples_what_an_earlier_pass_drew() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba8Unorm;
        let made = [(); 2].map(|_| {
            device
                .create_texture(TextureDesc {
                    width: 2,
                    height: 2,
                    format,
                    usage: TextureUsage::RENDER_TARGET
                        | TextureUsage::SAMPLED
                        | TextureUsage::TRANSFER_SRC,
                    ..tex_desc(TexDim::D2)
                })
                .unwrap()
        });
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        let slots = made.map(|tex| device.bind_texture(tex, sampler).unwrap());
        let pipeline = quad_pipeline(device, &SAMPLE_FS, format, None);
        let mut list = device.create_command_list().unwrap();
        let pass = |target: TextureHandle, color| {
            [ColorAttachment {
                target: target.into(),
                load: LoadOp::Clear(color),
                store: true,
            }]
        };
        list.begin_render_pass(&RenderPassDesc {
            color: &pass(made[0], CLEAR),
            depth: None,
        });
        list.end_render_pass();
        // there and back, so the first one is drawn again after it was sampled
        for (from, to) in [(0, 1), (1, 0)] {
            list.begin_render_pass(&RenderPassDesc {
                color: &pass(made[to], [0.0; 4]),
                depth: None,
            });
            list.set_pipeline(pipeline);
            list.set_viewport_scissor(ViewportScissor {
                viewport: Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: 2.0,
                    height: 2.0,
                    min_depth: 0.0,
                    max_depth: 1.0,
                },
                scissor: None,
            });
            list.bind(Bindings {
                textures: &[slots[from]],
                scalars: &[Scalar::U32(slots[from])],
                ..Default::default()
            });
            list.draw(0..6, 0..1);
            list.end_render_pass();
        }
        device.run_list(list).unwrap();
        for tex in made {
            assert_texels(format, &read_texels(device, tex, format, 2, 2), &[CLEAR; 4]);
        }
        device.destroy_pipeline(pipeline);
        device.destroy_sampler(sampler);
        for tex in made {
            device.destroy_texture(tex);
        }
    }

    #[test]
    fn a_pass_samples_another_level_of_its_target() {
        const LEVEL_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            push P { slot: u32, level: f32 }
            fragment fs(@location(0) uv: f32x2, tex: textures, p: P) -> f32x4 {
                tex[p.slot].sample_level(uv, p.level)
            }
        );
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba8Unorm;
        let tex = device
            .create_texture(TextureDesc {
                width: 8,
                height: 8,
                format,
                usage: TextureUsage::RENDER_TARGET
                    | TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_SRC,
                mip_levels: 3,
                ..tex_desc(TexDim::D2)
            })
            .unwrap();
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        let slot = device.bind_texture(tex, sampler).unwrap();
        let pipeline = quad_pipeline(device, &LEVEL_FS, format, None);
        let mut list = device.create_command_list().unwrap();
        for level in 0..3u8 {
            let side = f32::from(8u8 >> level);
            list.begin_render_pass(&RenderPassDesc {
                color: &[ColorAttachment {
                    target: Target::texture(tex, u32::from(level), 0),
                    load: LoadOp::Clear(if level == 0 { CLEAR } else { [0.0; 4] }),
                    store: true,
                }],
                depth: None,
            });
            if level > 0 {
                list.set_pipeline(pipeline);
                list.set_viewport_scissor(ViewportScissor {
                    viewport: Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: side,
                        height: side,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    },
                    scissor: None,
                });
                list.bind(Bindings {
                    scalars: &[Scalar::U32(slot), Scalar::F32(f32::from(level - 1))],
                    ..Default::default()
                });
                list.draw(0..6, 0..1);
            }
            list.end_render_pass();
        }
        device.run_list(list).unwrap();
        let out = device.create_buffer(rw_desc(16)).unwrap();
        let region = TextureRegion {
            mip_level: 2,
            ..TextureRegion::rect(0, 0, 2, 2)
        };
        let copied = device
            .copy_texture_region_to_buffer(tex, region, out, 0, 8)
            .unwrap();
        device.wait(copied, Duration::from_secs(5)).unwrap();
        let raw = device.read_buffer(out, 0, 16).unwrap();
        let got: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| decode(format, t))
            .collect();
        assert_texels(format, &got, &[CLEAR; 4]);
        device.destroy_buffer(out);
        device.destroy_pipeline(pipeline);
        device.destroy_sampler(sampler);
        device.destroy_texture(tex);
    }

    #[test]
    fn a_target_that_can_not_be_drawn_into_fails_the_list() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let color = render_target(device, Format::Rgba8Unorm, 2, 2);
        let plain = device.create_texture(tex_desc(TexDim::D2)).unwrap();
        let gone = render_target(device, Format::Rgba8Unorm, 2, 2);
        device.destroy_texture(gone);
        let fails = |what: &str, color: &[Target], depth: Option<Target>| {
            let color: Vec<_> = color
                .iter()
                .map(|&target| ColorAttachment {
                    target,
                    load: LoadOp::Clear(CLEAR),
                    store: true,
                })
                .collect();
            let mut list = device.create_command_list().unwrap();
            list.begin_render_pass(&RenderPassDesc {
                color: &color,
                depth: depth.map(|target| zengpu_hal::DepthAttachment {
                    target,
                    load: LoadOp::clear_depth(1.0),
                    store: true,
                }),
            });
            list.end_render_pass();
            assert!(device.run_list(list).is_err(), "{what}");
        };
        fails("no RENDER_TARGET", &[plain.into()], None);
        fails("destroyed", &[gone.into()], None);
        fails("no such level", &[Target::texture(color, 1, 0)], None);
        fails("no such layer", &[Target::texture(color, 0, 1)], None);
        fails("the same one twice", &[color.into(), color.into()], None);
        fails("color as depth", &[], Some(color.into()));
        device.destroy_texture(color);
        device.destroy_texture(plain);
    }

    /// One indirect call with two draws, the second from instance 1: each instance covers its
    /// half of the target, so both halves show only if both draws ran from their own instance.
    #[test]
    fn one_indirect_call_runs_each_draw_from_its_first_instance() {
        use zengpu_hal::{Features, IndexFormat};

        const HALF_VS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            vertex vs(vi: vertex_index, ii: instance_index) -> f32x4 {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                f32x4(f32(ii) - 1.0 + corner.x, corner.y * 2.0 - 1.0, 0.0, 1.0)
            }
        );
        const RED_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            fragment fs() -> f32x4 { f32x4(1.0, 0.0, 0.0, 1.0) }
        );
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        if !device
            .capabilities()
            .features
            .contains(Features::MULTI_DRAW_INDIRECT)
        {
            return;
        }
        let format = Format::Rgba8Unorm;
        let tex = render_target(device, format, 2, 2);
        let vs = device.create_shader(HALF_VS.spirv_desc().unwrap()).unwrap();
        let fs = device.create_shader(RED_FS.spirv_desc().unwrap()).unwrap();
        let pipeline = device
            .create_graphics_pipeline(GraphicsPipelineDesc {
                vertex_shader: vs,
                fragment_shader: fs,
                vertex_layouts: &[],
                topology: PrimitiveTopology::TriangleList,
                color_targets: &[ColorTargetState {
                    format,
                    blend: None,
                }],
                depth_format: None,
                depth: DepthState::default(),
                stencil: None,
                raster: RasterState::default(),
                samples: 1,
            })
            .unwrap();
        let upload = |bytes: &[u8], usage| {
            let buffer = device
                .create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            device.write_buffer(buffer, 0, bytes).unwrap();
            buffer
        };
        let le =
            |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let indices = upload(&le(&[0, 1, 2, 3, 4, 5]), BufferUsage::INDEX);
        // index count, instance count, first index, base vertex, first instance
        let draws = upload(&le(&[6, 1, 0, 0, 0, 6, 1, 0, 0, 1]), BufferUsage::INDIRECT);
        let mut cmd = device.create_command_list().unwrap();
        cmd.begin_render_pass(&RenderPassDesc {
            color: &[ColorAttachment {
                target: tex.into(),
                load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
                store: true,
            }],
            depth: None,
        });
        cmd.set_pipeline(pipeline);
        cmd.set_viewport_scissor(ViewportScissor {
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: 2.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: None,
        });
        cmd.set_index_buffer(indices, 0, IndexFormat::U32);
        cmd.draw_indexed_indirect(draws, 0, 2, 0);
        cmd.end_render_pass();
        device.run_list(cmd).unwrap();
        let got = read_texels(device, tex, format, 2, 2);
        assert_texels(format, &got, &[[1.0, 0.0, 0.0, 1.0]; 4]);
        device.destroy_pipeline(pipeline);
        device.destroy_shader(vs);
        device.destroy_shader(fs);
        device.destroy_buffer(indices);
        device.destroy_buffer(draws);
        device.destroy_texture(tex);
    }

    /// The gpu decides how many indirect draws run: a count of 0 leaves the target clear, 1
    /// draws the quad.
    #[test]
    fn indirect_draws_run_as_many_times_as_the_count_buffer_says() {
        use zengpu_hal::{
            Features, IndexFormat, StepMode, VertexAttribute, VertexFormat, VertexLayout,
        };

        const POSITION_VS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            vertex vs(@location(0) at: f32x2) -> f32x4 { f32x4(at, 0.0, 1.0) }
        );
        const RED_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            fragment fs() -> f32x4 { f32x4(1.0, 0.0, 0.0, 1.0) }
        );
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        if !device
            .capabilities()
            .features
            .contains(Features::DRAW_INDIRECT_COUNT)
        {
            return;
        }
        let format = Format::Rgba8Unorm;
        let attrs = [VertexAttribute {
            location: 0,
            offset: 0,
            format: VertexFormat::Float32x2,
        }];
        let layouts = [VertexLayout {
            stride: 8,
            attributes: &attrs,
            step_mode: StepMode::Vertex,
        }];
        let vs = device
            .create_shader(POSITION_VS.spirv_desc().unwrap())
            .unwrap();
        let fs = device.create_shader(RED_FS.spirv_desc().unwrap()).unwrap();
        let pipeline = device
            .create_graphics_pipeline(GraphicsPipelineDesc {
                vertex_shader: vs,
                fragment_shader: fs,
                vertex_layouts: &layouts,
                topology: PrimitiveTopology::TriangleList,
                color_targets: &[ColorTargetState {
                    format,
                    blend: None,
                }],
                depth_format: None,
                depth: DepthState::default(),
                stencil: None,
                raster: RasterState::default(),
                samples: 1,
            })
            .unwrap();
        let upload = |bytes: &[u8], usage| {
            let buffer = device
                .create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            device.write_buffer(buffer, 0, bytes).unwrap();
            buffer
        };
        let le =
            |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let quad = [
            -1.0f32, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
        ];
        let vertex_bytes: Vec<u8> = quad.iter().flat_map(|v| v.to_le_bytes()).collect();
        let vertices = upload(&vertex_bytes, BufferUsage::VERTEX);
        let indices = upload(&le(&[0, 1, 2, 3, 4, 5]), BufferUsage::INDEX);
        // index count, instance count, first index, base vertex, first instance
        let draws = upload(&le(&[6, 1, 0, 0, 0, 6, 1, 0, 0, 0]), BufferUsage::INDIRECT);
        for (count, want) in [(0u32, [0.0, 0.0, 0.0, 1.0]), (1, [1.0, 0.0, 0.0, 1.0])] {
            let counts = upload(&le(&[count]), BufferUsage::INDIRECT);
            let tex = render_target(device, format, 2, 2);
            let mut cmd = device.create_command_list().unwrap();
            cmd.begin_render_pass(&RenderPassDesc {
                color: &[ColorAttachment {
                    target: tex.into(),
                    load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
                    store: true,
                }],
                depth: None,
            });
            cmd.set_pipeline(pipeline);
            cmd.set_viewport_scissor(ViewportScissor {
                viewport: Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: 2.0,
                    height: 2.0,
                    min_depth: 0.0,
                    max_depth: 1.0,
                },
                scissor: None,
            });
            cmd.set_vertex_buffer(0, vertices, 0);
            cmd.set_index_buffer(indices, 0, IndexFormat::U32);
            cmd.draw_indexed_indirect_count(draws, 0, counts, 0, 2, 0);
            cmd.end_render_pass();
            device.run_list(cmd).unwrap();
            let got = read_texels(device, tex, format, 2, 2);
            assert_texels(format, &got, &[want; 4]);
            device.destroy_texture(tex);
            device.destroy_buffer(counts);
        }
        device.destroy_pipeline(pipeline);
        device.destroy_shader(vs);
        device.destroy_shader(fs);
        for buffer in [vertices, indices, draws] {
            device.destroy_buffer(buffer);
        }
    }

    /// Two meshes in one vertex and one index buffer: the draw finds its own by the buffers'
    /// byte offsets, the 16 bit index width and the base vertex. Missing any of them it reads
    /// the junk vertices in front, which cover nothing.
    #[test]
    fn indexed_draws_find_their_mesh_by_offset_and_base_vertex() {
        use zengpu_hal::{IndexFormat, StepMode, VertexAttribute, VertexFormat, VertexLayout};

        const POSITION_VS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            vertex vs(@location(0) at: f32x2) -> f32x4 { f32x4(at, 0.0, 1.0) }
        );
        const RED_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            fragment fs() -> f32x4 { f32x4(1.0, 0.0, 0.0, 1.0) }
        );
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba8Unorm;
        let tex = render_target(device, format, 2, 2);
        let attrs = [VertexAttribute {
            location: 0,
            offset: 0,
            format: VertexFormat::Float32x2,
        }];
        let layouts = [VertexLayout {
            stride: 8,
            attributes: &attrs,
            step_mode: StepMode::Vertex,
        }];
        let vs = device
            .create_shader(POSITION_VS.spirv_desc().unwrap())
            .unwrap();
        let fs = device.create_shader(RED_FS.spirv_desc().unwrap()).unwrap();
        let pipeline = device
            .create_graphics_pipeline(GraphicsPipelineDesc {
                vertex_shader: vs,
                fragment_shader: fs,
                vertex_layouts: &layouts,
                topology: PrimitiveTopology::TriangleList,
                color_targets: &[ColorTargetState {
                    format,
                    blend: None,
                }],
                depth_format: None,
                depth: DepthState::default(),
                stencil: None,
                raster: RasterState::default(),
                samples: 1,
            })
            .unwrap();
        // four junk vertices at the middle, then a quad over the whole target
        let mut points = vec![0.0f32; 8];
        points.extend([
            -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
        ]);
        let vertex_bytes: Vec<u8> = points.iter().flat_map(|v| v.to_le_bytes()).collect();
        // two junk indices, then the quad's
        let index_bytes: Vec<u8> = [9u16, 9, 0, 1, 2, 3, 4, 5]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let upload = |bytes: &[u8], usage| {
            let buffer = device
                .create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            device.write_buffer(buffer, 0, bytes).unwrap();
            buffer
        };
        let vertices = upload(&vertex_bytes, BufferUsage::VERTEX);
        let indices = upload(&index_bytes, BufferUsage::INDEX);
        let mut cmd = device.create_command_list().unwrap();
        cmd.begin_render_pass(&RenderPassDesc {
            color: &[ColorAttachment {
                target: tex.into(),
                load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
                store: true,
            }],
            depth: None,
        });
        cmd.set_pipeline(pipeline);
        cmd.set_viewport_scissor(ViewportScissor {
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: 2.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: None,
        });
        // one junk vertex skipped by the offset, three by the base vertex
        cmd.set_vertex_buffer(0, vertices, 8);
        cmd.set_index_buffer(indices, 4, IndexFormat::U16);
        cmd.draw_indexed(0..6, 3, 0..1);
        cmd.end_render_pass();
        device.run_list(cmd).unwrap();
        let got = read_texels(device, tex, format, 2, 2);
        assert_texels(format, &got, &[[1.0, 0.0, 0.0, 1.0]; 4]);
        device.destroy_pipeline(pipeline);
        device.destroy_shader(vs);
        device.destroy_shader(fs);
        device.destroy_buffer(vertices);
        device.destroy_buffer(indices);
        device.destroy_texture(tex);
    }

    /// Draws a full 4x4 quad, then the top-left 2x2 quad again, with `fs` writing a counter per
    /// pixel into slot 0 of `buffers`. Returns the 16 counters, row by row.
    fn overdraw_counts(
        dev: &VulkanDevice,
        fs: &zengpu_shader::ZslShader,
        inputs: &[BufferHandle],
    ) -> Vec<u32> {
        let format = Format::Rgba8Unorm;
        let tex = render_target(dev, format, 4, 4);
        let pipeline = quad_pipeline(dev, fs, format, None);
        let counter = dev
            .create_buffer(BufferDesc {
                size: 64,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        dev.write_buffer(counter, 0, &[0; 64]).unwrap();
        let mut slots = vec![counter.index()];
        slots.extend(inputs.iter().map(|b| b.index()));
        let mut cmd = dev.create_command_list().unwrap();
        let color = [ColorAttachment {
            target: tex.into(),
            load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
            store: true,
        }];
        cmd.begin_render_pass(&RenderPassDesc {
            color: &color,
            depth: None,
        });
        cmd.set_pipeline(pipeline);
        for side in [4.0, 2.0] {
            cmd.set_viewport_scissor(ViewportScissor {
                viewport: Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: side,
                    height: side,
                    min_depth: 0.0,
                    max_depth: 1.0,
                },
                scissor: None,
            });
            cmd.bind(Bindings {
                buffers: &slots,
                scalars: &[Scalar::U32(4)],
                ..Default::default()
            });
            cmd.draw(0..6, 0..1);
        }
        cmd.end_render_pass();
        dev.run_list(cmd).unwrap();
        let raw = dev.read_buffer(counter, 0, 64).unwrap();
        dev.destroy_buffer(counter);
        dev.destroy_pipeline(pipeline);
        dev.destroy_texture(tex);
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_ne_bytes(*word))
            .collect()
    }

    /// The overdraw counts `overdraw_counts` should give: two in the top-left 2x2, one elsewhere.
    fn overdraw_want() -> Vec<u32> {
        (0..16)
            .map(|i| if i % 4 < 2 && i / 4 < 2 { 2 } else { 1 })
            .collect()
    }

    #[test]
    fn fragment_atomics_count_overdraw_into_a_u32_buffer() {
        const COUNT_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            push P { width: u32 }
            fragment fs(pos: frag_coord, hits: device mut buffer<u32>, p: P) -> f32x4 {
                let at = u32(pos.y) * p.width + u32(pos.x)
                atomic_add(hits, at, 1u)
                f32x4(1.0, 0.0, 0.0, 1.0)
            }
        );
        let Some(device) = try_graphics_device() else {
            return;
        };
        let dev = vulkan(&device);
        assert!(
            dev.capabilities()
                .features
                .contains(Features::GRAPHICS_STORES)
        );
        assert_eq!(overdraw_counts(dev, &COUNT_FS, &[]), overdraw_want());
    }

    #[test]
    fn fragment_atomics_add_signed_steps_into_an_i32_buffer() {
        const COUNT_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            push P { width: u32 }
            fragment fs(pos: frag_coord, hits: device mut buffer<i32>, step: device buffer<i32>, p: P) -> f32x4 {
                let at = u32(pos.y) * p.width + u32(pos.x)
                atomic_add(hits, at, step[0])
                f32x4(1.0, 0.0, 0.0, 1.0)
            }
        );
        let Some(device) = try_graphics_device() else {
            return;
        };
        let dev = vulkan(&device);
        let step = dev
            .create_buffer(BufferDesc {
                size: 4,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        dev.write_buffer(step, 0, &(-1i32).to_ne_bytes()).unwrap();
        // each pixel gets -1 per fragment: -2 in the top-left 2x2, -1 elsewhere
        let got = overdraw_counts(dev, &COUNT_FS, &[step]);
        let want: Vec<u32> = overdraw_want()
            .into_iter()
            .map(|n| (-(n as i32)) as u32)
            .collect();
        assert_eq!(got, want);
        dev.destroy_buffer(step);
    }

    /// Draws `(side, depth, id)` quads over a 4x4 target. `side` is the viewport edge from the
    /// corner. Each fragment does `atomic_max` of `(depth << 32) | id` into its pixel's u64 slot,
    /// and this returns the 16 slots, row by row.
    fn visibility_winners(
        dev: &VulkanDevice,
        fs: &zengpu_shader::ZslShader,
        draws: &[(f32, u32, u32)],
    ) -> Vec<u64> {
        let format = Format::Rgba8Unorm;
        let tex = render_target(dev, format, 4, 4);
        let pipeline = quad_pipeline(dev, fs, format, None);
        let vis = dev
            .create_buffer(BufferDesc {
                size: 16 * 8,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        dev.write_buffer(vis, 0, &[0; 16 * 8]).unwrap();
        let mut cmd = dev.create_command_list().unwrap();
        let color = [ColorAttachment {
            target: tex.into(),
            load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
            store: true,
        }];
        cmd.begin_render_pass(&RenderPassDesc {
            color: &color,
            depth: None,
        });
        cmd.set_pipeline(pipeline);
        for &(side, depth, id) in draws {
            cmd.set_viewport_scissor(ViewportScissor {
                viewport: Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: side,
                    height: side,
                    min_depth: 0.0,
                    max_depth: 1.0,
                },
                scissor: None,
            });
            cmd.bind(Bindings {
                buffers: &[vis.index()],
                scalars: &[Scalar::U32(4), Scalar::U32(depth), Scalar::U32(id)],
                ..Default::default()
            });
            cmd.draw(0..6, 0..1);
        }
        cmd.end_render_pass();
        dev.run_list(cmd).unwrap();
        let raw = dev.read_buffer(vis, 0, 16 * 8).unwrap();
        dev.destroy_buffer(vis);
        dev.destroy_pipeline(pipeline);
        dev.destroy_texture(tex);
        raw.as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_ne_bytes(*word))
            .collect()
    }

    #[test]
    fn fragment_u64_atomic_max_keeps_the_deepest_then_highest_id_per_pixel() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const VIS_FS: ZslShader = zsl_shader!(
            push P { width: u32, depth: u32, id: u32 }
            fragment fs(pos: frag_coord, vis: device mut buffer<u64>, p: P) -> f32x4 {
                let at = u32(pos.y) * p.width + u32(pos.x)
                atomic_max(vis, at, (u64(p.depth) << 32) | u64(p.id))
                f32x4(1.0, 0.0, 0.0, 1.0)
            }
        );
        let Some(device) = try_graphics_device() else {
            return;
        };
        let dev = vulkan(&device);
        if !dev.capabilities().features.contains(Features::ATOMIC_U64) {
            // MoltenVK on M1 and older mobile GPUs have no 64-bit atomics
            return;
        }
        // Full quad at depth 5 with id 4, top-left 2x2 at depth 9 with id 2, full quad at depth 5
        // with id 1. The 2x2 wins where it covers, since depth sits above id in the packed value.
        let got = visibility_winners(dev, &VIS_FS, &[(4.0, 5, 4), (2.0, 9, 2), (4.0, 5, 1)]);
        let deep = (9u64 << 32) | 2;
        let near = (5u64 << 32) | 4;
        let want: Vec<u64> = (0..16)
            .map(|i| if i % 4 < 2 && i / 4 < 2 { deep } else { near })
            .collect();
        assert_eq!(got, want);
        println!("u64 visibility winners on the GPU: {got:x?}");
    }

    #[test]
    fn compute_u64_atomic_max_reads_back_the_packed_winner() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const PACK: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel pack(best: device mut buffer<u64>, depth: device buffer<u32>, id: global_id) {
                let packed = (u64(depth[id.x]) << 32) | u64(id.x)
                atomic_max(best, 0, packed)
                atomic_add(best, 1, 1u64)
            }
        );
        let Some(dev) = try_device() else {
            return;
        };
        if !dev.capabilities().features.contains(Features::ATOMIC_U64) {
            // MoltenVK on M1 and older mobile GPUs have no 64-bit atomics
            return;
        }
        let n: u32 = 256;
        let depth: Vec<u32> = (0..n).map(|i| (i * 73 + 11) % 251).collect();
        let depth_bytes: Vec<u8> = depth.iter().flat_map(|d| d.to_ne_bytes()).collect();
        let best = dev
            .create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        dev.write_buffer(best, 0, &[0; 16]).unwrap();
        let input = dev
            .create_buffer(BufferDesc {
                size: u64::from(n) * 4,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        dev.write_buffer(input, 0, &depth_bytes).unwrap();
        let shader = dev.create_shader(PACK.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &[best.index(), input.index()],
                ..Default::default()
            },
            [n / 64, 1, 1],
        )
        .unwrap();
        let raw = dev.read_buffer(best, 0, 16).unwrap();
        let words: Vec<u64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_ne_bytes(*word))
            .collect();
        let want = depth
            .iter()
            .zip(0u64..)
            .map(|(&d, i)| (u64::from(d) << 32) | i)
            .max()
            .unwrap();
        assert_eq!(words, vec![want, u64::from(n)]);
        println!("u64 compute winner on the GPU: {:#x}", words[0]);
        dev.destroy_buffer(best);
        dev.destroy_buffer(input);
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
    }

    #[test]
    fn the_gpu_writes_the_marks_it_reached() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let marks = &device.inner.marks;
        let Some(written) = &marks.written else {
            return;
        };
        let mut list = device.create_command_list().unwrap();
        list.insert_debug_label("sky");
        list.insert_debug_label("water");
        device.run_list(list).unwrap();
        assert_eq!(written.reached().map(|at| marks.label(at)), ["water"; 2]);
    }

    /// A stale handle fails the submit and what follows it records nothing.
    #[test]
    fn a_stale_handle_fails_the_submit() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let buffer = device
            .create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::VERTEX,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        device.destroy_buffer(buffer);
        let mut list = device.create_command_list().unwrap();
        list.set_vertex_buffer(0, buffer, 0);
        list.draw(0..3, 0..1);
        let submitted = device.run_list(list);
        assert!(
            matches!(
                submitted,
                Err(GpuError::InvalidUsage(UsageError::StaleHandle { .. }))
            ),
            "{submitted:?}"
        );
        let list = device.create_command_list().unwrap();
        device.run_list(list).unwrap();
    }

    /// A resource destroyed while a list holds it keeps its native object until the list is gone
    /// and its work is done, whether the list was submitted or dropped.
    #[test]
    fn resources_destroyed_under_an_open_list_outlive_its_submit() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let make = || {
            device
                .create_buffer(BufferDesc {
                    size: 16,
                    usage: BufferUsage::VERTEX,
                    memory: MemoryUsage::Upload,
                })
                .unwrap()
        };
        let (submitted, dropped) = (make(), make());
        let pool = device.create_query_pool(2).unwrap();

        let mut list = device.create_command_list().unwrap();
        list.set_vertex_buffer(0, submitted, 0);
        list.write_timestamp(pool, 0);
        device.destroy_buffer(submitted);
        device.destroy_query_pool(pool);
        {
            let lifetime = device.queues.lifetime.lock().unwrap();
            assert_eq!(lifetime.held.len(), 2);
            assert!(lifetime.deferred.is_empty());
        }
        // the native objects are valid, so the recorded work is safe to run
        let point = device.submit_list(list, &[]).unwrap();
        {
            let lifetime = device.queues.lifetime.lock().unwrap();
            assert!(lifetime.held.is_empty() && lifetime.open.is_empty());
            assert_eq!(lifetime.deferred.len(), 2);
        }
        device.wait(point, Duration::from_secs(5)).unwrap();
        device.wait_idle().unwrap();
        assert!(device.queues.lifetime.lock().unwrap().deferred.is_empty());

        let mut list = device.create_command_list().unwrap();
        list.set_vertex_buffer(0, dropped, 0);
        device.destroy_buffer(dropped);
        assert_eq!(device.queues.lifetime.lock().unwrap().held.len(), 1);
        drop(list);
        device.wait_idle().unwrap();
        let lifetime = device.queues.lifetime.lock().unwrap();
        assert!(lifetime.held.is_empty() && lifetime.deferred.is_empty());
    }

    /// A buffer a submitted list binds stays busy until the list is waited on. A list dropped
    /// before its submit marks nothing.
    #[test]
    fn a_submitted_list_keeps_its_buffers_busy_until_it_finishes() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let make = || {
            device
                .create_buffer(BufferDesc {
                    size: 16,
                    usage: BufferUsage::VERTEX | BufferUsage::INDEX,
                    memory: MemoryUsage::Upload,
                })
                .unwrap()
        };
        let (vertex, index, dropped) = (make(), make(), make());

        let mut list = device.create_command_list().unwrap();
        list.set_vertex_buffer(0, dropped, 0);
        drop(list);
        assert!(!device.buffer_busy(dropped));

        let mut list = device.create_command_list().unwrap();
        list.set_vertex_buffer(0, vertex, 0);
        list.set_index_buffer(index, 0, zengpu_hal::IndexFormat::U16);
        let point = device.submit_list(list, &[]).unwrap();
        // nothing has looked at the queue since, so the point is still open here
        let used = |buffer: BufferHandle| device.queues.open_use(buffer.index(), super::Lane::Main);
        assert_eq!(used(vertex), Some(point));
        assert_eq!(used(index), Some(point));
        assert_eq!(used(dropped), None);

        device.wait(point, Duration::from_secs(5)).unwrap();
        assert!(!device.buffer_busy(vertex));
        assert!(!device.buffer_busy(index));
        for buffer in [vertex, index, dropped] {
            device.destroy_buffer(buffer);
        }
    }

    /// A mapped buffer a pending list still reads takes a queued write, not a refusal.
    #[test]
    fn queued_writes_reach_a_busy_mapped_buffer() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let vertex = device
            .create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::VERTEX | BufferUsage::READBACK,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let mut list = device.create_command_list().unwrap();
        list.set_vertex_buffer(0, vertex, 0);
        let point = device.submit_list(list, &[]).unwrap();
        let data: Vec<u8> = (1..=16).collect();
        let write = device.submit_write_buffer(vertex, 0, &data).unwrap();
        device.wait(write, Duration::from_secs(5)).unwrap();
        device.wait(point, Duration::from_secs(5)).unwrap();
        assert_eq!(device.read_buffer(vertex, 0, 16).unwrap(), data);
        device.destroy_buffer(vertex);
    }

    #[test]
    fn only_writes_that_wait_are_counted() {
        let Some(dev) = try_device() else { return };
        let device = vulkan(&dev);
        let buffer = |size, memory| {
            let usage =
                BufferUsage::READBACK | BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST;
            let desc = BufferDesc {
                size,
                usage,
                memory,
            };
            device.create_buffer(desc).unwrap()
        };
        let copy = |src, dst, len| Op::Copy(zengpu_hal::BufferCopyOp::new(src, dst, len));
        let small = buffer(16, MemoryUsage::Upload);
        let copied = buffer(16, MemoryUsage::Readback);
        let [a, b] = [(); 2].map(|()| buffer(64 << 20, MemoryUsage::GpuOnly));
        device.write_buffer(small, 0, &[1; 16]).unwrap();
        assert_eq!(device.upload_stats().write_waits, 0);

        // long copies keep `small` in use, its own copy runs last
        let mut ops = vec![copy(a, b, 64 << 20); 200];
        ops.push(copy(small, copied, 16));
        device.submit(Queue::Main, &ops, &[]).unwrap();
        device.write_buffer(small, 0, &[2; 16]).unwrap();
        assert_eq!(device.upload_stats().write_waits, 1);
        assert_eq!(device.read_buffer(copied, 0, 16).unwrap(), [1; 16]);
        device.write_buffer(small, 0, &[3; 16]).unwrap();
        assert_eq!(device.upload_stats().write_waits, 1);
        for buffer in [small, copied, a, b] {
            device.destroy_buffer(buffer);
        }
    }

    /// A list dropped without a submit gives its buffer back, so no new command pool is made.
    #[test]
    fn dropped_lists_reuse_their_command_buffer() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        for _ in 0..8 {
            drop(device.create_command_list().unwrap());
        }
        assert_eq!(device.queues.pool(super::Lane::Main).pool_count(), 1);
    }

    fn storage_buffer(device: &VulkanDevice) -> BufferHandle {
        device
            .create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::Upload,
            })
            .unwrap()
    }

    #[test]
    fn checked_bindings_reject_stale_foreign_and_unfit_handles() {
        use zengpu_hal::CheckedBindings;

        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let buffer = storage_buffer(device);
        let texture = device.create_texture(tex_desc(TexDim::D2)).unwrap();
        let ok = CheckedBindings::new()
            .buffer(buffer)
            .texture(texture)
            .scalar(Scalar::U32(7));
        let bindings = ok.check(device).unwrap();
        assert_eq!(bindings.buffers, [buffer.index()]);
        assert_eq!(bindings.textures, [texture.index()]);
        assert_eq!(bindings.scalars, [Scalar::U32(7)]);

        // sampled only, so not a storage image
        let as_image = CheckedBindings::new().image(texture);
        assert!(matches!(
            as_image.check(device),
            Err(GpuError::InvalidUsage(UsageError::MissingUsage { .. }))
        ));
        let vertex_only = device
            .create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::VERTEX,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        assert!(matches!(
            CheckedBindings::new().buffer(vertex_only).check(device),
            Err(GpuError::InvalidUsage(UsageError::MissingUsage { .. }))
        ));

        if let Some(other) = VulkanInstance::new()
            .ok()
            .and_then(|i| i.request_vulkan_adapter())
            .and_then(|a| a.open_headless(DeviceRequest::default()).ok())
        {
            let foreign = storage_buffer(&other);
            assert!(matches!(
                CheckedBindings::new().buffer(foreign).check(device),
                Err(GpuError::InvalidUsage(UsageError::StaleHandle { .. }))
            ));
            other.destroy_buffer(foreign);
        }

        device.destroy_buffer(buffer);
        assert!(matches!(
            ok.check(device),
            Err(GpuError::InvalidUsage(UsageError::StaleHandle { .. }))
        ));
        let buffer = storage_buffer(device);
        device.destroy_texture(texture);
        let rebuilt = CheckedBindings::new().buffer(buffer).texture(texture);
        assert!(matches!(
            rebuilt.check(device),
            Err(GpuError::InvalidUsage(UsageError::StaleHandle { .. }))
        ));
        device.destroy_buffer(buffer);
        device.destroy_buffer(vertex_only);
    }

    /// Records a draw that binds `bindings` between `bind_checked` and the `after` step.
    fn submit_checked(
        device: &VulkanDevice,
        bindings: &zengpu_hal::CheckedBindings,
        after: impl FnOnce(),
    ) -> Result<()> {
        let format = Format::Rgba8Unorm;
        let out = render_target(device, format, 2, 2);
        let pipeline = quad_pipeline(device, &HALF_RED_FS, format, None);
        let mut cmd = device.create_command_list().unwrap();
        cmd.begin_render_pass(&RenderPassDesc {
            color: &[ColorAttachment {
                target: out.into(),
                load: LoadOp::Clear([0.0; 4]),
                store: true,
            }],
            depth: None,
        });
        cmd.set_pipeline(pipeline);
        cmd.bind_checked(bindings);
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        after();
        let submitted = device.run_list(cmd);
        device.destroy_pipeline(pipeline);
        device.destroy_texture(out);
        submitted
    }

    #[test]
    fn a_stale_checked_bind_fails_the_submit() {
        use zengpu_hal::CheckedBindings;

        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let buffer = storage_buffer(device);
        let bindings = CheckedBindings::new().buffer(buffer);
        submit_checked(device, &bindings, || {}).unwrap();

        // gone before the bind
        device.destroy_buffer(buffer);
        let submitted = submit_checked(device, &bindings, || {});
        assert!(
            matches!(
                submitted,
                Err(GpuError::InvalidUsage(UsageError::StaleHandle { .. }))
            ),
            "{submitted:?}"
        );

        // gone between the bind and the submit
        let buffer = storage_buffer(device);
        let bindings = CheckedBindings::new().buffer(buffer);
        let submitted = submit_checked(device, &bindings, || device.destroy_buffer(buffer));
        assert!(
            matches!(
                submitted,
                Err(GpuError::InvalidUsage(UsageError::StaleHandle { .. }))
            ),
            "{submitted:?}"
        );
    }

    #[test]
    fn rendered_and_uploaded_texels_survive_readback_and_load() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba8Unorm;
        let pass = |target: TextureHandle, load| {
            let mut cmd = device.create_command_list().unwrap();
            cmd.begin_render_pass(&RenderPassDesc {
                color: &[ColorAttachment {
                    target: target.into(),
                    load,
                    store: true,
                }],
                depth: None,
            });
            cmd.end_render_pass();
            device.run_list(cmd).unwrap();
        };

        let drawn = render_target(device, format, 2, 2);
        pass(drawn, LoadOp::Clear(CLEAR));
        let got = read_texels(device, drawn, format, 2, 2);
        assert_texels(format, &got, &[CLEAR; 4]);
        pass(drawn, LoadOp::Load);
        let got = read_texels(device, drawn, format, 2, 2);
        assert_texels(format, &got, &[CLEAR; 4]);
        device.destroy_texture(drawn);

        let tex = device
            .create_texture(TextureDesc {
                width: 2,
                height: 2,
                depth: 1,
                format,
                usage: TextureUsage::RENDER_TARGET
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        device.upload_texture_data(tex, &[255u8; 16]).unwrap();
        pass(tex, LoadOp::Load);
        let got = read_texels(device, tex, format, 2, 2);
        assert_texels(format, &got, &[[1.0; 4]; 4]);
        device.destroy_texture(tex);
    }

    #[test]
    fn colour_formats_alpha_blend() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        for &format in Format::ALL {
            let caps = device.format_caps(format);
            if has_codec(format) && caps.render_target && caps.blendable {
                blend_round_trip(device, format);
            }
        }
    }

    #[test]
    fn a_depth_texture_is_drawn_then_sampled_every_frame() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        if !device.format_caps(Format::Rgba32Float).render_target {
            return;
        }
        let depth = device
            .create_texture(TextureDesc {
                width: 2,
                height: 1,
                depth: 1,
                format: Format::Depth32Float,
                usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        let sampler = device
            .create_sampler(SamplerDesc {
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                mip_filter: FilterMode::Nearest,
                ..SamplerDesc::default()
            })
            .unwrap();
        let slot = device.bind_texture(depth, sampler).unwrap();
        let out = render_target(device, Format::Rgba32Float, 2, 1);
        let pipeline = quad_pipeline(device, &SAMPLE_FS, Format::Rgba32Float, None);
        // the second frame draws over a texture the first one sampled
        for value in [0.25_f32, 0.75] {
            let mut cmd = device.create_command_list().unwrap();
            cmd.begin_render_pass(&RenderPassDesc {
                color: &[],
                depth: Some(zengpu_hal::DepthAttachment {
                    target: depth.into(),
                    load: LoadOp::clear_depth(value),
                    store: true,
                }),
            });
            cmd.end_render_pass();
            device.run_list(cmd).unwrap();
            draw_quad(
                device,
                out,
                LoadOp::Clear([0.0; 4]),
                pipeline,
                &[Scalar::U32(slot)],
                (2, 1),
            );
            let got = read_texels(device, out, Format::Rgba32Float, 2, 1);
            for texel in got {
                assert!((texel[0] - value).abs() < 1e-6, "{texel:?} for {value}");
            }
        }
        device.destroy_pipeline(pipeline);
        device.destroy_texture(out);
        device.destroy_sampler(sampler);
        device.destroy_texture(depth);
    }

    /// Depth-writing pipeline: the vertex stage sets z from a push scalar, and the fragment
    /// writes a colour nobody reads.
    fn depth_pipeline(device: &VulkanDevice) -> PipelineHandle {
        let vs = device
            .create_shader(DEPTH_VS.spirv_desc().unwrap())
            .unwrap();
        let fs = device
            .create_shader(HALF_RED_FS.spirv_desc().unwrap())
            .unwrap();
        let pipeline = device
            .create_graphics_pipeline(GraphicsPipelineDesc {
                vertex_shader: vs,
                fragment_shader: fs,
                vertex_layouts: &[],
                topology: PrimitiveTopology::TriangleList,
                color_targets: &[ColorTargetState {
                    format: Format::Rgba32Float,
                    blend: None,
                }],
                depth_format: Some(Format::Depth32Float),
                depth: DepthState {
                    test: true,
                    write: true,
                    compare: zengpu_hal::CompareFn::Always,
                },
                stencil: None,
                raster: RasterState::default(),
                samples: 1,
            })
            .unwrap();
        device.destroy_shader(vs);
        device.destroy_shader(fs);
        pipeline
    }

    /// Depths 0.2, 0.4, 0.6, 0.8 in a 2x2 map. Centres compare per texel, the middle blends the
    /// four results. `LessEqual` passes where the reference is at most the stored depth.
    #[test]
    fn a_depth_texture_is_compared_with_linear_filtering() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        if !device.format_caps(Format::Rgba32Float).render_target {
            return;
        }
        let depth = device
            .create_texture(TextureDesc {
                width: 2,
                height: 2,
                depth: 1,
                format: Format::Depth32Float,
                usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        let dummy = render_target(device, Format::Rgba32Float, 2, 2);
        let pipeline = depth_pipeline(device);
        let texels = [(0, 0, 0.2_f32), (1, 0, 0.4), (0, 1, 0.6), (1, 1, 0.8)];
        for (i, &(x, y, z)) in texels.iter().enumerate() {
            let load = if i == 0 {
                LoadOp::clear_depth(1.0)
            } else {
                LoadOp::Load
            };
            let mut cmd = device.create_command_list().unwrap();
            cmd.begin_render_pass(&RenderPassDesc {
                color: &[ColorAttachment {
                    target: dummy.into(),
                    load: LoadOp::Load,
                    store: true,
                }],
                depth: Some(zengpu_hal::DepthAttachment {
                    target: depth.into(),
                    load,
                    store: true,
                }),
            });
            cmd.set_pipeline(pipeline);
            cmd.set_viewport_scissor(ViewportScissor {
                viewport: Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: 2.0,
                    height: 2.0,
                    min_depth: 0.0,
                    max_depth: 1.0,
                },
                scissor: Some(zengpu_hal::Rect {
                    x: x as f32,
                    y: y as f32,
                    width: 1.0,
                    height: 1.0,
                }),
            });
            cmd.bind(Bindings {
                scalars: &[Scalar::F32(z)],
                ..Default::default()
            });
            cmd.draw(0..6, 0..1);
            cmd.end_render_pass();
            device.run_list(cmd).unwrap();
        }

        let sampler = device
            .create_sampler(SamplerDesc {
                compare: Some(zengpu_hal::CompareFn::LessEqual),
                ..SamplerDesc::default()
            })
            .unwrap();
        let slot = device.bind_texture(depth, sampler).unwrap();
        let centres = render_target(device, Format::Rgba32Float, 2, 2);
        let middle = render_target(device, Format::Rgba32Float, 1, 1);
        let fs = quad_pipeline(device, &COMPARE_FS, Format::Rgba32Float, None);
        let cases = [
            (0.1_f32, [1.0_f32, 1.0, 1.0, 1.0], 1.0_f32),
            (0.5, [0.0, 0.0, 1.0, 1.0], 0.5),
            (0.9, [0.0; 4], 0.0),
        ];
        for (dref, want_centres, want_middle) in cases {
            let scalars = [Scalar::U32(slot), Scalar::F32(dref)];
            draw_quad(
                device,
                centres,
                LoadOp::Clear([0.0; 4]),
                fs,
                &scalars,
                (2, 2),
            );
            let got = read_texels(device, centres, Format::Rgba32Float, 2, 2);
            for (texel, want) in got.iter().zip(want_centres) {
                assert!(
                    (texel[0] - want).abs() < 1e-3,
                    "centre {texel:?} for ref {dref}, want {want}"
                );
            }
            draw_quad(
                device,
                middle,
                LoadOp::Clear([0.0; 4]),
                fs,
                &scalars,
                (1, 1),
            );
            let got = read_texels(device, middle, Format::Rgba32Float, 1, 1);
            assert!(
                (got[0][0] - want_middle).abs() < 1e-3,
                "middle {:?} for ref {dref}, want {want_middle}",
                got[0]
            );
        }

        device.destroy_pipeline(fs);
        device.destroy_pipeline(pipeline);
        device.destroy_texture(centres);
        device.destroy_texture(middle);
        device.destroy_texture(dummy);
        device.destroy_sampler(sampler);
        device.destroy_texture(depth);
    }

    #[test]
    fn colour_formats_sample_nearest() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        if !device.format_caps(Format::Rgba32Float).render_target {
            return;
        }
        for &format in Format::ALL {
            if has_codec(format) && device.format_caps(format).sampled {
                sample_round_trip(device, format);
            }
        }
    }

    /// Bits of a power-of-two `[r, g, b]` (or zero) in `R11G11B10Float`.
    fn pack_r11g11b10(rgb: [f32; 3]) -> u32 {
        let field = |v: f32, mant: u32| {
            if v == 0.0 {
                0
            } else {
                ((v.log2() as i32 + 15) as u32) << mant
            }
        };
        field(rgb[0], 6) | (field(rgb[1], 6) << 11) | (field(rgb[2], 5) << 22)
    }

    fn plain_texture(device: &VulkanDevice, format: Format, w: u32, h: u32) -> TextureHandle {
        device
            .create_texture(TextureDesc {
                width: w,
                height: h,
                depth: 1,
                format,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap()
    }

    #[test]
    fn r11g11b10_and_rg16_read_back_known_texels() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let packed: Vec<u8> = [[1.0, 0.5, 2.0], [0.0, 0.25, 1.0]]
            .iter()
            .flat_map(|rgb| pack_r11g11b10(*rgb).to_le_bytes())
            .collect();
        let tex = plain_texture(device, Format::R11G11B10Float, 2, 1);
        device.upload_texture_data(tex, &packed).unwrap();
        let buf = device.create_buffer(rw_desc(8)).unwrap();
        device
            .wait(
                device
                    .copy_texture_region_to_buffer(tex, TextureRegion::rect(0, 0, 2, 1), buf, 0, 8)
                    .unwrap(),
                Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(device.read_buffer(buf, 0, 8).unwrap(), packed);
        device.destroy_buffer(buf);
        device.destroy_texture(tex);

        let texels = [[0.25, 0.5, 0.0, 1.0], [1.0, 0.75, 0.0, 1.0]];
        let bytes: Vec<u8> = texels
            .iter()
            .flat_map(|t| encode(Format::Rg16Float, *t))
            .collect();
        let tex = plain_texture(device, Format::Rg16Float, 2, 1);
        device.upload_texture_data(tex, &bytes).unwrap();
        let got = read_texels(device, tex, Format::Rg16Float, 2, 1);
        assert_texels(Format::Rg16Float, &got, &texels);
        device.destroy_texture(tex);
    }

    #[test]
    fn bc1_block_uploads_and_samples_its_colour() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        if !device.format_caps(Format::Bc1RgbaUnorm).sampled {
            return;
        }
        let tex = device
            .create_texture(TextureDesc {
                width: 4,
                height: 4,
                depth: 1,
                format: Format::Bc1RgbaUnorm,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        // Both endpoints pure red in RGB565, every index 0.
        let block = [0x00, 0xF8, 0x00, 0xF8, 0, 0, 0, 0];
        device.upload_texture_data(tex, &block).unwrap();
        let buf = device.create_buffer(rw_desc(8)).unwrap();
        device
            .wait(
                device
                    .copy_texture_region_to_buffer(tex, TextureRegion::rect(0, 0, 4, 4), buf, 0, 8)
                    .unwrap(),
                Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(device.read_buffer(buf, 0, 8).unwrap(), block);
        device.destroy_buffer(buf);

        let sampler = device
            .create_sampler(SamplerDesc {
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                mip_filter: FilterMode::Nearest,
                ..SamplerDesc::default()
            })
            .unwrap();
        let slot = device.bind_texture(tex, sampler).unwrap();
        let out_format = Format::Rgba32Float;
        let out = render_target(device, out_format, 2, 2);
        let pipeline = quad_pipeline(device, &SAMPLE_FS, out_format, None);
        draw_quad(
            device,
            out,
            LoadOp::Clear([0.0; 4]),
            pipeline,
            &[Scalar::U32(slot)],
            (2, 2),
        );
        let got = read_texels(device, out, out_format, 2, 2);
        assert_texels(out_format, &got, &[[1.0, 0.0, 0.0, 1.0]; 4]);
        device.destroy_pipeline(pipeline);
        device.destroy_texture(out);
        device.destroy_sampler(sampler);
        device.destroy_texture(tex);
    }

    /// One pixel per texel picks level 0, so a bias of one level picks level 1.
    #[test]
    fn a_sample_bias_moves_the_mip_level() {
        const BIAS_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            push P { slot: u32, bias: f32 }
            fragment fs(@location(0) uv: f32x2, tex: textures, p: P) -> f32x4 {
                tex[p.slot].sample_bias(uv, p.bias)
            }
        );
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba8Unorm;
        let src = device
            .create_texture(TextureDesc {
                width: 4,
                height: 4,
                mip_levels: 3,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                ..tex_desc(TexDim::D2)
            })
            .unwrap();
        let levels = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255u8]];
        for (mip_level, texel) in (0..).zip(levels) {
            let side = 4 >> mip_level;
            let write = zengpu_hal::TextureWrite {
                texture: src,
                region: TextureRegion {
                    mip_level,
                    ..TextureRegion::rect(0, 0, side, side)
                },
                data: &texel.repeat((side * side) as usize),
                bytes_per_row: side * 4,
            };
            device.write_textures(&[write]).unwrap();
        }
        let sampler = device
            .create_sampler(SamplerDesc {
                mip_filter: FilterMode::Nearest,
                ..SamplerDesc::default()
            })
            .unwrap();
        let slot = device.bind_texture(src, sampler).unwrap();
        let out = render_target(device, format, 4, 4);
        let pipeline = quad_pipeline(device, &BIAS_FS, format, None);
        for (bias, level) in [(0.0, 0), (1.0, 1), (2.0, 2)] {
            let scalars = [Scalar::U32(slot), Scalar::F32(bias)];
            let load = LoadOp::Clear([0.0; 4]);
            draw_quad(device, out, load, pipeline, &scalars, (4, 4));
            let want = levels[level].map(|c| f32::from(c) / 255.0);
            assert_texels(format, &read_texels(device, out, format, 4, 4), &[want; 16]);
        }
        device.destroy_pipeline(pipeline);
        device.destroy_sampler(sampler);
        device.destroy_texture(out);
        device.destroy_texture(src);
    }

    /// Drawn, changed in place by a kernel and drawn over again, all in one list.
    #[test]
    fn a_storage_target_goes_from_pass_to_kernel_to_pass() {
        const DOUBLE: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            @workgroup_size(4, 4)
            kernel double(img: image, id: global_id) {
                let x = id.x
                let y = id.y
                img.store(x, y, img.load(x, y).r * 2.0, img.load(x, y).g * 2.0, 0.0, 1.0)
            }
        );
        const ADD_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            fragment fs() -> f32x4 { f32x4(0.0, 0.25, 0.0, 0.0) }
        );
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba16Float;
        let caps = device.format_caps(format);
        if !caps.storage || !caps.render_target || device.limits().max_storage_textures == 0 {
            return;
        }
        let tex = device
            .create_texture(TextureDesc {
                width: 4,
                height: 4,
                format,
                usage: TextureUsage::STORAGE
                    | TextureUsage::RENDER_TARGET
                    | TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_SRC,
                ..tex_desc(TexDim::D2)
            })
            .unwrap();
        let shader = device.create_shader(DOUBLE.spirv_desc().unwrap()).unwrap();
        let double = device
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [4, 4, 1],
            })
            .unwrap();
        let one = zengpu_hal::BlendComponent {
            src_factor: zengpu_hal::BlendFactor::One,
            dst_factor: zengpu_hal::BlendFactor::One,
            op: zengpu_hal::BlendOp::Add,
        };
        let add = BlendState {
            color: one,
            alpha: one,
        };
        let add = quad_pipeline(device, &ADD_FS, format, Some(add));
        // twice: the second list finds the image as the first one left it
        for _ in 0..2 {
            let mut list = device.create_command_list().unwrap();
            let pass = |load| {
                [ColorAttachment {
                    target: tex.into(),
                    load,
                    store: true,
                }]
            };
            list.begin_render_pass(&RenderPassDesc {
                color: &pass(LoadOp::Clear([0.25, 0.125, 0.0, 1.0])),
                depth: None,
            });
            list.end_render_pass();
            let images = [tex.index()];
            let bindings = Bindings {
                images: &images,
                ..Default::default()
            };
            list.dispatch(double, bindings, [1, 1, 1]);
            list.begin_render_pass(&RenderPassDesc {
                color: &pass(LoadOp::Load),
                depth: None,
            });
            list.set_pipeline(add);
            list.set_viewport_scissor(ViewportScissor {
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
            list.draw(0..6, 0..1);
            list.end_render_pass();
            list.dispatch(double, bindings, [1, 1, 1]);
            device.run_list(list).unwrap();
            let got = read_texels(device, tex, format, 4, 4);
            assert_texels(format, &got, &[[1.0, 1.0, 0.0, 1.0]; 16]);
        }
        device.destroy_pipeline(add);
        device.destroy_pipeline(double);
        device.destroy_texture(tex);
    }

    fn sample_centre(device: &VulkanDevice, src: TextureHandle, sampler: SamplerHandle) -> f32 {
        let slot = device.bind_texture(src, sampler).unwrap();
        let out_format = Format::Rgba32Float;
        let out = render_target(device, out_format, 1, 1);
        let pipeline = quad_pipeline(device, &SAMPLE_FS, out_format, None);
        draw_quad(
            device,
            out,
            LoadOp::Clear([0.0; 4]),
            pipeline,
            &[Scalar::U32(slot)],
            (1, 1),
        );
        let got = read_texels(device, out, out_format, 1, 1)[0][0];
        device.destroy_pipeline(pipeline);
        device.destroy_texture(out);
        got
    }

    #[test]
    fn reduction_samplers_take_the_min_max_or_average_of_a_footprint() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::R32Float;
        if !device.format_caps(format).filterable
            || !device.format_caps(Format::Rgba32Float).render_target
        {
            return;
        }
        let src = device
            .create_texture(TextureDesc {
                width: 2,
                height: 2,
                depth: 1,
                format,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        let bytes: Vec<u8> = [0.1, 0.2, 0.3, 0.4]
            .iter()
            .flat_map(|&t| encode(format, [t, 0.0, 0.0, 1.0]))
            .collect();
        device.upload_texture_data(src, &bytes).unwrap();
        let sampler = |reduction| SamplerDesc {
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            reduction,
            ..SamplerDesc::default()
        };

        let average = device
            .create_sampler(sampler(zengpu_hal::Reduction::Average))
            .unwrap();
        assert!((sample_centre(device, src, average) - 0.25).abs() < 1e-4);
        device.destroy_sampler(average);

        let minmax = device
            .capabilities()
            .features
            .contains(zengpu_hal::Features::SAMPLER_MINMAX);
        for (reduction, want) in [
            (zengpu_hal::Reduction::Min, 0.1),
            (zengpu_hal::Reduction::Max, 0.4),
        ] {
            match device.create_sampler(sampler(reduction)) {
                Ok(sampler) => {
                    assert!(minmax, "{reduction:?} sampler created without the feature");
                    let got = sample_centre(device, src, sampler);
                    assert!((got - want).abs() < 1e-4, "{reduction:?}: got {got}");
                    device.destroy_sampler(sampler);
                }
                Err(err) => {
                    assert!(!minmax, "{reduction:?} sampler refused: {err:?}");
                    assert!(matches!(err, zengpu_hal::GpuError::UnsupportedFeatures(_)));
                }
            }
        }
        device.destroy_texture(src);
    }

    #[test]
    fn compressed_formats_refuse_drawn_and_stored_use() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        for usage in [
            TextureUsage::RENDER_TARGET,
            TextureUsage::DEPTH_STENCIL,
            TextureUsage::STORAGE,
        ] {
            let made = device.create_texture(TextureDesc {
                width: 4,
                height: 4,
                depth: 1,
                format: Format::Bc7RgbaUnorm,
                usage: usage | TextureUsage::SAMPLED,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            });
            assert!(
                matches!(made, Err(GpuError::Unsupported(_))),
                "compressed texture accepted a drawn or stored use"
            );
        }
    }

    fn try_graphics_device() -> Option<TestDevice> {
        let guard = crate::test_gpu_lock();
        let inst = VulkanInstance::new().ok()?;
        let adapter = inst.request_vulkan_adapter()?;
        let dev = adapter.open_headless(DeviceRequest::default()).ok()?;
        Some(TestDevice {
            dev: Box::new(dev),
            _guard: guard,
        })
    }

    fn rw_desc(size: u64) -> BufferDesc {
        BufferDesc {
            size,
            usage: BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
            memory: MemoryUsage::Upload,
        }
    }

    fn u32s_to_bytes(words: &[u32]) -> &[u8] {
        unsafe { from_raw_parts(words.as_ptr() as *const u8, size_of_val(words)) }
    }

    #[test]
    fn timestamp_query_pool_writes_and_resolves() {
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

        let pool = device.create_query_pool(1).unwrap();
        let mut commands = device.create_command_list().unwrap();
        commands.write_timestamp(pool, 0);
        device.run_list(commands).unwrap();

        let timestamps = device.resolve_query_pool(pool).unwrap();
        assert_eq!(timestamps.len(), 1);
        assert_ne!(timestamps[0], 0);
    }

    #[test]
    fn destroyed_query_pool_is_stale_and_a_second_destroy_is_a_no_op() {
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

        let pool = device.create_query_pool(2).unwrap();
        let mut commands = device.create_command_list().unwrap();
        commands.write_timestamp(pool, 0);
        device.submit_list(commands, &[]).unwrap();
        device.destroy_query_pool(pool);
        device.destroy_query_pool(pool);
        assert!(device.read_timestamps(pool).is_err());
        device.wait_idle().unwrap();
        device.collect_garbage();
        assert!(device.queues.lifetime.lock().unwrap().deferred.is_empty());
        let again = device.create_query_pool(1).unwrap();
        assert_ne!(again, pool);
    }

    #[test]
    fn compute_batches_time_their_work_with_timestamps() {
        const LOOP: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            @workgroup_size(64)
            kernel spin(out: device mut buffer<f32>, id: global_id) {
                let x = f32(id.x)
                for i in 0..4096 {
                    x = x * 0.999 + 0.001
                }
                out[id.x] = x
            }
        );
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
        const N: u32 = 1 << 14;
        let shader = device.create_shader(LOOP.spirv_desc().unwrap()).unwrap();
        let pipeline = device
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        let out = device
            .create_buffer(BufferDesc {
                size: u64::from(N) * 4,
                usage: BufferUsage::STORAGE | BufferUsage::TRANSFER_SRC,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let pool = device.create_query_pool(2).unwrap();
        let buffers = [out.index()];
        let work = Op::Dispatch(DispatchOp {
            pipeline,
            bindings: Bindings {
                buffers: &buffers,
                ..Default::default()
            },
            grid: [N / 64, 1, 1],
        });
        let ops = [
            Op::Timestamp { pool, index: 0 },
            work,
            Op::Timestamp { pool, index: 1 },
        ];
        run_ops(&device, &ops);
        let times = device.read_timestamps(pool).unwrap().unwrap();
        assert!(times[1] > times[0], "{times:?}");

        let out_of_range = Op::Timestamp { pool, index: 2 };
        assert!(device.submit(Queue::Main, &[out_of_range], &[]).is_err());

        device.destroy_buffer(out);
        device.destroy_pipeline(pipeline);
        device.destroy_shader(shader);
    }

    #[test]
    fn timestamp_pools_time_copies_against_host_clock() {
        use std::time::Instant;
        use zengpu_hal::BufferCopyOp;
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
        let limits = device.limits();
        if !limits.timestamp_supported {
            return;
        }
        assert!(limits.timestamp_period_ns > 0.0);
        let bytes = 64u64 << 20;
        let usage = BufferUsage::STORAGE | BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST;
        let make = || {
            device
                .create_buffer(BufferDesc {
                    size: bytes,
                    usage,
                    memory: MemoryUsage::GpuOnly,
                })
                .unwrap()
        };
        let (a, b) = (make(), make());
        let copy = |src, dst| {
            Op::Copy(BufferCopyOp {
                src,
                src_offset: 0,
                dst,
                dst_offset: 0,
                len: bytes,
            })
        };
        let pool = device.create_timestamp_pool(2).unwrap();
        assert_eq!(device.read_timestamp_pool(pool).unwrap(), None);
        let ops = [
            Op::Timestamp { pool, index: 0 },
            copy(a, b),
            copy(b, a),
            Op::Timestamp { pool, index: 1 },
        ];
        let started = Instant::now();
        run_ops(&device, &ops);
        let host_ns = started.elapsed().as_nanos() as f64;
        let ticks = device.read_timestamp_pool(pool).unwrap().unwrap();
        let gpu_ns = (ticks[1] - ticks[0]) as f64 * f64::from(limits.timestamp_period_ns);
        assert!(gpu_ns > 0.0 && gpu_ns <= host_ns, "{gpu_ns} vs {host_ns}");
        device.destroy_timestamp_pool(pool);
        device.destroy_buffer(a);
        device.destroy_buffer(b);
    }

    #[test]
    fn async_copies_chain_by_point_and_compute_waits_for_them() {
        use zengpu_hal::BufferCopyOp;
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
        let bytes = 4u64 << 20;
        let usage = BufferUsage::STORAGE
            | BufferUsage::TRANSFER_SRC
            | BufferUsage::TRANSFER_DST
            | BufferUsage::READBACK;
        let make = || {
            device
                .create_buffer(BufferDesc {
                    size: bytes,
                    usage,
                    memory: MemoryUsage::GpuOnly,
                })
                .unwrap()
        };
        let (a, b, c) = (make(), make(), make());
        let data: Vec<u8> = (0..bytes).map(|i| (i * 7 % 251) as u8).collect();
        device.write_buffer(a, 0, &data).unwrap();
        let copy = |src, dst| Op::Copy(BufferCopyOp::new(src, dst, bytes));
        let first = device.submit(Queue::Copy, &[copy(a, b)], &[]).unwrap();
        let second = device.submit(Queue::Copy, &[copy(b, c)], &[first]).unwrap();
        device.wait(second, Duration::from_secs(30)).unwrap();
        assert!(device.is_done(first).unwrap());
        assert_eq!(device.read_buffer(c, 0, bytes).unwrap(), data);

        let after = make();
        let copying = device.submit(Queue::Copy, &[copy(a, b)], &[]).unwrap();
        let follow = device
            .submit(Queue::Main, &[copy(b, after)], &[copying])
            .unwrap();
        device.wait(follow, Duration::from_secs(30)).unwrap();
        device.wait(copying, Duration::from_secs(30)).unwrap();
        assert_eq!(device.read_buffer(after, 0, bytes).unwrap(), data);
        for handle in [a, b, c, after] {
            device.destroy_buffer(handle);
        }
    }

    #[test]
    fn a_pool_is_reset_and_written_every_frame_and_read_without_waiting() {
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
        let pool = device.create_query_pool(2).unwrap();
        let mut last = 0;
        for _ in 0..3 {
            let mut commands = device.create_command_list().unwrap();
            commands.reset_queries(pool, 0, 2);
            commands.write_timestamp(pool, 0);
            commands.write_timestamp(pool, 1);
            let point = device.submit_list(commands, &[]).unwrap();
            device.wait(point, Duration::from_secs(5)).unwrap();
            let times = device.read_timestamps(pool).unwrap().unwrap();
            assert_eq!(times.len(), 2);
            assert!(
                times[1] >= times[0] && times[0] > last,
                "{times:?} after {last}"
            );
            last = times[1];
        }
        // reset and not written again reads as not ready, never a wait
        let mut commands = device.create_command_list().unwrap();
        commands.reset_queries(pool, 0, 2);
        device.run_list(commands).unwrap();
        assert_eq!(device.read_timestamps(pool).unwrap(), None);
    }

    #[test]
    fn pipeline_cache_is_persisted_to_disk() {
        use std::time::{SystemTime, UNIX_EPOCH};
        use zengpu_shader::{ZslShader, zsl_shader};

        const CACHE_TEST_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(1)
            kernel cache_test() {}
        );

        let _guard = crate::test_gpu_lock();
        let Ok(inst) = VulkanInstance::new() else {
            return;
        };
        let Some(adapter) = inst.request_vulkan_adapter() else {
            return;
        };
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "zengpu-pipeline-cache-{}-{unique}.bin",
            process::id()
        ));
        let Ok(device) = adapter.open_headless(DeviceRequest {
            pipeline_cache_path: Some(path.clone()),
            ..Default::default()
        }) else {
            return;
        };
        let shader = device
            .create_shader(CACHE_TEST_ZSL.spirv_desc().unwrap())
            .unwrap();
        device
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [1, 1, 1],
            })
            .unwrap();
        drop(device);

        let metadata = fs::metadata(&path).unwrap();
        assert!(metadata.len() > 0);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn device_local_buffer_staging_round_trip() {
        const SIZE: usize = 4 * 1024 * 1024;
        let Some(dev) = try_device() else { return };
        let upload = dev
            .create_buffer(BufferDesc {
                size: SIZE as u64,
                usage: BufferUsage::TRANSFER_SRC,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let gpu = dev
            .create_buffer(BufferDesc {
                size: SIZE as u64,
                usage: BufferUsage::STORAGE | BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let readback = dev
            .create_buffer(BufferDesc {
                size: SIZE as u64,
                usage: BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        let data: Vec<u8> = (0..SIZE)
            .map(|i| (i as u32).wrapping_mul(31).wrapping_add(7) as u8)
            .collect();
        dev.write_buffer(upload, 0, &data).unwrap();
        dev.write_buffer(gpu, 0, &[1]).unwrap();
        dev.copy_buffer(zengpu_hal::BufferCopyOp::new(upload, gpu, SIZE as u64))
            .unwrap();
        dev.copy_buffer(zengpu_hal::BufferCopyOp::new(gpu, readback, SIZE as u64))
            .unwrap();
        assert_eq!(dev.read_buffer(readback, 0, SIZE as u64).unwrap(), data);

        dev.destroy_buffer(upload);
        dev.destroy_buffer(gpu);
        dev.destroy_buffer(readback);
    }

    #[test]
    fn buffer_misuse_is_reported() {
        let Some(dev) = try_device() else { return };
        let no_readback = dev
            .create_buffer(BufferDesc {
                size: 4,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let err = dev.read_buffer(no_readback, 0, 4).unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidUsage(UsageError::MissingUsage {
                needed: "READBACK",
                ..
            })
        ));
        dev.destroy_buffer(no_readback);

        let h = dev.create_buffer(rw_desc(4)).unwrap();
        let err = dev.write_buffer(h, 2, &[1, 2, 3]).unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidUsage(UsageError::BindingMismatch(_))
        ));
        dev.destroy_buffer(h);
        let err = dev.read_buffer(h, 0, 4).unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidUsage(UsageError::StaleHandle { .. })
        ));
    }

    #[test]
    fn required_unimplemented_feature_is_rejected() {
        let _guard = crate::test_gpu_lock();
        let Some(adapter) = VulkanInstance::new()
            .ok()
            .and_then(|instance| instance.request_vulkan_adapter())
        else {
            return;
        };
        let err = match adapter.open_headless(DeviceRequest {
            required: Features::TIMESTAMPS,
            ..Default::default()
        }) {
            Ok(_) => panic!("unsupported required feature unexpectedly succeeded"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            GpuError::UnsupportedFeatures(features) if features == Features::TIMESTAMPS
        ));

        let Ok(instance) = VulkanInstance::new() else {
            return;
        };
        let Some(any_adapter) = instance.request_adapter(AdapterRequest::default()) else {
            return;
        };
        let err = match any_adapter.open(DeviceRequest {
            required: Features::GRAPHICS,
            ..Default::default()
        }) {
            Ok(_) => panic!("compute-only device unexpectedly accepted graphics"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            GpuError::UnsupportedFeatures(features) if features == Features::GRAPHICS
        ));
    }

    #[test]
    fn graphics_device_accepts_required_backend_features() {
        let _guard = crate::test_gpu_lock();
        let Some(adapter) = VulkanInstance::new()
            .ok()
            .and_then(|instance| instance.request_vulkan_adapter())
        else {
            return;
        };
        let dev = adapter
            .open_headless(DeviceRequest {
                required: Features::COMPUTE | Features::GRAPHICS | Features::DESCRIPTOR_INDEXING,
                optional: Features::TIMESTAMPS,
                ..Default::default()
            })
            .unwrap();
        assert!(dev.capabilities().compute);
        assert!(dev.capabilities().graphics);
    }

    fn tex_desc(dimension: zengpu_hal::TexDim) -> TextureDesc {
        TextureDesc {
            width: 8,
            height: 8,
            depth: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
            samples: 1,
            dimension,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    #[test]
    fn pooled_texture_memory_keeps_surviving_texels_and_releases_empty_blocks() {
        use std::collections::HashSet;
        let Some(dev) = try_device() else { return };
        let device = vulkan(&dev);
        let desc = TextureDesc {
            width: 256,
            height: 256,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST | TextureUsage::TRANSFER_SRC,
            ..tex_desc(TexDim::D2)
        };
        let textures: Vec<_> = (0..128)
            .map(|_| device.create_texture(desc).unwrap())
            .collect();
        let allocations: HashSet<_> = {
            let table = device.textures.lock().unwrap();
            textures
                .iter()
                .map(|&t| table.get(t).unwrap()._allocation.memory())
                .collect()
        };
        eprintln!(
            "128 tile textures use {} Vulkan memory allocations",
            allocations.len()
        );
        // Drivers may request dedicated allocations. Verify pooling whenever this
        // device opted into a block rather than overriding its dedicated preference.
        if !device.image_memory.lock().unwrap().blocks_empty() {
            assert!(allocations.len() < textures.len());
        }
        let data: Vec<Vec<u8>> = (0..128u8)
            .map(|i| [i, 255 - i, i / 2, 255].repeat(256 * 256))
            .collect();
        let writes: Vec<_> = textures
            .iter()
            .zip(&data)
            .map(|(&texture, bytes)| zengpu_hal::TextureWrite {
                texture,
                region: TextureRegion::rect(0, 0, 256, 256),
                data: bytes,
                bytes_per_row: 1024,
            })
            .collect();
        device
            .wait(
                device.write_textures(&writes).unwrap(),
                Duration::from_secs(5),
            )
            .unwrap();
        for &texture in textures.iter().step_by(2) {
            device.destroy_texture(texture);
        }
        let replacements: Vec<_> = (0..64)
            .map(|_| device.create_texture(desc).unwrap())
            .collect();
        let clear = vec![233; 256 * 256 * 4];
        let writes: Vec<_> = replacements
            .iter()
            .map(|&texture| zengpu_hal::TextureWrite {
                texture,
                region: TextureRegion::rect(0, 0, 256, 256),
                data: &clear,
                bytes_per_row: 1024,
            })
            .collect();
        device
            .wait(
                device.write_textures(&writes).unwrap(),
                Duration::from_secs(5),
            )
            .unwrap();
        let output = device
            .create_buffer(BufferDesc {
                size: 256 * 256 * 4,
                usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        for (i, &texture) in textures.iter().enumerate().skip(1).step_by(2) {
            device
                .wait(
                    device
                        .copy_texture_region_to_buffer(
                            texture,
                            TextureRegion::rect(0, 0, 256, 256),
                            output,
                            0,
                            1024,
                        )
                        .unwrap(),
                    Duration::from_secs(5),
                )
                .unwrap();
            assert_eq!(
                device.read_buffer(output, 0, 256 * 256 * 4).unwrap(),
                data[i]
            );
            device.destroy_texture(texture);
        }
        for texture in replacements {
            device.destroy_texture(texture);
        }
        device.destroy_buffer(output);
        assert!(
            device.image_memory.lock().unwrap().blocks_empty(),
            "last texture frees its entire block"
        );
    }

    #[test]
    fn emptied_blocks_are_kept_for_the_next_textures() {
        let Some(dev) = try_device() else { return };
        let device = vulkan(&dev);
        let desc = TextureDesc {
            width: 256,
            height: 256,
            ..tex_desc(TexDim::D2)
        };
        let make = || -> Vec<_> {
            (0..32)
                .map(|_| device.create_texture(desc).unwrap())
                .collect()
        };
        let first = make();
        let blocks = device.image_memory.lock().unwrap().block_count();
        for texture in first {
            device.destroy_texture(texture);
        }
        device.wait_idle().unwrap();
        device.collect_garbage();
        assert!(device.image_memory.lock().unwrap().blocks_empty());
        let second = make();
        assert_eq!(device.image_memory.lock().unwrap().block_count(), blocks);
        for texture in second {
            device.destroy_texture(texture);
        }
    }

    #[test]
    fn buffers_of_one_block_keep_their_bytes_apart() {
        use std::collections::HashSet;
        let Some(dev) = try_device() else { return };
        let device = vulkan(&dev);
        for memory in [
            MemoryUsage::GpuOnly,
            MemoryUsage::Upload,
            MemoryUsage::CpuToGpu,
            MemoryUsage::Readback,
        ] {
            let make = |i: usize| {
                let bytes = vec![i as u8; 37 * i + 1];
                let desc = BufferDesc {
                    size: bytes.len() as u64,
                    usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                    memory,
                };
                let buffer = device.create_buffer(desc).unwrap();
                device.write_buffer(buffer, 0, &bytes).unwrap();
                (buffer, bytes)
            };
            let mut live: Vec<_> = (0..64).map(make).collect();
            // holes, then new buffers that land in them
            for i in (0..64).step_by(3) {
                device.destroy_buffer(live[i].0);
                live[i] = make(64 + i);
            }
            let blocks: HashSet<_> = {
                let table = device.buffers.lock().unwrap();
                live.iter()
                    .map(|&(b, _)| table.get(b).unwrap()._allocation.memory())
                    .collect()
            };
            assert!(blocks.len() < live.len(), "{memory:?} shares no memory");
            for (buffer, bytes) in live {
                let read = device.read_buffer(buffer, 0, bytes.len() as u64).unwrap();
                assert!(read == bytes, "{memory:?}, {} bytes", bytes.len());
                device.destroy_buffer(buffer);
            }
        }
    }

    #[test]
    #[ignore = "manual buffer allocation benchmark"]
    fn buffer_allocation_timing() {
        use std::time::Instant;
        let Some(dev) = try_device() else { return };
        let device = vulkan(&dev);
        for _ in 0..3 {
            for dedicated in [true, false] {
                device.buffer_memory.lock().unwrap().force_dedicated = dedicated;
                let mut times: Vec<_> = (0..4000)
                    .map(|_| {
                        let start = Instant::now();
                        let buffer = device
                            .create_buffer(BufferDesc {
                                size: 158 << 10,
                                usage: BufferUsage::STORAGE,
                                memory: MemoryUsage::Upload,
                            })
                            .unwrap();
                        device.destroy_buffer(buffer);
                        start.elapsed()
                    })
                    .collect();
                times.sort();
                eprintln!(
                    "dedicated={dedicated}: p50 {:?}, p99 {:?}, max {:?}",
                    times[times.len() / 2],
                    times[times.len() * 99 / 100],
                    times[times.len() - 1]
                );
            }
        }
    }

    #[test]
    fn create_textures_batches_storage_textures_and_rolls_back() {
        let Some(dev) = try_device() else { return };
        let device = vulkan(&dev);
        if device.bindless.storage_capacity == 0 {
            return;
        }
        let desc = TextureDesc {
            width: 64,
            height: 64,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST | TextureUsage::STORAGE,
            mip_levels: 4,
            ..tex_desc(TexDim::D2)
        };
        let made = device.create_textures(&[desc; 5]).unwrap();
        assert_eq!(made.len(), 5);
        for &texture in &made {
            assert_ne!(device.storage_level(texture, 3).unwrap(), texture.index());
        }
        let bad = TextureDesc {
            dimension: TexDim::Cube,
            array_layers: 1,
            ..desc
        };
        assert!(device.create_textures(&[desc, bad]).is_err());
        for texture in made {
            device.destroy_texture(texture);
        }
    }

    #[test]
    #[ignore = "manual tile allocation benchmark"]
    fn tile_pyramid_allocation_timing() {
        use std::collections::HashMap;
        use std::time::Instant;
        let Some(dev) = try_device() else { return };
        let device = vulkan(&dev);
        let mut dimensions = Vec::new();
        let (mut w, mut h) = (6000u32, 4000u32);
        loop {
            for y in (0..h).step_by(256) {
                for x in (0..w).step_by(256) {
                    dimensions.push(((w - x).min(256), (h - y).min(256)));
                }
            }
            if w == 1 && h == 1 {
                break;
            }
            (w, h) = ((w / 2).max(1), (h / 2).max(1));
        }
        for round in 0..6 {
            for dedicated in [true, false] {
                device.image_memory.lock().unwrap().force_dedicated = dedicated;
                let start = Instant::now();
                let textures: Vec<_> = dimensions
                    .iter()
                    .map(|&(width, height)| {
                        device
                            .create_texture(TextureDesc {
                                width,
                                height,
                                ..tex_desc(TexDim::D2)
                            })
                            .unwrap()
                    })
                    .collect();
                let elapsed = start.elapsed();
                let table = device.textures.lock().unwrap();
                let memories: HashMap<_, _> = textures
                    .iter()
                    .map(|&t| {
                        let allocation = &table.get(t).unwrap()._allocation;
                        (allocation.memory(), allocation.reserved_bytes())
                    })
                    .collect();
                let used: u64 = textures
                    .iter()
                    .map(|&t| table.get(t).unwrap()._allocation.used_bytes())
                    .sum();
                let reserved: u64 = memories.values().sum();
                drop(table);
                eprintln!(
                    "round {round}, dedicated={dedicated}: {} textures, {} allocations, {:.3} ms, {used} required / {reserved} reserved bytes",
                    textures.len(),
                    memories.len(),
                    elapsed.as_secs_f64() * 1000.0
                );
                for texture in textures {
                    device.destroy_texture(texture);
                }
            }
        }
    }

    #[test]
    fn create_texture_cube_requires_six_layers() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let err = dev
            .create_texture(TextureDesc {
                array_layers: 3,
                ..tex_desc(zengpu_hal::TexDim::Cube)
            })
            .unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidUsage(UsageError::BindingMismatch(_))
        ));

        let tex = dev
            .create_texture(TextureDesc {
                array_layers: 6,
                ..tex_desc(zengpu_hal::TexDim::Cube)
            })
            .unwrap();
        dev.destroy_texture(tex);
    }

    /// Slots of freed memory lose the device when they are read.
    #[test]
    fn a_freed_slot_reads_zeros() {
        const LOOK_FS: zengpu_shader::ZslShader = zengpu_shader::zsl_shader!(
            push P { was: u32 }
            fragment fs(@location(0) uv: f32x2, tex: textures, gone: device buffer<f32>, p: P) -> f32x4 {
                f32x4(tex[p.was].sample(uv).r, gone[0], gone[1000], 1.0)
            }
        );
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let device = vulkan(&dev);
        let format = Format::Rgba32Float;
        let out = render_target(device, format, 2, 2);
        let pipeline = quad_pipeline(device, &LOOK_FS, format, None);
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        // large ones, their memory goes back to the driver
        const SIDE: u32 = 4096;
        let texture = plain_texture(device, Format::Rgba8Unorm, SIDE, SIDE);
        let ones = vec![0xFF; (SIDE * SIDE * 4) as usize];
        device.upload_texture_data(texture, &ones).unwrap();
        let was = device.bind_texture(texture, sampler).unwrap();
        let gone = device
            .create_buffer(BufferDesc {
                size: 64 << 20,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let ones = 1.0f32.to_le_bytes().repeat(1024);
        device.write_buffer(gone, 0, &ones).unwrap();
        let look = || {
            // a buffer is its slot behind the scalars
            let slots = [Scalar::U32(was), Scalar::U32(gone.index())];
            let load = LoadOp::Clear([0.5; 4]);
            draw_quad(device, out, load, pipeline, &slots, (2, 2));
            read_texels(device, out, format, 2, 2)
        };
        assert_texels(format, &look(), &[[1.0; 4]; 4]);
        // one goes while work is out, the other after it
        let work = device.queues.pretend_work();
        device.destroy_texture(texture);
        device.queues.pretend_done(work);
        device.collect_garbage();
        device.wait_idle().unwrap();
        device.destroy_buffer(gone);
        assert_texels(format, &look(), &[[0.0, 0.0, 0.0, 1.0]; 4]);
        device.destroy_pipeline(pipeline);
        device.destroy_texture(out);
        device.destroy_sampler(sampler);
    }

    #[test]
    fn retired_texture_keeps_its_level_slots_until_queue_completion() {
        let Some(dev) = try_device() else { return };
        let native = vulkan(&dev);
        if native.bindless.level_view_capacity == 0 {
            return;
        }
        let texture = dev
            .create_texture(TextureDesc {
                mip_levels: 3,
                usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
                ..tex_desc(TexDim::D2)
            })
            .unwrap();
        let slot = dev.storage_level(texture, 1).unwrap();
        native.wait_idle().unwrap();
        // real work could be done before the slots are looked at
        let work = native.queues.pretend_work();
        dev.destroy_texture(texture);
        assert_eq!(
            native.bindless.level_slots.lock().unwrap().owner(slot),
            Some(texture.index())
        );
        native.queues.pretend_done(work);
        native.collect_garbage();
        assert_eq!(
            native.bindless.level_slots.lock().unwrap().owner(slot),
            None
        );
    }

    #[test]
    fn textures_destroyed_while_in_flight_are_recovered() {
        let Some(dev) = try_device() else {
            return;
        };
        if !dev.capabilities().transfers.texture_region_write {
            return;
        }
        let desc = TextureDesc {
            width: 256,
            height: 256,
            depth: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        };
        let pixels = vec![0x7Fu8; 256 * 256 * 4];
        let write_full = |tex| zengpu_hal::TextureWrite {
            texture: tex,
            region: zengpu_hal::TextureRegion::rect(0, 0, 256, 256),
            data: &pixels,
            bytes_per_row: 256 * 4,
        };
        let mut window: VecDeque<Point> = VecDeque::new();
        for _ in 0..200 {
            let tex = dev.create_texture(desc).unwrap();
            window.push_back(dev.write_textures(&[write_full(tex)]).unwrap());
            dev.destroy_texture(tex);
            if window.len() == 8 {
                dev.wait(window.pop_front().unwrap(), Duration::from_secs(5))
                    .unwrap();
            }
        }
        for work in window {
            dev.wait(work, Duration::from_secs(5)).unwrap();
        }
        let fresh = dev.create_texture(desc).unwrap();
        dev.wait(
            dev.write_textures(&[write_full(fresh)]).unwrap(),
            Duration::from_secs(5),
        )
        .unwrap();
        dev.destroy_texture(fresh);
    }

    #[test]
    fn generate_mipmaps_without_transfer_usage_fails() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let tex = dev
            .create_texture(TextureDesc {
                mip_levels: 4,
                usage: TextureUsage::SAMPLED,
                ..tex_desc(zengpu_hal::TexDim::D2)
            })
            .unwrap();
        let err = dev.generate_mipmaps(tex).unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidUsage(UsageError::MissingUsage {
                needed: "TRANSFER_SRC | TRANSFER_DST",
                ..
            })
        ));
        dev.destroy_texture(tex);
    }

    /// A blit on a compute queue loses the device.
    #[test]
    fn generate_mipmaps_needs_a_graphics_queue() {
        let Some(dev) = try_device() else { return };
        let tex = dev
            .create_texture(TextureDesc {
                mip_levels: 4,
                usage: TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST,
                ..tex_desc(zengpu_hal::TexDim::D2)
            })
            .unwrap();
        let err = dev.generate_mipmaps(tex).unwrap_err();
        assert!(matches!(err, GpuError::UnsupportedFeatures(_)), "{err:?}");
        dev.destroy_texture(tex);
    }

    #[test]
    fn generate_mipmaps_builds_full_chain() {
        let Some(dev) = try_graphics_device() else {
            return;
        };
        let tex = dev
            .create_texture(TextureDesc {
                mip_levels: 4,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                ..tex_desc(zengpu_hal::TexDim::D2)
            })
            .unwrap();
        dev.upload_texture_data(tex, &vec![0xFFu8; 8 * 8 * 4])
            .unwrap();
        dev.generate_mipmaps(tex).unwrap();
        let mut region = TextureRegion::rect(0, 0, 4, 4);
        region.mip_level = 1;
        let out = dev.create_buffer(rw_desc(4 * 4 * 4)).unwrap();
        dev.wait(
            dev.copy_texture_region_to_buffer(tex, region, out, 0, 4 * 4)
                .unwrap(),
            Duration::from_secs(5),
        )
        .unwrap();
        assert!(
            dev.read_buffer(out, 0, 4 * 4 * 4)
                .unwrap()
                .iter()
                .all(|&b| b == 0xFF)
        );
        dev.destroy_buffer(out);
        dev.destroy_texture(tex);
    }

    #[test]
    fn storage_level_writes_each_mip() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const FILL: ZslShader = zsl_shader!(
            push P { w: u32, h: u32, r: f32, g: f32, b: f32, a: f32 }
            @workgroup_size(8, 8)
            kernel fill(dst: image, p: P, id: global_id) {
                let x = id.x
                let y = id.y
                if x < p.w && y < p.h {
                    dst.store(x, y, p.r, p.g, p.b, p.a)
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let vk_dev = dev.as_any().downcast_ref::<VulkanDevice>().unwrap();
        if vk_dev.limits().max_storage_textures == 0 {
            return;
        }
        let shader = dev.create_shader(FILL.spirv_desc().unwrap()).unwrap();
        let fill = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [8, 8, 1],
            })
            .unwrap();
        let tex = dev
            .create_texture(TextureDesc {
                width: 8,
                height: 8,
                depth: 1,
                format: Format::Rgba8Unorm,
                usage: TextureUsage::STORAGE | TextureUsage::TRANSFER_SRC,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 4,
                array_layers: 1,
            })
            .unwrap();

        let colours: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
        ];
        assert_eq!(dev.storage_level(tex, 0).unwrap(), tex.index());
        for (level, [r, g, b, a]) in colours.iter().copied().enumerate() {
            let level = level as u32;
            let (w, h) = (8 >> level, 8 >> level);
            let slot = dev.storage_level(tex, level).unwrap();
            assert_eq!(dev.storage_level(tex, level).unwrap(), slot);
            dev.dispatch(
                fill,
                Bindings {
                    buffers: &[],
                    textures: &[],
                    images: &[slot],
                    scalars: &[
                        Scalar::U32(w),
                        Scalar::U32(h),
                        Scalar::F32(r),
                        Scalar::F32(g),
                        Scalar::F32(b),
                        Scalar::F32(a),
                    ],
                },
                [1, 1, 1],
            )
            .unwrap();
        }

        for (level, colour) in colours.iter().enumerate() {
            let level = level as u32;
            let (w, h) = (8 >> level, 8 >> level);
            let row = w * 4;
            let len = u64::from(row * h);
            let buf = dev.create_buffer(rw_desc(len)).unwrap();
            let mut region = TextureRegion::rect(0, 0, w, h);
            region.mip_level = level;
            dev.wait(
                dev.copy_texture_region_to_buffer(tex, region, buf, 0, row)
                    .unwrap(),
                Duration::from_secs(5),
            )
            .unwrap();
            let raw = dev.read_buffer(buf, 0, len).unwrap();
            dev.destroy_buffer(buf);
            let want: [u8; 4] = colour.map(|c| (c * 255.0) as u8);
            for texel in raw.as_chunks::<4>().0 {
                assert_eq!(texel, &want[..], "mip {level}");
            }
        }

        assert!(matches!(
            dev.storage_level(tex, 4),
            Err(GpuError::InvalidUsage(UsageError::BindingMismatch(_)))
        ));
        let sampled = dev
            .create_texture(TextureDesc {
                mip_levels: 4,
                usage: TextureUsage::SAMPLED,
                ..tex_desc(TexDim::D2)
            })
            .unwrap();
        assert!(matches!(
            dev.storage_level(sampled, 1),
            Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                needed: "STORAGE",
                ..
            }))
        ));
        dev.destroy_texture(sampled);

        // Level views must return their slots on destroy, or this runs out.
        let churn = vk_dev.bindless.level_view_capacity / 3 + 2;
        for _ in 0..churn {
            let t = dev
                .create_texture(TextureDesc {
                    mip_levels: 4,
                    usage: TextureUsage::STORAGE,
                    ..tex_desc(TexDim::D2)
                })
                .unwrap();
            for level in 1..4 {
                dev.storage_level(t, level).unwrap();
            }
            dev.destroy_texture(t);
        }

        dev.destroy_texture(tex);
        dev.destroy_pipeline(fill);
        dev.destroy_shader(shader);
    }

    #[test]
    fn storage_level_slots_reusable_after_release() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const FILL: ZslShader = zsl_shader!(
            push P { w: u32, h: u32, r: f32, g: f32, b: f32, a: f32 }
            @workgroup_size(8, 8)
            kernel fill(dst: image, p: P, id: global_id) {
                let x = id.x
                let y = id.y
                if x < p.w && y < p.h {
                    dst.store(x, y, p.r, p.g, p.b, p.a)
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let vk_dev = dev.as_any().downcast_ref::<VulkanDevice>().unwrap();
        if vk_dev.limits().max_storage_textures == 0 {
            return;
        }
        let shader = dev.create_shader(FILL.spirv_desc().unwrap()).unwrap();
        let fill = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [8, 8, 1],
            })
            .unwrap();
        let tex = dev
            .create_texture(TextureDesc {
                mip_levels: 4,
                usage: TextureUsage::STORAGE | TextureUsage::TRANSFER_SRC,
                ..tex_desc(TexDim::D2)
            })
            .unwrap();

        // Each cycle takes 3 slots. Without release, the loop exhausts the table.
        let cycles = vk_dev.bindless.level_view_capacity / 3 + 2;
        for _ in 0..cycles {
            for level in 1..4 {
                dev.storage_level(tex, level).unwrap();
            }
            dev.release_storage_levels(tex).unwrap();
        }
        assert_eq!(
            vk_dev.bindless.level_slots.lock().unwrap().free.len(),
            vk_dev.bindless.level_view_capacity as usize
        );

        // Recreated views still write their own mip.
        for level in 0..4u32 {
            let (w, h) = (8 >> level, 8 >> level);
            let slot = dev.storage_level(tex, level).unwrap();
            dev.dispatch(
                fill,
                Bindings {
                    buffers: &[],
                    textures: &[],
                    images: &[slot],
                    scalars: &[
                        Scalar::U32(w),
                        Scalar::U32(h),
                        Scalar::F32(1.0),
                        Scalar::F32(0.0),
                        Scalar::F32(1.0),
                        Scalar::F32(1.0),
                    ],
                },
                [1, 1, 1],
            )
            .unwrap();
            let row = w * 4;
            let len = u64::from(row * h);
            let buf = dev.create_buffer(rw_desc(len)).unwrap();
            let mut region = TextureRegion::rect(0, 0, w, h);
            region.mip_level = level;
            dev.wait(
                dev.copy_texture_region_to_buffer(tex, region, buf, 0, row)
                    .unwrap(),
                Duration::from_secs(5),
            )
            .unwrap();
            let raw = dev.read_buffer(buf, 0, len).unwrap();
            dev.destroy_buffer(buf);
            for texel in raw.as_chunks::<4>().0 {
                assert_eq!(texel, &[255, 0, 255, 255][..], "mip {level}");
            }
        }

        dev.destroy_texture(tex);
        assert!(dev.release_storage_levels(tex).is_ok());
        dev.destroy_pipeline(fill);
        dev.destroy_shader(shader);
    }

    #[test]
    fn storage_layer_level_builds_mips_inside_an_array() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const DOWN: ZslShader = zsl_shader!(
            push P { w: u32, h: u32 }
            @workgroup_size(8, 8)
            kernel down(src: image, dst: image, p: P, id: global_id) {
                let x = id.x
                let y = id.y
                if x < p.w && y < p.h {
                    let x0 = 2 * x
                    let y0 = 2 * y
                    let r = src.load(x0, y0).r + src.load(x0 + 1, y0).r + src.load(x0, y0 + 1).r + src.load(x0 + 1, y0 + 1).r
                    let g = src.load(x0, y0).g + src.load(x0 + 1, y0).g + src.load(x0, y0 + 1).g + src.load(x0 + 1, y0 + 1).g
                    let b = src.load(x0, y0).b + src.load(x0 + 1, y0).b + src.load(x0, y0 + 1).b + src.load(x0 + 1, y0 + 1).b
                    let a = src.load(x0, y0).a + src.load(x0 + 1, y0).a + src.load(x0, y0 + 1).a + src.load(x0 + 1, y0 + 1).a
                    dst.store(x, y, r * 0.25, g * 0.25, b * 0.25, a * 0.25)
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let vk_dev = dev.as_any().downcast_ref::<VulkanDevice>().unwrap();
        if vk_dev.limits().max_storage_textures == 0
            || vk_dev.bindless.level_view_capacity == 0
            || !dev.capabilities().transfers.texture_region_write
        {
            return;
        }
        const SIDE: u32 = 8;
        const LAYERS: u32 = 4;
        const LEVELS: u32 = 4;
        let shader = dev.create_shader(DOWN.spirv_desc().unwrap()).unwrap();
        let down = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [8, 8, 1],
            })
            .unwrap();
        let tex = dev
            .create_texture(TextureDesc {
                width: SIDE,
                height: SIDE,
                depth: 1,
                format: Format::Rgba8Unorm,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::STORAGE
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: LEVELS,
                array_layers: LAYERS,
            })
            .unwrap();
        assert_eq!(dev.storage_layer_level(tex, 0, 0).unwrap(), tex.index());
        assert!(matches!(
            dev.storage_layer_level(tex, LAYERS, 0),
            Err(GpuError::InvalidUsage(UsageError::BindingMismatch(_)))
        ));

        let base = |layer: u32| -> Vec<u8> {
            (0..SIDE * SIDE * 4)
                .map(|i| ((i * 37 + (i / 4) * 91 + layer * 29) % 256) as u8)
                .collect()
        };
        let layers = [1, 3];
        for layer in layers {
            let data = base(layer);
            dev.wait(
                dev.write_textures(&[zengpu_hal::TextureWrite {
                    texture: tex,
                    region: TextureRegion {
                        layer,
                        ..TextureRegion::rect(0, 0, SIDE, SIDE)
                    },
                    data: &data,
                    bytes_per_row: SIDE * 4,
                }])
                .unwrap(),
                Duration::from_secs(5),
            )
            .unwrap();
            for level in 1..LEVELS {
                let (src, dst) = (
                    dev.storage_layer_level(tex, layer, level - 1).unwrap(),
                    dev.storage_layer_level(tex, layer, level).unwrap(),
                );
                assert_eq!(dev.storage_layer_level(tex, layer, level).unwrap(), dst);
                let side = SIDE >> level;
                dev.dispatch(
                    down,
                    Bindings {
                        buffers: &[],
                        textures: &[],
                        images: &[src, dst],
                        scalars: &[Scalar::U32(side), Scalar::U32(side)],
                    },
                    [1, 1, 1],
                )
                .unwrap();
            }
        }

        let check = |texture: TextureHandle| {
            for layer in layers {
                let mut want = base(layer);
                for level in 1..LEVELS {
                    let side = (SIDE >> level) as usize;
                    let from = side * 2;
                    want = (0..side * side * 4)
                        .map(|i| {
                            let (texel, channel) = (i / 4, i % 4);
                            let (x, y) = (texel % side, texel / side);
                            let sum: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
                                .iter()
                                .map(|&(dx, dy)| {
                                    u32::from(
                                        want[((2 * y + dy) * from + 2 * x + dx) * 4 + channel],
                                    )
                                })
                                .sum();
                            ((sum + 2) / 4) as u8
                        })
                        .collect();
                    let (w, row) = (side as u32, side as u32 * 4);
                    let len = u64::from(row * w);
                    let buf = dev.create_buffer(rw_desc(len)).unwrap();
                    dev.wait(
                        dev.copy_texture_region_to_buffer(
                            texture,
                            TextureRegion {
                                layer,
                                mip_level: level,
                                ..TextureRegion::rect(0, 0, w, w)
                            },
                            buf,
                            0,
                            row,
                        )
                        .unwrap(),
                        Duration::from_secs(5),
                    )
                    .unwrap();
                    let got = dev.read_buffer(buf, 0, len).unwrap();
                    dev.destroy_buffer(buf);
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        // the kernel's float average rounds to a texel; a tie may go either way
                        assert!(g.abs_diff(*w) <= 1, "layer {layer} mip {level} byte {i}");
                    }
                }
            }
        };
        check(tex);

        // a grown array keeps every level of the layers it had
        let big = dev
            .create_texture(TextureDesc {
                width: SIDE,
                height: SIDE,
                depth: 1,
                format: Format::Rgba8Unorm,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::STORAGE
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: LEVELS,
                array_layers: 2 * LAYERS,
            })
            .unwrap();
        dev.wait(
            dev.copy_texture_layers(tex, big, LAYERS).unwrap(),
            Duration::from_secs(5),
        )
        .unwrap();
        check(big);
        dev.destroy_texture(big);

        // freeing one layer's views leaves the others' slots alone
        let kept = dev.storage_layer_level(tex, 3, 1).unwrap();
        dev.release_storage_layer(tex, 1).unwrap();
        assert_eq!(dev.storage_layer_level(tex, 3, 1).unwrap(), kept);
        assert_eq!(
            vk_dev.bindless.level_slots.lock().unwrap().free.len(),
            vk_dev.bindless.level_view_capacity as usize - (LEVELS as usize - 1) - 1
        );

        dev.destroy_texture(tex);
        dev.destroy_pipeline(down);
        dev.destroy_shader(shader);
    }

    /// Median ms of `f` over `reps` timed runs after `warm` untimed ones.
    fn median_ms(warm: usize, reps: usize, mut f: impl FnMut()) -> f64 {
        use std::time::Instant;
        for _ in 0..warm {
            f();
        }
        let mut ms: Vec<f64> = (0..reps)
            .map(|_| {
                let start = Instant::now();
                f();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        ms[reps / 2]
    }

    /// Ms per case for one device: buffer copy, compute, sampled draw, image copy, image upload.
    fn sharing_cases(device: &VulkanDevice) -> Vec<(String, f64)> {
        use zengpu_hal::BufferCopyOp;
        use zengpu_shader::{ZslShader, zsl_shader};

        const SCALE: ZslShader = zsl_shader!(
            push P { len: u32 }
            @workgroup_size(64)
            kernel scale(inp: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
                let i = id.x
                if i < p.len { out[i] = inp[i] * 3.0 + 1.0 }
            }
        );
        const WARM: usize = 3;
        const REPS: usize = 31;
        let mut out = Vec::new();

        let bytes = 64u64 << 20;
        let src = device
            .create_buffer(BufferDesc {
                size: bytes,
                usage: BufferUsage::TRANSFER_SRC,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let dst = device
            .create_buffer(BufferDesc {
                size: bytes,
                usage: BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let ms = median_ms(WARM, REPS, || {
            let op = Op::Copy(BufferCopyOp {
                src,
                src_offset: 0,
                dst,
                dst_offset: 0,
                len: bytes,
            });
            run_ops(device, &[op]);
        });
        out.push(("buffer copy 64 MiB".to_string(), ms));
        device.destroy_buffer(src);
        device.destroy_buffer(dst);

        let n: u32 = 32 << 20;
        let big = |usage| BufferDesc {
            size: n as u64 * 4,
            usage,
            memory: MemoryUsage::GpuOnly,
        };
        let input = device.create_buffer(big(BufferUsage::STORAGE)).unwrap();
        let output = device.create_buffer(big(BufferUsage::STORAGE)).unwrap();
        let shader = device.create_shader(SCALE.spirv_desc().unwrap()).unwrap();
        let pipeline = device
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        let buffers = [input.index(), output.index()];
        let scalars = [Scalar::U32(n)];
        let ms = median_ms(WARM, REPS, || {
            let ops: Vec<Op<'_>> = (0..4)
                .map(|_| {
                    Op::Dispatch(DispatchOp {
                        pipeline,
                        bindings: Bindings {
                            buffers: &buffers,
                            textures: &[],
                            images: &[],
                            scalars: &scalars,
                        },
                        grid: [n / 64, 1, 1],
                    })
                })
                .collect();
            run_ops(device, &ops);
        });
        out.push(("compute 4x scale, 128 MiB in/out".to_string(), ms));
        device.destroy_pipeline(pipeline);
        device.destroy_shader(shader);
        device.destroy_buffer(input);
        device.destroy_buffer(output);

        let (w, h) = (2048u32, 2048u32);
        let tex = |width, height| TextureDesc {
            width,
            height,
            ..tex_desc(TexDim::D2)
        };
        let src_tex = device.create_texture(tex(w, h)).unwrap();
        let data = vec![0x7fu8; (w * h * 4) as usize];
        device.upload_texture_data(src_tex, &data).unwrap();
        let sampler = device
            .create_sampler(SamplerDesc {
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                ..SamplerDesc::default()
            })
            .unwrap();
        let slot = device.bind_texture(src_tex, sampler).unwrap();
        let target = render_target(device, Format::Rgba8Unorm, w, h);
        let pipeline = quad_pipeline(device, &SAMPLE_FS, Format::Rgba8Unorm, None);
        let ms = median_ms(WARM, REPS, || {
            let mut cmd = device.create_command_list().unwrap();
            let color = [ColorAttachment {
                target: target.into(),
                load: LoadOp::Clear([0.0; 4]),
                store: true,
            }];
            cmd.begin_render_pass(&RenderPassDesc {
                color: &color,
                depth: None,
            });
            cmd.set_pipeline(pipeline);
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
            for _ in 0..16 {
                cmd.bind(Bindings {
                    scalars: &[Scalar::U32(slot)],
                    ..Default::default()
                });
                cmd.draw(0..6, 0..1);
            }
            cmd.end_render_pass();
            device.run_list(cmd).unwrap();
        });
        out.push(("sampled draw 16x 2048^2 rgba8".to_string(), ms));
        device.destroy_pipeline(pipeline);

        let readback = device
            .create_buffer(BufferDesc {
                size: (w * h * 4) as u64,
                usage: BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let ms = median_ms(WARM, REPS, || {
            device.copy_texture_to_buffer(src_tex, readback).unwrap();
        });
        out.push(("image copy to buffer 2048^2 rgba8".to_string(), ms));
        device.destroy_buffer(readback);
        device.destroy_texture(target);
        device.destroy_texture(src_tex);
        device.destroy_sampler(sampler);

        for side in [512u32, 2048, 4096] {
            let texture = device.create_texture(tex(side, side)).unwrap();
            let data = vec![0x3cu8; (side * side * 4) as usize];
            let ms = median_ms(2, 7, || {
                device.upload_texture_data(texture, &data).unwrap();
            });
            out.push((format!("image upload {side}^2 rgba8"), ms));
            device.destroy_texture(texture);
        }
        out
    }

    /// CONCURRENT against EXCLUSIVE on the same adapter, alternating twice.
    ///
    /// Run with `cargo test --release -p zengpu-vulkan concurrent_vs_exclusive -- --ignored --nocapture`.
    #[test]
    #[ignore = "sharing benchmark: CONCURRENT vs EXCLUSIVE"]
    fn concurrent_vs_exclusive_sharing() {
        let mut runs: Vec<(bool, Vec<(String, f64)>)> = Vec::new();
        for exclusive in [false, true, false, true] {
            let Some((dev, _guard)) = try_async_device(exclusive) else {
                return;
            };
            let concurrent = dev.inner.sharing().0 == vk::SharingMode::CONCURRENT;
            if concurrent == exclusive {
                eprintln!("no dedicated async family here; nothing to compare");
                return;
            }
            runs.push((exclusive, sharing_cases(&dev)));
        }
        let mean = |exclusive: bool, case: usize| {
            let v: Vec<f64> = runs
                .iter()
                .filter(|(e, _)| *e == exclusive)
                .map(|(_, c)| c[case].1)
                .collect();
            v.iter().sum::<f64>() / v.len() as f64
        };
        eprintln!("| case | EXCLUSIVE ms | CONCURRENT ms | CONCURRENT vs EXCLUSIVE |");
        eprintln!("|---|---|---|---|");
        for (i, (name, _)) in runs[0].1.iter().enumerate() {
            let (ex, co) = (mean(true, i), mean(false, i));
            eprintln!(
                "| {name} | {ex:.3} | {co:.3} | {:+.1}% |",
                (co / ex - 1.0) * 100.0
            );
        }
    }

    /// Host cost of one trivial one-workgroup dispatch.
    ///
    /// Run with `cargo test --release -p zengpu-vulkan dispatch_overhead -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn dispatch_overhead() {
        use std::time::{Duration, Instant};

        use zengpu_shader::{ZslShader, zsl_shader};

        const TOUCH: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel touch(out: device mut buffer<f32>, id: global_id) {
                out[id.x] = 1.0
            }
        );
        let Some(dev) = try_device() else { return };
        let shader = dev.create_shader(TOUCH.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        let out = dev
            .create_buffer(BufferDesc {
                size: 4096,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let bindings = Bindings {
            buffers: &[out.index()],
            ..Bindings::default()
        };
        dev.dispatch(pipeline, bindings, [1, 1, 1]).unwrap();
        const N: u32 = 2000;
        let per = |d: Duration| d.as_secs_f64() * 1e6 / f64::from(N);

        let t = Instant::now();
        for _ in 0..N {
            dev.dispatch(pipeline, bindings, [1, 1, 1]).unwrap();
        }
        println!(
            "vulkan: single dispatch + sync   {:.2} us",
            per(t.elapsed())
        );

        let op = Op::Dispatch(DispatchOp {
            pipeline,
            bindings,
            grid: [1, 1, 1],
        });
        let ops = vec![op; N as usize];
        let t = Instant::now();
        let done = dev.submit(Queue::Main, &ops, &[]).unwrap();
        println!(
            "vulkan: enqueue N dispatches (CPU) {:.2} us",
            per(t.elapsed())
        );
        dev.wait(done, Duration::from_secs(10)).unwrap();
        println!(
            "vulkan: N in one submit          {:.2} us",
            per(t.elapsed())
        );

        program_destroy(&*dev, pipeline, shader, out);
    }

    fn program_destroy(
        dev: &dyn GpuDevice,
        pipeline: PipelineHandle,
        shader: ShaderHandle,
        out: BufferHandle,
    ) {
        dev.destroy_buffer(out);
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
    }

    #[test]
    fn pipeline_stats_order_tiny_and_heavy_kernels_when_reported() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const TINY: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel tiny(out: device mut buffer<f32>, id: global_id) {
                out[id.x] = 1.0
            }
        );
        const HEAVY: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel heavy(inp: device buffer<f32>, out: device mut buffer<f32>, id: global_id) {
                let i = id.x
                let x0 = inp[i]
                let x1 = x0 * 1.5
                let x2 = x1 + x0
                let x3 = x2 * x1
                let x4 = x3 + x2
                let x5 = x4 * x3
                let x6 = x5 + x4
                let x7 = x6 * x5
                let x8 = x7 + x6
                let x9 = x8 * x7
                let x10 = x9 + x8
                let x11 = x10 * x9
                let x12 = x11 + x10
                let x13 = x12 * x11
                let x14 = x13 + x12
                let x15 = x14 * x13
                out[i] = x0 * x1 + x2 * x3 + x4 * x5 + x6 * x7 + x8 * x9 + x10 * x11 + x12 * x13 + x14 * x15
            }
        );
        let Some(dev) = try_device() else { return };
        let capture = zengpu_hal::ComputePipelineHints {
            capture_stats: true,
            ..Default::default()
        };
        let stats = |shader: &ZslShader, entry: &str| {
            let module = dev.create_shader(shader.spirv_desc().unwrap()).unwrap();
            let pipeline = dev
                .create_compute_pipeline_with(
                    ComputePipelineDesc {
                        shader: module,
                        entry,
                        block: [64, 1, 1],
                    },
                    capture,
                )
                .unwrap();
            let stats = dev.pipeline_stats(pipeline);
            dev.destroy_pipeline(pipeline);
            dev.destroy_shader(module);
            stats
        };
        let (tiny, heavy) = (stats(&TINY, "main"), stats(&HEAVY, "main"));
        let (Some(tiny), Some(heavy)) = (tiny, heavy) else {
            assert!(
                tiny.is_none() && heavy.is_none(),
                "inconsistent statistics availability"
            );
            eprintln!("driver does not expose the recognized pipeline resource counters");
            return;
        };
        if tiny.vgprs != 0 || heavy.vgprs != 0 {
            assert!(tiny.vgprs > 0, "{tiny:?}");
            assert!(heavy.vgprs > tiny.vgprs, "{heavy:?} vs {tiny:?}");
        }
        assert_eq!(tiny.scratch_bytes, 0);
        assert!(tiny.max_threads >= 64);
        if let Some(waves) = tiny.waves_per_simd {
            assert!(waves > 0, "{tiny:?}");
        }
        println!("vulkan stats: tiny {tiny:?} heavy {heavy:?}");
    }

    #[test]
    fn mixed_copy_dispatch_submission_round_trips_device_local_data() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const DOUBLE_ZSL: ZslShader = zsl_shader!(
            push P { len: u32 }
            @workgroup_size(64)
            kernel double(inp: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
                let i = id.x
                if i < p.len { out[i] = inp[i] + inp[i] }
            }
        );
        let Some(dev) = try_device() else { return };
        let shader = dev.create_shader(DOUBLE_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        const N: u32 = 64;
        let size = N as u64 * 4;
        let upload = dev
            .create_buffer(BufferDesc {
                size,
                usage: BufferUsage::TRANSFER_SRC,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let input = dev
            .create_buffer(BufferDesc {
                size,
                usage: BufferUsage::TRANSFER_DST | BufferUsage::STORAGE,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let output = dev
            .create_buffer(BufferDesc {
                size,
                usage: BufferUsage::STORAGE | BufferUsage::TRANSFER_SRC,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let readback = dev
            .create_buffer(BufferDesc {
                size,
                usage: BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        let values: Vec<f32> = (0..N).map(|i| i as f32 - 17.0).collect();
        let bytes = unsafe { from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) };
        dev.write_buffer(upload, 0, bytes).unwrap();
        let buffers = [input.index(), output.index()];
        let ops = [
            Op::Copy(zengpu_hal::BufferCopyOp {
                src: upload,
                src_offset: 0,
                dst: input,
                dst_offset: 0,
                len: size,
            }),
            Op::Dispatch(DispatchOp {
                pipeline,
                bindings: Bindings {
                    buffers: &buffers,
                    textures: &[],
                    images: &[],
                    scalars: &[Scalar::U32(N)],
                },
                grid: [1, 1, 1],
            }),
            Op::Copy(zengpu_hal::BufferCopyOp {
                src: output,
                src_offset: 0,
                dst: readback,
                dst_offset: 0,
                len: size,
            }),
        ];
        run_ops(&*dev, &ops);
        let actual = dev.read_buffer(readback, 0, size).unwrap();
        for (index, bytes) in actual.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(f32::from_ne_bytes(*bytes), values[index] * 2.0);
        }
        dev.destroy_buffer(upload);
        dev.destroy_buffer(input);
        dev.destroy_buffer(output);
        dev.destroy_buffer(readback);
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
    }

    #[test]
    fn a_command_list_runs_compute_between_passes_in_order() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const READ_DEPTH: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel read_depth(src: texture, out: device mut buffer<f32>, id: global_id) {
                if id.x == 0 {
                    out[0] = src.load(1, 0).r
                }
            }
        );
        const WRITE_ARGS: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel write_args(a: device mut buffer<u32>, id: global_id) {
                if id.x == 0 {
                    a[0] = 2
                    a[1] = 1
                    a[2] = 1
                }
            }
        );
        const COUNT: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel count(n: device mut buffer<u32>, id: global_id) {
                let before = atomic_add(n, 0, 1)
            }
        );
        let Some(device) = try_graphics_device() else {
            return;
        };
        let dev = vulkan(&device);
        let pipeline = |zsl: &ZslShader| {
            let shader = dev.create_shader(zsl.spirv_desc().unwrap()).unwrap();
            dev.create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap()
        };
        let (read, write, count) = (
            pipeline(&READ_DEPTH),
            pipeline(&WRITE_ARGS),
            pipeline(&COUNT),
        );
        let depth = dev
            .create_texture(TextureDesc {
                width: 2,
                height: 1,
                depth: 1,
                format: Format::Depth32Float,
                usage: TextureUsage::SAMPLED | TextureUsage::RENDER_TARGET,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .unwrap();
        let sampler = dev.create_sampler(SamplerDesc::default()).unwrap();
        let slot = dev.bind_texture(depth, sampler).unwrap();
        let readable = |size| {
            dev.create_buffer(BufferDesc {
                size,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .unwrap()
        };
        let (out, counter) = (readable(4), readable(4));
        dev.write_buffer(counter, 0, &[0; 4]).unwrap();
        let args = dev
            .create_buffer(BufferDesc {
                size: 12,
                usage: BufferUsage::STORAGE | BufferUsage::INDIRECT,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let mut list = dev.create_command_list().unwrap();
        list.begin_render_pass(&RenderPassDesc {
            color: &[],
            depth: Some(zengpu_hal::DepthAttachment {
                target: depth.into(),
                load: LoadOp::clear_depth(0.375),
                store: true,
            }),
        });
        list.end_render_pass();
        fn only(buffers: &[u32]) -> Bindings<'_> {
            Bindings {
                buffers,
                ..Default::default()
            }
        }
        list.dispatch(
            read,
            Bindings {
                buffers: &[out.index()],
                textures: &[slot],
                ..Default::default()
            },
            [1, 1, 1],
        );
        list.dispatch(write, only(&[args.index()]), [1, 1, 1]);
        list.dispatch_indirect(count, only(&[counter.index()]), args, 0);
        dev.run_list(list).unwrap();
        let word = |buffer| dev.read_buffer(buffer, 0, 4).unwrap().try_into().unwrap();
        assert_eq!(f32::from_ne_bytes(word(out)), 0.375);
        assert_eq!(u32::from_ne_bytes(word(counter)), 2 * 64);
        for buffer in [out, counter, args] {
            dev.destroy_buffer(buffer);
        }
        for pipeline in [read, write, count] {
            dev.destroy_pipeline(pipeline);
        }
        dev.destroy_sampler(sampler);
        dev.destroy_texture(depth);
    }

    #[test]
    fn uploads_queue_in_order_without_a_wait_and_mapped_ones_land_at_once() {
        let Some(dev) = try_device() else { return };
        let gpu = dev
            .create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let first = dev.submit_write_buffer(gpu, 0, &[1; 16]).unwrap();
        // overlapping, queued after the first: its bytes win where they meet
        let second = dev.submit_write_buffer(gpu, 8, &[2; 8]).unwrap();
        dev.wait(second, Duration::from_secs(5)).unwrap();
        dev.wait(first, Duration::from_secs(5)).unwrap();
        let read = dev.read_buffer(gpu, 0, 16).unwrap();
        assert_eq!(read, [[1; 8], [2; 8]].concat());
        assert!(dev.submit_write_buffer(gpu, 12, &[0; 8]).is_err());
        let mapped = dev
            .create_buffer(BufferDesc {
                size: 4,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let done = dev.submit_write_buffer(mapped, 0, &[7; 4]).unwrap();
        assert!(dev.is_done(done).unwrap());
        dev.destroy_buffer(gpu);
        dev.destroy_buffer(mapped);
    }

    #[test]
    fn a_dispatch_runs_as_many_groups_as_an_earlier_kernel_wrote() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const WRITE_ARGS: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel write_args(a: device mut buffer<u32>, id: global_id) {
                if id.x == 0 {
                    a[0] = 3
                    a[1] = 1
                    a[2] = 1
                }
            }
        );
        const COUNT: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel count(n: device mut buffer<u32>, id: global_id) {
                let before = atomic_add(n, 0, 1)
            }
        );
        let Some(dev) = try_device() else { return };
        let pipeline = |zsl: &ZslShader| {
            let shader = dev.create_shader(zsl.spirv_desc().unwrap()).unwrap();
            dev.create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap()
        };
        let (write, count) = (pipeline(&WRITE_ARGS), pipeline(&COUNT));
        let buffer = |usage| {
            dev.create_buffer(BufferDesc {
                size: 16,
                usage,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap()
        };
        let args = buffer(BufferUsage::STORAGE | BufferUsage::INDIRECT);
        let counter =
            buffer(BufferUsage::STORAGE | BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST);
        let readback = dev
            .create_buffer(BufferDesc {
                size: 4,
                usage: BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        dev.write_buffer(counter, 0, &[0; 16]).unwrap();
        let (written, counted) = ([args.index()], [counter.index()]);
        let ops = [
            Op::Dispatch(DispatchOp {
                pipeline: write,
                bindings: Bindings {
                    buffers: &written,
                    ..Default::default()
                },
                grid: [1, 1, 1],
            }),
            Op::DispatchIndirect(zengpu_hal::IndirectDispatchOp {
                pipeline: count,
                bindings: Bindings {
                    buffers: &counted,
                    ..Default::default()
                },
                args,
                offset: 0,
            }),
            Op::Copy(zengpu_hal::BufferCopyOp {
                src: counter,
                src_offset: 0,
                dst: readback,
                dst_offset: 0,
                len: 4,
            }),
        ];
        run_ops(&*dev, &ops);
        let counted = dev.read_buffer(readback, 0, 4).unwrap();
        assert_eq!(u32::from_ne_bytes(counted.try_into().unwrap()), 3 * 64);
        // arguments past the end, unaligned, or in a buffer without INDIRECT are refused
        let bound = [counter.index()];
        for (from, offset) in [(args, 8), (args, 2), (counter, 0)] {
            let op = Op::DispatchIndirect(zengpu_hal::IndirectDispatchOp {
                pipeline: count,
                bindings: Bindings {
                    buffers: &bound,
                    ..Default::default()
                },
                args: from,
                offset,
            });
            assert!(dev.submit(Queue::Main, &[op], &[]).is_err(), "{offset}");
        }
        for buffer in [args, counter, readback] {
            dev.destroy_buffer(buffer);
        }
        dev.destroy_pipeline(write);
        dev.destroy_pipeline(count);
    }

    #[test]
    fn compute_chains_texture_passes_in_one_submission() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const INVERT: ZslShader = zsl_shader!(
            push P { w: u32, h: u32 }
            @workgroup_size(8, 8)
            kernel invert(src: texture, dst: image, p: P, id: global_id) {
                let x = id.x
                let y = id.y
                if x < p.w && y < p.h {
                    dst.store(x, y, 1.0 - src.load(x, y).r, 1.0 - src.load(x, y).g, 1.0 - src.load(x, y).b, src.load(x, y).a)
                }
            }
        );
        const COMBINE: ZslShader = zsl_shader!(
            @workgroup_size(8, 8)
            kernel combine(inv: image, smooth: texture, out: image, id: global_id) {
                let x = id.x
                let y = id.y
                if x < out.width() && y < out.height() {
                    let u = (x + 0.5) / out.width()
                    let v = (y + 0.5) / out.height()
                    let r = (inv.load(x, y).r + smooth.sample(u, v).r) * 0.5
                    out.store(x, y, r, inv.load(x, y).g, smooth.sample_level(u, v, 0.0).b, 1.0)
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let vk_dev = dev.as_any().downcast_ref::<VulkanDevice>().unwrap();
        if vk_dev.limits().max_storage_textures == 0 {
            return;
        }
        let pipeline = |shader: &ZslShader| {
            let shader = dev.create_shader(shader.spirv_desc().unwrap()).unwrap();
            dev.create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [8, 8, 1],
            })
            .unwrap()
        };
        let (invert, combine) = (pipeline(&INVERT), pipeline(&COMBINE));
        let (w, h) = (5u32, 3u32);
        let texture = |format: Format, usage: TextureUsage| {
            dev.create_texture(TextureDesc {
                width: w,
                height: h,
                depth: 1,
                format,
                usage,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
        };
        let src = texture(
            Format::Rgba8Unorm,
            TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
        )
        .unwrap();
        let mid = texture(
            Format::Rgba16Float,
            TextureUsage::STORAGE | TextureUsage::SAMPLED,
        )
        .unwrap();
        let out = texture(
            Format::Rgba32Float,
            TextureUsage::STORAGE | TextureUsage::TRANSFER_SRC,
        )
        .unwrap();
        let texels: Vec<u8> = (0..w * h * 4).map(|i| (i * 13 % 256) as u8).collect();
        dev.upload_texture_data(src, &texels).unwrap();
        let nearest = dev.create_sampler(SamplerDesc::default()).unwrap();
        let src_slot = vk_dev.bind_texture(src, nearest).unwrap();
        let mid_slot = vk_dev.bind_texture(mid, nearest).unwrap();

        let src_textures = [src_slot];
        let mid_images = [mid.index()];
        let dimensions = [Scalar::U32(w), Scalar::U32(h)];
        let mid_textures = [mid_slot];
        let out_images = [mid.index(), out.index()];
        let ops = [
            Op::Dispatch(DispatchOp {
                pipeline: invert,
                bindings: Bindings {
                    buffers: &[],
                    textures: &src_textures,
                    images: &mid_images,
                    scalars: &dimensions,
                },
                grid: [1, 1, 1],
            }),
            Op::Dispatch(DispatchOp {
                pipeline: combine,
                bindings: Bindings {
                    buffers: &[],
                    textures: &mid_textures,
                    images: &out_images,
                    scalars: &[],
                },
                grid: [1, 1, 1],
            }),
        ];
        run_ops(&*dev, &ops);

        let got = read_texels(vk_dev, out, Format::Rgba32Float, w, h);
        for (i, (texel, src)) in got.iter().zip(texels.as_chunks::<4>().0.iter()).enumerate() {
            let inv = |c: u8| 1.0 - f32::from(c) / 255.0;
            let want = [inv(src[0]), inv(src[1]), inv(src[2]), 1.0];
            for (g, w) in texel.iter().zip(want) {
                assert!((g - w).abs() < 2e-3, "texel {i}: {texel:?} != {want:?}");
            }
        }

        let not_storage = Bindings {
            buffers: &[],
            textures: &[src_slot],
            images: &[src.index()],
            scalars: &[Scalar::U32(w), Scalar::U32(h)],
        };
        assert!(dev.dispatch(invert, not_storage, [1, 1, 1]).is_err());
    }

    #[test]
    fn a_kernel_sees_all_the_side_by_side_ones_before_it() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const COUNT_UP: ZslShader = zsl_shader!(
            push P { steps: u32 }
            @workgroup_size(64)
            kernel count_up(src: device buffer<u32>, dst: device mut buffer<u32>, p: P, id: global_id) {
                let x = src[id.x]
                for i in 0..p.steps { x = x + (((x >> 7) ^ i) & 1) }
                dst[id.x] = x
            }
        );
        const SUM: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel sum(a: device buffer<u32>, b: device buffer<u32>, c: device buffer<u32>, out: device mut buffer<u32>, id: global_id) {
                out[id.x] = a[id.x] + b[id.x] + c[id.x]
            }
        );
        let Some(dev) = try_device() else { return };
        const N: u32 = 1 << 14;
        let buffer = || {
            dev.create_buffer(BufferDesc {
                size: u64::from(N) * 4,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap()
        };
        let (src, parts, out) = (buffer(), [buffer(), buffer(), buffer()], buffer());
        let start: Vec<u32> = (0..N).collect();
        dev.write_buffer(src, 0, u32s_to_bytes(&start)).unwrap();
        let (count_up, sum) = (
            COUNT_UP.compute_pipeline(&*dev).unwrap(),
            SUM.compute_pipeline(&*dev).unwrap(),
        );
        let slots = parts.map(|part| [src.index(), part.index()]);
        let steps = [[Scalar::U32(3000)], [Scalar::U32(20)], [Scalar::U32(700)]];
        let grid = [N / 64, 1, 1];
        let mut ops: Vec<Op<'_>> = slots
            .iter()
            .zip(&steps)
            .map(|(buffers, scalars)| {
                let bindings = Bindings {
                    buffers,
                    scalars,
                    ..Bindings::default()
                };
                Op::Dispatch(DispatchOp {
                    pipeline: count_up,
                    bindings,
                    grid,
                })
            })
            .collect();
        let all = [parts[0], parts[1], parts[2], out].map(|b| b.index());
        ops.push(Op::Dispatch(DispatchOp {
            pipeline: sum,
            bindings: Bindings {
                buffers: &all,
                ..Bindings::default()
            },
            grid,
        }));
        let done = dev.submit(Queue::Main, &ops, &[]).unwrap();
        dev.wait(done, Duration::from_secs(10)).unwrap();
        let got = dev.read_buffer(out, 0, u64::from(N) * 4).unwrap();
        let count = |x: u32, steps| (0..steps).fold(x, |x: u32, i| x + (((x >> 7) ^ i) & 1));
        let want: Vec<u32> = start
            .iter()
            .map(|&x| count(x, 3000) + count(x, 20) + count(x, 700))
            .collect();
        assert!(got == u32s_to_bytes(&want));
        for buffer in parts.into_iter().chain([src, out]) {
            dev.destroy_buffer(buffer);
        }
        dev.destroy_pipeline(count_up);
        dev.destroy_pipeline(sum);
    }

    #[test]
    fn submits_chain_with_visible_writes() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const ADD_ZSL: ZslShader = zsl_shader!(
            push P { len: u32 }
            @workgroup_size(64)
            kernel add(a: device buffer<f32>, b: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
                let i = id.x
                if i < p.len { out[i] = a[i] + b[i] }
            }
        );
        const RELU_ZSL: ZslShader = zsl_shader!(
            push P { len: u32 }
            @workgroup_size(64)
            kernel relu(inp: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
                let i = id.x
                if i < p.len { out[i] = max(inp[i], 0.0) }
            }
        );

        let Some(dev) = try_device() else { return };

        let add_shader = dev.create_shader(ADD_ZSL.spirv_desc().unwrap()).unwrap();
        let add_pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: add_shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        let relu_shader = dev.create_shader(RELU_ZSL.spirv_desc().unwrap()).unwrap();
        let relu_pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: relu_shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();

        let storage_rw = |size: u64| BufferDesc {
            size,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::Upload,
        };
        let n: u32 = 8;
        let a = dev.create_buffer(storage_rw(n as u64 * 4)).unwrap();
        let b = dev.create_buffer(storage_rw(n as u64 * 4)).unwrap();
        let sum = dev.create_buffer(storage_rw(n as u64 * 4)).unwrap();
        let out = dev.create_buffer(storage_rw(n as u64 * 4)).unwrap();

        let a_vals: Vec<f32> = (0..n).map(|i| i as f32 - 4.0).collect();
        let b_vals: Vec<f32> = (0..n).map(|_| -10.0).collect();
        dev.write_buffer(
            a,
            0,
            u32s_to_bytes(unsafe { from_raw_parts(a_vals.as_ptr() as *const u32, a_vals.len()) }),
        )
        .unwrap();
        dev.write_buffer(
            b,
            0,
            u32s_to_bytes(unsafe { from_raw_parts(b_vals.as_ptr() as *const u32, b_vals.len()) }),
        )
        .unwrap();

        let n_scalar = [Scalar::U32(n)];
        let start = |pipeline, slots: &[u32]| {
            let op = Op::Dispatch(DispatchOp {
                pipeline,
                bindings: Bindings {
                    buffers: slots,
                    textures: &[],
                    images: &[],
                    scalars: &n_scalar,
                },
                grid: [n.div_ceil(64), 1, 1],
            });
            dev.submit(Queue::Main, &[op], &[]).unwrap()
        };
        start(add_pipeline, &[a.index(), b.index(), sum.index()]);
        let first = start(relu_pipeline, &[sum.index(), out.index()]);
        let second_out = dev.create_buffer(storage_rw(n as u64 * 4)).unwrap();
        let second = start(relu_pipeline, &[a.index(), second_out.index()]);
        let unrelated = dev.create_buffer(storage_rw(16)).unwrap();
        dev.write_buffer(unrelated, 0, &[1, 2, 3, 4]).unwrap();
        assert_eq!(dev.read_buffer(unrelated, 0, 4).unwrap(), vec![1, 2, 3, 4]);
        let retired_sum_index = sum.index();
        dev.destroy_buffer(sum);
        dev.destroy_pipeline(add_pipeline);
        assert!(dev.read_buffer(sum, 0, 4).is_err());
        let zero_wait = dev.wait(first, Duration::ZERO);
        assert!(zero_wait.is_ok() || matches!(zero_wait, Err(GpuError::Timeout)));
        dev.wait(second, Duration::from_secs(5)).unwrap();
        // earlier on the same queue
        assert!(dev.is_done(first).unwrap());
        let reused = dev.create_buffer(storage_rw(n as u64 * 4)).unwrap();
        assert_eq!(reused.index(), retired_sum_index);
        dev.write_buffer(a, 0, &[0; 4]).unwrap();

        let bytes = dev.read_buffer(out, 0, n as u64 * 4).unwrap();
        let result: &[f32] = unsafe { from_raw_parts(bytes.as_ptr() as *const f32, n as usize) };
        assert_eq!(result, &[0.0; 8]);

        dev.destroy_shader(add_shader);
        dev.destroy_pipeline(relu_pipeline);
        dev.destroy_shader(relu_shader);
        dev.destroy_buffer(unrelated);
        dev.destroy_buffer(reused);
        dev.destroy_buffer(second_out);
    }

    /// Graphics device, which has a compute-only family to use as the async queue. `shared_only`
    /// hides that family, to exercise the fallback to the main queue.
    fn try_async_device(shared_only: bool) -> Option<(VulkanDevice, MutexGuard<'static, ()>)> {
        let guard = crate::test_gpu_lock();
        let inst = VulkanInstance::new().ok()?;
        let adapter = inst.request_vulkan_adapter()?;
        SHARED_QUEUES_ONLY.store(shared_only, Ordering::Release);
        let dev = adapter.open_headless(DeviceRequest::default());
        SHARED_QUEUES_ONLY.store(false, Ordering::Release);
        Some((dev.ok()?, guard))
    }

    /// Dispatches on the compute queue, copies after its point on the main queue, and checks the
    /// copied words.
    fn async_fill_then_copy(dev: &dyn GpuDevice) {
        use zengpu_hal::BufferCopyOp;
        use zengpu_shader::{ZslShader, zsl_shader};
        const FILL_ZSL: ZslShader = zsl_shader!(
            push P { base: u32, len: u32 }
            @workgroup_size(64)
            kernel fill(out: device mut buffer<u32>, p: P, id: global_id) {
                let i = id.x
                if i < p.len { out[i] = p.base + i }
            }
        );

        let shader = dev.create_shader(FILL_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        let n: u32 = 64;
        let bytes = n as u64 * 4;
        let out = dev
            .create_buffer(BufferDesc {
                size: bytes,
                usage: BufferUsage::STORAGE | BufferUsage::TRANSFER_SRC,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let dst = dev
            .create_buffer(BufferDesc {
                size: bytes,
                usage: BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                memory: MemoryUsage::Upload,
            })
            .unwrap();

        let (bound, scalars) = ([out.index()], [Scalar::U32(7), Scalar::U32(n)]);
        let fill = Op::Dispatch(DispatchOp {
            pipeline,
            bindings: Bindings {
                buffers: &bound,
                textures: &[],
                images: &[],
                scalars: &scalars,
            },
            grid: [1, 1, 1],
        });
        let filled = dev.submit(Queue::Compute, &[fill], &[]).unwrap();
        let copy = Op::Copy(BufferCopyOp::new(out, dst, bytes));
        let copied = dev.submit(Queue::Main, &[copy], &[filled]).unwrap();
        dev.wait(copied, Duration::from_secs(5)).unwrap();
        // the copy waited for it on the GPU
        assert!(dev.is_done(filled).unwrap());

        let read = dev.read_buffer(dst, 0, bytes).unwrap();
        let words: Vec<u32> = read
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let expected: Vec<u32> = (0..n).map(|i| 7 + i).collect();
        assert_eq!(words, expected);

        dev.destroy_buffer(out);
        dev.destroy_buffer(dst);
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
    }

    /// The first use of a new image is on the compute queue.
    #[test]
    fn the_compute_queue_stores_to_a_new_image() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const FILL: ZslShader = zsl_shader!(
            @workgroup_size(8, 8)
            kernel fill(dst: image, id: global_id) {
                dst.store(id.x, id.y, 0.0, 1.0, 0.0, 1.0)
            }
        );
        let Some((dev, _guard)) = try_async_device(false) else {
            return;
        };
        if dev.limits().max_storage_textures == 0 {
            return;
        }
        let fill = FILL.compute_pipeline(&dev).unwrap();
        let image = dev
            .create_texture(TextureDesc {
                usage: TextureUsage::STORAGE | TextureUsage::TRANSFER_SRC,
                ..tex_desc(TexDim::D2)
            })
            .unwrap();
        let images = [image.index()];
        let op = Op::Dispatch(DispatchOp {
            pipeline: fill,
            bindings: Bindings {
                images: &images,
                ..Default::default()
            },
            grid: [1, 1, 1],
        });
        let filled = dev.submit(Queue::Compute, &[op], &[]).unwrap();
        dev.wait(filled, Duration::from_secs(5)).unwrap();
        let format = Format::Rgba8Unorm;
        let got = read_texels(&dev, image, format, 8, 8);
        assert_texels(format, &got, &[[0.0, 1.0, 0.0, 1.0]; 64]);
        dev.destroy_texture(image);
        dev.destroy_pipeline(fill);
    }

    #[test]
    fn a_copy_waits_for_a_point_of_the_compute_queue() {
        let Some((dev, _guard)) = try_async_device(false) else {
            return;
        };
        async_fill_then_copy(&dev);
    }

    #[test]
    fn compute_queue_falls_back_to_main() {
        let Some((dev, _guard)) = try_async_device(true) else {
            return;
        };
        assert!(dev.inner.async_lane.is_none());
        async_fill_then_copy(&dev);
        let point = dev.submit(Queue::Compute, &[], &[]).unwrap();
        assert_eq!(point.queue(), Queue::Main);
        // covers work given to the queue before it
        dev.wait(point, Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn dispatch_rejects_invalid_bindless_buffer_indices() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const FILL_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(1)
            kernel fill(out: device mut buffer<f32>, id: global_id) {
                out[id.x] = 1.0
            }
        );

        let Some(dev) = try_device() else { return };
        let shader = dev.create_shader(FILL_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [1, 1, 1],
            })
            .unwrap();

        let non_storage = dev.create_buffer(rw_desc(4)).unwrap();
        let err = dev
            .dispatch(
                pipeline,
                Bindings {
                    buffers: &[non_storage.index()],
                    ..Default::default()
                },
                [1, 1, 1],
            )
            .unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidUsage(UsageError::MissingUsage {
                needed: "STORAGE",
                ..
            })
        ));
        dev.destroy_buffer(non_storage);

        let storage = dev
            .create_buffer(BufferDesc {
                size: 4,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let stale_index = storage.index();
        dev.destroy_buffer(storage);
        let err = dev
            .dispatch(
                pipeline,
                Bindings {
                    buffers: &[stale_index],
                    ..Default::default()
                },
                [1, 1, 1],
            )
            .unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidUsage(UsageError::BindingMismatch(message))
                if message.contains("not live")
        ));

        let err = dev
            .dispatch(
                pipeline,
                Bindings {
                    buffers: &[dev.limits().max_storage_buffers],
                    ..Default::default()
                },
                [1, 1, 1],
            )
            .unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidUsage(UsageError::BindingMismatch(message))
                if message.contains("capacity") || message.contains("not live")
        ));

        let output = dev
            .create_buffer(BufferDesc {
                size: 4,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let texture = dev.create_texture(tex_desc(TexDim::D2)).unwrap();
        let sampler = dev.create_sampler(SamplerDesc::default()).unwrap();
        let texture_index = vulkan(&dev).bind_texture(texture, sampler).unwrap();
        dev.destroy_texture(texture);
        let err = dev
            .dispatch(
                pipeline,
                Bindings {
                    buffers: &[output.index()],
                    textures: &[texture_index],
                    images: &[],
                    scalars: &[],
                },
                [1, 1, 1],
            )
            .unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidUsage(UsageError::BindingMismatch(message))
                if message.contains("not live and bound")
        ));
        dev.destroy_sampler(sampler);
        dev.destroy_buffer(output);

        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
    }

    #[test]
    fn concurrent_dispatches_share_the_queue_safely() {
        use std::sync::{Arc, Barrier};
        use zengpu_shader::{ZslShader, zsl_shader};

        const FILL_ZSL: ZslShader = zsl_shader!(
            push P { value: f32 }
            @workgroup_size(64)
            kernel fill(out: device mut buffer<f32>, p: P, id: global_id) {
                out[id.x] = p.value
            }
        );

        let Some(dev) = try_device() else { return };
        let TestDevice {
            dev,
            _guard: test_guard,
        } = dev;
        let dev: Arc<dyn GpuDevice> = Arc::from(dev);
        let shader = dev.create_shader(FILL_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();

        const THREADS: usize = 2;
        const LEN: u64 = 256;
        let desc = BufferDesc {
            size: LEN * 4,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::Upload,
        };
        let outputs: Vec<_> = (0..THREADS)
            .map(|_| dev.create_buffer(desc).unwrap())
            .collect();
        let start = Arc::new(Barrier::new(THREADS));
        let workers: Vec<_> = outputs
            .iter()
            .copied()
            .enumerate()
            .map(|(worker, output)| {
                let dev = Arc::clone(&dev);
                let start = Arc::clone(&start);
                spawn(move || {
                    let buffers = [output.index()];
                    let scalars = [Scalar::F32(worker as f32 + 0.5)];
                    start.wait();
                    dev.dispatch(
                        pipeline,
                        Bindings {
                            buffers: &buffers,
                            textures: &[],
                            images: &[],
                            scalars: &scalars,
                        },
                        [LEN.div_ceil(64) as u32, 1, 1],
                    )
                })
            })
            .collect();
        for worker in workers {
            worker.join().expect("dispatch worker panicked").unwrap();
        }

        for (worker, output) in outputs.iter().copied().enumerate() {
            let bytes = dev.read_buffer(output, 0, LEN * 4).unwrap();
            let expected = worker as f32 + 0.5;
            for value in bytes.as_chunks::<4>().0.iter() {
                assert_eq!(f32::from_ne_bytes(*value), expected);
            }
            dev.destroy_buffer(output);
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        drop(dev);
        drop(test_guard);
    }

    #[test]
    fn zsl_trigonometry_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const TRIG_ZSL: ZslShader = zsl_shader!(
            push P { len: u32 }
            @workgroup_size(64)
            kernel trig(src: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
                let i = id.x
                if i < p.len {
                    let x = src[i]
                    out[i] = sin(x) + cos(x) + tan(x)
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 128u32;
        let size = u64::from(n) * 4;
        let desc = BufferDesc {
            size,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::Upload,
        };
        let src = dev.create_buffer(desc).unwrap();
        let out = dev.create_buffer(desc).unwrap();
        let input: Vec<f32> = (0..n).map(|i| -0.5 + i as f32 / n as f32).collect();
        dev.write_buffer(
            src,
            0,
            u32s_to_bytes(unsafe { from_raw_parts(input.as_ptr() as *const u32, input.len()) }),
        )
        .unwrap();

        let shader = dev.create_shader(TRIG_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &[src.index(), out.index()],
                scalars: &[Scalar::U32(n)],
                textures: &[],
                images: &[],
            },
            [n.div_ceil(64), 1, 1],
        )
        .unwrap();

        let raw = dev.read_buffer(out, 0, size).unwrap();
        for (i, value) in input.iter().copied().enumerate() {
            let got = f32::from_ne_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            let expected = value.sin() + value.cos() + value.tan();
            assert!((got - expected).abs() < 2e-5, "out[{i}] mismatch");
        }

        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        dev.destroy_buffer(src);
        dev.destroy_buffer(out);
    }

    #[test]
    fn zsl_shadowed_lets_keep_their_own_values_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const SHADOW_ZSL: ZslShader = zsl_shader!(
            push P { len: u32 }
            @workgroup_size(64)
            kernel shadows(src: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
                let i = id.x
                if i < p.len {
                    let x = src[i]
                    let acc = 0.0
                    for k in 0..3 {
                        let x = k * 2u
                        acc = acc + f32(x)
                    }
                    for k in 0..2 {
                        acc = acc + 1.0
                    }
                    let acc = acc * 2.0
                    out[i] = x + acc
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 128u32;
        let size = u64::from(n) * 4;
        let desc = BufferDesc {
            size,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::Upload,
        };
        let src = dev.create_buffer(desc).unwrap();
        let out = dev.create_buffer(desc).unwrap();
        let input: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 3.0).collect();
        dev.write_buffer(
            src,
            0,
            u32s_to_bytes(unsafe { from_raw_parts(input.as_ptr() as *const u32, input.len()) }),
        )
        .unwrap();

        let shader = dev.create_shader(SHADOW_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &[src.index(), out.index()],
                scalars: &[Scalar::U32(n)],
                textures: &[],
                images: &[],
            },
            [n.div_ceil(64), 1, 1],
        )
        .unwrap();

        let raw = dev.read_buffer(out, 0, size).unwrap();
        for (i, value) in input.iter().copied().enumerate() {
            let got = f32::from_ne_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            // the inner x is 0, 2, 4 and never the outer one; then twice the sum, 2 * (6 + 2)
            assert_eq!(got, value + 16.0, "out[{i}]");
        }

        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        dev.destroy_buffer(src);
        dev.destroy_buffer(out);
    }

    #[test]
    fn zsl_inverse_trigonometry_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const ARC_ZSL: ZslShader = zsl_shader!(
            push P { len: u32 }
            @workgroup_size(64)
            kernel arcs(src: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
                let i = id.x
                if i < p.len {
                    let x = src[i]
                    out[i] = asin(x) + acos(x) + atan(x) + atan2(x, -0.5)
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 128u32;
        let size = u64::from(n) * 4;
        let desc = BufferDesc {
            size,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::Upload,
        };
        let src = dev.create_buffer(desc).unwrap();
        let out = dev.create_buffer(desc).unwrap();
        let input: Vec<f32> = (0..n).map(|i| -0.5 + i as f32 / n as f32).collect();
        dev.write_buffer(
            src,
            0,
            u32s_to_bytes(unsafe { from_raw_parts(input.as_ptr() as *const u32, input.len()) }),
        )
        .unwrap();

        let shader = dev.create_shader(ARC_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &[src.index(), out.index()],
                scalars: &[Scalar::U32(n)],
                textures: &[],
                images: &[],
            },
            [n.div_ceil(64), 1, 1],
        )
        .unwrap();

        let raw = dev.read_buffer(out, 0, size).unwrap();
        for (i, value) in input.iter().copied().enumerate() {
            let got = f32::from_ne_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            let expected = value.asin() + value.acos() + value.atan() + value.atan2(-0.5);
            assert!((got - expected).abs() < 2e-5, "out[{i}] mismatch");
        }

        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        dev.destroy_buffer(src);
        dev.destroy_buffer(out);
    }

    #[test]
    fn zsl_dot4_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const DOT4_ZSL: ZslShader = zsl_shader!(
            push P { n: u32 }
            @workgroup_size(64)
            kernel dot4(x: device buffer<i32>, y: device buffer<u32>, k: device buffer<i32>, z: device buffer<u32>, out_i: device mut buffer<i32>, out_iu: device mut buffer<i32>, out_u: device mut buffer<u32>, p: P, id: global_id) {
                let i = id.x
                if i < p.n {
                    out_i[i] = dot4_i8(x[i], x[i ^ 1], k[i])
                    out_iu[i] = dot4_iu8(x[i], y[i], k[i])
                    out_u[i] = dot4_u8(y[i], y[i ^ 1], z[i])
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 256u32;
        let size = u64::from(n) * 4;
        let input = BufferDesc {
            size,
            usage: BufferUsage::STORAGE,
            memory: MemoryUsage::Upload,
        };
        let output = BufferDesc {
            size,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::Upload,
        };
        const EDGE: [u8; 4] = [0x80, 0x7f, 0xff, 0x00];
        let word = |i: u32| {
            u32::from_le_bytes([
                EDGE[(i % 4) as usize],
                EDGE[((i / 4 + 1) % 4) as usize],
                EDGE[((i / 2 + 2) % 4) as usize],
                (i.wrapping_mul(0x9e37_79b9) >> 24) as u8,
            ])
        };
        let xs: Vec<u32> = (0..n).map(word).collect();
        let ys: Vec<u32> = (0..n).map(|i| word(i + 7)).collect();
        let ks: Vec<u32> = (0..n).map(|i| i32::MAX as u32 - i % 100).collect();
        let zs: Vec<u32> = (0..n).map(|i| u32::MAX - i % 100).collect();
        let inputs: Vec<_> = [&xs, &ys, &ks, &zs]
            .iter()
            .map(|data| {
                let buf = dev.create_buffer(input).unwrap();
                dev.write_buffer(buf, 0, u32s_to_bytes(data)).unwrap();
                buf
            })
            .collect();
        let outs: Vec<_> = (0..3).map(|_| dev.create_buffer(output).unwrap()).collect();

        let shader = dev.create_shader(DOT4_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        let slots: Vec<u32> = inputs.iter().chain(&outs).map(|b| b.index()).collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[Scalar::U32(n)],
                textures: &[],
                images: &[],
            },
            [n.div_ceil(64), 1, 1],
        )
        .unwrap();

        let words = |b| -> Vec<u32> {
            dev.read_buffer(b, 0, size)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };
        let (got_i, got_iu, got_u) = (words(outs[0]), words(outs[1]), words(outs[2]));
        let s8 = |w: u32, l: u32| ((w >> (8 * l)) as u8) as i8 as i32;
        let u8l = |w: u32, l: u32| ((w >> (8 * l)) & 0xff) as i32;
        for i in 0..n as usize {
            let (x, x2, y, y2) = (xs[i], xs[i ^ 1], ys[i], ys[i ^ 1]);
            let (mut want_i, mut want_iu, mut want_u) = (ks[i] as i32, ks[i] as i32, zs[i]);
            for l in 0..4 {
                want_i = want_i.wrapping_add(s8(x, l).wrapping_mul(s8(x2, l)));
                want_iu = want_iu.wrapping_add(s8(x, l).wrapping_mul(u8l(y, l)));
                want_u = want_u.wrapping_add((u8l(y, l) * u8l(y2, l)) as u32);
            }
            assert_eq!(got_i[i] as i32, want_i, "dot4_i8 at {i}");
            assert_eq!(got_iu[i] as i32, want_iu, "dot4_iu8 at {i}");
            assert_eq!(got_u[i], want_u, "dot4_u8 at {i}");
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for b in inputs.into_iter().chain(outs) {
            dev.destroy_buffer(b);
        }
    }

    /// f16 results: products and sums combine unrounded, then round once.
    mod packed_ref {
        #[derive(Clone, Copy)]
        enum Fin {
            Zero(bool),
            Num(bool, i128, i32),
            Inf(bool),
            Nan,
        }

        fn classify(h: u16) -> Fin {
            let neg = h >> 15 == 1;
            let exp = (h >> 10) & 0x1f;
            let frac = i128::from(h & 0x3ff);
            match exp {
                0x1f if frac == 0 => Fin::Inf(neg),
                0x1f => Fin::Nan,
                0 if frac == 0 => Fin::Zero(neg),
                0 => Fin::Num(neg, frac, -24),
                _ => Fin::Num(neg, frac | 0x400, i32::from(exp) - 25),
            }
        }

        fn sign(f: Fin) -> bool {
            match f {
                Fin::Zero(s) | Fin::Inf(s) | Fin::Num(s, ..) => s,
                Fin::Nan => false,
            }
        }

        fn mul(a: Fin, b: Fin) -> Fin {
            let s = sign(a) ^ sign(b);
            match (a, b) {
                (Fin::Nan, _) | (_, Fin::Nan) => Fin::Nan,
                (Fin::Inf(_), Fin::Zero(_)) | (Fin::Zero(_), Fin::Inf(_)) => Fin::Nan,
                (Fin::Inf(_), _) | (_, Fin::Inf(_)) => Fin::Inf(s),
                (Fin::Zero(_), _) | (_, Fin::Zero(_)) => Fin::Zero(s),
                (Fin::Num(_, m1, e1), Fin::Num(_, m2, e2)) => Fin::Num(s, m1 * m2, e1 + e2),
            }
        }

        fn add(a: Fin, b: Fin) -> Fin {
            match (a, b) {
                (Fin::Nan, _) | (_, Fin::Nan) => Fin::Nan,
                (Fin::Inf(x), Fin::Inf(y)) => {
                    if x == y {
                        Fin::Inf(x)
                    } else {
                        Fin::Nan
                    }
                }
                (Fin::Inf(x), _) | (_, Fin::Inf(x)) => Fin::Inf(x),
                (Fin::Zero(x), Fin::Zero(y)) => Fin::Zero(x && y),
                (Fin::Zero(_), o) | (o, Fin::Zero(_)) => o,
                (Fin::Num(sa, ma, ea), Fin::Num(sb, mb, eb)) => {
                    let e = ea.min(eb);
                    let va = (if sa { -ma } else { ma }) << (ea - e);
                    let vb = (if sb { -mb } else { mb }) << (eb - e);
                    let s = va + vb;
                    if s == 0 {
                        Fin::Zero(false)
                    } else {
                        Fin::Num(s < 0, s.abs(), e)
                    }
                }
            }
        }

        /// `m * 2^e` (m > 0) to f16, nearest even.
        fn round(neg: bool, m: u128, e: i32) -> u16 {
            let bitlen = (128 - m.leading_zeros()) as i32;
            let drop = (bitlen - 11).max(-24 - e);
            let (mut q, mut qe) = if drop <= 0 {
                (m << (-drop) as u32, e + drop)
            } else if drop >= 127 {
                (0, -24)
            } else {
                let d = drop as u32;
                let mut q = m >> d;
                let rem = m & ((1u128 << d) - 1);
                let half = 1u128 << (d - 1);
                if rem > half || (rem == half && q & 1 == 1) {
                    q += 1;
                }
                (q, e + drop)
            };
            let sign = u16::from(neg) << 15;
            if q == 0 {
                return sign;
            }
            while q >= 2048 {
                q >>= 1;
                qe += 1;
            }
            if q >= 1024 {
                let t = qe + 10;
                if t > 15 {
                    return sign | 0x7c00;
                }
                sign | (((t + 15) as u16) << 10) | (q as u16 - 1024)
            } else {
                sign | q as u16
            }
        }

        fn bits(f: Fin) -> u16 {
            match f {
                Fin::Nan => 0x7e00,
                Fin::Inf(s) => (u16::from(s) << 15) | 0x7c00,
                Fin::Zero(s) => u16::from(s) << 15,
                Fin::Num(s, m, e) => round(s, m as u128, e),
            }
        }

        pub fn add16(a: u16, b: u16) -> u16 {
            bits(add(classify(a), classify(b)))
        }

        pub fn mul16(a: u16, b: u16) -> u16 {
            bits(mul(classify(a), classify(b)))
        }

        pub fn fma16(a: u16, b: u16, c: u16) -> u16 {
            bits(add(mul(classify(a), classify(b)), classify(c)))
        }

        fn to_f32(h: u16) -> f32 {
            match classify(h) {
                Fin::Nan => f32::NAN,
                Fin::Inf(s) => {
                    if s {
                        f32::NEG_INFINITY
                    } else {
                        f32::INFINITY
                    }
                }
                Fin::Zero(s) => {
                    if s {
                        -0.0
                    } else {
                        0.0
                    }
                }
                Fin::Num(s, m, e) => {
                    let v = m as f32 * 2f32.powi(e);
                    if s { -v } else { v }
                }
            }
        }

        /// Products exact in f32, then two f32 adds.
        pub fn dot2(a: u32, b: u32, acc: f32) -> f32 {
            let p0 = to_f32(a as u16) * to_f32(b as u16);
            let p1 = to_f32((a >> 16) as u16) * to_f32((b >> 16) as u16);
            (acc + p0) + p1
        }

        pub fn lanes(a: u32, b: u32, f: impl Fn(u16, u16) -> u16) -> u32 {
            u32::from(f(a as u16, b as u16))
                | (u32::from(f((a >> 16) as u16, (b >> 16) as u16)) << 16)
        }

        pub fn lanes3(a: u32, b: u32, c: u32, f: impl Fn(u16, u16, u16) -> u16) -> u32 {
            u32::from(f(a as u16, b as u16, c as u16))
                | (u32::from(f((a >> 16) as u16, (b >> 16) as u16, (c >> 16) as u16)) << 16)
        }

        /// Bit-exact per f16 lane, except that any NaN matches any NaN.
        pub fn same_f16x2(got: u32, want: u32) -> bool {
            let lane_ok = |g: u16, w: u16| {
                let nan = |h: u16| (h & 0x7fff) > 0x7c00;
                (nan(g) && nan(w)) || g == w
            };
            lane_ok(got as u16, want as u16) && lane_ok((got >> 16) as u16, (want >> 16) as u16)
        }

        pub fn pk_add_u16(a: u32, b: u32) -> u32 {
            lanes(a, b, |x, y| x.wrapping_add(y))
        }

        pub fn pk_mul_u16(a: u32, b: u32) -> u32 {
            lanes(a, b, |x, y| x.wrapping_mul(y))
        }

        pub fn pk_mad_u16(a: u32, b: u32, c: u32) -> u32 {
            lanes3(a, b, c, |x, y, z| x.wrapping_mul(y).wrapping_add(z))
        }

        pub fn funnel_shr(hi: u32, lo: u32, s: u32) -> u32 {
            ((u64::from(hi) << 32 | u64::from(lo)) >> (s & 31)) as u32
        }

        /// CUDA `__byte_perm` with the 3-bit selector and no sign mode.
        pub fn byte_perm(a: u32, b: u32, sel: u32) -> u32 {
            let src = u64::from(a) | (u64::from(b) << 32);
            (0..4).fold(0u32, |out, i| {
                let k = (sel >> (4 * i)) & 7;
                let byte = ((src >> (8 * k)) & 0xff) as u32;
                out | (byte << (8 * i))
            })
        }
    }

    #[test]
    fn zsl_packed_ops_run_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const PACKED_ZSL: ZslShader = zsl_shader!(
            push P { n: u32 }
            @workgroup_size(64)
            kernel packed(x: device buffer<u32>, y: device buffer<u32>, z: device buffer<u32>, f: device buffer<f32>, o1: device mut buffer<u32>, o2: device mut buffer<u32>, o3: device mut buffer<u32>, o4: device mut buffer<u32>, o5: device mut buffer<u32>, o6: device mut buffer<u32>, o7: device mut buffer<u32>, o8: device mut buffer<u32>, of: device mut buffer<f32>, o9: device mut buffer<u32>, o10: device mut buffer<u32>, p: P, id: global_id) {
                let i = id.x
                if i < p.n {
                    o1[i] = pk_add_u16(x[i], y[i])
                    o2[i] = pk_mul_u16(x[i], y[i])
                    o3[i] = pk_mad_u16(x[i], y[i], z[i])
                    o4[i] = pk_add_f16(x[i], y[i])
                    o5[i] = pk_mul_f16(x[i], y[i])
                    o6[i] = pk_fma_f16(x[i], y[i], z[i])
                    o7[i] = funnel_shr(x[i], y[i], z[i])
                    o8[i] = byte_perm(x[i], y[i], z[i])
                    of[i] = dot2_f16(x[i], y[i], f[i])
                    o9[i] = pk_mul_f16(x[i], 0x3c003c00u32)
                    o10[i] = pk_add_u16(x[i], 0x3c003c00u32) + (-2147483648) + 0b1010 + 0o17 + 0xffffffffu32
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 1024u32;
        let size = u64::from(n) * 4;
        let input = BufferDesc {
            size,
            usage: BufferUsage::STORAGE,
            memory: MemoryUsage::Upload,
        };
        let output = BufferDesc {
            size,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::Upload,
        };
        const F16_EDGE: [u16; 16] = [
            0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0x0001, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff,
            0x3c00, 0xbc00, 0x3555, 0x4000, 0x0200,
        ];
        let half = |s: u32| -> u16 {
            if s.is_multiple_of(3) {
                (s.wrapping_mul(0x9e37_79b9) >> 16) as u16
            } else {
                F16_EDGE[(s % 16) as usize]
            }
        };
        let lanes = |s: u32| u32::from(half(s)) | (u32::from(half(s.wrapping_add(7919))) << 16);
        let mut xs: Vec<u32> = (0..n).map(lanes).collect();
        let mut ys: Vec<u32> = (0..n).map(|i| lanes(i + 4096)).collect();
        let mut zs: Vec<u32> = (0..n)
            .map(|i| match i % 5 {
                0 => 0,
                1 => 31,
                2 => 32,
                3 => 0x7654_3210,
                _ => lanes(i + 8192),
            })
            .collect();
        xs[0] = (xs[0] & 0xffff_0000) | 0x3c01;
        ys[0] = (ys[0] & 0xffff_0000) | 0x3bff;
        zs[0] = (zs[0] & 0xffff_0000) | 0x0009;
        let fs: Vec<f32> = (0..n)
            .map(|i| match i % 4 {
                0 => 0.0,
                1 => -0.0,
                2 => i as f32 * 0.37 - 100.0,
                _ => f32::from_bits(lanes(i + 123)),
            })
            .collect();
        let f_bits: Vec<u32> = fs.iter().map(|v| v.to_bits()).collect();
        let inputs: Vec<_> = [&xs, &ys, &zs, &f_bits]
            .iter()
            .map(|data| {
                let buf = dev.create_buffer(input).unwrap();
                dev.write_buffer(buf, 0, u32s_to_bytes(data)).unwrap();
                buf
            })
            .collect();
        let outs: Vec<_> = (0..11)
            .map(|_| dev.create_buffer(output).unwrap())
            .collect();

        let shader = dev.create_shader(PACKED_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        let slots: Vec<u32> = inputs.iter().chain(&outs).map(|b| b.index()).collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[Scalar::U32(n)],
                textures: &[],
                images: &[],
            },
            [n.div_ceil(64), 1, 1],
        )
        .unwrap();

        let words = |b| -> Vec<u32> {
            dev.read_buffer(b, 0, size)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };
        let got: Vec<Vec<u32>> = outs.iter().map(|b| words(*b)).collect();
        use packed_ref as r;
        for i in 0..n as usize {
            let (x, y, z) = (xs[i], ys[i], zs[i]);
            assert!(
                r::same_f16x2(got[9][i], r::lanes(x, 0x3c00_3c00, r::mul16)),
                "pk_mul_f16 with a hex literal at {i}: x={x:08x}"
            );
            assert_eq!(
                got[10][i],
                r::pk_add_u16(x, 0x3c00_3c00)
                    .wrapping_add(0x8000_0000)
                    .wrapping_add(10)
                    .wrapping_add(15)
                    .wrapping_add(0xffff_ffff),
                "literal expression at {i}"
            );
            let want = [
                r::pk_add_u16(x, y),
                r::pk_mul_u16(x, y),
                r::pk_mad_u16(x, y, z),
                r::lanes(x, y, r::add16),
                r::lanes(x, y, r::mul16),
                r::lanes3(x, y, z, r::fma16),
                r::funnel_shr(x, y, z),
                r::byte_perm(x, y, z),
            ];
            for (k, w) in want.iter().enumerate() {
                let f16_out = (3..=5).contains(&k);
                let ok = if f16_out {
                    r::same_f16x2(got[k][i], *w)
                } else {
                    got[k][i] == *w
                };
                assert!(
                    ok,
                    "output {k} at {i}: got {:08x} want {w:08x} x={x:08x} y={y:08x} z={z:08x}",
                    got[k][i]
                );
            }
            let want_f = r::dot2(x, y, fs[i]);
            let got_f = f32::from_bits(got[8][i]);
            assert!(
                (want_f.is_nan() && got_f.is_nan()) || want_f.to_bits() == got_f.to_bits(),
                "dot2_f16 at {i}: got {got_f:?} want {want_f:?}"
            );
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for b in inputs.into_iter().chain(outs) {
            dev.destroy_buffer(b);
        }
    }

    #[test]
    fn zsl_bitwise_ops_unpack_nibbles_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const NIBBLES_ZSL: ZslShader = zsl_shader!(
            push P { n: u32 }
            @workgroup_size(64)
            kernel nibbles(packed: device buffer<u32>, out: device mut buffer<u32>, p: P, id: global_id) {
                let i = id.x
                if i < p.n {
                    let w = packed[i >> 3]
                    out[i] = ((w >> ((i & 7) << 2)) & 15) | ((i ^ 1) << 8)
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 1000u32;
        let words: Vec<u32> = (0..n.div_ceil(8))
            .map(|i| i.wrapping_mul(0x9e37_79b9))
            .collect();
        let packed = dev
            .create_buffer(BufferDesc {
                size: words.len() as u64 * 4,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let out = dev
            .create_buffer(BufferDesc {
                size: u64::from(n) * 4,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        dev.write_buffer(packed, 0, u32s_to_bytes(&words)).unwrap();
        let shader = dev
            .create_shader(NIBBLES_ZSL.spirv_desc().unwrap())
            .unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &[packed.index(), out.index()],
                scalars: &[Scalar::U32(n)],
                textures: &[],
                images: &[],
            },
            [n.div_ceil(64), 1, 1],
        )
        .unwrap();
        let raw = dev.read_buffer(out, 0, u64::from(n) * 4).unwrap();
        for i in 0..n {
            let at = i as usize * 4;
            let got = u32::from_ne_bytes(raw[at..at + 4].try_into().unwrap());
            let want = ((words[(i >> 3) as usize] >> ((i & 7) << 2)) & 15) | ((i ^ 1) << 8);
            assert_eq!(got, want, "at {i}");
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        dev.destroy_buffer(packed);
        dev.destroy_buffer(out);
    }

    /// f32 to nearest f16, ties to even, exact in f64. 65520 and up round to inf. NaN, inf,
    /// zero pass.
    fn f16_round_ref(x: f32) -> f32 {
        if !x.is_finite() || x == 0.0 {
            return x;
        }
        let mag = f64::from(x.abs());
        if mag >= 65520.0 {
            return f32::INFINITY.copysign(x);
        }
        let scale = 2f64.powf(mag.log2().floor() - 10.0);
        let rounded = (mag / scale).round_ties_even() * scale;
        (rounded as f32).copysign(x)
    }

    #[test]
    fn signed_remainders_keep_the_dividend_sign() {
        use zengpu_shader::{ZslShader, zsl_shader};
        const REM: ZslShader = zsl_shader!(
            push P { len: u32 }
            @workgroup_size(32)
            kernel rem(a: device buffer<i32>, b: device buffer<i32>, out: device mut buffer<i32>, p: P, id: global_id) {
                if id.x < p.len { out[id.x] = a[id.x] % b[id.x] }
            }
        );
        let Some(dev) = try_device() else { return };
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut expected = Vec::new();
        for a in [
            i32::MIN,
            i32::MIN + 1,
            -1500,
            -7,
            -1,
            0,
            1,
            7,
            1500,
            i32::MAX,
        ] {
            for b in [i32::MIN, -1500, -7, -5, -1, 1, 5, 7, 1500, i32::MAX] {
                if let Some(rem) = a.checked_rem(b) {
                    left.push(a);
                    right.push(b);
                    expected.push(rem);
                }
            }
        }
        let upload = |values: &[i32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buffer = dev
                .create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    usage: BufferUsage::STORAGE | BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buffer, 0, &bytes).unwrap();
            buffer
        };
        let buffers = [upload(&left), upload(&right), upload(&vec![0; left.len()])];
        let shader = dev.create_shader(REM.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [32, 1, 1],
            })
            .unwrap();
        let slots = buffers.map(|b| b.index());
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[Scalar::U32(left.len() as u32)],
                textures: &[],
                images: &[],
            },
            [(left.len() as u32).div_ceil(32), 1, 1],
        )
        .unwrap();
        let bytes = dev
            .read_buffer(buffers[2], 0, (left.len() * 4) as u64)
            .unwrap();
        for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(
                i32::from_le_bytes(*chunk),
                expected[i],
                "{} % {}",
                left[i],
                right[i]
            );
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buffer in buffers {
            dev.destroy_buffer(buffer);
        }
    }

    #[test]
    fn zsl_scalar_features_run_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const FEATURES_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel scalar_features(ua: device buffer<u32>, ia: device buffer<i32>, fa: device buffer<f32>, sb: device buffer<i8>, ub: device buffer<u8>, ou: device mut buffer<u32>, oi: device mut buffer<i32>, of: device mut buffer<f32>, ob: device mut buffer<i8>, oub: device mut buffer<u8>, oh: device mut buffer<i32>, oh2: device mut buffer<i32>, ofr: device mut buffer<f32>, osel: device mut buffer<i32>, id: global_id) {
                let i = id.x
                ou[i] = ua[i] % 7u
                oi[i] = ia[i] % 5
                of[i] = fa[i] % 2.5
                ob[i] = sb[i] + 1
                oub[i] = ub[i] + 1
                oh[i] = i32(fa[i] * 3.0)
                oh2[i] = i32(ua[i])
                ofr[i] = f16_round(fa[i])
                osel[i] = select(ia[i] < 0, ia[i] * 2, ia[i])
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 256usize;
        let ua: Vec<u32> = (0..n as u32).map(|i| i * 37 + 5).collect();
        let ia: Vec<i32> = (0..n as i32).map(|i| i * 13 - 1500).collect();
        let fa: Vec<f32> = (0..n)
            .map(|i| match i % 16 {
                0 => 3.0e9,
                1 => -3.0e9,
                _ => i as f32 * 0.37 - 40.0,
            })
            .collect();
        let sb: Vec<u8> = (0..n as i32).map(|i| (i * 7 - 500) as i8 as u8).collect();
        let ub: Vec<u8> = (0..n).map(|i| (i * 11 % 256) as u8).collect();
        let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let i32_bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let make = |data: &[u8], usage: BufferUsage| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size: data.len() as u64,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let input = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let inputs = [
            make(&u32_bytes(&ua), input),
            make(&i32_bytes(&ia), input),
            make(&f32_bytes(&fa), input),
            make(&sb, input),
            make(&ub, input),
        ];
        let out_sizes = [1024u64, 1024, 1024, 256, 256, 1024, 1024, 1024, 1024];
        let outs: Vec<_> = out_sizes
            .iter()
            .map(|&s| make(&vec![0u8; s as usize], output))
            .collect();

        let shader = dev
            .create_shader(FEATURES_ZSL.spirv_desc().unwrap())
            .unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [32, 1, 1],
            })
            .unwrap();
        let slots: Vec<u32> = inputs
            .iter()
            .chain(outs.iter())
            .map(|b| b.index())
            .collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[],
                textures: &[],
                images: &[],
            },
            [8, 1, 1],
        )
        .unwrap();
        let read = |b: zengpu_hal::BufferHandle, len: u64| dev.read_buffer(b, 0, len).unwrap();
        let words = |b: zengpu_hal::BufferHandle| -> Vec<u32> {
            read(b, 1024)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };
        let ou = words(outs[0]);
        let oi: Vec<i32> = words(outs[1]).into_iter().map(|w| w as i32).collect();
        let of: Vec<f32> = words(outs[2]).into_iter().map(f32::from_bits).collect();
        let ob = read(outs[3], 256);
        let oub = read(outs[4], 256);
        let oh: Vec<i32> = words(outs[5]).into_iter().map(|w| w as i32).collect();
        let oh2: Vec<i32> = words(outs[6]).into_iter().map(|w| w as i32).collect();
        let ofr: Vec<f32> = words(outs[7]).into_iter().map(f32::from_bits).collect();
        let osel: Vec<i32> = words(outs[8]).into_iter().map(|w| w as i32).collect();
        for i in 0..n {
            assert_eq!(ou[i], ua[i] % 7, "u32 % at {i}");
            assert_eq!(oi[i], ia[i] % 5, "i32 % at {i}");
            assert!(
                of[i] == fa[i] % 2.5,
                "f32 % at {i}: {} vs {}",
                of[i],
                fa[i] % 2.5
            );
            assert_eq!(ob[i], sb[i].wrapping_add(1), "i8 store at {i}");
            assert_eq!(oub[i], ub[i].wrapping_add(1), "u8 store at {i}");
            assert_eq!(oh[i], (fa[i] * 3.0) as i32, "i32(f32) at {i}");
            assert_eq!(oh2[i], ua[i] as i32, "i32(u32) at {i}");
            let want_round = f16_round_ref(fa[i]);
            assert!(
                ofr[i] == want_round || (ofr[i].is_nan() && want_round.is_nan()),
                "f16_round at {i}: {} vs {want_round}",
                ofr[i]
            );
            let want_sel = if ia[i] < 0 { ia[i] * 2 } else { ia[i] };
            assert_eq!(osel[i], want_sel, "select at {i}");
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for b in inputs.into_iter().chain(outs) {
            dev.destroy_buffer(b);
        }
    }

    /// `frag_load_a/b` from f32 shared: each subgroup stages its tile in f16 workgroup memory.
    #[test]
    fn zsl_frag_ab_from_shared_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const SHARED_AB_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel frag_shared_ab(a: device buffer<f32>, b: device buffer<f32>, c: device buffer<f32>, out: device mut buffer<f32>) {
                shared sa: array<f32, 256>
                shared sb: array<f32, 256>
                let lane = local_id().x
                for i in 0..8 {
                    sa[lane + i * 32] = a[lane + i * 32]
                    sb[lane + i * 32] = b[lane + i * 32]
                }
                barrier()
                let fa: frag<f16, 16, 16, a> = frag_load_a(sa, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b(sb, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                let d = mma(fa, fb, acc)
                frag_store(out, 0, 16, d)
            }
        );

        let Some(dev) = try_device() else { return };
        if dev.compute_caps().mma.is_empty() {
            return;
        }
        let fa: Vec<f32> = (0..256)
            .map(|i| ((i * 7 + 3) % 9 - 4) as f32 / 4.0)
            .collect();
        let fb: Vec<f32> = (0..256)
            .map(|i| ((i * 5 + 1) % 9 - 4) as f32 / 4.0)
            .collect();
        let fc: Vec<f32> = (0..256).map(|i| ((i * 3) % 11) as f32 - 5.0).collect();
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let make = |data: &[u8], usage: BufferUsage| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size: data.len() as u64,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let input = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let a = make(&f32_bytes(&fa), input);
        let b = make(&f32_bytes(&fb), input);
        let c = make(&f32_bytes(&fc), input);
        let out = make(&[0u8; 1024], output);

        let shader = dev
            .create_shader(SHARED_AB_ZSL.spirv_desc().unwrap())
            .unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [32, 1, 1],
            })
            .unwrap();
        let slots: Vec<u32> = [a, b, c, out].iter().map(|b| b.index()).collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[],
                textures: &[],
                images: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let got: Vec<f32> = dev
            .read_buffer(out, 0, 1024)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        for m in 0..16 {
            for n in 0..16 {
                let mut s = fc[m * 16 + n];
                for k in 0..16 {
                    s += fa[m * 16 + k] * fb[k * 16 + n];
                }
                let at = m * 16 + n;
                assert!(
                    (got[at] - s).abs() <= 1e-3 * s.abs().max(1.0),
                    "shared a/b mma at ({m}, {n}): got {} want {s}",
                    got[at]
                );
            }
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buf in [a, b, c, out] {
            dev.destroy_buffer(buf);
        }
    }

    /// `u32x4` buffer elements on SPIR-V. Scalar tail past the last full vector.
    #[test]
    fn zsl_u32x4_copy_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const VEC_COPY_ZSL: ZslShader = zsl_shader!(
            push P { n: u32, tail: u32 }
            @workgroup_size(64)
            kernel vec_copy(src: device buffer<u32x4>, out: device mut buffer<u32x4>, words: device buffer<u32>, out_words: device mut buffer<u32>, p: P, id: global_id) {
                if id.x < p.n {
                    let v = src[id.x]
                    out[id.x] = u32x4(v.w, v.z, v.y + v.x, v.x)
                }
                if id.x < p.tail {
                    out_words[p.n * 4 + id.x] = words[p.n * 4 + id.x]
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let (n, tail) = (5u32, 3u32);
        let words: Vec<u32> = (0..32u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let src_words: Vec<u32> = (0..20u32)
            .map(|i| i.wrapping_mul(40_503) ^ 0x9e37)
            .collect();
        let as_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let make = |data: &[u8], usage: BufferUsage| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size: data.len() as u64,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let input = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let src = make(&as_bytes(&src_words), input);
        let wbuf = make(&as_bytes(&words), input);
        let out = make(&as_bytes(&[0u32; 20]), output);
        let out_words = make(&as_bytes(&[0u32; 32]), output);

        let shader = dev
            .create_shader(VEC_COPY_ZSL.spirv_desc().unwrap())
            .unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        let slots: Vec<u32> = [src, out, wbuf, out_words]
            .iter()
            .map(|b| b.index())
            .collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[Scalar::U32(n), Scalar::U32(tail)],
                textures: &[],
                images: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let read = |b: zengpu_hal::BufferHandle, count: usize| -> Vec<u32> {
            dev.read_buffer(b, 0, (count * 4) as u64)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };
        let got = read(out, 20);
        for i in 0..n as usize {
            let v = &src_words[i * 4..i * 4 + 4];
            let want = [v[3], v[2], v[1].wrapping_add(v[0]), v[0]];
            assert_eq!(&got[i * 4..i * 4 + 4], &want, "vector {i}");
        }
        let got_words = read(out_words, 32);
        let tail_start = (n * 4) as usize;
        for i in 0..tail as usize {
            assert_eq!(
                got_words[tail_start + i],
                words[tail_start + i],
                "tail word {i}"
            );
        }
        assert!(got_words[..tail_start].iter().all(|&w| w == 0));
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buf in [src, wbuf, out, out_words] {
            dev.destroy_buffer(buf);
        }
    }

    /// `C = A*B + C` on one 16x16x16 tile. Exercise each supported input type.
    #[test]
    fn zsl_frag_mma_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const FRAG_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel frag_gemm(a: device buffer<f16>, b: device buffer<f16>, c: device buffer<f32>, out: device mut buffer<f32>, ba: device buffer<u32>, bb: device buffer<u32>, ci: device buffer<i32>, oi: device mut buffer<i32>, zout: device mut buffer<f32>) {
                let fa: frag<f16, 16, 16, a> = frag_load_a(a, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b(b, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                let d = mma(fa, fb, acc)
                frag_store(out, 0, 16, d)
                let zacc: frag<f32, 16, 16, acc> = frag_zero_acc()
                let dz = mma(fa, fb, zacc)
                frag_store(zout, 0, 16, dz)
                let ia: frag<i8, 16, 16, a> = frag_load_a(ba, 0, 16)
                let ib: frag<i8, 16, 16, b> = frag_load_b(bb, 0, 16)
                let iacc: frag<i32, 16, 16, acc> = frag_load_acc(ci, 0, 16)
                let id2 = mma(ia, ib, iacc)
                frag_store(oi, 0, 16, id2)
            }
        );

        const FLOAT_FRAG: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel frag_float(a: device buffer<f16>, b: device buffer<f16>, c: device buffer<f32>, out: device mut buffer<f32>, ba: device buffer<u32>, bb: device buffer<u32>, ci: device buffer<i32>, oi: device mut buffer<i32>, zout: device mut buffer<f32>) {
                let fa: frag<f16, 16, 16, a> = frag_load_a(a, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b(b, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                frag_store(out, 0, 16, mma(fa, fb, acc))
                let zero: frag<f32, 16, 16, acc> = frag_zero_acc()
                frag_store(zout, 0, 16, mma(fa, fb, zero))
            }
        );

        let Some(dev) = try_device() else { return };
        if !has_mma(&*dev, zengpu_hal::DType::F16) {
            return;
        }
        let f16_bits = |x: f32| -> u16 {
            if x == 0.0 {
                return 0;
            }
            let b = x.to_bits();
            let sign = (b >> 16) & 0x8000;
            let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
            let m = (b >> 13) & 0x3ff;
            (sign | ((e as u32) << 10) | m) as u16
        };
        let fa: Vec<f32> = (0..256)
            .map(|i| ((i * 7 + 3) % 9 - 4) as f32 / 4.0)
            .collect();
        let fb: Vec<f32> = (0..256)
            .map(|i| ((i * 5 + 1) % 9 - 4) as f32 / 4.0)
            .collect();
        let fc: Vec<f32> = (0..256).map(|i| ((i * 3) % 11) as f32 - 5.0).collect();
        let ba8: Vec<i8> = (0..256).map(|i| ((i * 5 + 2) % 16) as i8 - 8).collect();
        let bb8: Vec<i8> = (0..256).map(|i| ((i * 11 + 7) % 16) as i8 - 8).collect();
        let ci: Vec<i32> = (0..256i32).map(|i| i % 13 - 6).collect();
        let f16_bytes =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| f16_bits(x).to_le_bytes()).collect() };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let i32_bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let packed: Vec<u8> = ba8.iter().chain(&bb8).map(|&b| b as u8).collect();
        let (pa, pb) = packed.split_at(256);
        let make = |size: u64, usage: BufferUsage, data: &[u8]| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let input = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let a = make(512, input, &f16_bytes(&fa));
        let b = make(512, input, &f16_bytes(&fb));
        let c = make(1024, input, &f32_bytes(&fc));
        let ba = make(256, input, pa);
        let bb = make(256, input, pb);
        let ci_buf = make(1024, input, &i32_bytes(&ci));
        let out = make(1024, output, &[0u8; 1024]);
        let oi = make(1024, output, &[0u8; 1024]);
        let zout = make(1024, output, &[0u8; 1024]);

        let (shader, int8) = mixed_or_float_shader(&*dev, &FRAG_ZSL, &FLOAT_FRAG);
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [32, 1, 1],
            })
            .unwrap();
        let slots: Vec<u32> = [a, b, c, out, ba, bb, ci_buf, oi, zout]
            .iter()
            .map(|b| b.index())
            .collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[],
                textures: &[],
                images: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let floats = |b| -> Vec<f32> {
            dev.read_buffer(b, 0, 1024)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let ints = |b| -> Vec<i32> {
            dev.read_buffer(b, 0, 1024)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        };
        let (got_f, got_i, got_z) = (floats(out), ints(oi), floats(zout));
        for m in 0..16 {
            for n in 0..16 {
                let mut s = fc[m * 16 + n];
                let mut si = ci[m * 16 + n];
                for k in 0..16 {
                    s += fa[m * 16 + k] * fb[k * 16 + n];
                    si = si.wrapping_add(i32::from(ba8[m * 16 + k]) * i32::from(bb8[k * 16 + n]));
                }
                let at = m * 16 + n;
                assert!(
                    (got_f[at] - s).abs() <= 1e-3 * s.abs().max(1.0),
                    "f16 mma at ({m}, {n}): got {} want {s}",
                    got_f[at]
                );
                if int8 {
                    assert_eq!(got_i[at], si, "i8 mma at ({m}, {n})");
                }
                let p: f32 = (0..16).map(|k| fa[m * 16 + k] * fb[k * 16 + n]).sum();
                assert!(
                    (got_z[at] - p).abs() <= 1e-3 * p.abs().max(1.0),
                    "zero-acc mma at ({m}, {n}): got {} want {p}",
                    got_z[at]
                );
            }
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buf in [a, b, c, out, ba, bb, ci_buf, oi, zout] {
            dev.destroy_buffer(buf);
        }
    }

    /// Stores narrow into shared arrays on RADV (RNE for f16 and bf16).
    #[test]
    fn zsl_typed_shared_round_trips_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const TYPED_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel typed_rt(a: device buffer<f32>, ci: device buffer<i32>, ui: device buffer<u8>, ub: device buffer<u32>, oh: device mut buffer<f32>, oq: device mut buffer<i32>, ou: device mut buffer<u32>, ow: device mut buffer<f32>, on: device mut buffer<u32>) {
                shared sh: array<f16, 256>
                shared sq: array<i8, 256>
                shared su: array<u8, 256>
                shared sw: array<bf16, 256>
                shared sn: array<u32, 256>
                let lane = local_id().x
                for i in 0..8 {
                    sh[lane + i * 32] = a[lane + i * 32]
                    sq[lane + i * 32] = ci[lane + i * 32]
                    su[lane + i * 32] = ui[lane + i * 32]
                    sw[lane + i * 32] = a[lane + i * 32]
                    sn[lane + i * 32] = ub[lane + i * 32]
                }
                barrier()
                for i in 0..8 {
                    oh[lane + i * 32] = sh[lane + i * 32]
                    oq[lane + i * 32] = sq[lane + i * 32]
                    ou[lane + i * 32] = su[lane + i * 32]
                    ow[lane + i * 32] = sw[lane + i * 32]
                    on[lane + i * 32] = sn[lane + i * 32]
                }
            }
        );

        let f16_round = |x: f32| -> f32 {
            if !x.is_finite() || x == 0.0 {
                return x;
            }
            let a = x.abs();
            if a >= 65520.0 {
                return f32::INFINITY.copysign(x);
            }
            let e = a.log2().floor().max(-14.0);
            let q = 2f32.powf(e - 10.0);
            ((a / q).round_ties_even() * q).copysign(x)
        };
        let bf16_round = |x: f32| -> f32 {
            if !x.is_finite() {
                return x;
            }
            let b = x.to_bits();
            f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
        };

        let Some(dev) = try_device() else { return };
        let a_vals: Vec<f32> = (0..256)
            .map(|i| {
                [
                    0.1,
                    65504.0,
                    65520.0,
                    1.0 + 2f32.powi(-11),
                    1.0 + 3.0 * 2f32.powi(-11),
                    1e-5,
                    -2.5e-7,
                    123.456,
                    2.75,
                    -0.0,
                ][i % 10]
            })
            .collect();
        let ci: Vec<i32> = (0..256i32).map(|i| i * 37 - 4000).collect();
        let ui: Vec<u8> = (0..256u32).map(|i| (i * 53 % 256) as u8).collect();
        let ub: Vec<u32> = (0..256u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let i32_bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let make = |size: u64, usage: BufferUsage, data: &[u8]| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let input = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let a = make(1024, input, &f32_bytes(&a_vals));
        let c = make(1024, input, &i32_bytes(&ci));
        let u8s = make(256, input, &ui);
        let uw = make(1024, input, &u32_bytes(&ub));
        let oh = make(1024, output, &[0u8; 1024]);
        let oq = make(1024, output, &[0u8; 1024]);
        let ou = make(1024, output, &[0u8; 1024]);
        let ow = make(1024, output, &[0u8; 1024]);
        let on = make(1024, output, &[0u8; 1024]);

        let shader = dev.create_shader(TYPED_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline_with(
                ComputePipelineDesc {
                    shader,
                    entry: "main",
                    block: [32, 1, 1],
                },
                zengpu_hal::ComputePipelineHints {
                    subgroup_size: Some(32),
                    capture_stats: false,
                },
            )
            .unwrap();
        let slots: Vec<u32> = [a, c, u8s, uw, oh, oq, ou, ow, on]
            .iter()
            .map(|b| b.index())
            .collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[],
                textures: &[],
                images: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let read = |b| dev.read_buffer(b, 0, 1024).unwrap();
        let floats = |b| -> Vec<f32> {
            read(b)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let ints = |b| -> Vec<i32> {
            read(b)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        };
        let uints = |b| -> Vec<u32> {
            read(b)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };
        let (got_h, got_q, got_u) = (floats(oh), ints(oq), uints(ou));
        let (got_w, got_n) = (floats(ow), uints(on));
        for i in 0..256 {
            assert_eq!(
                got_h[i].to_bits(),
                f16_round(a_vals[i]).to_bits(),
                "f16 shared at {i}"
            );
            assert_eq!(got_q[i], i32::from(ci[i] as i8), "i8 narrowing at {i}");
            assert_eq!(got_u[i], u32::from(ui[i]), "u8 shared at {i}");
            assert_eq!(
                got_w[i].to_bits(),
                bf16_round(a_vals[i]).to_bits(),
                "bf16 shared at {i}"
            );
            assert_eq!(got_n[i], ub[i], "u32 shared at {i}");
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buf in [a, c, u8s, uw, oh, oq, ou, ow, on] {
            dev.destroy_buffer(buf);
        }
    }

    /// `frag_load_a/b` load straight from f16 and i8 shared arrays, with no f16 stage.
    #[test]
    fn zsl_frag_from_typed_shared_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const SHARED_FRAG: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel shared_frag(a: device buffer<f16>, b: device buffer<f16>, c: device buffer<f32>, ba: device buffer<i32>, bb: device buffer<i32>, ci: device buffer<i32>, out: device mut buffer<f32>, oi: device mut buffer<i32>) {
                shared sa: array<f16, 256>
                shared sb: array<f16, 256>
                shared qa: array<i8, 256>
                shared qb: array<i8, 256>
                let lane = local_id().x
                for i in 0..8 {
                    sa[lane + i * 32] = a[lane + i * 32]
                    sb[lane + i * 32] = b[lane + i * 32]
                    qa[lane + i * 32] = ba[lane + i * 32]
                    qb[lane + i * 32] = bb[lane + i * 32]
                }
                barrier()
                let fa: frag<f16, 16, 16, a> = frag_load_a(sa, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b(sb, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                frag_store(out, 0, 16, mma(fa, fb, acc))
                let ia: frag<i8, 16, 16, a> = frag_load_a(qa, 0, 16)
                let ib: frag<i8, 16, 16, b> = frag_load_b(qb, 0, 16)
                let iacc: frag<i32, 16, 16, acc> = frag_load_acc(ci, 0, 16)
                frag_store(oi, 0, 16, mma(ia, ib, iacc))
            }
        );

        const FLOAT_SHARED: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel float_shared(a: device buffer<f16>, b: device buffer<f16>, c: device buffer<f32>, ba: device buffer<i32>, bb: device buffer<i32>, ci: device buffer<i32>, out: device mut buffer<f32>, oi: device mut buffer<i32>) {
                shared sa: array<f16, 256>
                shared sb: array<f16, 256>
                let lane = local_id().x
                for i in 0..8 {
                    sa[lane + i * 32] = a[lane + i * 32]
                    sb[lane + i * 32] = b[lane + i * 32]
                }
                shared_barrier()
                let fa: frag<f16, 16, 16, a> = frag_load_a(sa, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b(sb, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                frag_store(out, 0, 16, mma(fa, fb, acc))
            }
        );

        let Some(dev) = try_device() else { return };
        if !has_mma(&*dev, zengpu_hal::DType::F16) {
            return;
        }
        let f16_bits = |x: f32| -> u16 {
            if x == 0.0 {
                return 0;
            }
            let b = x.to_bits();
            let sign = (b >> 16) & 0x8000;
            let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
            let m = (b >> 13) & 0x3ff;
            (sign | ((e as u32) << 10) | m) as u16
        };
        let fa: Vec<f32> = (0..256)
            .map(|i| ((i * 7 + 3) % 9 - 4) as f32 / 4.0)
            .collect();
        let fb: Vec<f32> = (0..256)
            .map(|i| ((i * 5 + 1) % 9 - 4) as f32 / 4.0)
            .collect();
        let fc: Vec<f32> = (0..256).map(|i| ((i * 3) % 11) as f32 - 5.0).collect();
        let ba8: Vec<i8> = (0..256).map(|i| ((i * 5 + 2) % 16) as i8 - 8).collect();
        let bb8: Vec<i8> = (0..256).map(|i| ((i * 11 + 7) % 16) as i8 - 8).collect();
        let ci: Vec<i32> = (0..256i32).map(|i| i % 13 - 6).collect();
        let f16_bytes =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| f16_bits(x).to_le_bytes()).collect() };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let i32_bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let make = |size: u64, usage: BufferUsage, data: &[u8]| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let input = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let a = make(512, input, &f16_bytes(&fa));
        let b = make(512, input, &f16_bytes(&fb));
        let c = make(1024, input, &f32_bytes(&fc));
        let ba32: Vec<i32> = ba8.iter().map(|&x| i32::from(x)).collect();
        let bb32: Vec<i32> = bb8.iter().map(|&x| i32::from(x)).collect();
        let ba = make(1024, input, &i32_bytes(&ba32));
        let bb = make(1024, input, &i32_bytes(&bb32));
        let ci_buf = make(1024, input, &i32_bytes(&ci));
        let out = make(1024, output, &[0u8; 1024]);
        let oi = make(1024, output, &[0u8; 1024]);

        let (shader, int8) = mixed_or_float_shader(&*dev, &SHARED_FRAG, &FLOAT_SHARED);
        let pipeline = dev
            .create_compute_pipeline_with(
                ComputePipelineDesc {
                    shader,
                    entry: "main",
                    block: [32, 1, 1],
                },
                zengpu_hal::ComputePipelineHints {
                    subgroup_size: Some(32),
                    capture_stats: false,
                },
            )
            .unwrap();
        let slots: Vec<u32> = [a, b, c, ba, bb, ci_buf, out, oi]
            .iter()
            .map(|b| b.index())
            .collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[],
                textures: &[],
                images: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let floats = |b| -> Vec<f32> {
            dev.read_buffer(b, 0, 1024)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let ints = |b| -> Vec<i32> {
            dev.read_buffer(b, 0, 1024)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        };
        let (got_f, got_i) = (floats(out), ints(oi));
        for m in 0..16 {
            for n in 0..16 {
                let mut s = fc[m * 16 + n];
                let mut si = ci[m * 16 + n];
                for k in 0..16 {
                    s += fa[m * 16 + k] * fb[k * 16 + n];
                    si = si.wrapping_add(i32::from(ba8[m * 16 + k]) * i32::from(bb8[k * 16 + n]));
                }
                let at = m * 16 + n;
                assert!(
                    (got_f[at] - s).abs() <= 1e-3 * s.abs().max(1.0),
                    "f16 mma from shared at ({m}, {n}): got {} want {s}",
                    got_f[at]
                );
                if int8 {
                    assert_eq!(got_i[at], si, "i8 mma from shared at ({m}, {n})");
                }
            }
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buf in [a, b, c, ba, bb, ci_buf, out, oi] {
            dev.destroy_buffer(buf);
        }
    }

    /// `frag_load_b_t`: N x K row-major f16 or packed i8 B, loaded as a ColumnMajor
    /// cooperative load.
    #[test]
    fn zsl_frag_load_b_t_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const BT_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel frag_bt(a: device buffer<f16>, b: device buffer<f16>, c: device buffer<f32>, ba: device buffer<u32>, bb: device buffer<u32>, ci: device buffer<i32>, out: device mut buffer<f32>, oi: device mut buffer<i32>) {
                let fa: frag<f16, 16, 16, a> = frag_load_a(a, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b_t(b, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                frag_store(out, 0, 16, mma(fa, fb, acc))
                let ia: frag<i8, 16, 16, a> = frag_load_a(ba, 0, 16)
                let ib: frag<i8, 16, 16, b> = frag_load_b_t(bb, 0, 16)
                let iacc: frag<i32, 16, 16, acc> = frag_load_acc(ci, 0, 16)
                frag_store(oi, 0, 16, mma(ia, ib, iacc))
            }
        );

        const FLOAT_BT: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel float_bt(a: device buffer<f16>, b: device buffer<f16>, c: device buffer<f32>, ba: device buffer<u32>, bb: device buffer<u32>, ci: device buffer<i32>, out: device mut buffer<f32>, oi: device mut buffer<i32>) {
                let fa: frag<f16, 16, 16, a> = frag_load_a(a, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b_t(b, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                frag_store(out, 0, 16, mma(fa, fb, acc))
            }
        );

        let Some(dev) = try_device() else { return };
        if !has_mma(&*dev, zengpu_hal::DType::F16) {
            return;
        }
        let f16_bits = |x: f32| -> u16 {
            if x == 0.0 {
                return 0;
            }
            let b = x.to_bits();
            let sign = (b >> 16) & 0x8000;
            let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
            let m = (b >> 13) & 0x3ff;
            (sign | ((e as u32) << 10) | m) as u16
        };
        let fa: Vec<f32> = (0..256)
            .map(|i| ((i * 7 + 3) % 9 - 4) as f32 / 4.0)
            .collect();
        let fb: Vec<f32> = (0..256)
            .map(|i| ((i * 5 + 1) % 9 - 4) as f32 / 4.0)
            .collect();
        let fc: Vec<f32> = (0..256).map(|i| ((i * 3) % 11) as f32 - 5.0).collect();
        let ba8: Vec<i8> = (0..256).map(|i| ((i * 5 + 2) % 16) as i8 - 8).collect();
        let bb8: Vec<i8> = (0..256).map(|i| ((i * 11 + 7) % 16) as i8 - 8).collect();
        let ci: Vec<i32> = (0..256i32).map(|i| i % 13 - 6).collect();
        let f16_bytes =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| f16_bits(x).to_le_bytes()).collect() };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let i32_bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let pack = |v: &[i8]| -> Vec<u8> { v.iter().map(|&x| x as u8).collect() };
        let make = |size: u64, usage: BufferUsage, data: &[u8]| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let input = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let a = make(512, input, &f16_bytes(&fa));
        let b = make(512, input, &f16_bytes(&fb));
        let c = make(1024, input, &f32_bytes(&fc));
        let ba = make(256, input, &pack(&ba8));
        let bb = make(256, input, &pack(&bb8));
        let ci_buf = make(1024, input, &i32_bytes(&ci));
        let out = make(1024, output, &[0u8; 1024]);
        let oi = make(1024, output, &[0u8; 1024]);

        let (shader, int8) = mixed_or_float_shader(&*dev, &BT_ZSL, &FLOAT_BT);
        let pipeline = dev
            .create_compute_pipeline_with(
                ComputePipelineDesc {
                    shader,
                    entry: "main",
                    block: [32, 1, 1],
                },
                zengpu_hal::ComputePipelineHints {
                    subgroup_size: Some(32),
                    capture_stats: false,
                },
            )
            .unwrap();
        let slots: Vec<u32> = [a, b, c, ba, bb, ci_buf, out, oi]
            .iter()
            .map(|b| b.index())
            .collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[],
                textures: &[],
                images: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let floats = |b| -> Vec<f32> {
            dev.read_buffer(b, 0, 1024)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let ints = |b| -> Vec<i32> {
            dev.read_buffer(b, 0, 1024)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        };
        let (got_f, got_i) = (floats(out), ints(oi));
        for m in 0..16 {
            for n in 0..16 {
                let mut s = fc[m * 16 + n];
                let mut si = ci[m * 16 + n];
                for k in 0..16 {
                    s += fa[m * 16 + k] * fb[n * 16 + k];
                    si = si.wrapping_add(i32::from(ba8[m * 16 + k]) * i32::from(bb8[n * 16 + k]));
                }
                let at = m * 16 + n;
                assert!(
                    (got_f[at] - s).abs() <= 1e-3 * s.abs().max(1.0),
                    "f16 b_t at ({m}, {n}): got {} want {s}",
                    got_f[at]
                );
                if int8 {
                    assert_eq!(got_i[at], si, "i8 b_t at ({m}, {n})");
                }
            }
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buf in [a, b, c, ba, bb, ci_buf, out, oi] {
            dev.destroy_buffer(buf);
        }
    }

    /// Compares bit builtins on RADV with the CPU: f16 decode and RNE pack on subnormal, inf, NaN
    /// and tie inputs.
    #[test]
    fn zsl_bit_builtins_run_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const BITS_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel bits(x: device buffer<u32>, y: device buffer<f32>, z: device buffer<f32>, lo: device mut buffer<f32>, hi: device mut buffer<f32>, packed: device mut buffer<u32>, bf: device mut buffer<f32>, bu: device mut buffer<u32>, bi: device mut buffer<i32>, sb: device mut buffer<i32>, ub: device mut buffer<u32>, id: global_id) {
                lo[id.x] = f16_lo(x[id.x])
                hi[id.x] = f16_hi(x[id.x])
                packed[id.x] = pack_f16x2(y[id.x], z[id.x])
                bf[id.x] = bitcast_f32(x[id.x])
                bu[id.x] = bitcast_u32(y[id.x])
                bi[id.x] = bitcast_i32(x[id.x])
                sb[id.x] = sbyte(x[id.x], id.x)
                ub[id.x] = byte(x[id.x], id.x)
            }
        );
        const HALVES: [u16; 16] = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00,
            0x3c00, 0xbc00, 0x3555, 0x0200, 0x7d00,
        ];
        const F32S: [f32; 16] = [
            0.0,
            -0.0,
            1.000_488_3,
            1.001_464_8,
            65520.0,
            2.980_232_2e-8,
            8.940_697e-8,
            1.0,
            -2.5,
            65504.0,
            f32::INFINITY,
            f32::NAN,
            1.0e-8,
            -1.0e-8,
            0.333_333_34,
            3.0e-5,
        ];
        const F32S_F16: [u16; 16] = [
            0x0000, 0x8000, 0x3c00, 0x3c02, 0x7c00, 0x0000, 0x0002, 0x3c00, 0xc100, 0x7bff, 0x7c00,
            0x7e00, 0x0000, 0x8000, 0x3555, 0x01f7,
        ];
        let f16_decode = |h: u16| -> f32 {
            let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
            let e = i32::from((h >> 10) & 0x1f);
            let m = f32::from(h & 0x3ff);
            if e == 0 {
                sign * m * 2f32.powi(-24)
            } else if e == 31 {
                if m == 0.0 {
                    sign * f32::INFINITY
                } else {
                    f32::NAN
                }
            } else {
                sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
            }
        };

        let Some(dev) = try_device() else { return };
        let n = 256usize;
        let xs: Vec<u32> = (0..n)
            .map(|i| u32::from(HALVES[i % 16]) | (u32::from(HALVES[(i * 7 + 3) % 16]) << 16))
            .collect();
        let ys: Vec<f32> = (0..n).map(|i| F32S[i % 16]).collect();
        let zs: Vec<f32> = (0..n).map(|i| F32S[(i * 5 + 1) % 16]).collect();
        let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let make = |size: u64, usage: BufferUsage, data: &[u8]| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let input = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let size = (n * 4) as u64;
        let x = make(size, input, &words(&xs));
        let y = make(size, input, &floats(&ys));
        let z = make(size, input, &floats(&zs));
        let outs: Vec<_> = (0..8).map(|_| make(size, output, &[0u8; 1024])).collect();
        let shader = dev.create_shader(BITS_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline_with(
                ComputePipelineDesc {
                    shader,
                    entry: "main",
                    block: [32, 1, 1],
                },
                zengpu_hal::ComputePipelineHints {
                    subgroup_size: Some(32),
                    capture_stats: false,
                },
            )
            .unwrap();
        let mut slots = vec![x.index(), y.index(), z.index()];
        slots.extend(outs.iter().map(|b| b.index()));
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[],
                textures: &[],
                images: &[],
            },
            [(n / 32) as u32, 1, 1],
        )
        .unwrap();
        let bytes = |b| dev.read_buffer(b, 0, size).unwrap();
        let floats_of = |b| -> Vec<f32> {
            bytes(b)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let words_of = |b| -> Vec<u32> {
            bytes(b)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };
        let got_lo = floats_of(outs[0]);
        let got_hi = floats_of(outs[1]);
        let got_packed = words_of(outs[2]);
        let got_bf = floats_of(outs[3]);
        let got_bu = words_of(outs[4]);
        let got_bi = words_of(outs[5]);
        let got_sb = words_of(outs[6]);
        let got_ub = words_of(outs[7]);
        for i in 0..n {
            let x_bits = xs[i];
            let (lo_h, hi_h) = ((x_bits & 0xffff) as u16, (x_bits >> 16) as u16);
            let want_lo = f16_decode(lo_h);
            let want_hi = f16_decode(hi_h);
            assert!(
                if want_lo.is_nan() {
                    got_lo[i].is_nan()
                } else {
                    got_lo[i].to_bits() == want_lo.to_bits()
                },
                "f16_lo {lo_h:#06x}: {}",
                got_lo[i]
            );
            assert!(
                if want_hi.is_nan() {
                    got_hi[i].is_nan()
                } else {
                    got_hi[i].to_bits() == want_hi.to_bits()
                },
                "f16_hi {hi_h:#06x}: {}",
                got_hi[i]
            );
            let k = i % 16;
            let k2 = (i * 5 + 1) % 16;
            let (g_lo, g_hi) = (
                (got_packed[i] & 0xffff) as u16,
                (got_packed[i] >> 16) as u16,
            );
            for (got, want) in [(g_lo, F32S_F16[k]), (g_hi, F32S_F16[k2])] {
                let ok = if want == 0x7e00 {
                    got & 0x7fff > 0x7c00
                } else {
                    got == want
                };
                assert!(ok, "pack_f16x2 at {i}: got {got:#06x} want {want:#06x}");
            }
            assert_eq!(got_bf[i].to_bits(), x_bits, "bitcast_f32 at {i}");
            assert_eq!(got_bu[i], ys[i].to_bits(), "bitcast_u32 at {i}");
            assert_eq!(got_bi[i], x_bits, "bitcast_i32 at {i}");
            let lane = (i % 4) as u32;
            let byte = (x_bits >> (8 * lane)) & 0xff;
            assert_eq!(got_ub[i], byte, "byte at {i}");
            assert_eq!(
                got_sb[i] as i32,
                i32::from(byte as u8 as i8),
                "sbyte at {i}"
            );
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buf in [x, y, z].into_iter().chain(outs) {
            dev.destroy_buffer(buf);
        }
    }

    /// `view` shared arrays on RADV: u32x4 stores through an f16 view, barrier, f16 loads, one mma.
    #[test]
    fn zsl_shared_view_mma_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const VIEW_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel view_mma(a: device buffer<u32x4>, b: device buffer<u32x4>, c: device buffer<f32>, out: device mut buffer<f32>) {
                shared sa: array<f16, 256>
                shared sb: array<f16, 256>
                view sa4: array<u32x4> = sa
                view sb4: array<u32x4> = sb
                let lane = local_id().x
                sa4[lane] = a[lane]
                sb4[lane] = b[lane]
                barrier()
                let fa: frag<f16, 16, 16, a> = frag_load_a(sa, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b_t(sb, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                let done: frag<f32, 16, 16, acc> = mma(fa, fb, acc)
                frag_store(out, 0, 16, done)
            }
        );

        let Some(dev) = try_device() else { return };
        if dev.compute_caps().mma.is_empty() {
            return;
        }
        let f16_bits = |x: f32| -> u16 {
            if x == 0.0 {
                return 0;
            }
            let b = x.to_bits();
            let sign = (b >> 16) & 0x8000;
            let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
            let m = (b >> 13) & 0x3ff;
            (sign | ((e as u32) << 10) | m) as u16
        };
        let fa: Vec<f32> = (0..256)
            .map(|i| ((i * 7 + 3) % 9 - 4) as f32 / 4.0)
            .collect();
        let fb: Vec<f32> = (0..256)
            .map(|i| ((i * 5 + 1) % 9 - 4) as f32 / 4.0)
            .collect();
        let fc: Vec<f32> = (0..256).map(|i| ((i * 3) % 11) as f32 - 5.0).collect();
        let f16_bytes =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| f16_bits(x).to_le_bytes()).collect() };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let make = |size: u64, usage: BufferUsage, data: &[u8]| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let input = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let a = make(512, input, &f16_bytes(&fa));
        let b = make(512, input, &f16_bytes(&fb));
        let c = make(1024, input, &f32_bytes(&fc));
        let out = make(1024, output, &[0u8; 1024]);

        let shader = dev.create_shader(VIEW_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline_with(
                ComputePipelineDesc {
                    shader,
                    entry: "main",
                    block: [32, 1, 1],
                },
                zengpu_hal::ComputePipelineHints {
                    subgroup_size: Some(32),
                    capture_stats: false,
                },
            )
            .unwrap();
        let slots: Vec<u32> = [a, b, c, out].iter().map(|b| b.index()).collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[],
                textures: &[],
                images: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let got: Vec<f32> = dev
            .read_buffer(out, 0, 1024)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        for m in 0..16 {
            for n in 0..16 {
                let mut s = fc[m * 16 + n];
                for k in 0..16 {
                    s += fa[m * 16 + k] * fb[n * 16 + k];
                }
                let at = m * 16 + n;
                assert!(
                    (got[at] - s).abs() <= 1e-3 * s.abs().max(1.0),
                    "view mma at ({m}, {n}): got {} want {s}",
                    got[at]
                );
            }
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buf in [a, b, c, out] {
            dev.destroy_buffer(buf);
        }
    }

    /// One buffer, two params (u32x4 writes, f16 reads after a barrier), on RADV.
    #[test]
    fn zsl_one_buffer_two_element_types_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const ALIAS_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel alias_buf(src: device buffer<u32x4>, x: device mut buffer<u32x4>, xh: device buffer<f16>, out: device mut buffer<f32>, id: global_id) {
                x[id.x] = src[id.x]
                barrier()
                for j in 0..8 {
                    out[id.x * 8 + j] = xh[id.x * 8 + j]
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let vals: Vec<f32> = (0..256)
            .map(|i| ((i * 7 + 3) % 9 - 4) as f32 / 4.0)
            .collect();
        let f16_bits = |x: f32| -> u16 {
            if x == 0.0 {
                return 0;
            }
            let b = x.to_bits();
            let sign = (b >> 16) & 0x8000;
            let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
            let m = (b >> 13) & 0x3ff;
            (sign | ((e as u32) << 10) | m) as u16
        };
        let src_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&x| f16_bits(x).to_le_bytes())
            .collect();
        let make = |size: u64, usage: BufferUsage, data: &[u8]| {
            let buf = dev
                .create_buffer(BufferDesc {
                    size,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(buf, 0, data).unwrap();
            buf
        };
        let rw = BufferUsage::STORAGE;
        let output = BufferUsage::STORAGE | BufferUsage::READBACK;
        let src = make(512, rw, &src_bytes);
        let x = make(512, rw, &[0u8; 512]);
        let out = make(1024, output, &[0u8; 1024]);

        let shader = dev.create_shader(ALIAS_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline_with(
                ComputePipelineDesc {
                    shader,
                    entry: "main",
                    block: [32, 1, 1],
                },
                zengpu_hal::ComputePipelineHints {
                    subgroup_size: Some(32),
                    capture_stats: false,
                },
            )
            .unwrap();
        let slots = [src.index(), x.index(), x.index(), out.index()];
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars: &[],
                textures: &[],
                images: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let got: Vec<f32> = dev
            .read_buffer(out, 0, 1024)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        for (h, (&g, &v)) in got.iter().zip(&vals).enumerate() {
            assert_eq!(g, v, "half {h}");
        }
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        for buf in [src, x, out] {
            dev.destroy_buffer(buf);
        }
    }

    #[test]
    fn zsl_bf16_mma_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        // A from a buffer, B from a `view`ed shared array; then B^T
        const MMA_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel bf16_mma(a: device buffer<bf16>, b: device buffer<u32x4>, c: device buffer<f32>, out: device mut buffer<f32>, out_t: device mut buffer<f32>) {
                shared sb: array<bf16, 256>
                view sb4: array<u32x4> = sb
                let lane = local_id().x
                sb4[lane] = b[lane]
                barrier()
                let fa: frag<bf16, 16, 16, a> = frag_load_a(a, 0, 16)
                let fb: frag<bf16, 16, 16, b> = frag_load_b(sb, 0, 16)
                let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                let done: frag<f32, 16, 16, acc> = mma(fa, fb, acc)
                frag_store(out, 0, 16, done)
                let ft: frag<bf16, 16, 16, b> = frag_load_b_t(sb, 0, 16)
                frag_store(out_t, 0, 16, mma(fa, ft, frag_load_acc(c, 0, 16)))
            }
        );

        let Some(dev) = try_device() else { return };
        if !has_bf16_mma(&*dev) {
            return;
        }
        let fa: Vec<f32> = (0..256).map(|i| bf16_round((i as f32).sin())).collect();
        let fb: Vec<f32> = (0..256).map(|i| bf16_round((i as f32).cos())).collect();
        let fc: Vec<f32> = (0..256).map(|i| (i % 11) as f32 - 5.0).collect();
        let out = run_zsl(
            &*dev,
            &MMA_ZSL,
            [32, 1, 1],
            [1, 1, 1],
            &[bf16_bytes(&fa), bf16_bytes(&fb), zsl_f32_bytes(&fc)],
            &[1024, 1024],
            &[],
        );
        for (trans, got) in [(false, &out[0]), (true, &out[1])] {
            let got = zsl_bytes_f32(got);
            for m in 0..16 {
                for n in 0..16 {
                    let mut s = fc[m * 16 + n];
                    for k in 0..16 {
                        let at = if trans { n * 16 + k } else { k * 16 + n };
                        s += fa[m * 16 + k] * fb[at];
                    }
                    let got = got[m * 16 + n];
                    assert!(
                        (got - s).abs() <= 1e-4 * s.abs().max(1.0),
                        "bf16 mma trans {trans} at ({m}, {n}): got {got} want {s}"
                    );
                }
            }
        }
    }

    #[test]
    fn zsl_bf16_frag_elements_run_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        // loads from a buffer and from shared words (staged), then one add per element
        const ELEMENTS_ZSL: ZslShader = zsl_shader!(
            @workgroup_size(32)
            kernel bf16_elements(a: device buffer<bf16>, out: device mut buffer<f32>, staged: device mut buffer<f32>) {
                shared tile: array<bf16, 256>
                let lane = local_id().x
                for i in 0..8 {
                    tile[lane + i * 32] = a[lane + i * 32]
                }
                barrier()
                let fa: frag<bf16, 16, 16, a> = frag_load_a(a, 0, 16)
                let fs: frag<bf16, 16, 16, a> = frag_load_a(tile, 0, 16)
                for i in 0..8 {
                    fa = frag_set(fa, i, frag_get(fa, i) + 1.0)
                }
                for i in 0..8 {
                    out[frag_row(fa, i) * 16 + frag_col(fa, i)] = frag_get(fa, i)
                    staged[frag_row(fs, i) * 16 + frag_col(fs, i)] = frag_get(fs, i)
                }
            }
        );

        let Some(dev) = try_device() else { return };
        if !has_bf16_mma(&*dev) {
            return;
        }
        // small integers: exact in bf16 before and after the add
        let a: Vec<f32> = (0..256).map(|i| (i % 100) as f32 - 50.0).collect();
        let out = run_zsl(
            &*dev,
            &ELEMENTS_ZSL,
            [32, 1, 1],
            [1, 1, 1],
            &[bf16_bytes(&a)],
            &[1024, 1024],
            &[],
        );
        let want: Vec<f32> = a.iter().map(|x| x + 1.0).collect();
        assert_eq!(zsl_bytes_f32(&out[0]), want);
        assert_eq!(zsl_bytes_f32(&out[1]), a);
    }

    fn has_bf16_mma(dev: &dyn GpuDevice) -> bool {
        dev.compute_caps()
            .mma
            .iter()
            .any(|s| s.a == zengpu_hal::DType::Bf16)
    }

    /// `x` rounded to bf16, ties to even.
    fn bf16_round(x: f32) -> f32 {
        let bits = x.to_bits();
        f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
    }

    /// Bytes of values already exact in bf16.
    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn compute_caps_match_the_device() {
        let Some(dev) = try_device() else { return };
        let caps = dev.compute_caps();
        let (lo, hi) = caps.subgroup_sizes;
        assert!(lo <= caps.default_subgroup && caps.default_subgroup <= hi);
        assert!(
            caps.shared_bytes >= 32 * 1024,
            "shared {}",
            caps.shared_bytes
        );
        assert!(
            caps.max_workgroup >= 256,
            "workgroup {}",
            caps.max_workgroup
        );
        let native = dev.as_any().downcast_ref::<VulkanDevice>().unwrap();
        let loader = khr::cooperative_matrix::Instance::new(
            &native.inner.shared.entry,
            &native.inner.shared.instance,
        );
        let supported = if native.inner.coop_matrix {
            unsafe {
                loader.get_physical_device_cooperative_matrix_properties(native.inner.physical)
            }
            .unwrap()
        } else {
            Vec::new()
        };
        for shape in &caps.mma {
            assert_eq!(
                (shape.m, shape.n, shape.k, shape.subgroup),
                (16, 16, 16, 32)
            );
            let (a, c) = match (shape.a, shape.acc) {
                (zengpu_hal::DType::F16, zengpu_hal::DType::F32) => {
                    (vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32)
                }
                (zengpu_hal::DType::I8, zengpu_hal::DType::I32) => {
                    (vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32)
                }
                (zengpu_hal::DType::Bf16, zengpu_hal::DType::F32) => (
                    cooperative::COMPONENT_BFLOAT16,
                    vk::ComponentTypeKHR::FLOAT32,
                ),
                other => panic!("unexpected shape types: {other:?}"),
            };
            assert!(
                supported.iter().any(|p| (p.m_size, p.n_size, p.k_size)
                    == (shape.m, shape.n, shape.k)
                    && p.scope == vk::ScopeKHR::SUBGROUP
                    && (p.a_type, p.b_type, p.c_type, p.result_type) == (a, a, c, c)),
                "advertised shape missing from device properties: {shape:?}"
            );
        }
        if native.inner.compute_full_subgroups && (lo..=hi).contains(&32) {
            for (a, c, dtype) in [
                (
                    vk::ComponentTypeKHR::FLOAT16,
                    vk::ComponentTypeKHR::FLOAT32,
                    zengpu_hal::DType::F16,
                ),
                (
                    vk::ComponentTypeKHR::SINT8,
                    vk::ComponentTypeKHR::SINT32,
                    zengpu_hal::DType::I8,
                ),
                (
                    cooperative::COMPONENT_BFLOAT16,
                    vk::ComponentTypeKHR::FLOAT32,
                    zengpu_hal::DType::Bf16,
                ),
            ] {
                let available = supported.iter().any(|p| {
                    (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                        && p.scope == vk::ScopeKHR::SUBGROUP
                        && p.saturating_accumulation == vk::FALSE
                        && (p.a_type, p.b_type, p.c_type, p.result_type) == (a, a, c, c)
                });
                let enabled = dtype != zengpu_hal::DType::Bf16 || native.inner.coop_bf16;
                assert_eq!(caps.mma.iter().any(|s| s.a == dtype), available && enabled);
            }
        }
    }

    #[test]
    fn zsl_finite_classification_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const FINITE_ZSL: ZslShader = zsl_shader!(
            push P { len: u32 }
            @workgroup_size(64)
            kernel classify(src: device buffer<f32>, out: device mut buffer<u32>, p: P, id: global_id) {
                let i = id.x
                if i < p.len {
                    let x = src[i]
                    if isfinite(x) {
                        out[i] = 1
                    } else {
                        if isnan(x) {
                            out[i] = 2
                        } else {
                            if isinf(x) { out[i] = 3 } else { out[i] = 4 }
                        }
                    }
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let input = [0.0f32, -12.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let expected = [1u32, 1, 2, 3, 3];
        let size = size_of_val(&input) as u64;
        let desc = BufferDesc {
            size,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::Upload,
        };
        let src = dev.create_buffer(desc).unwrap();
        let out = dev.create_buffer(desc).unwrap();
        dev.write_buffer(
            src,
            0,
            u32s_to_bytes(unsafe { from_raw_parts(input.as_ptr() as *const u32, input.len()) }),
        )
        .unwrap();

        let shader = dev.create_shader(FINITE_ZSL.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [64, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &[src.index(), out.index()],
                scalars: &[Scalar::U32(input.len() as u32)],
                textures: &[],
                images: &[],
            },
            [1, 1, 1],
        )
        .unwrap();

        let raw = dev.read_buffer(out, 0, size).unwrap();
        let actual: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| u32::from_ne_bytes(*bytes))
            .collect();
        assert_eq!(actual, expected);
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
        dev.destroy_buffer(src);
        dev.destroy_buffer(out);
    }

    /// Little-endian bytes of `v`, for a storage buffer.
    fn zsl_f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_ne_bytes()).collect()
    }

    fn zsl_bytes_f32(b: &[u8]) -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect()
    }

    fn zsl_bytes_u32(b: &[u8]) -> Vec<u32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_ne_bytes(*c))
            .collect()
    }

    /// Bindings: `inputs`, then `outputs` (byte sizes, zero-filled).
    fn run_zsl(
        dev: &dyn GpuDevice,
        shader: &zengpu_shader::ZslShader,
        block: [u32; 3],
        groups: [u32; 3],
        inputs: &[Vec<u8>],
        outputs: &[u64],
        scalars: &[Scalar],
    ) -> Vec<Vec<u8>> {
        let shader_h = dev.create_shader(shader.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: shader_h,
                entry: "main",
                block,
            })
            .unwrap();
        let mut bufs = Vec::new();
        for bytes in inputs {
            let b = dev
                .create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    usage: BufferUsage::STORAGE,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(b, 0, bytes).unwrap();
            bufs.push(b);
        }
        for &size in outputs {
            let b = dev
                .create_buffer(BufferDesc {
                    size,
                    usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(b, 0, &vec![0u8; size as usize]).unwrap();
            bufs.push(b);
        }
        let slots: Vec<u32> = bufs.iter().map(|b| b.index()).collect();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &slots,
                scalars,
                textures: &[],
                images: &[],
            },
            groups,
        )
        .unwrap();
        let results = outputs
            .iter()
            .enumerate()
            .map(|(k, &size)| dev.read_buffer(bufs[inputs.len() + k], 0, size).unwrap())
            .collect();
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader_h);
        for b in bufs {
            dev.destroy_buffer(b);
        }
        results
    }

    #[test]
    fn a_sampler_can_clamp_to_its_border() {
        use zengpu_hal::{AddressMode, BorderColor, SamplerDesc};

        let Some(dev) = try_device() else { return };
        let sampler = dev
            .create_sampler(SamplerDesc {
                address: AddressMode::ClampToBorder,
                border: BorderColor::OpaqueWhite,
                ..SamplerDesc::default()
            })
            .expect("sampler");
        dev.destroy_sampler(sampler);
    }

    #[test]
    fn zsl_mul_add_f32_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const FMA3: ZslShader = zsl_shader!(
            @workgroup_size(64)
            kernel fma3(a: device buffer<f32>, b: device buffer<f32>, c: device buffer<f32>, out: device mut buffer<f32>, id: global_id) {
                out[id.x] = mul_add_f32(a[id.x], b[id.x], c[id.x])
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 1024u32;
        let val = |i: u32, k: u32| {
            (i.wrapping_mul(2_654_435_761).wrapping_add(k) % 2001) as f32 / 100.0 - 10.0
        };
        let a: Vec<f32> = (0..n).map(|i| val(i, 1)).collect();
        let b: Vec<f32> = (0..n).map(|i| val(i, 2)).collect();
        let c: Vec<f32> = (0..n).map(|i| val(i, 3)).collect();
        let out = run_zsl(
            &*dev,
            &FMA3,
            [64, 1, 1],
            [n.div_ceil(64), 1, 1],
            &[zsl_f32_bytes(&a), zsl_f32_bytes(&b), zsl_f32_bytes(&c)],
            &[u64::from(n) * 4],
            &[],
        );
        let got = zsl_bytes_f32(&out[0]);
        for i in 0..n as usize {
            // SPIR-V lets Fma round like a separate multiply and add.
            let (fused, split) = (a[i].mul_add(b[i], c[i]), a[i] * b[i] + c[i]);
            assert!(got[i] == fused || got[i] == split, "fma at {i}: {}", got[i]);
        }
    }

    #[test]
    fn zsl_scatter_add_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const SCATTER: ZslShader = zsl_shader!(
            push Scatter { n: u32 }
            @workgroup_size(256)
            kernel scatter_add(idx: device buffer<f32>, val: device buffer<f32>, out: device mut buffer<f32>, p: Scatter, id: global_id) {
                let i = id.x
                if i < p.n {
                    atomic_add(out, idx[i], val[i])
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let (n, bins) = (1000u32, 16u32);
        let idx: Vec<f32> = (0..n).map(|i| ((i * 7) % bins) as f32).collect();
        let val: Vec<f32> = (0..n).map(|i| (i % 5) as f32 - 2.0).collect();
        let out = run_zsl(
            &*dev,
            &SCATTER,
            [256, 1, 1],
            [n.div_ceil(256), 1, 1],
            &[zsl_f32_bytes(&idx), zsl_f32_bytes(&val)],
            &[u64::from(bins) * 4],
            &[Scalar::U32(n)],
        );
        let mut want = vec![0f32; bins as usize];
        for i in 0..n as usize {
            want[idx[i] as usize] += val[i];
        }
        assert_eq!(zsl_bytes_f32(&out[0]), want);
    }

    /// Every third invocation takes a place from the counter's old value: each place once, no
    /// gaps, so the kept list is exactly the multiples of three.
    #[test]
    fn zsl_atomic_add_hands_each_invocation_its_own_place() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const KEEP: ZslShader = zsl_shader!(
            push Keep { n: u32 }
            @workgroup_size(64)
            kernel keep(count: device mut buffer<u32>, kept: device mut buffer<u32>, p: Keep, id: global_id) {
                let i = id.x
                if i < p.n {
                    if i % 3u == 0u {
                        let at = atomic_add(count, 0u, 1u)
                        kept[at] = i
                    }
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 1000u32;
        let out = run_zsl(
            &*dev,
            &KEEP,
            [64, 1, 1],
            [n.div_ceil(64), 1, 1],
            &[],
            &[4, u64::from(n) * 4],
            &[Scalar::U32(n)],
        );
        let words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_ne_bytes(*w))
                .collect()
        };
        let count = words(&out[0])[0];
        let mut kept = words(&out[1])[..count as usize].to_vec();
        kept.sort_unstable();
        assert_eq!(kept, (0..n).step_by(3).collect::<Vec<_>>());
    }

    #[test]
    fn zsl_workgroup_reduce_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const WG_REDUCE: ZslShader = zsl_shader!(
            push P { n: u32 }
            @workgroup_size(256)
            kernel workgroup_reduce(src: device buffer<f32>, out_add: device mut buffer<f32>, out_min: device mut buffer<f32>, out_max: device mut buffer<f32>, p: P, id: global_id) {
                if group_id().x < p.n {
                    let value = src[id.x]
                    out_add[id.x] = workgroup_reduce_add(value)
                    out_min[id.x] = workgroup_reduce_min(value)
                    out_max[id.x] = workgroup_reduce_max(value)
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let groups = 2u32;
        let n = groups * 256;
        let src: Vec<f32> = (0..n).map(|i| ((i * 37) % 61) as f32 - 30.0).collect();
        let out = run_zsl(
            &*dev,
            &WG_REDUCE,
            [256, 1, 1],
            [groups, 1, 1],
            &[zsl_f32_bytes(&src)],
            &[u64::from(n) * 4; 3],
            &[Scalar::U32(groups)],
        );
        let (add, min, max) = (
            zsl_bytes_f32(&out[0]),
            zsl_bytes_f32(&out[1]),
            zsl_bytes_f32(&out[2]),
        );
        for i in 0..n as usize {
            let g = &src[(i / 256) * 256..(i / 256 + 1) * 256];
            let sum: f32 = g.iter().sum();
            let lo = g.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!((add[i], min[i], max[i]), (sum, lo, hi), "lane {i}");
        }
    }

    #[test]
    fn zsl_subgroup_ops_run_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const QUERY: ZslShader = zsl_shader!(
            @workgroup_size(256)
            kernel query(out_size: device mut buffer<u32>, out_id: device mut buffer<u32>, out_lane: device mut buffer<u32>, id: global_id) {
                out_size[id.x] = subgroup_size()
                out_id[id.x] = subgroup_id()
                out_lane[id.x] = subgroup_local_id()
            }
        );
        const PROOF: ZslShader = zsl_shader!(
            @workgroup_size(256)
            kernel proof(out_reduce_add: device mut buffer<u32>, out_scan_inclusive: device mut buffer<u32>, out_scan_exclusive: device mut buffer<u32>, out_reduce_min: device mut buffer<u32>, out_reduce_max: device mut buffer<u32>, id: global_id) {
                out_reduce_add[id.x] = subgroup_reduce_add(1u32)
                out_scan_inclusive[id.x] = subgroup_scan_inclusive_add(1u32)
                out_scan_exclusive[id.x] = subgroup_scan_exclusive_add(1u32)
                out_reduce_min[id.x] = subgroup_reduce_min(subgroup_local_id())
                out_reduce_max[id.x] = subgroup_reduce_max(subgroup_local_id())
            }
        );
        const XOR: ZslShader = zsl_shader!(
            @workgroup_size(256)
            kernel shuffle_xor(out: device mut buffer<f32>, id: global_id) {
                out[id.x] = subgroup_shuffle_xor(id.x * 1.0, 1u32)
            }
        );

        let Some(dev) = try_device() else { return };
        let n = 256u32;
        let bytes = u64::from(n) * 4;
        let q = run_zsl(&*dev, &QUERY, [256, 1, 1], [1, 1, 1], &[], &[bytes; 3], &[]);
        let (size, id, lane) = (
            zsl_bytes_u32(&q[0]),
            zsl_bytes_u32(&q[1]),
            zsl_bytes_u32(&q[2]),
        );
        let w = size[0];
        // Full subgroups in lane order hold for these widths, not for every driver.
        if w != 32 && w != 64 {
            return;
        }
        for i in 0..n as usize {
            assert_eq!(
                (size[i], id[i], lane[i]),
                (w, i as u32 / w, i as u32 % w),
                "query at {i}"
            );
        }
        let p = run_zsl(&*dev, &PROOF, [256, 1, 1], [1, 1, 1], &[], &[bytes; 5], &[]);
        for i in 0..n as usize {
            let l = i as u32 % w;
            let got: Vec<u32> = p.iter().map(|o| zsl_bytes_u32(o)[i]).collect();
            assert_eq!(got, [w, l + 1, l, 0, w - 1], "proof at {i}");
        }
        let x = run_zsl(&*dev, &XOR, [256, 1, 1], [1, 1, 1], &[], &[bytes], &[]);
        for (i, v) in zsl_bytes_f32(&x[0]).into_iter().enumerate() {
            assert_eq!(v, (i ^ 1) as f32, "shuffle_xor at {i}");
        }
    }

    #[test]
    fn zsl_tiled_gemm_runs_through_vulkan() {
        use zengpu_shader::{ZslShader, zsl_shader};

        const GEMM: ZslShader = zsl_shader!(
            push Shape { m: u32, n: u32, k: u32 }
            @workgroup_size(16, 16)
            kernel tiled_gemm(a: device buffer<f32>, b: device buffer<f32>, c: device mut buffer<f32>, p: Shape) {
                shared as_tile: array<f32, 256>
                shared bs_tile: array<f32, 256>
                let lx = local_id().x
                let ly = local_id().y
                let row = group_id().y * 16 + ly
                let col = group_id().x * 16 + lx
                let sum: f32 = 0.0
                let tile_count = (p.k + 15) / 16
                for tile in 0..tile_count {
                    let ak = tile * 16 + lx
                    let bk = tile * 16 + ly
                    if row < p.m && ak < p.k {
                        as_tile[ly * 16 + lx] = a[row * p.k + ak]
                    } else {
                        as_tile[ly * 16 + lx] = 0.0
                    }
                    if bk < p.k && col < p.n {
                        bs_tile[ly * 16 + lx] = b[bk * p.n + col]
                    } else {
                        bs_tile[ly * 16 + lx] = 0.0
                    }
                    barrier()
                    for q in 0..16 {
                        sum = sum + as_tile[ly * 16 + q] * bs_tile[q * 16 + lx]
                    }
                    barrier()
                }
                if row < p.m && col < p.n {
                    c[row * p.n + col] = sum
                }
            }
        );

        let Some(dev) = try_device() else { return };
        let (m, n, k) = (32u32, 32u32, 32u32);
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 5) as f32 - 2.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i * 3) % 7) as f32 - 3.0).collect();
        let out = run_zsl(
            &*dev,
            &GEMM,
            [16, 16, 1],
            [n / 16, m / 16, 1],
            &[zsl_f32_bytes(&a), zsl_f32_bytes(&b)],
            &[u64::from(m * n) * 4],
            &[Scalar::U32(m), Scalar::U32(n), Scalar::U32(k)],
        );
        let got = zsl_bytes_f32(&out[0]);
        for r in 0..m as usize {
            for c in 0..n as usize {
                let want: f32 = (0..k as usize)
                    .map(|q| a[r * k as usize + q] * b[q * n as usize + c])
                    .sum();
                assert_eq!(got[r * n as usize + c], want, "c[{r}][{c}]");
            }
        }
    }
}
