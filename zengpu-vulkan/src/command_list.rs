//! Pooled command-buffer recorder implementing [`zengpu_hal::RenderCommands`].
//!
//! Records straight to `ash`: no intermediate command list, no per-frame allocation after warmup.

use std::{
    collections::HashSet,
    ffi::CString,
    ops::Range,
    ptr,
    sync::{Arc, Mutex},
};

use ash::{khr, vk};
use zengpu_hal::{
    Bindings, BufferHandle, BufferUsage, CheckedBindings, Features, GpuError, IndexFormat, LoadOp,
    PipelineHandle, Point, QueryPoolHandle, RenderCommands, RenderPassDesc, Result, Scalar,
    SlotMap, Target, TargetHandle, TextureHandle, TextureUsage, UsageError, Viewport,
    ViewportScissor, marker,
};

use crate::device::{
    DEPTH_FORMAT, FrameImage, Handoff, Lane, LevelSlots, ListRef, Queues, VulkanBuffer,
    VulkanDeviceInner, VulkanLifetimeState, VulkanPipeline, VulkanQueryPool, VulkanTexture,
    hal_texture_usage, kernel_buffers, kernel_textures, push_constants, stale,
};
use crate::order::{self, Drawn, Key, Order, Scope, Surface, Use};
use crate::swapchain::map_vk_err;

pub(crate) const COLOR_SUBRESOURCE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// Pool of `vk::CommandBuffer`s for [`VulkanCommandList`]. One command pool per buffer, since
/// recording is externally synchronized per pool.
pub(crate) struct CmdListPool {
    inner: Arc<VulkanDeviceInner>,
    /// Queue family the command pools are created for.
    family: u32,
    free: Mutex<Vec<vk::CommandBuffer>>,
    pools: Mutex<Vec<vk::CommandPool>>,
}

impl CmdListPool {
    pub(crate) fn new(inner: Arc<VulkanDeviceInner>, family: u32) -> Self {
        Self {
            inner,
            family,
            free: Mutex::new(Vec::new()),
            pools: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn acquire(&self) -> Result<vk::CommandBuffer> {
        let (cmd, reused) = match self.free.lock().unwrap().pop() {
            Some(cmd) => (cmd, true),
            None => {
                let pool = unsafe {
                    self.inner.device.create_command_pool(
                        &vk::CommandPoolCreateInfo {
                            flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                            queue_family_index: self.family,
                            ..Default::default()
                        },
                        None,
                    )
                }
                .map_err(|e| GpuError::Backend(format!("create command list pool: {e}")))?;
                let bufs = unsafe {
                    self.inner
                        .device
                        .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                            command_pool: pool,
                            level: vk::CommandBufferLevel::PRIMARY,
                            command_buffer_count: 1,
                            ..Default::default()
                        })
                };
                let bufs = match bufs {
                    Ok(bufs) => bufs,
                    Err(e) => {
                        unsafe { self.inner.device.destroy_command_pool(pool, None) };
                        return Err(GpuError::Backend(format!("allocate command buffer: {e}")));
                    }
                };
                self.pools.lock().unwrap().push(pool);
                (bufs[0], false)
            }
        };
        unsafe {
            if reused {
                self.inner
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| GpuError::Backend(format!("reset command buffer: {e}")))?;
            }
        }
        unsafe {
            self.inner.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo {
                    flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                    ..Default::default()
                },
            )
        }
        .map_err(|e| GpuError::Backend(format!("begin command buffer: {e}")))?;
        Ok(cmd)
    }

    /// The GPU must be done with `cmd`.
    pub(crate) fn release(&self, cmd: vk::CommandBuffer) {
        self.free.lock().unwrap().push(cmd);
    }

    #[cfg(test)]
    pub(crate) fn pool_count(&self) -> usize {
        self.pools.lock().unwrap().len()
    }
}

impl Drop for CmdListPool {
    fn drop(&mut self) {
        unsafe {
            for pool in self.pools.get_mut().unwrap().drain(..) {
                self.inner.device.destroy_command_pool(pool, None);
            }
        }
    }
}

impl Drop for VulkanCommandList {
    fn drop(&mut self) {
        // never submitted, so the GPU never saw it; acquire resets it
        if !self.taken {
            self.queues.pool(Lane::Main).release(self.cmd);
        }
        // after a submit has numbered the list, so held resources outlive its work
        if !self.refs.is_empty() {
            let mut lifetime = self.queues.lifetime.lock().unwrap();
            lifetime.release(self.refs.drain(), &self.queues);
        }
    }
}

/// Counts `key` against the device once per list. Call with the resource's table locked, so a
/// destroy either sees the count or the list sees the stale handle.
fn hold(lifetime: &Mutex<VulkanLifetimeState>, refs: &mut HashSet<ListRef>, key: ListRef) {
    if refs.insert(key) {
        lifetime.lock().unwrap().hold(key);
    }
}

fn color_load_op(load: LoadOp) -> (vk::AttachmentLoadOp, vk::ClearValue) {
    match load {
        LoadOp::Clear(c) => (
            vk::AttachmentLoadOp::CLEAR,
            vk::ClearValue {
                color: vk::ClearColorValue { float32: c },
            },
        ),
        LoadOp::Load => (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default()),
        LoadOp::DontCare => (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default()),
    }
}

/// Depth variant. Clear depth is component 0 of [`LoadOp::clear_depth`].
fn depth_load_op(load: LoadOp) -> (vk::AttachmentLoadOp, vk::ClearValue) {
    match load {
        LoadOp::Clear(c) => (
            vk::AttachmentLoadOp::CLEAR,
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: c[0],
                    stencil: 0,
                },
            },
        ),
        LoadOp::Load => (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default()),
        LoadOp::DontCare => (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default()),
    }
}

fn store_op(store: bool) -> vk::AttachmentStoreOp {
    if store {
        vk::AttachmentStoreOp::STORE
    } else {
        vk::AttachmentStoreOp::DONT_CARE
    }
}

/// A checked attachment of a pass about to begin.
struct Attached {
    target: Target,
    drawn: Drawn,
    /// Layout to come from on first use here.
    found: vk::ImageLayout,
    view: vk::ImageView,
    extent: vk::Extent2D,
}

/// Maximum color attachments per render pass, so `begin_render_pass` can use a stack array.
const MAX_COLOR_ATTACHMENTS: usize = 4;
/// The push block's size limit, in four byte words.
const PUSH_WORDS: usize = 64;
const MAX_VERTEX_BUFFERS: usize = 16;

/// Records draw commands into a pooled `vk::CommandBuffer` via `VK_KHR_dynamic_rendering`.
///
/// Shares the device's slotmaps (`Arc<Mutex<...>>`) to resolve handles.
pub struct VulkanCommandList {
    pub(crate) inner: Arc<VulkanDeviceInner>,
    queues: Arc<Queues>,
    pub(crate) cmd: vk::CommandBuffer,
    /// A submit took `cmd`; Drop returns it to the pool otherwise.
    taken: bool,
    pub(crate) pipelines: Arc<Mutex<SlotMap<marker::Pipeline, VulkanPipeline>>>,
    frames: Arc<Mutex<SlotMap<marker::RenderTarget, FrameImage>>>,
    pub(crate) textures: Arc<Mutex<SlotMap<marker::Texture, VulkanTexture>>>,
    pub(crate) buffers: Arc<Mutex<SlotMap<marker::Buffer, VulkanBuffer>>>,
    pub(crate) query_pools: Arc<Mutex<SlotMap<marker::QueryPool, VulkanQueryPool>>>,
    pub(crate) bindless_set: vk::DescriptorSet,
    current_pipeline: Option<PipelineHandle>,
    /// Layout of the bound graphics pipeline. Scopes push constants for `bind`.
    current_layout: Option<vk::PipelineLayout>,
    /// Push range of `current_layout`, in bytes.
    current_push_bytes: u32,
    current_vertex_buffers: [Option<(BufferHandle, u64)>; MAX_VERTEX_BUFFERS],
    current_index_buffer: Option<(BufferHandle, u64, IndexFormat)>,
    /// Swapchain images drawn into, shown to the screen's layout by the end of the list.
    drawn_frames: HashSet<TargetHandle>,
    /// The first command that could not be recorded. Later binds, draws and dispatches are
    /// skipped and the submit returns it.
    error: Option<GpuError>,
    /// A render pass is open.
    in_pass: bool,
    /// Handles `bind_checked` took, checked again at submit.
    checked_buffers: HashSet<BufferHandle>,
    checked_textures: HashSet<TextureHandle>,
    /// Buffer slots recorded commands read or write, marked busy at submit.
    used: HashSet<u32>,
    order: Order,
    /// A pipeline of the open pass writes buffers.
    pass_writes: bool,
    level_slots: Arc<Mutex<LevelSlots>>,
    /// Resources counted against the device: destroying one keeps its native object until this
    /// list is dropped, which a submit does after queueing the work.
    refs: HashSet<ListRef>,
}

/// A usage the handle at this position needs.
fn require(held: bool, resource: &'static str, needed: &'static str) -> Result<()> {
    if held {
        Ok(())
    } else {
        Err(GpuError::InvalidUsage(UsageError::MissingUsage {
            resource,
            needed,
        }))
    }
}

fn recording(what: &str) -> GpuError {
    GpuError::InvalidUsage(UsageError::Recording(what.into()))
}

fn unfit(what: String) -> GpuError {
    GpuError::InvalidUsage(UsageError::BindingMismatch(format!(
        "a pass cannot draw into {what}"
    )))
}

impl VulkanCommandList {
    /// Waits for the earlier work it shares with, then binds a compute pipeline and its push
    /// constants. `None` and the list failed for a stale or graphics pipeline, or bindings past the
    /// push constant room. `args` is the slot of the group counts.
    fn compute_setup(
        &mut self,
        pipeline: PipelineHandle,
        bindings: &Bindings<'_>,
        args: Option<u32>,
    ) -> Option<vk::PipelineLayout> {
        if self.error.is_some() {
            return None;
        }
        if self.in_pass {
            self.misplaced("dispatch inside a render pass");
            return None;
        }
        let pipelines = self.pipelines.lock().unwrap();
        let (layout, raw, access) = match pipelines.get(pipeline) {
            Some(VulkanPipeline::Compute {
                layout,
                pipeline: raw,
                buffers,
            }) => {
                hold(
                    &self.queues.lifetime,
                    &mut self.refs,
                    ListRef::Pipeline(pipeline.index()),
                );
                (*layout, *raw, buffers.clone())
            }
            Some(VulkanPipeline::Graphics { .. }) => {
                drop(pipelines);
                self.fail(GpuError::Dispatch("graphics pipeline in a dispatch".into()));
                return None;
            }
            None => {
                let error = stale(pipeline, &pipelines);
                drop(pipelines);
                self.fail(error);
                return None;
            }
        };
        drop(pipelines);
        let (pc, pc_len) = match push_constants(bindings) {
            Ok(pc) => pc,
            Err(error) => {
                self.fail(error);
                return None;
            }
        };
        self.use_bindings(bindings);
        let mut uses = Vec::new();
        kernel_buffers(&access, bindings.buffers, &mut uses);
        kernel_textures(&self.level_slots, bindings, &mut uses);
        uses.extend(args.map(|slot| Use {
            key: Key::Buffer(slot),
            scope: Scope::Indirect,
            write: false,
        }));
        let moves = self.order.rest_readable(&self.inner.image_rules);
        let waits = self.order.step(&uses);
        unsafe {
            let device = &self.inner.device;
            waits.record(device, self.inner.sync2.as_ref(), self.cmd, &moves);
            device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, raw);
            device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[self.bindless_set],
                &[],
            );
            if pc_len != 0 {
                device.cmd_push_constants(
                    self.cmd,
                    layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &pc[..pc_len],
                );
            }
        }
        Some(layout)
    }

    /// Hands the writes of this list on to later work, and leaves what it drew into at rest. Call
    /// before the command buffer ends.
    fn close(&mut self) {
        if self.in_pass {
            return;
        }
        let moves = self.order.rest_all(&self.inner.image_rules);
        let writes = self.order.close(self.inner.graphics);
        let sync2 = self.inner.sync2.as_ref();
        unsafe {
            order::record(
                &self.inner.device,
                sync2,
                self.cmd,
                writes.as_slice(),
                &moves,
            );
        }
    }

    /// Everything about the attachment `target` that a pass needs. Checks that it can be drawn
    /// into as `surface`, and keeps its texture for the work.
    fn attach(&mut self, target: Target, surface: Surface, load: LoadOp) -> Result<Attached> {
        let (texture, level, layer) = match target {
            Target::Texture {
                texture,
                level,
                layer,
            } => (texture, level, layer),
            Target::Frame(handle) if surface == Surface::Color => {
                let frames = self.frames.lock().unwrap();
                let frame = frames.get(handle).ok_or_else(|| stale(handle, &frames))?;
                self.drawn_frames.insert(handle);
                return Ok(Attached {
                    target,
                    drawn: frame.drawn(),
                    found: match load {
                        LoadOp::Load => frame.layout,
                        _ => vk::ImageLayout::UNDEFINED,
                    },
                    view: frame.view,
                    extent: frame.extent,
                });
            }
            _ => return Err(unfit("a frame as depth".into())),
        };
        let mut textures = self.textures.lock().unwrap();
        if textures.get(texture).is_none() {
            return Err(stale(texture, &textures));
        }
        let tex = textures.get_mut(texture).expect("looked up just now");
        let (usage, needed) = match surface {
            Surface::Depth => (
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                "DEPTH_STENCIL",
            ),
            _ => (vk::ImageUsageFlags::COLOR_ATTACHMENT, "RENDER_TARGET"),
        };
        require(tex.usage.contains(usage), "pass target", needed)?;
        if surface == Surface::Depth && tex.format != DEPTH_FORMAT {
            return Err(unfit(format!("{:?} as depth", tex.hal_format)));
        }
        if tex.depth > 1 || level >= tex.mip_levels || layer >= tex.array_layers {
            return Err(unfit(format!(
                "level {level} of layer {layer} of a texture with {} levels, {} layers and depth {}",
                tex.mip_levels, tex.array_layers, tex.depth
            )));
        }
        let view = tex.draw_view(&self.inner.device, level, layer)?;
        let part = tex.part(level..level + 1, layer..layer + 1);
        let vk::Extent3D { width, height, .. } = tex.level_extent(level);
        let shaders = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE;
        hold(
            &self.queues.lifetime,
            &mut self.refs,
            ListRef::Texture(texture.index()),
        );
        Ok(Attached {
            target,
            drawn: Drawn {
                part,
                surface,
                read: tex.usage.intersects(shaders),
            },
            found: match load {
                LoadOp::Load => part.rest,
                _ => vk::ImageLayout::UNDEFINED,
            },
            view,
            extent: vk::Extent2D { width, height },
        })
    }

    /// All attachments of a pass, color first, and their size.
    fn attach_all(&mut self, desc: &RenderPassDesc<'_>) -> Result<(Vec<Attached>, vk::Extent2D)> {
        let mut all: Vec<Attached> = Vec::with_capacity(desc.color.len() + 1);
        let color = desc
            .color
            .iter()
            .map(|a| (a.target, Surface::Color, a.load));
        let depth = desc.depth.map(|a| (a.target, Surface::Depth, a.load));
        for (target, surface, load) in color.chain(depth) {
            let next = self.attach(target, surface, load)?;
            if all.iter().any(|other| other.extent != next.extent) {
                return Err(recording("render pass attachments differ in size"));
            }
            if all.iter().any(|other| other.target == target) {
                return Err(recording("a render pass draws into the same target twice"));
            }
            all.push(next);
        }
        let extent = all.first().map(|one| one.extent).unwrap_or_default();
        Ok((all, extent))
    }

    /// The vulkan buffer behind a handle. `None` and the list failed if it is stale, or after an
    /// earlier failure.
    fn buffer(&mut self, handle: BufferHandle) -> Option<vk::Buffer> {
        if self.error.is_some() {
            return None;
        }
        let buffers = self.buffers.lock().unwrap();
        let found = buffers
            .get(handle)
            .map(|b| b.buffer)
            .ok_or_else(|| stale(handle, &buffers));
        if found.is_ok() {
            hold(
                &self.queues.lifetime,
                &mut self.refs,
                ListRef::Buffer(handle.index()),
            );
        }
        drop(buffers);
        if found.is_ok() {
            self.used.insert(handle.index());
        }
        found.map_err(|error| self.fail(error)).ok()
    }

    /// `cmd` must already be recording.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        inner: Arc<VulkanDeviceInner>,
        queues: Arc<Queues>,
        cmd: vk::CommandBuffer,
        pipelines: Arc<Mutex<SlotMap<marker::Pipeline, VulkanPipeline>>>,
        frames: Arc<Mutex<SlotMap<marker::RenderTarget, FrameImage>>>,
        textures: Arc<Mutex<SlotMap<marker::Texture, VulkanTexture>>>,
        buffers: Arc<Mutex<SlotMap<marker::Buffer, VulkanBuffer>>>,
        query_pools: Arc<Mutex<SlotMap<marker::QueryPool, VulkanQueryPool>>>,
        bindless_set: vk::DescriptorSet,
        level_slots: Arc<Mutex<LevelSlots>>,
    ) -> Self {
        Self {
            inner,
            queues,
            cmd,
            taken: false,
            pipelines,
            frames,
            textures,
            buffers,
            query_pools,
            bindless_set,
            current_pipeline: None,
            current_layout: None,
            current_push_bytes: 0,
            current_vertex_buffers: [None; MAX_VERTEX_BUFFERS],
            current_index_buffer: None,
            drawn_frames: HashSet::new(),
            error: None,
            in_pass: false,
            checked_buffers: HashSet::new(),
            checked_textures: HashSet::new(),
            used: HashSet::new(),
            order: Order::new(true),
            pass_writes: false,
            level_slots,
            refs: HashSet::new(),
        }
    }

    /// Counts the buffers and textures a bind names. Indices are not checked here.
    fn use_bindings(&mut self, bindings: &Bindings<'_>) {
        self.used.extend(bindings.buffers);
        for &index in bindings.buffers {
            hold(
                &self.queues.lifetime,
                &mut self.refs,
                ListRef::Buffer(index),
            );
        }
        for &index in bindings.textures.iter().chain(bindings.images) {
            hold(
                &self.queues.lifetime,
                &mut self.refs,
                ListRef::Texture(index),
            );
        }
    }

    /// Buffer slots this list's recorded commands use.
    fn used_buffers(&self) -> Vec<u32> {
        self.used.iter().copied().collect()
    }

    /// Keeps the first error and lets go of what is bound, so nothing draws with stale state.
    fn fail(&mut self, error: GpuError) {
        self.error.get_or_insert(error);
        self.current_pipeline = None;
        self.current_layout = None;
        self.current_push_bytes = 0;
        self.current_vertex_buffers = [None; MAX_VERTEX_BUFFERS];
        self.current_index_buffer = None;
    }

    /// Fails for a command recorded where it can't be.
    fn misplaced(&mut self, what: &str) {
        self.fail(recording(what));
    }

    /// Whether a command that belongs in a render pass may record.
    fn can_set(&mut self, outside: &str) -> bool {
        if self.error.is_none() && !self.in_pass {
            self.misplaced(outside);
        }
        self.error.is_none()
    }

    /// Whether a draw may record. A bound pipeline means a pass is open and nothing failed: the
    /// end of a pass and `fail` both unbind it.
    fn can_draw(&mut self) -> bool {
        if self.current_pipeline.is_some() {
            return true;
        }
        if self.can_set("draw outside a render pass") {
            self.misplaced("draw without a pipeline set in its pass");
        }
        false
    }

    fn can_draw_indexed(&mut self) -> bool {
        if !self.can_draw() {
            return false;
        }
        if self.current_index_buffer.is_none() {
            self.misplaced("indexed draw without an index buffer");
        }
        self.current_index_buffer.is_some()
    }

    /// `None` and the list failed where the device lacks count driven draws.
    fn indirect_count(&mut self) -> Option<khr::draw_indirect_count::Device> {
        let loader = self.inner.draw_indirect_count.clone();
        if loader.is_none() {
            self.fail(GpuError::UnsupportedFeatures(Features::DRAW_INDIRECT_COUNT));
        }
        loader
    }

    /// The error a submit returns after running what was recorded before it. Handles from
    /// `bind_checked` must still be live then.
    pub(crate) fn take_error(&mut self) -> Option<GpuError> {
        if self.in_pass {
            self.end_render_pass();
            if self.error.is_none() {
                self.misplaced("render pass still open at submit");
            }
        }
        if self.error.is_none()
            && let Err(error) = self.recheck()
        {
            self.error = Some(error);
        }
        self.error.take()
    }

    /// Checks the handles of one `bind_checked`: live on this device, with the usage their
    /// position needs.
    fn check_bound(&self, bindings: &CheckedBindings) -> Result<()> {
        let buffers = self.buffers.lock().unwrap();
        for &handle in bindings.buffers() {
            let buffer = buffers.get(handle).ok_or_else(|| stale(handle, &buffers))?;
            require(
                buffer.usage.contains(BufferUsage::STORAGE),
                "bound buffer",
                "STORAGE",
            )?;
        }
        drop(buffers);
        let textures = self.textures.lock().unwrap();
        for &handle in bindings.textures() {
            let texture = textures
                .get(handle)
                .ok_or_else(|| stale(handle, &textures))?;
            let usage = hal_texture_usage(texture.usage);
            require(
                usage.contains(TextureUsage::SAMPLED),
                "bound texture",
                "SAMPLED",
            )?;
        }
        for &handle in bindings.images() {
            let texture = textures
                .get(handle)
                .ok_or_else(|| stale(handle, &textures))?;
            let usage = hal_texture_usage(texture.usage);
            require(
                usage.contains(TextureUsage::STORAGE),
                "bound image",
                "STORAGE",
            )?;
        }
        Ok(())
    }

    /// Every handle `bind_checked` took is still live.
    fn recheck(&self) -> Result<()> {
        let buffers = self.buffers.lock().unwrap();
        for &handle in &self.checked_buffers {
            if buffers.get(handle).is_none() {
                return Err(stale(handle, &buffers));
            }
        }
        drop(buffers);
        let textures = self.textures.lock().unwrap();
        for &handle in &self.checked_textures {
            if textures.get(handle).is_none() {
                return Err(stale(handle, &textures));
            }
        }
        Ok(())
    }

    /// Ends the list and puts it on the main queue after `waits`. A frame's list also moves its
    /// target to where the screen reads it. The caller takes the error first.
    pub(crate) fn submit(
        mut self,
        waits: &[Point],
        frame: Option<(TargetHandle, Handoff)>,
    ) -> Result<Point> {
        if let Some((target, _)) = frame
            && !self.drawn_frames.contains(&target)
        {
            // nothing drew it, but the screen needs it in its layout all the same
            let frames = self.frames.lock().unwrap();
            if let Some(shown) = frames.get(target) {
                self.drawn_frames.insert(target);
                let first = [(shown.drawn(), shown.layout)];
                let moves = self.order.draw(&self.inner.image_rules, &first);
                let sync2 = self.inner.sync2.as_ref();
                unsafe { order::record(&self.inner.device, sync2, self.cmd, &[], &moves) };
            }
        }
        self.close();
        unsafe { self.inner.device.end_command_buffer(self.cmd) }
            .map_err(|e| map_vk_err("vkEndCommandBuffer", e))?;
        // from here the submit owns `cmd`
        self.taken = true;
        let handoff = frame.map(|(_, handoff)| handoff);
        let point = self.queues.submit(Lane::Main, self.cmd, waits, handoff)?;
        for &drawn in &self.drawn_frames {
            if let Some(frame) = self.frames.lock().unwrap().get_mut(drawn) {
                frame.layout = vk::ImageLayout::PRESENT_SRC_KHR;
            }
        }
        self.queues.mark_used(&self.used_buffers(), point);
        Ok(point)
    }
}

impl RenderCommands for VulkanCommandList {
    fn push_debug_group(&mut self, label: &str) {
        self.inner.marks.mark(self.cmd, label);
        let Some(debug_utils) = &self.inner.debug_utils else {
            return;
        };
        let Ok(label) = CString::new(label) else {
            return;
        };
        let info = vk::DebugUtilsLabelEXT {
            p_label_name: label.as_ptr(),
            color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        };
        unsafe { debug_utils.cmd_begin_debug_utils_label(self.cmd, &info) };
    }

    fn pop_debug_group(&mut self) {
        if let Some(debug_utils) = &self.inner.debug_utils {
            unsafe { debug_utils.cmd_end_debug_utils_label(self.cmd) };
        }
    }

    fn insert_debug_label(&mut self, label: &str) {
        self.inner.marks.mark(self.cmd, label);
        let Some(debug_utils) = &self.inner.debug_utils else {
            return;
        };
        let Ok(label) = CString::new(label) else {
            return;
        };
        let info = vk::DebugUtilsLabelEXT {
            p_label_name: label.as_ptr(),
            color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        };
        unsafe { debug_utils.cmd_insert_debug_utils_label(self.cmd, &info) };
    }

    fn write_timestamp(&mut self, pool: QueryPoolHandle, index: u32) {
        let query_pools = self.query_pools.lock().unwrap();
        let Some(query_pool) = query_pools.get(pool) else {
            drop(query_pools);
            self.fail(GpuError::Backend("stale query pool handle".into()));
            return;
        };
        hold(
            &self.queues.lifetime,
            &mut self.refs,
            ListRef::QueryPool(pool.index()),
        );
        if index >= query_pool.count {
            let count = query_pool.count;
            drop(query_pools);
            self.misplaced(&format!("timestamp {index} in a pool of {count}"));
            return;
        }
        unsafe {
            self.inner.device.cmd_write_timestamp(
                self.cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                query_pool.pool,
                index,
            );
        }
    }

    fn reset_queries(&mut self, pool: QueryPoolHandle, first: u32, count: u32) {
        if self.in_pass {
            self.misplaced("reset_queries inside a render pass");
            return;
        }
        let query_pools = self.query_pools.lock().unwrap();
        let Some(query_pool) = query_pools.get(pool) else {
            drop(query_pools);
            self.fail(GpuError::Backend("stale query pool handle".into()));
            return;
        };
        hold(
            &self.queues.lifetime,
            &mut self.refs,
            ListRef::QueryPool(pool.index()),
        );
        let Some(end) = first
            .checked_add(count)
            .filter(|end| *end <= query_pool.count)
        else {
            let size = query_pool.count;
            drop(query_pools);
            self.misplaced(&format!(
                "reset of {count} queries from {first} in a pool of {size}"
            ));
            return;
        };
        if end == first {
            return;
        }
        unsafe {
            self.inner
                .device
                .cmd_reset_query_pool(self.cmd, query_pool.pool, first, count);
        }
    }

    fn begin_render_pass(&mut self, desc: &RenderPassDesc<'_>) {
        if self.error.is_some() {
            return;
        }
        if self.in_pass {
            self.misplaced("begin_render_pass inside a render pass");
            return;
        }
        if desc.color.len() > MAX_COLOR_ATTACHMENTS {
            self.misplaced(&format!(
                "render pass has {} color attachments, at most {MAX_COLOR_ATTACHMENTS} are supported",
                desc.color.len(),
            ));
            return;
        }
        // every attachment checked before anything is recorded
        let (attached, extent) = match self.attach_all(desc) {
            Ok(all) => all,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        let rules = self.inner.image_rules;
        let info = |one: &Attached, (load_op, clear_value), store| vk::RenderingAttachmentInfo {
            image_view: one.view,
            image_layout: one.drawn.layout(&rules),
            load_op,
            store_op: store_op(store),
            clear_value,
            ..Default::default()
        };
        let mut color_attachments = [vk::RenderingAttachmentInfo::default(); MAX_COLOR_ATTACHMENTS];
        let count = desc.color.len();
        for ((slot, one), att) in color_attachments.iter_mut().zip(&attached).zip(desc.color) {
            *slot = info(one, color_load_op(att.load), att.store);
        }
        let depth = desc.depth.as_ref().zip(attached.last());
        let depth_info = depth.map(|(att, one)| info(one, depth_load_op(att.load), att.store));
        let rendering_info = vk::RenderingInfo {
            render_area: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            },
            layer_count: 1,
            color_attachment_count: count as u32,
            p_color_attachments: color_attachments.as_ptr(),
            p_depth_attachment: depth_info.as_ref().map_or(ptr::null(), |info| info),
            ..Default::default()
        };
        let targets: Vec<_> = attached.iter().map(|one| (one.drawn, one.found)).collect();
        let moves = self.order.draw(&rules, &targets);
        // what the pass uses is not known yet, so it waits for all work before it
        let waits = self.order.wait(&[Use {
            key: Key::Any,
            scope: Scope::Draw,
            write: true,
        }]);
        unsafe {
            waits.record(
                &self.inner.device,
                self.inner.sync2.as_ref(),
                self.cmd,
                &moves,
            );
            self.inner
                .dynamic_rendering
                .cmd_begin_rendering(self.cmd, &rendering_info);
        }
        self.in_pass = true;
        self.pass_writes = false;
        self.set_viewport_scissor(ViewportScissor {
            viewport: Viewport::new(extent.width as f32, extent.height as f32),
            scissor: None,
        });
    }

    fn set_pipeline(&mut self, pipeline: PipelineHandle) {
        if self.current_pipeline == Some(pipeline)
            || !self.can_set("set_pipeline outside a render pass")
        {
            return;
        }
        let pipelines = self.pipelines.lock().unwrap();
        let (layout, vk_pipeline, push_bytes) = match pipelines.get(pipeline) {
            Some(VulkanPipeline::Graphics {
                layout,
                pipeline: raw,
                push_bytes,
                writes,
            }) => {
                self.pass_writes |= *writes;
                hold(
                    &self.queues.lifetime,
                    &mut self.refs,
                    ListRef::Pipeline(pipeline.index()),
                );
                (*layout, *raw, *push_bytes)
            }
            Some(VulkanPipeline::Compute { .. }) => {
                drop(pipelines);
                self.fail(GpuError::Dispatch(
                    "compute pipeline in set_pipeline".into(),
                ));
                return;
            }
            None => {
                let error = stale(pipeline, &pipelines);
                drop(pipelines);
                self.fail(error);
                return;
            }
        };
        drop(pipelines);
        unsafe {
            self.inner.device.cmd_bind_pipeline(
                self.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                vk_pipeline,
            );
            self.inner.device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[self.bindless_set],
                &[],
            );
        }
        self.current_pipeline = Some(pipeline);
        self.current_layout = Some(layout);
        self.current_push_bytes = push_bytes;
    }

    fn set_viewport_scissor(&mut self, vs: ViewportScissor) {
        if !self.can_set("set_viewport_scissor outside a render pass") {
            return;
        }
        // upside down: Vulkan's own clip space has +y down
        let viewport = vk::Viewport {
            x: vs.viewport.x,
            y: vs.viewport.y + vs.viewport.height,
            width: vs.viewport.width,
            height: -vs.viewport.height,
            min_depth: vs.viewport.min_depth,
            max_depth: vs.viewport.max_depth,
        };
        let scissor = match vs.scissor {
            Some(r) => vk::Rect2D {
                offset: vk::Offset2D {
                    x: r.x as i32,
                    y: r.y as i32,
                },
                extent: vk::Extent2D {
                    width: r.width as u32,
                    height: r.height as u32,
                },
            },
            None => vk::Rect2D {
                offset: vk::Offset2D {
                    x: vs.viewport.x as i32,
                    y: vs.viewport.y as i32,
                },
                extent: vk::Extent2D {
                    width: vs.viewport.width as u32,
                    height: vs.viewport.height as u32,
                },
            },
        };
        unsafe {
            self.inner.device.cmd_set_viewport(self.cmd, 0, &[viewport]);
            self.inner.device.cmd_set_scissor(self.cmd, 0, &[scissor]);
        }
    }

    fn bind_checked(&mut self, bindings: &CheckedBindings) {
        if self.error.is_some() {
            return;
        }
        if let Err(error) = self.check_bound(bindings) {
            self.fail(error);
            return;
        }
        self.checked_buffers.extend(bindings.buffers());
        self.checked_textures.extend(bindings.textures());
        self.checked_textures.extend(bindings.images());
        self.bind(bindings.unchecked());
    }

    fn bind(&mut self, bindings: Bindings<'_>) {
        if self.error.is_some() {
            return;
        }
        let Some(layout) = self.current_layout else {
            self.misplaced("bind without a pipeline set in its pass");
            return;
        };
        if bindings.scalars.len() + bindings.buffers.len() > PUSH_WORDS {
            self.misplaced("bind past the 256 bytes of push constants");
            return;
        }
        self.use_bindings(&bindings);

        let mut pc = [0u8; PUSH_WORDS * 4];
        let mut len = 0usize;
        let mut push = |bytes: [u8; 4]| {
            if len + 4 <= pc.len() {
                pc[len..len + 4].copy_from_slice(&bytes);
                len += 4;
            }
        };
        // the same order the shaders lay the block out in: scalars, then buffer slots
        for scalar in bindings.scalars {
            push(match scalar {
                Scalar::U32(v) => v.to_ne_bytes(),
                Scalar::I32(v) => v.to_ne_bytes(),
                Scalar::F32(v) => v.to_bits().to_ne_bytes(),
            });
        }
        for &idx in bindings.buffers {
            push(idx.to_ne_bytes());
        }
        for &idx in bindings.textures {
            push(idx.to_ne_bytes());
        }
        // Trailing texture indices past the range are unused by the shader: drop them.
        let len = len.min(self.current_push_bytes as usize);
        if len == 0 {
            return;
        }
        unsafe {
            self.inner.device.cmd_push_constants(
                self.cmd,
                layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                &pc[..len],
            );
        }
    }

    fn set_vertex_buffer(&mut self, slot: u32, buffer: BufferHandle, offset: u64) {
        let Some(current) = self.current_vertex_buffers.get(slot as usize) else {
            self.misplaced(&format!(
                "vertex buffer slot {slot}, there are {MAX_VERTEX_BUFFERS}"
            ));
            return;
        };
        if *current == Some((buffer, offset)) {
            return;
        }
        let Some(vk_buf) = self.buffer(buffer) else {
            return;
        };
        unsafe {
            self.inner
                .device
                .cmd_bind_vertex_buffers(self.cmd, slot, &[vk_buf], &[offset]);
        }
        self.current_vertex_buffers[slot as usize] = Some((buffer, offset));
    }

    fn set_index_buffer(&mut self, buffer: BufferHandle, offset: u64, format: IndexFormat) {
        if self.current_index_buffer == Some((buffer, offset, format)) {
            return;
        }
        let Some(vk_buf) = self.buffer(buffer) else {
            return;
        };
        let kind = match format {
            IndexFormat::U16 => vk::IndexType::UINT16,
            IndexFormat::U32 => vk::IndexType::UINT32,
        };
        unsafe {
            self.inner
                .device
                .cmd_bind_index_buffer(self.cmd, vk_buf, offset, kind);
        }
        self.current_index_buffer = Some((buffer, offset, format));
    }

    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        if !self.can_draw() || vertices.is_empty() || instances.is_empty() {
            return;
        }
        unsafe {
            self.inner.device.cmd_draw(
                self.cmd,
                vertices.end - vertices.start,
                instances.end - instances.start,
                vertices.start,
                instances.start,
            );
        }
    }

    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        if !self.can_draw_indexed() || indices.is_empty() || instances.is_empty() {
            return;
        }
        unsafe {
            self.inner.device.cmd_draw_indexed(
                self.cmd,
                indices.end - indices.start,
                instances.end - instances.start,
                indices.start,
                base_vertex,
                instances.start,
            );
        }
    }

    fn draw_indirect(&mut self, buffer: BufferHandle, offset: u64, draw_count: u32, stride: u32) {
        if !self.can_draw() {
            return;
        }
        let Some(vk_buf) = self.buffer(buffer) else {
            return;
        };
        let stride = if stride == 0 {
            size_of::<vk::DrawIndirectCommand>() as u32
        } else {
            stride
        };
        // one call per draw without the feature, the same result
        let calls = if self.inner.multi_draw_indirect {
            vec![(offset, draw_count)]
        } else {
            (0..u64::from(draw_count))
                .map(|i| (offset + i * u64::from(stride), 1))
                .collect()
        };
        for (offset, count) in calls {
            unsafe {
                self.inner
                    .device
                    .cmd_draw_indirect(self.cmd, vk_buf, offset, count, stride);
            }
        }
    }

    fn draw_indexed_indirect(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) {
        if !self.can_draw_indexed() {
            return;
        }
        let Some(vk_buf) = self.buffer(buffer) else {
            return;
        };
        let stride = if stride == 0 {
            size_of::<vk::DrawIndexedIndirectCommand>() as u32
        } else {
            stride
        };
        let calls = if self.inner.multi_draw_indirect {
            vec![(offset, draw_count)]
        } else {
            (0..u64::from(draw_count))
                .map(|i| (offset + i * u64::from(stride), 1))
                .collect()
        };
        for (offset, count) in calls {
            unsafe {
                self.inner
                    .device
                    .cmd_draw_indexed_indirect(self.cmd, vk_buf, offset, count, stride);
            }
        }
    }

    fn draw_indirect_count(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        count_buffer: BufferHandle,
        count_offset: u64,
        max_draws: u32,
        stride: u32,
    ) {
        if !self.can_draw() {
            return;
        }
        let (Some(draws), Some(counts)) = (self.buffer(buffer), self.buffer(count_buffer)) else {
            return;
        };
        let Some(loader) = self.indirect_count() else {
            return;
        };
        let stride = if stride == 0 {
            size_of::<vk::DrawIndirectCommand>() as u32
        } else {
            stride
        };
        unsafe {
            loader.cmd_draw_indirect_count(
                self.cmd,
                draws,
                offset,
                counts,
                count_offset,
                max_draws,
                stride,
            );
        }
    }

    fn draw_indexed_indirect_count(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        count_buffer: BufferHandle,
        count_offset: u64,
        max_draws: u32,
        stride: u32,
    ) {
        if !self.can_draw_indexed() {
            return;
        }
        let (Some(draws), Some(counts)) = (self.buffer(buffer), self.buffer(count_buffer)) else {
            return;
        };
        let Some(loader) = self.indirect_count() else {
            return;
        };
        let stride = if stride == 0 {
            size_of::<vk::DrawIndexedIndirectCommand>() as u32
        } else {
            stride
        };
        unsafe {
            loader.cmd_draw_indexed_indirect_count(
                self.cmd,
                draws,
                offset,
                counts,
                count_offset,
                max_draws,
                stride,
            );
        }
    }

    fn dispatch(&mut self, pipeline: PipelineHandle, bindings: Bindings<'_>, grid: [u32; 3]) {
        if grid.contains(&0) {
            return;
        }
        if self.compute_setup(pipeline, &bindings, None).is_some() {
            unsafe {
                self.inner
                    .device
                    .cmd_dispatch(self.cmd, grid[0], grid[1], grid[2]);
            }
        }
    }

    fn dispatch_indirect(
        &mut self,
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        args: BufferHandle,
        offset: u64,
    ) {
        if self.error.is_some() {
            return;
        }
        let buffers = self.buffers.lock().unwrap();
        let found = match buffers.get(args) {
            Some(b) if !b.usage.contains(BufferUsage::INDIRECT) => {
                Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                    resource: "dispatch_indirect args",
                    needed: "INDIRECT",
                }))
            }
            Some(b)
                if !offset.is_multiple_of(4)
                    || offset.checked_add(12).is_none_or(|end| end > b.size) =>
            {
                Err(GpuError::Dispatch(
                    "dispatch_indirect args past the buffer".into(),
                ))
            }
            Some(b) => {
                hold(
                    &self.queues.lifetime,
                    &mut self.refs,
                    ListRef::Buffer(args.index()),
                );
                Ok(b.buffer)
            }
            None => Err(stale(args, &buffers)),
        };
        drop(buffers);
        let raw = match found {
            Ok(raw) => raw,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        let slot = Some(args.index());
        if self.compute_setup(pipeline, &bindings, slot).is_some() {
            self.used.insert(args.index());
            unsafe {
                self.inner
                    .device
                    .cmd_dispatch_indirect(self.cmd, raw, offset);
            }
        }
    }

    fn end_render_pass(&mut self) {
        // a pass that never began (error, or none open) has nothing to end
        if !self.in_pass {
            if self.error.is_none() {
                self.misplaced("end_render_pass outside a render pass");
            }
            return;
        }
        self.in_pass = false;
        self.current_pipeline = None;
        self.current_layout = None;
        self.current_push_bytes = 0;
        unsafe {
            self.inner.dynamic_rendering.cmd_end_rendering(self.cmd);
        }
        // a texture table slot is not named by a bind, so a pass may read anything
        self.order.note(&[Use {
            key: Key::Any,
            scope: Scope::Draw,
            write: self.pass_writes,
        }]);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod zsl_parity_tests {
    //! Runs the same ZSL shaders and checks the same expected pixels as the `zengpu-metal`
    //! graphics tests.

    use crate::{VulkanDevice, VulkanInstance};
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

    /// A square texture the tests draw into.
    struct Canvas {
        texture: TextureHandle,
        size: u32,
    }

    fn canvas(dev: &VulkanDevice, size: u32) -> Canvas {
        let texture = dev
            .create_texture(TextureDesc {
                width: size,
                height: size,
                depth: 1,
                format: Format::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .expect("canvas");
        Canvas { texture, size }
    }

    fn read_pixels(dev: &VulkanDevice, canvas: &Canvas) -> Vec<[u8; 4]> {
        let len = u64::from(canvas.size * canvas.size * 4);
        let buf = dev
            .create_buffer(BufferDesc {
                size: len,
                usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Readback,
            })
            .expect("readback buffer");
        dev.copy_texture_to_buffer(canvas.texture, buf)
            .expect("copy");
        let raw = dev.read_buffer(buf, 0, len).expect("read");
        dev.destroy_buffer(buf);
        raw.as_chunks::<4>().0.to_vec()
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
        target: &Canvas,
        p: PipelineHandle,
        bindings: Bindings<'_>,
    ) -> Vec<[u8; 4]> {
        draw_ranges(dev, target, p, bindings, 0..6, 0..1)
    }

    fn draw_ranges(
        dev: &VulkanDevice,
        target: &Canvas,
        p: PipelineHandle,
        bindings: Bindings<'_>,
        vertices: Range<u32>,
        instances: Range<u32>,
    ) -> Vec<[u8; 4]> {
        let mut cmd = dev.create_command_list().expect("list");
        cmd.begin_render_pass(&RenderPassDesc {
            color: &[ColorAttachment {
                target: target.texture.into(),
                load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
                store: true,
            }],
            depth: None,
        });
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(ViewportScissor {
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: target.size as f32,
                height: target.size as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: None,
        });
        cmd.bind(bindings);
        cmd.draw(vertices, instances);
        cmd.end_render_pass();
        dev.run_list(cmd).expect("submit");
        read_pixels(dev, target)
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
        let target = canvas(&dev, SIZE);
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
                target: target.texture.into(),
                load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
                store: true,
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
        assert!(read_pixels(&dev, &target).iter().all(|p| p[0] == 255));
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
        let target = canvas(&dev, 4);
        let p = pipeline(&dev, &QUAD_VS, &COLOR_FS);
        let fill = |r: f32, g: f32| {
            let mut cmd = dev.create_command_list().expect("list");
            cmd.begin_render_pass(&RenderPassDesc {
                color: &[ColorAttachment {
                    target: target.texture.into(),
                    load: LoadOp::clear_rgb(0.0, 0.0, 0.0),
                    store: true,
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
        let px = read_pixels(&dev, &target);
        assert!(px.iter().all(|px| *px == [0, 255, 0, 255]), "{px:?}");
        dev.wait_idle().expect("idle");
        assert_eq!(dev.queues.open_count(), 0);
        fill(1.0, 1.0);
        dev.wait_idle().expect("idle");
        fill(1.0, 1.0);
        // the earlier one was done, the next submit took it back
        assert_eq!(dev.queues.open_count(), 1);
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
        let target = canvas(&dev, 4);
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
        let target = canvas(&dev, 4);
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
        let target = canvas(&dev, 4);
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
        let target = canvas(&dev, 4);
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
        let target = canvas(&dev, 4);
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
        let target = canvas(&dev, 2);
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
        let target = canvas(&dev, 2);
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
