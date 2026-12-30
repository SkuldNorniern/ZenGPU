//! Pooled command-buffer recorder implementing [`zengpu_hal::RenderCommands`].
//!
//! Records straight to `ash`: no intermediate command list, no per-frame allocation after warmup.

use std::{
    collections::HashSet,
    ffi::CString,
    mem,
    ops::Range,
    ptr,
    sync::{Arc, Mutex, MutexGuard},
};

use ash::{khr, vk};
use zengpu_hal::{
    Bindings, BufferHandle, BufferUsage, CheckedBindings, ColorAttachment, DepthAttachment,
    Features, GpuError, IndexFormat, LoadOp, PipelineHandle, Point, QueryPoolHandle,
    RenderCommands, RenderPassDesc, Result, Scalar, SlotMap, TargetHandle, TextureHandle,
    TextureUsage, UsageError, Viewport, ViewportScissor, marker,
};

use crate::device::{
    Handoff, Lane, LevelSlots, ListRef, Queues, VulkanBuffer, VulkanDeviceInner,
    VulkanLifetimeState, VulkanPipeline, VulkanQueryPool, VulkanRenderTarget, VulkanTexture,
    hal_texture_usage, kernel_buffers, kernel_textures, push_constants, stale,
};
use crate::order::{self, Key, Order, Scope, Use};
use crate::swapchain::map_vk_err;

pub(crate) const COLOR_SUBRESOURCE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

const DEPTH_SUBRESOURCE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::DEPTH,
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
            lifetime.release(self.refs.drain(), self.queues.submitted());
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

/// A render target this list touched. Shared state is written only when the list is submitted.
struct Tracked {
    target: TargetHandle,
    image: vk::Image,
    resting: vk::ImageLayout,
    texture: Option<TextureHandle>,
    depth: bool,
    /// Layout the list assumed at first use.
    expected: vk::ImageLayout,
    /// Layout after the last command recorded so far.
    current: vk::ImageLayout,
    /// A pass left it sampled: the texture holds texels once the list runs.
    sampled: bool,
}

type Textures = SlotMap<marker::Texture, VulkanTexture>;
type RenderTargets = SlotMap<marker::RenderTarget, VulkanRenderTarget>;

/// Target tables locked from fix-up to queue submit, so shared layouts publish in queue order.
/// Lock order: textures, then render targets, then the queue.
struct TargetLocks<'a> {
    list: &'a VulkanCommandList,
    held: Option<(MutexGuard<'a, Textures>, MutexGuard<'a, RenderTargets>)>,
    /// Ended buffer that moves images from their actual layout to the one the list assumed.
    /// Submit it ahead of the list's own.
    fixup: Option<vk::CommandBuffer>,
}

impl TargetLocks<'_> {
    /// The submit happened: the list's layouts and texels are now the shared state.
    fn commit(mut self) {
        let Some((mut textures, mut targets)) = self.held.take() else {
            return;
        };
        for t in &self.list.tracked {
            if let Some(rt) = targets.get_mut(t.target) {
                rt.layout = t.current;
            }
            if t.sampled
                && let Some(tex) = t.texture.and_then(|h| textures.get_mut(h))
            {
                tex.mark_ready(0, 0);
            }
        }
    }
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
    pub(crate) render_targets: Arc<Mutex<SlotMap<marker::RenderTarget, VulkanRenderTarget>>>,
    /// Whether each color target's texture holds texels. Don't lock while `render_targets` is held
    /// (`register_color_target` takes them in reverse).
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
    /// Targets from this pass with `sample_after` set: moved to
    /// `SHADER_READ_ONLY_OPTIMAL` in `end_render_pass`.
    pending_shader_read: [Option<TargetHandle>; MAX_COLOR_ATTACHMENTS],
    /// A depth texture drawn in this pass, moved to its sampled layout in `end_render_pass`.
    pending_depth_read: Option<TargetHandle>,
    /// Targets drawn into, in first-use order.
    tracked: Vec<Tracked>,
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
        let waits = self.order.step(&uses);
        unsafe {
            let device = &self.inner.device;
            waits.record(device, self.inner.sync2.as_ref(), self.cmd);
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

    /// Hands the writes of this list on to later work. Call before the command buffer ends.
    fn close(&mut self) {
        if self.in_pass {
            return;
        }
        if let Some(barrier) = self.order.close(self.inner.graphics) {
            let sync2 = self.inner.sync2.as_ref();
            unsafe { order::record(&self.inner.device, sync2, self.cmd, &[barrier]) };
        }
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
        render_targets: Arc<Mutex<SlotMap<marker::RenderTarget, VulkanRenderTarget>>>,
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
            render_targets,
            textures,
            buffers,
            query_pools,
            bindless_set,
            current_pipeline: None,
            current_layout: None,
            current_push_bytes: 0,
            current_vertex_buffers: [None; MAX_VERTEX_BUFFERS],
            current_index_buffer: None,
            pending_shader_read: [None; MAX_COLOR_ATTACHMENTS],
            pending_depth_read: None,
            tracked: Vec::new(),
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
        self.fail(GpuError::InvalidUsage(UsageError::Recording(what.into())));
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
        self.close();
        if let Some((target, _)) = frame {
            self.transition_to_present(target);
        }
        unsafe { self.inner.device.end_command_buffer(self.cmd) }
            .map_err(|e| map_vk_err("vkEndCommandBuffer", e))?;
        // from here the submit owns `cmd`, unless the targets fail before it
        self.taken = true;
        let locks = self.lock_targets().inspect_err(|_| {
            self.queues.pool(Lane::Main).release(self.cmd);
        })?;
        let handoff = frame.map(|(_, handoff)| handoff);
        let both = [locks.fixup.unwrap_or_default(), self.cmd];
        let cmds = &both[usize::from(locks.fixup.is_none())..];
        let point = self.queues.submit(Lane::Main, cmds, waits, handoff)?;
        locks.commit();
        self.queues.mark_used(&self.used_buffers(), point);
        Ok(point)
    }

    /// Index of `target`'s entry, made on first use from the layout shared state shows now.
    fn track(
        &mut self,
        target: TargetHandle,
        rt: &VulkanRenderTarget,
        expected: vk::ImageLayout,
        depth: bool,
    ) -> usize {
        if let Some(i) = self.tracked.iter().position(|t| t.target == target) {
            return i;
        }
        self.tracked.push(Tracked {
            target,
            image: rt.image,
            resting: rt.resting,
            texture: rt.texture,
            depth,
            expected,
            current: expected,
            sampled: false,
        });
        self.tracked.len() - 1
    }

    /// Locks the tables and records what the shared layouts need before this list runs. Call after
    /// `take_cmd`, hold across the queue submit, then `commit` or `abort`.
    fn lock_targets(&self) -> Result<TargetLocks<'_>> {
        if self.tracked.is_empty() {
            return Ok(TargetLocks {
                list: self,
                held: None,
                fixup: None,
            });
        }
        let textures = self.textures.lock().unwrap();
        let targets = self.render_targets.lock().unwrap();
        let mut fixup: Option<vk::CommandBuffer> = None;
        let mut recorded = Ok(());
        for t in &self.tracked {
            let Some(rt) = targets.get(t.target) else {
                continue;
            };
            let actual = if rt.layout == vk::ImageLayout::UNDEFINED
                && !t.depth
                && rt
                    .texture
                    .and_then(|h| textures.get(h))
                    .is_some_and(|tex| tex.is_ready(0, 0))
            {
                rt.resting
            } else {
                rt.layout
            };
            // from UNDEFINED the list's own first barrier already discards
            if actual == t.expected || t.expected == vk::ImageLayout::UNDEFINED {
                continue;
            }
            let cmd = match fixup {
                Some(cmd) => cmd,
                None => match self.queues.pool(Lane::Main).acquire() {
                    Ok(cmd) => *fixup.insert(cmd),
                    Err(e) => {
                        recorded = Err(e);
                        break;
                    }
                },
            };
            let barrier = vk::ImageMemoryBarrier {
                old_layout: actual,
                new_layout: t.expected,
                src_access_mask: vk::AccessFlags::MEMORY_WRITE,
                dst_access_mask: vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                image: t.image,
                subresource_range: if t.depth {
                    DEPTH_SUBRESOURCE
                } else {
                    COLOR_SUBRESOURCE
                },
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                ..Default::default()
            };
            // a swapchain image is only safe after its acquire wait, at color output
            let swapchain = t.texture.is_none() && !t.depth;
            let src_stage = if swapchain {
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            } else {
                vk::PipelineStageFlags::ALL_COMMANDS
            };
            unsafe {
                self.inner.device.cmd_pipeline_barrier(
                    cmd,
                    src_stage,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
            }
        }
        if recorded.is_ok()
            && let Some(cmd) = fixup
        {
            recorded = unsafe { self.inner.device.end_command_buffer(cmd) }
                .map_err(|e| GpuError::Backend(format!("end fix-up buffer: {e}")));
        }
        if let Err(e) = recorded {
            if let Some(cmd) = fixup {
                self.queues.pool(Lane::Main).release(cmd);
            }
            return Err(e);
        }
        Ok(TargetLocks {
            list: self,
            held: Some((textures, targets)),
            fixup,
        })
    }

    /// Moves a swapchain target to `PRESENT_SRC_KHR`. Dynamic rendering makes no automatic
    /// transitions: do this before ending the list for a present.
    fn transition_to_present(&mut self, target: TargetHandle) {
        let render_targets = Arc::clone(&self.render_targets);
        let targets = render_targets.lock().unwrap();
        let Some(rt) = targets.get(target) else {
            return;
        };
        let i = self.track(target, rt, rt.layout, false);
        let (image, old) = (rt.image, self.tracked[i].current);
        drop(targets);
        if old == vk::ImageLayout::PRESENT_SRC_KHR {
            return;
        }
        let barrier = vk::ImageMemoryBarrier {
            old_layout: old,
            new_layout: vk::ImageLayout::PRESENT_SRC_KHR,
            src_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            dst_access_mask: vk::AccessFlags::empty(),
            image,
            subresource_range: COLOR_SUBRESOURCE,
            src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            ..Default::default()
        };
        self.tracked[i].current = vk::ImageLayout::PRESENT_SRC_KHR;
        unsafe {
            self.inner.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }

    fn transition_color(&self, image: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout) {
        if old == new {
            return;
        }
        // only a storage target rests in GENERAL: a kernel or a copy may have written it
        let written = if old == vk::ImageLayout::GENERAL {
            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE
        } else {
            vk::AccessFlags::empty()
        };
        let barrier = vk::ImageMemoryBarrier {
            old_layout: old,
            new_layout: new,
            src_access_mask: written,
            // a LOAD op reads the target at color output
            dst_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_READ
                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            image,
            subresource_range: COLOR_SUBRESOURCE,
            src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            ..Default::default()
        };
        // a swapchain image is acquired with a semaphore waited at color output, and a target
        // sampled earlier on the queue must not be written before those reads finish
        let readers = if old == vk::ImageLayout::UNDEFINED {
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
        } else {
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER
        };
        unsafe {
            self.inner.device.cmd_pipeline_barrier(
                self.cmd,
                readers,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }

    /// Transitions to the resting layout (`SHADER_READ_ONLY_OPTIMAL` for sampled)
    /// for `sample_after`.
    ///
    /// Shaders and copies read it next, and kernels may write a storage target.
    fn transition_to_shader_read(&self, image: vk::Image, resting: vk::ImageLayout) {
        let mut users = vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ;
        if resting == vk::ImageLayout::GENERAL {
            users |= vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        }
        let barrier = vk::ImageMemoryBarrier {
            old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            new_layout: resting,
            src_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            dst_access_mask: users,
            image,
            subresource_range: COLOR_SUBRESOURCE,
            src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            ..Default::default()
        };
        unsafe {
            self.inner.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }

    /// A depth texture drawn into, to its sampled layout: shaders read it next.
    fn depth_to_shader_read(&self, image: vk::Image, resting: vk::ImageLayout) {
        let barrier = vk::ImageMemoryBarrier {
            old_layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            new_layout: resting,
            src_access_mask: vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ,
            image,
            subresource_range: DEPTH_SUBRESOURCE,
            src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            ..Default::default()
        };
        unsafe {
            self.inner.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }

    fn transition_depth(&self, image: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout) {
        if old == new {
            return;
        }
        // a depth texture sampled before: wait for those reads before drawing over it
        let after_reads = old != vk::ImageLayout::UNDEFINED;
        let src_stage = if after_reads {
            vk::PipelineStageFlags::VERTEX_SHADER
                | vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COMPUTE_SHADER
        } else {
            vk::PipelineStageFlags::TOP_OF_PIPE
        };
        let barrier = vk::ImageMemoryBarrier {
            old_layout: old,
            new_layout: new,
            src_access_mask: vk::AccessFlags::empty(),
            // a LOAD op reads the target in the fragment tests
            dst_access_mask: vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            image,
            subresource_range: DEPTH_SUBRESOURCE,
            src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            ..Default::default()
        };
        unsafe {
            self.inner.device.cmd_pipeline_barrier(
                self.cmd,
                src_stage,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }
    /// Per color attachment new to this list: uploaded to since the layout was last tracked. Read
    /// with one lock at a time.
    fn uploaded_targets(&self, color: &[ColorAttachment]) -> [bool; MAX_COLOR_ATTACHMENTS] {
        let mut backing = [None; MAX_COLOR_ATTACHMENTS];
        {
            let targets = self.render_targets.lock().unwrap();
            for (slot, att) in color.iter().enumerate() {
                if self.tracked.iter().any(|t| t.target == att.target) {
                    continue;
                }
                backing[slot] = targets
                    .get(att.target)
                    .filter(|rt| rt.layout == vk::ImageLayout::UNDEFINED)
                    .and_then(|rt| rt.texture);
            }
        }
        let mut uploaded = [false; MAX_COLOR_ATTACHMENTS];
        if backing.iter().any(Option::is_some) {
            let textures = self.textures.lock().unwrap();
            for (slot, texture) in backing.into_iter().enumerate() {
                uploaded[slot] = texture
                    .and_then(|t| textures.get(t))
                    .is_some_and(|tex| tex.is_ready(0, 0));
            }
        }
        uploaded
    }

    /// `None` for a stale handle.
    fn color_attachment_info(
        &mut self,
        targets: &SlotMap<marker::RenderTarget, VulkanRenderTarget>,
        att: &ColorAttachment,
        uploaded: bool,
    ) -> Option<(vk::RenderingAttachmentInfo<'static>, vk::Extent2D)> {
        let rt = targets.get(att.target)?;
        let expected = if uploaded && rt.layout == vk::ImageLayout::UNDEFINED {
            rt.resting
        } else {
            rt.layout
        };
        // a Load from UNDEFINED wants the content: the submit moves the image in its fix-up
        let deferred = expected == vk::ImageLayout::UNDEFINED
            && matches!(att.load, LoadOp::Load)
            && !self.tracked.iter().any(|t| t.target == att.target);
        let expected = if deferred {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        } else {
            expected
        };
        let i = self.track(att.target, rt, expected, false);
        if !deferred {
            self.transition_color(
                rt.image,
                self.tracked[i].current,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
        }
        self.tracked[i].current = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let (load_op, clear_value) = color_load_op(att.load);
        Some((
            vk::RenderingAttachmentInfo {
                image_view: rt.view,
                image_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                load_op,
                store_op: store_op(att.store),
                clear_value,
                ..Default::default()
            },
            rt.extent,
        ))
    }

    /// `None` for a stale handle.
    fn depth_attachment_info(
        &mut self,
        targets: &SlotMap<marker::RenderTarget, VulkanRenderTarget>,
        att: &DepthAttachment,
    ) -> Option<(vk::RenderingAttachmentInfo<'static>, vk::Extent2D)> {
        let rt = targets.get(att.target)?;
        let deferred = rt.layout == vk::ImageLayout::UNDEFINED
            && matches!(att.load, LoadOp::Load)
            && !self.tracked.iter().any(|t| t.target == att.target);
        let expected = if deferred {
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
        } else {
            rt.layout
        };
        let i = self.track(att.target, rt, expected, true);
        if !deferred {
            self.transition_depth(
                rt.image,
                self.tracked[i].current,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            );
        }
        self.tracked[i].current = vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL;
        let (load_op, clear_value) = depth_load_op(att.load);
        Some((
            vk::RenderingAttachmentInfo {
                image_view: rt.view,
                image_layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                load_op,
                store_op: store_op(att.store),
                clear_value,
                ..Default::default()
            },
            rt.extent,
        ))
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
        // every attachment live and one size, before anything is recorded
        {
            let targets = self.render_targets.lock().unwrap();
            let mut extent = None;
            let handles = desc
                .color
                .iter()
                .map(|a| a.target)
                .chain(desc.depth.map(|d| d.target));
            for handle in handles {
                let Some(rt) = targets.get(handle) else {
                    let error = stale(handle, &targets);
                    drop(targets);
                    self.fail(error);
                    return;
                };
                let size = (rt.extent.width, rt.extent.height);
                if *extent.get_or_insert(size) != size {
                    drop(targets);
                    self.misplaced("render pass attachments differ in size");
                    return;
                }
            }
        }
        let mut color_attachments = [vk::RenderingAttachmentInfo::default(); MAX_COLOR_ATTACHMENTS];
        let mut pending_shader_read = [None; MAX_COLOR_ATTACHMENTS];
        let mut extent = vk::Extent2D::default();
        let count = desc.color.len();
        let uploaded = self.uploaded_targets(desc.color);
        let render_targets = Arc::clone(&self.render_targets);
        let targets = render_targets.lock().unwrap();
        for (i, att) in desc.color.iter().enumerate() {
            match self.color_attachment_info(&targets, att, uploaded[i]) {
                Some((info, e)) => {
                    color_attachments[i] = info;
                    extent = e;
                }
                // destroyed since the check above
                None => {
                    let error = stale(att.target, &targets);
                    drop(targets);
                    self.fail(error);
                    return;
                }
            }
            if att.sample_after {
                pending_shader_read[i] = Some(att.target);
            }
        }
        self.pending_shader_read = pending_shader_read;

        let depth_info = desc
            .depth
            .and_then(|d| self.depth_attachment_info(&targets, &d));
        self.pending_depth_read = desc
            .depth
            .filter(|d| targets.get(d.target).is_some_and(|rt| rt.texture.is_some()))
            .map(|d| d.target);
        if let Some((_, e)) = &depth_info {
            extent = *e;
        }
        let backing: Vec<TextureHandle> = desc
            .color
            .iter()
            .map(|att| att.target)
            .chain(desc.depth.map(|d| d.target))
            .filter_map(|target| targets.get(target)?.texture)
            .collect();
        let depth_stale = depth_info
            .is_none()
            .then(|| desc.depth.map(|d| d.target))
            .flatten();
        let depth_error = depth_stale.map(|t| stale(t, &targets));
        drop(targets);
        if let Some(error) = depth_error {
            self.fail(error);
            return;
        }
        if !backing.is_empty() {
            let textures = self.textures.lock().unwrap();
            for texture in backing {
                if textures.get(texture).is_some() {
                    hold(
                        &self.queues.lifetime,
                        &mut self.refs,
                        ListRef::Texture(texture.index()),
                    );
                }
            }
        }

        let rendering_info = vk::RenderingInfo {
            render_area: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            },
            layer_count: 1,
            color_attachment_count: count as u32,
            p_color_attachments: color_attachments.as_ptr(),
            p_depth_attachment: depth_info.as_ref().map_or(ptr::null(), |(info, _)| info),
            ..Default::default()
        };
        // what the pass uses is not known yet, so it waits for all work before it
        let waits = self.order.wait(&[Use {
            key: Key::Any,
            scope: Scope::Draw,
            write: true,
        }]);
        unsafe {
            waits.record(&self.inner.device, self.inner.sync2.as_ref(), self.cmd);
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
            mem::size_of::<vk::DrawIndirectCommand>() as u32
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
            mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32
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
            mem::size_of::<vk::DrawIndirectCommand>() as u32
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
            mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32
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
        let pending = mem::replace(&mut self.pending_shader_read, [None; MAX_COLOR_ATTACHMENTS]);
        if let Some(i) = self
            .pending_depth_read
            .take()
            .and_then(|t| self.tracked.iter().position(|e| e.target == t))
        {
            let (image, resting) = (self.tracked[i].image, self.tracked[i].resting);
            self.tracked[i].current = resting;
            self.tracked[i].sampled = true;
            self.depth_to_shader_read(image, resting);
        }
        for target in pending.into_iter().flatten() {
            if let Some(i) = self.tracked.iter().position(|e| e.target == target) {
                let (image, resting) = (self.tracked[i].image, self.tracked[i].resting);
                self.tracked[i].current = resting;
                self.tracked[i].sampled = true;
                self.transition_to_shader_read(image, resting);
            }
        }
    }
}
