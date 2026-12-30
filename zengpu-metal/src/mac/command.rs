//! Render command recording straight into an `MTLCommandBuffer`.

use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::{size_of_val, take};
use std::ops::Range;
use std::sync::Arc;

use metal::{
    Buffer, CommandBuffer, CommandBufferRef, ComputeCommandEncoder, MTLClearColor, MTLIndexType,
    MTLLoadAction, MTLPrimitiveType, MTLResourceUsage, MTLScissorRect, MTLStoreAction, MTLViewport,
    RenderCommandEncoder, RenderCommandEncoderRef, RenderPassAttachmentDescriptorRef,
    RenderPassDescriptor, ResourceRef, Texture,
};
use objc::rc::autoreleasepool;
use objc::{msg_send, sel, sel_impl};
use zengpu_hal::{
    Bindings, BufferHandle, BufferUsage, CheckedBindings, DispatchOp, GpuError, IndexFormat,
    IndirectDispatchOp, LoadOp, PipelineHandle, Point, QueryPoolHandle, RenderCommands,
    RenderPassDesc, Scalar, Target, TextureHandle, TextureUsage, UsageError, ViewportScissor,
};

use super::compute::ResolvedDispatch;
use super::convert;
use super::count::{self, Clamp, DRAW_WORDS, INDEXED_WORDS};
use super::device::{Inner, MetalPipeline, MetalTexture, RenderPipeline, lock, stale};
use super::table::{
    DEPTH_TEXTURE_BUFFER_INDEX, GRAPHICS_BUFFER_INDEX, MAX_GRAPHICS_BUFFERS, MAX_VERTEX_BUFFERS,
    PUSH_BUFFER_INDEX, TEXTURE_BUFFER_INDEX, TEXTURE_IDS_BUFFER_INDEX,
};
use super::timestamps;

/// The push block's size limit, as on Vulkan: 64 four-byte words.
const PUSH_BYTES: usize = 256;
/// Bytes per tightly packed `MTLDrawPrimitivesIndirectArguments`.
const DRAW_INDIRECT_STRIDE: u64 = 16;
/// Bytes per tightly packed `MTLDrawIndexedPrimitivesIndirectArguments`.
const DRAW_INDEXED_INDIRECT_STRIDE: u64 = 20;

/// A command that can't be recorded fails the list: what is bound is let go, later binds and draws
/// are skipped, and the submit returns the error.
pub struct MetalCommandList {
    inner: Arc<Inner>,
    cmd: Option<CommandBuffer>,
    encoder: Option<RenderCommandEncoder>,
    pipeline: Option<Arc<RenderPipeline>>,
    /// Bound index buffer, the byte offset its indices start at and their width.
    index: Option<(Buffer, u64, IndexFormat)>,
    /// The current pass's attachment size, which scissors must stay inside.
    extent: (u32, u32),
    /// Work the GPU must do before `cmd`: count driven draws clamping their arguments.
    pre: Option<CommandBuffer>,
    /// Finished parts of the list, before `pre`. See [`Self::split_after_compute`].
    parts: Vec<CommandBuffer>,
    /// Open while dispatches follow each other.
    compute: Option<ComputeCommandEncoder>,
    /// `cmd` holds a dispatch.
    computed: bool,
    /// Debug groups open outside passes. Each command buffer has to close its own.
    groups: Vec<String>,
    /// Timestamps written inside the open pass, taken when it ends.
    pass_samples: Vec<(QueryPoolHandle, u32)>,
    /// The first command that could not be recorded.
    error: Option<GpuError>,
    /// Handles `bind_checked` took, checked again at submit.
    checked_buffers: HashSet<BufferHandle>,
    checked_textures: HashSet<TextureHandle>,
    /// Buffer slots the list references, for the busy check once it is in flight.
    used: Vec<u32>,
    /// Its number in [`Retired`](super::device::Retired), and where its work is done.
    number: u64,
    point: Option<Point>,
}

/// One attachment of a pass.
struct Attached {
    target: Target,
    tex: Texture,
    level: u32,
    layer: u32,
    stencil: bool,
}

impl Attached {
    fn size(&self) -> (u32, u32) {
        let side = |full: u64| (full as u32 >> self.level).max(1);
        (side(self.tex.width()), side(self.tex.height()))
    }

    fn set(&self, to: &RenderPassAttachmentDescriptorRef, load: LoadOp, store: bool) {
        to.set_texture(Some(&self.tex));
        to.set_level(self.level.into());
        to.set_slice(self.layer.into());
        to.set_load_action(load_action(load));
        to.set_store_action(store_action(store));
    }
}

fn unfit(what: String) -> GpuError {
    GpuError::InvalidUsage(UsageError::BindingMismatch(format!(
        "a pass cannot draw into {what}"
    )))
}

/// A usage the handle at this position needs.
fn require(held: bool, resource: &'static str, needed: &'static str) -> Result<(), GpuError> {
    if held {
        Ok(())
    } else {
        Err(GpuError::InvalidUsage(UsageError::MissingUsage {
            resource,
            needed,
        }))
    }
}

// SAFETY: used only through `&mut self`, so one thread encodes at a time.
unsafe impl Send for MetalCommandList {}

impl MetalCommandList {
    pub(crate) fn new(inner: Arc<Inner>) -> Self {
        let cmd = inner.command_buffer();
        // a poisoned lock frees nothing any more
        let number = inner.retired.lock().map_or(0, |mut r| r.open_list());
        Self {
            inner,
            cmd: Some(cmd),
            encoder: None,
            pipeline: None,
            index: None,
            extent: (0, 0),
            pre: None,
            parts: Vec::new(),
            compute: None,
            computed: false,
            groups: Vec::new(),
            pass_samples: Vec::new(),
            error: None,
            checked_buffers: HashSet::new(),
            checked_textures: HashSet::new(),
            used: Vec::new(),
            number,
            point: None,
        }
    }

    /// Checks the handles of one `bind_checked`: live on this device, with the usage their
    /// position needs.
    fn check_bound(&self, bindings: &CheckedBindings) -> Result<(), GpuError> {
        let buffers = lock(&self.inner.buffers)?;
        for &handle in bindings.buffers() {
            let buffer = buffers.get(handle).ok_or_else(|| stale(handle, &buffers))?;
            require(
                buffer.usage.contains(BufferUsage::STORAGE),
                "bound buffer",
                "STORAGE",
            )?;
        }
        drop(buffers);
        let textures = lock(&self.inner.textures)?;
        for &handle in bindings.textures() {
            let texture = textures
                .get(handle)
                .ok_or_else(|| stale(handle, &textures))?;
            let usage = texture.desc.usage;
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
            let usage = texture.desc.usage;
            require(
                usage.contains(TextureUsage::STORAGE),
                "bound image",
                "STORAGE",
            )?;
        }
        Ok(())
    }

    /// Every handle `bind_checked` took is still live.
    fn recheck(&self) -> Result<(), GpuError> {
        let buffers = lock(&self.inner.buffers)?;
        for &handle in &self.checked_buffers {
            if buffers.get(handle).is_none() {
                return Err(stale(handle, &buffers));
            }
        }
        drop(buffers);
        let textures = lock(&self.inner.textures)?;
        for &handle in &self.checked_textures {
            if textures.get(handle).is_none() {
                return Err(stale(handle, &textures));
            }
        }
        Ok(())
    }

    /// Closes the list and submits it after `waits`. Handles from `bind_checked` must still be live.
    ///
    /// The error of a command the list could not record comes back after what was recorded before
    /// it is submitted.
    pub(crate) fn submit(self, waits: &[Point]) -> Result<Point, GpuError> {
        self.submit_frame(waits, |_| {})
    }

    /// [`Self::submit`] of a list that draws a frame. `show` adds the present, unless the list
    /// failed: it skipped draws, so its drawable holds undefined pixels.
    pub(crate) fn submit_frame(
        mut self,
        waits: &[Point],
        show: impl FnOnce(&CommandBufferRef),
    ) -> Result<Point, GpuError> {
        if self.error.is_none()
            && let Err(error) = self.recheck()
        {
            self.error = Some(error);
        }
        if self.encoder.is_some() && self.error.is_none() {
            self.misplaced("render pass still open at submit");
        }
        self.end_encoder();
        self.end_compute();
        let last = match self.cmd.take() {
            Some(cmd) => cmd,
            None => self.inner.command_buffer(),
        };
        if self.error.is_none() {
            show(&last);
        }
        let mut cmds = take(&mut self.parts);
        cmds.extend(self.pre.take());
        cmds.push(last);
        let mut used = take(&mut self.used);
        used.sort_unstable();
        used.dedup();
        let (point, _) = self.inner.submissions.start(cmds, used, waits)?;
        self.point = Some(point);
        self.error.take().map_or(Ok(point), Err)
    }

    fn end_compute(&mut self) {
        if let Some(enc) = self.compute.take() {
            enc.end_encoding();
        }
    }

    /// Goes on in a new command buffer if this one has a dispatch. A count driven draw clamps its
    /// arguments ahead of the buffer it is in, and must see what the dispatch wrote.
    fn split_after_compute(&mut self) {
        if !take(&mut self.computed) {
            return;
        }
        self.parts.extend(self.pre.take());
        let next = self.inner.command_buffer();
        if let Some(cmd) = &self.cmd {
            self.groups.iter().for_each(|_| cmd.pop_debug_group());
        }
        self.groups.iter().for_each(|g| next.push_debug_group(g));
        self.parts.extend(self.cmd.replace(next));
    }

    fn encode_dispatch(
        &mut self,
        bindings: Bindings<'_>,
        args: Option<BufferHandle>,
        resolve: impl FnOnce(&Inner) -> Result<ResolvedDispatch, GpuError>,
    ) {
        if self.error.is_some() {
            return;
        }
        if self.encoder.is_some() {
            self.misplaced("dispatch inside a render pass");
            return;
        }
        let dispatch = match resolve(&self.inner) {
            Ok(dispatch) => dispatch,
            Err(error) => return self.fail(error),
        };
        self.used.extend_from_slice(bindings.buffers);
        self.used.extend(args.map(|args| args.index()));
        let Some(cmd) = self.cmd.as_ref() else { return };
        let enc = self.compute.get_or_insert_with(|| {
            autoreleasepool(|| cmd.new_compute_command_encoder().to_owned())
        });
        dispatch.encode(enc);
        self.computed = true;
    }

    /// Keeps the first error and lets go of what is bound, so nothing draws with stale state.
    fn fail(&mut self, error: GpuError) {
        self.error.get_or_insert(error);
        self.pipeline = None;
        self.index = None;
    }

    /// Fails for a command recorded where it can't be.
    fn misplaced(&mut self, what: &str) {
        self.fail(GpuError::InvalidUsage(UsageError::Recording(what.into())));
    }

    /// Whether a command that belongs in a render pass may record.
    fn can_set(&mut self, outside: &str) -> bool {
        if self.error.is_none() && self.encoder.is_none() {
            self.misplaced(outside);
        }
        self.error.is_none()
    }

    /// The bound pipeline's topology, when a draw may record. A bound pipeline means a pass is
    /// open and nothing failed: the end of a pass and `fail` both unbind it.
    fn can_draw(&mut self) -> Option<MTLPrimitiveType> {
        if let Some(p) = &self.pipeline {
            return Some(p.primitive);
        }
        if self.can_set("draw outside a render pass") {
            self.misplaced("draw without a pipeline set in its pass");
        }
        None
    }

    fn can_draw_indexed(&mut self) -> Option<MTLPrimitiveType> {
        let primitive = self.can_draw()?;
        if self.index.is_none() {
            self.misplaced("indexed draw without an index buffer");
            return None;
        }
        Some(primitive)
    }

    fn end_encoder(&mut self) {
        if let Some(enc) = self.encoder.take() {
            enc.end_encoding();
        }
        for (pool, index) in take(&mut self.pass_samples) {
            self.sample(pool, index);
        }
        self.pipeline = None;
    }

    /// Looks up what a pass draws into.
    fn attach(&self, target: Target, as_depth: bool) -> Result<Attached, GpuError> {
        let (handle, level, layer) = match target {
            Target::Texture {
                texture,
                level,
                layer,
            } => (texture, level, layer),
            Target::Frame(handle) if !as_depth => {
                let frames = lock(&self.inner.frames)?;
                let tex = frames.get(handle).ok_or_else(|| stale(handle, &frames))?;
                return Ok(Attached {
                    target,
                    tex: tex.clone(),
                    level: 0,
                    layer: 0,
                    stencil: false,
                });
            }
            _ => return Err(unfit("a frame as depth".into())),
        };
        let textures = lock(&self.inner.textures)?;
        let MetalTexture { tex, desc, .. } = textures
            .get(handle)
            .ok_or_else(|| stale(handle, &textures))?;
        let drawable = desc.usage.contains(TextureUsage::RENDER_TARGET)
            || (as_depth && desc.usage.contains(TextureUsage::DEPTH_STENCIL));
        require(drawable, "pass target", "RENDER_TARGET")?;
        if desc.format.is_depth_stencil() != as_depth {
            let place = if as_depth { "depth" } else { "color" };
            return Err(unfit(format!("{:?} as {place}", desc.format)));
        }
        let (levels, layers) = (tex.mipmap_level_count() as u32, desc.array_layers.max(1));
        if tex.depth() > 1 || level >= levels || layer >= layers {
            return Err(unfit(format!(
                "level {level} of layer {layer} of a texture with {levels} levels, {layers} layers \
                 and depth {}",
                tex.depth()
            )));
        }
        Ok(Attached {
            target,
            tex: tex.clone(),
            level,
            layer,
            stencil: convert::has_stencil(desc.format),
        })
    }

    /// All attachments of a pass, color first, and their size.
    fn attach_all(
        &self,
        desc: &RenderPassDesc<'_>,
    ) -> Result<(Vec<Attached>, (u32, u32)), GpuError> {
        let recording = |what: &str| GpuError::InvalidUsage(UsageError::Recording(what.into()));
        let mut all: Vec<Attached> = Vec::with_capacity(desc.color.len() + 1);
        let color = desc.color.iter().map(|a| (a.target, false));
        for (target, as_depth) in color.chain(desc.depth.map(|a| (a.target, true))) {
            let next = self.attach(target, as_depth)?;
            if all.iter().any(|other| other.size() != next.size()) {
                return Err(recording("render pass attachments differ in size"));
            }
            if all.iter().any(|other| other.target == target) {
                return Err(recording("a render pass draws into the same target twice"));
            }
            all.push(next);
        }
        let size = all.first().map(Attached::size).unwrap_or_default();
        Ok((all, size))
    }

    /// Storage buffers of a draw, one slot each from `GRAPHICS_BUFFER_INDEX` for both stages.
    /// Fails when a draw has more than Metal takes or names a buffer that is gone.
    fn bind_buffers(&self, enc: &RenderCommandEncoderRef, slots: &[u32]) -> Result<(), GpuError> {
        if slots.is_empty() {
            return Ok(());
        }
        if slots.len() > MAX_GRAPHICS_BUFFERS {
            return Err(GpuError::Unsupported(format!(
                "metal: {} storage buffers, a draw takes {MAX_GRAPHICS_BUFFERS}",
                slots.len()
            )));
        }
        let table = self.inner.buffers.lock().map_err(|_| poisoned())?;
        for (at, &slot) in (GRAPHICS_BUFFER_INDEX..).zip(slots) {
            let Some(buffer) = table.get_by_slot_index(slot) else {
                return Err(GpuError::Dispatch(format!(
                    "metal: stale storage buffer {slot}"
                )));
            };
            enc.set_vertex_buffer(at, Some(&buffer.buf), 0);
            enc.set_fragment_buffer(at, Some(&buffer.buf), 0);
        }
        Ok(())
    }

    /// The tier 1 texture table of a draw, when its pipeline reads one.
    fn bind_textures(&self, enc: &RenderCommandEncoderRef, slots: &[u32]) -> Result<(), GpuError> {
        let Ok(table) = self.inner.table.lock() else {
            return Ok(());
        };
        if !table.tier1 || !self.pipeline.as_ref().is_some_and(|p| p.texture_table) {
            return Ok(());
        }
        let (buffer, ids, resident) = table.snapshot(&self.inner.device, slots)?;
        enc.set_vertex_buffer(TEXTURE_BUFFER_INDEX, Some(&buffer), 0);
        enc.set_fragment_buffer(TEXTURE_BUFFER_INDEX, Some(&buffer), 0);
        let bytes = size_of_val(&ids) as u64;
        let ptr = ids.as_ptr().cast();
        enc.set_vertex_bytes(TEXTURE_IDS_BUFFER_INDEX, bytes, ptr);
        enc.set_fragment_bytes(TEXTURE_IDS_BUFFER_INDEX, bytes, ptr);
        for texture in &resident {
            enc.use_resource_at(
                texture,
                MTLResourceUsage::Read,
                metal::MTLRenderStages::Vertex | metal::MTLRenderStages::Fragment,
            );
        }
        Ok(())
    }

    /// The Metal buffer behind a handle. `None` and the list failed if it is stale, or after an
    /// earlier failure.
    fn buffer(&mut self, what: &str, handle: BufferHandle) -> Option<Buffer> {
        if self.error.is_some() {
            return None;
        }
        let found = self
            .inner
            .buffers
            .lock()
            .ok()
            .and_then(|b| b.get(handle).map(|b| b.buf.clone()));
        if found.is_none() {
            self.fail(GpuError::Dispatch(format!("metal: {what}: stale buffer")));
        } else {
            self.used.push(handle.index());
        }
        found
    }

    /// Arguments of a count driven draw, clamped to the count in a pass before this list. `None`
    /// when there is nothing to draw, or the list failed: a stale buffer or arguments out of range.
    fn clamp(
        &mut self,
        what: &str,
        args: BufferHandle,
        count: BufferHandle,
        clamp: Clamp,
    ) -> Option<Buffer> {
        if clamp.max_draws == 0 {
            return None;
        }
        let (args_slot, count_slot) = (args.index(), count.index());
        let found = {
            let buffers = self.inner.buffers.lock().ok()?;
            match (buffers.get(args), buffers.get(count)) {
                (Some(a), Some(c)) => clamp
                    .check(a.size, c.size)
                    .map(|()| (a.buf.clone(), c.buf.clone()))
                    .map_err(|why| GpuError::Dispatch(format!("metal: {what}: {why}"))),
                _ => Err(GpuError::Dispatch(format!("metal: {what}: stale buffer"))),
            }
        };
        let (args, count) = match found {
            Ok(found) => found,
            Err(error) => {
                self.fail(error);
                return None;
            }
        };
        self.used.extend([args_slot, count_slot]);
        let Some(pipeline) = count::pipeline(&self.inner.count_clamp, &self.inner.device) else {
            self.fail(GpuError::Backend(format!(
                "metal: {what}: the count kernel did not build"
            )));
            return None;
        };
        let inner = Arc::clone(&self.inner);
        let pre = self.pre.get_or_insert_with(|| inner.command_buffer());
        Some(clamp.encode(&inner.device, &pipeline, pre, &args, &count))
    }

    /// Takes timestamp `index` of `pool` here, between encoders, and marks this list its writer.
    fn sample(&mut self, pool: QueryPoolHandle, index: u32) {
        self.end_compute();
        let Some(cmd) = self.cmd.as_ref() else {
            return;
        };
        let Ok(mut pools) = self.inner.query_pools.lock() else {
            return;
        };
        let Some(p) = pools.get_mut(pool) else {
            drop(pools);
            self.fail(GpuError::Dispatch(
                "metal: write_timestamp: stale query pool".into(),
            ));
            return;
        };
        let Some(writer) = p.writers.get_mut(index as usize) else {
            drop(pools);
            self.fail(GpuError::Dispatch(format!(
                "metal: write_timestamp: {index} past the pool"
            )));
            return;
        };
        *writer = Some(cmd.clone());
        timestamps::sample(&self.inner.device, cmd, &p.samples, index);
    }

    fn full_scissor(&self) -> MTLScissorRect {
        MTLScissorRect {
            x: 0,
            y: 0,
            width: u64::from(self.extent.0),
            height: u64::from(self.extent.1),
        }
    }
}

impl Drop for MetalCommandList {
    fn drop(&mut self) {
        self.end_encoder();
        self.end_compute();
        if let Ok(mut retired) = self.inner.retired.lock() {
            retired.close_list(self.number, self.point);
        }
    }
}

fn load_action(load: LoadOp) -> MTLLoadAction {
    match load {
        LoadOp::Clear(_) => MTLLoadAction::Clear,
        LoadOp::Load => MTLLoadAction::Load,
        LoadOp::DontCare => MTLLoadAction::DontCare,
    }
}

fn store_action(store: bool) -> MTLStoreAction {
    if store {
        MTLStoreAction::Store
    } else {
        MTLStoreAction::DontCare
    }
}

impl RenderCommands for MetalCommandList {
    fn push_debug_group(&mut self, label: &str) {
        self.end_compute();
        match (&self.encoder, &self.cmd) {
            (Some(enc), _) => enc.push_debug_group(label),
            (None, Some(cmd)) => {
                cmd.push_debug_group(label);
                self.groups.push(label.into());
            }
            (None, None) => {}
        }
    }

    fn pop_debug_group(&mut self) {
        self.end_compute();
        match (&self.encoder, &self.cmd) {
            (Some(enc), _) => enc.pop_debug_group(),
            (None, Some(cmd)) => {
                if self.groups.pop().is_some() {
                    cmd.pop_debug_group();
                }
            }
            (None, None) => {}
        }
    }

    fn insert_debug_label(&mut self, label: &str) {
        if let Some(enc) = &self.encoder {
            enc.insert_debug_signpost(label);
        }
    }

    /// Apple GPUs sample only where encoders start or end: inside a pass the timestamp is taken
    /// when the pass ends.
    fn write_timestamp(&mut self, pool: QueryPoolHandle, index: u32) {
        if self.encoder.is_some() {
            self.pass_samples.push((pool, index));
        } else {
            self.sample(pool, index);
        }
    }

    fn reset_queries(&mut self, pool: QueryPoolHandle, first: u32, count: u32) {
        if self.encoder.is_some() {
            self.misplaced("reset_queries inside a render pass");
            return;
        }
        let Ok(mut pools) = self.inner.query_pools.lock() else {
            return;
        };
        let Some(p) = pools.get_mut(pool) else {
            let error = stale(pool, &pools);
            drop(pools);
            self.fail(error);
            return;
        };
        let size = p.writers.len();
        let start = first as usize;
        let Some(writers) = p.writers.get_mut(start..start + count as usize) else {
            drop(pools);
            self.misplaced(&format!(
                "reset of {count} queries from {first} in a pool of {size}"
            ));
            return;
        };
        writers.fill_with(|| None);
    }

    fn begin_render_pass(&mut self, desc: &RenderPassDesc<'_>) {
        if self.error.is_some() {
            return;
        }
        if self.encoder.is_some() {
            self.misplaced("begin_render_pass inside a render pass");
            return;
        }
        self.end_compute();
        self.split_after_compute();
        let (attached, extent) = match self.attach_all(desc) {
            Ok(found) => found,
            Err(error) => return self.fail(error),
        };
        let rpd = RenderPassDescriptor::new();
        for (i, (att, to)) in desc.color.iter().zip(&attached).enumerate() {
            let Some(ca) = rpd.color_attachments().object_at(i as u64) else {
                self.misplaced("too many color attachments");
                return;
            };
            to.set(ca, att.load, att.store);
            if let LoadOp::Clear([r, g, b, a]) = att.load {
                ca.set_clear_color(MTLClearColor::new(
                    f64::from(r),
                    f64::from(g),
                    f64::from(b),
                    f64::from(a),
                ));
            }
        }
        if let Some((depth, to)) = desc.depth.zip(attached.last()) {
            if let Some(da) = rpd.depth_attachment() {
                to.set(da, depth.load, depth.store);
                if let LoadOp::Clear([d, ..]) = depth.load {
                    da.set_clear_depth(f64::from(d));
                }
            }
            if to.stencil
                && let Some(sa) = rpd.stencil_attachment()
            {
                to.set(sa, depth.load, depth.store);
                sa.set_clear_stencil(0);
            }
        }
        let Some(cmd) = self.cmd.as_ref() else { return };
        self.extent = extent;

        let resident = self
            .inner
            .table
            .lock()
            .map(|t| t.resident())
            .unwrap_or_default();
        let table = self
            .inner
            .table
            .lock()
            .ok()
            .and_then(|t| (!t.tier1).then(|| t.buffer().clone()));
        let (depth_table, depth_resident) = self
            .inner
            .depth_table
            .lock()
            .ok()
            .and_then(|t| t.as_ref().map(|t| (t.buffer().clone(), t.resident())))
            .unzip();
        let mut resident = resident;
        resident.extend(depth_resident.into_iter().flatten());
        let enc = autoreleasepool(|| cmd.new_render_command_encoder(rpd).to_owned());
        if let Some(table) = &table {
            enc.set_vertex_buffer(TEXTURE_BUFFER_INDEX, Some(table), 0);
            enc.set_fragment_buffer(TEXTURE_BUFFER_INDEX, Some(table), 0);
        }
        if let Some(depth) = &depth_table {
            enc.set_vertex_buffer(DEPTH_TEXTURE_BUFFER_INDEX, Some(depth), 0);
            enc.set_fragment_buffer(DEPTH_TEXTURE_BUFFER_INDEX, Some(depth), 0);
        }
        if !resident.is_empty() {
            let refs: Vec<&ResourceRef> = resident
                .iter()
                .map(|t| t.as_ref() as &ResourceRef)
                .collect();
            enc.use_resources(
                &refs,
                MTLResourceUsage::Read,
                metal::MTLRenderStages::Vertex | metal::MTLRenderStages::Fragment,
            );
        }
        self.encoder = Some(enc);
    }

    fn set_pipeline(&mut self, pipeline: PipelineHandle) {
        if !self.can_set("set_pipeline outside a render pass") {
            return;
        }
        let found = self
            .inner
            .pipelines
            .lock()
            .ok()
            .and_then(|p| match p.get(pipeline) {
                Some(MetalPipeline::Render(r)) => Some(Arc::clone(r)),
                _ => None,
            });
        let Some(p) = found else {
            self.fail(GpuError::Dispatch(
                "metal: set_pipeline: stale or not a graphics pipeline".into(),
            ));
            return;
        };
        let Some(enc) = &self.encoder else {
            return;
        };
        enc.set_render_pipeline_state(&p.state);
        if let Some(depth) = &p.depth {
            enc.set_depth_stencil_state(depth);
        }
        enc.set_cull_mode(p.cull);
        enc.set_front_facing_winding(p.winding);
        enc.set_triangle_fill_mode(p.fill);
        self.pipeline = Some(p);
    }

    fn set_viewport_scissor(&mut self, vs: ViewportScissor) {
        if !self.can_set("set_viewport_scissor outside a render pass") {
            return;
        }
        let full = self.full_scissor();
        let Some(enc) = &self.encoder else {
            return;
        };
        let v = vs.viewport;
        enc.set_viewport(MTLViewport {
            originX: f64::from(v.x),
            originY: f64::from(v.y),
            width: f64::from(v.width),
            height: f64::from(v.height),
            znear: f64::from(v.min_depth),
            zfar: f64::from(v.max_depth),
        });
        let rect = match vs.scissor {
            None => full,
            Some(r) => {
                let x0 = (r.x.max(0.0) as u64).min(full.width);
                let y0 = (r.y.max(0.0) as u64).min(full.height);
                let x1 = ((r.x + r.width).max(0.0).ceil() as u64).clamp(x0, full.width);
                let y1 = ((r.y + r.height).max(0.0).ceil() as u64).clamp(y0, full.height);
                MTLScissorRect {
                    x: x0,
                    y: y0,
                    width: x1 - x0,
                    height: y1 - y0,
                }
            }
        };
        enc.set_scissor_rect(rect);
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
        if self.pipeline.is_none() {
            self.misplaced("bind without a pipeline set in its pass");
            return;
        }
        if (bindings.scalars.len() + bindings.buffers.len()) * 4 > PUSH_BYTES {
            self.misplaced("bind past the 256 bytes of push constants");
            return;
        }
        let Some(enc) = &self.encoder else {
            return;
        };
        if let Err(error) = self.bind_textures(enc, bindings.textures) {
            self.fail(error);
            return;
        }
        if let Err(error) = self.bind_buffers(enc, bindings.buffers) {
            self.fail(error);
            return;
        }
        let mut pc = [0u8; PUSH_BYTES];
        let mut len = 0usize;
        let words = bindings
            .scalars
            .iter()
            .map(|s| match s {
                Scalar::U32(v) => v.to_le_bytes(),
                Scalar::I32(v) => v.to_le_bytes(),
                Scalar::F32(v) => v.to_le_bytes(),
            })
            .chain(bindings.textures.iter().map(|i| i.to_le_bytes()));
        for w in words {
            if let Some(dst) = pc.get_mut(len..len + 4) {
                dst.copy_from_slice(&w);
                len += 4;
            }
        }
        if len > 0 {
            let len = len.next_multiple_of(16).min(PUSH_BYTES);
            let ptr = pc.as_ptr() as *const c_void;
            enc.set_vertex_bytes(PUSH_BUFFER_INDEX, len as u64, ptr);
            enc.set_fragment_bytes(PUSH_BUFFER_INDEX, len as u64, ptr);
        }
        self.used.extend_from_slice(bindings.buffers);
    }

    fn set_vertex_buffer(&mut self, slot: u32, buffer: BufferHandle, offset: u64) {
        if !self.can_set("set_vertex_buffer outside a render pass") {
            return;
        }
        if slot >= MAX_VERTEX_BUFFERS {
            self.misplaced(&format!(
                "vertex buffer slot {slot}, there are {MAX_VERTEX_BUFFERS}"
            ));
            return;
        }
        let Some(buf) = self.buffer("set_vertex_buffer", buffer) else {
            return;
        };
        let Some(enc) = &self.encoder else {
            return;
        };
        enc.set_vertex_buffer(u64::from(slot), Some(&buf), offset);
    }

    fn set_index_buffer(&mut self, buffer: BufferHandle, offset: u64, format: IndexFormat) {
        self.index = self
            .buffer("set_index_buffer", buffer)
            .map(|buf| (buf, offset, format));
    }

    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        let Some(primitive) = self.can_draw() else {
            return;
        };
        let Some(enc) = &self.encoder else {
            return;
        };
        if vertices.is_empty() || instances.is_empty() {
            return;
        }
        enc.draw_primitives_instanced_base_instance(
            primitive,
            u64::from(vertices.start),
            u64::from(vertices.end - vertices.start),
            u64::from(instances.end - instances.start),
            u64::from(instances.start),
        );
    }

    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        let Some(primitive) = self.can_draw_indexed() else {
            return;
        };
        let (Some(enc), Some((index, start, format))) = (&self.encoder, &self.index) else {
            return;
        };
        let (start, format) = (*start, *format);
        if indices.is_empty() || instances.is_empty() {
            return;
        }
        let index_count = u64::from(indices.end - indices.start);
        let offset = start + u64::from(indices.start) * format.bytes();
        let instance_count = u64::from(instances.end - instances.start);
        let base_instance = u64::from(instances.start);
        let base_vertex = i64::from(base_vertex);
        let index_type = index_type(format);
        let enc_ref: &metal::RenderCommandEncoderRef = enc;
        unsafe {
            let _: () = msg_send![enc_ref,
                drawIndexedPrimitives: primitive
                indexCount: index_count
                indexType: index_type
                indexBuffer: index.as_ref() as &metal::BufferRef
                indexBufferOffset: offset
                instanceCount: instance_count
                baseVertex: base_vertex
                baseInstance: base_instance
            ];
        }
    }

    fn draw_indirect(&mut self, buffer: BufferHandle, offset: u64, draw_count: u32, stride: u32) {
        let Some(primitive) = self.can_draw() else {
            return;
        };
        let Some(buf) = self.buffer("draw_indirect", buffer) else {
            return;
        };
        let Some(enc) = &self.encoder else {
            return;
        };
        let stride = if stride == 0 {
            DRAW_INDIRECT_STRIDE
        } else {
            u64::from(stride)
        };
        for i in 0..u64::from(draw_count) {
            enc.draw_primitives_indirect(primitive, &buf, offset + i * stride);
        }
    }

    fn draw_indexed_indirect(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) {
        let Some(primitive) = self.can_draw_indexed() else {
            return;
        };
        let Some(buf) = self.buffer("draw_indexed_indirect", buffer) else {
            return;
        };
        let (Some(enc), Some((index, start, format))) = (&self.encoder, &self.index) else {
            return;
        };
        let stride = if stride == 0 {
            DRAW_INDEXED_INDIRECT_STRIDE
        } else {
            u64::from(stride)
        };
        for i in 0..u64::from(draw_count) {
            enc.draw_indexed_primitives_indirect(
                primitive,
                index_type(*format),
                index,
                *start,
                &buf,
                offset + i * stride,
            );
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
        let stride = if stride == 0 {
            DRAW_INDIRECT_STRIDE
        } else {
            u64::from(stride)
        };
        let clamp = Clamp {
            offset,
            stride,
            words: DRAW_WORDS,
            count_offset,
            max_draws,
        };
        let Some(primitive) = self.can_draw() else {
            return;
        };
        let Some(scratch) = self.clamp("draw_indirect_count", buffer, count_buffer, clamp) else {
            return;
        };
        let Some(enc) = &self.encoder else {
            return;
        };
        for i in 0..u64::from(max_draws) {
            enc.draw_primitives_indirect(primitive, &scratch, i * DRAW_INDIRECT_STRIDE);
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
        let stride = if stride == 0 {
            DRAW_INDEXED_INDIRECT_STRIDE
        } else {
            u64::from(stride)
        };
        let clamp = Clamp {
            offset,
            stride,
            words: INDEXED_WORDS,
            count_offset,
            max_draws,
        };
        let Some(primitive) = self.can_draw_indexed() else {
            return;
        };
        let Some(scratch) = self.clamp("draw_indexed_indirect_count", buffer, count_buffer, clamp)
        else {
            return;
        };
        let (Some(enc), Some((index, start, format))) = (&self.encoder, &self.index) else {
            return;
        };
        for i in 0..u64::from(max_draws) {
            enc.draw_indexed_primitives_indirect(
                primitive,
                index_type(*format),
                index,
                *start,
                &scratch,
                i * DRAW_INDEXED_INDIRECT_STRIDE,
            );
        }
    }

    fn end_render_pass(&mut self) {
        if self.encoder.is_none() && self.error.is_none() {
            self.misplaced("end_render_pass outside a render pass");
        }
        self.end_encoder();
    }

    fn dispatch(&mut self, pipeline: PipelineHandle, bindings: Bindings<'_>, grid: [u32; 3]) {
        self.encode_dispatch(bindings, None, |inner| {
            inner.resolve_dispatch(&DispatchOp {
                pipeline,
                bindings,
                grid,
            })
        });
    }

    fn dispatch_indirect(
        &mut self,
        pipeline: PipelineHandle,
        bindings: Bindings<'_>,
        args: BufferHandle,
        offset: u64,
    ) {
        self.encode_dispatch(bindings, Some(args), |inner| {
            inner.resolve_indirect(&IndirectDispatchOp {
                pipeline,
                bindings,
                args,
                offset,
            })
        });
    }
}

fn index_type(format: IndexFormat) -> MTLIndexType {
    match format {
        IndexFormat::U16 => MTLIndexType::UInt16,
        IndexFormat::U32 => MTLIndexType::UInt32,
    }
}

fn poisoned() -> GpuError {
    GpuError::Backend("metal: buffer table lock poisoned".into())
}
