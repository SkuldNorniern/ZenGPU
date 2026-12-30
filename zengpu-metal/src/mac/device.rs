//! `GpuDevice` for Metal: resources, transfers, compute.

use std::any::Any;
use std::collections::{BTreeSet, HashMap};
use std::mem::{discriminant, take};
use std::ptr::copy_nonoverlapping;
use std::str::from_utf8;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use metal::{
    BlitCommandEncoderRef, Buffer, CommandBuffer, CommandQueue, ComputePipelineState,
    CounterSampleBuffer, DepthStencilState, Device, Library, MTLBlitOption, MTLGPUFamily,
    MTLOrigin, MTLPrimitiveType, MTLResourceOptions, MTLSize, MTLStorageMode, MTLTextureType,
    MTLTextureUsage, NSRange, RenderPipelineState, SamplerDescriptor, SamplerState, Texture,
    TextureDescriptor,
};
use objc::rc::autoreleasepool;
use objc::runtime::{BOOL, NO};
use objc::{msg_send, sel, sel_impl};
use zengpu_hal::{
    BackendPreference, BufferCopyOp, BufferDesc, BufferHandle, BufferUsage, ComputeCaps,
    ComputePipelineDesc, DType, DeviceLimits, Features, Format, FormatCaps, GpuDevice, GpuError,
    HalCapabilities, Handle, MathMode, MemoryBudget, MmaShape, Op, PipelineHandle, Point,
    QueryPoolHandle, Queue, ReadbackStats, Reduction, Result, SamplerDesc, SamplerHandle, Scalar,
    ShaderDesc, ShaderHandle, ShaderSource, SharedTexture, SharedTimeline, SharedTimelineHandle,
    SlotMap, TexDim, TextureDesc, TextureHandle, TextureRead, TextureReadback, TextureRegion,
    TextureUsage, TextureWrite, TransferCaps, UsageError, VideoCodec, VideoDecodeCaps,
    VideoDecoderHandle, VideoInfo, VideoPlanes, marker,
};

use super::compute::ResolvedDispatch;
use super::convert;
use super::readback::ReadPool;
use super::shared::{self, Crossing, SharedLine};
use super::submission::Submissions;
use super::table::{TABLE_CAPACITY, TextureTable};
use super::timestamps::{self, MetalQueryPool};
use super::video::VideoUnit;
use crate::transfer;

pub(crate) struct MetalBuffer {
    pub(crate) buf: Buffer,
    pub(crate) size: u64,
    pub(crate) usage: BufferUsage,
}

pub(crate) struct MetalTexture {
    pub(crate) tex: Texture,
    pub(crate) desc: TextureDesc,
    pub(crate) level_slots: Vec<LevelSlot>,
    /// Another device can use it too.
    pub(super) crossing: Option<Crossing>,
}

/// The slot of a view from `storage_layer_level`.
#[derive(Clone, Copy)]
pub(crate) struct LevelSlot {
    layer: u32,
    level: u32,
    slot: u32,
}

impl MetalTexture {
    /// One level of one layer, which a kernel takes as a plain 2D texture.
    pub(super) fn level_view(&self, layer: u32, level: u32) -> Texture {
        self.tex.new_texture_view_from_slice(
            convert::pixel_format(self.desc.format),
            MTLTextureType::D2,
            NSRange::new(u64::from(level), 1),
            NSRange::new(u64::from(layer), 1),
        )
    }
}

/// Image slots for single-level views, past the texture-index range.
pub(super) const LEVEL_VIEW_BASE: u32 = 1 << 30;
const LEVEL_VIEW_CAPACITY: u32 = 1024;

#[derive(Default)]
pub(crate) struct LevelViews {
    next: u32,
    free: Vec<u32>,
    views: HashMap<u32, Texture>,
}

impl LevelViews {
    fn alloc(&mut self, view: Texture) -> Option<u32> {
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None if self.next < LEVEL_VIEW_CAPACITY => {
                self.next += 1;
                LEVEL_VIEW_BASE + self.next - 1
            }
            None => return None,
        };
        self.views.insert(slot, view);
        Some(slot)
    }

    fn release(&mut self, slot: u32) {
        if self.views.remove(&slot).is_some() {
            self.free.push(slot);
        }
    }

    pub(super) fn get(&self, slot: u32) -> Option<Texture> {
        self.views.get(&slot).cloned()
    }
}

pub(crate) struct MetalShader {
    pub(crate) library: Library,
    pub(crate) texture_table: bool,
}

pub(crate) struct RenderPipeline {
    pub(crate) texture_table: bool,
    pub(crate) state: RenderPipelineState,
    pub(crate) depth: Option<DepthStencilState>,
    pub(crate) primitive: MTLPrimitiveType,
    pub(crate) cull: metal::MTLCullMode,
    pub(crate) winding: metal::MTLWinding,
    pub(crate) fill: metal::MTLTriangleFillMode,
}

pub(crate) enum MetalPipeline {
    Compute {
        state: ComputePipelineState,
        /// Threadgroup size (`@workgroup_size`), used as threads-per-threadgroup.
        block: [u32; 3],
    },
    Render(Arc<RenderPipeline>),
}

/// Shared by the device, its command lists and its surfaces.
pub(crate) struct Inner {
    pub(crate) device: Device,
    pub(crate) queue: CommandQueue,
    pub(crate) buffers: Mutex<SlotMap<marker::Buffer, MetalBuffer>>,
    pub(crate) shaders: Mutex<SlotMap<marker::Shader, MetalShader>>,
    pub(crate) pipelines: Mutex<SlotMap<marker::Pipeline, MetalPipeline>>,
    pub(crate) textures: Mutex<SlotMap<marker::Texture, MetalTexture>>,
    pub(crate) samplers: Mutex<SlotMap<marker::Sampler, SamplerState>>,
    /// What `set_sampler` takes by itself: nearest, linear.
    pub(crate) default_samplers: [OnceLock<SamplerHandle>; 2],
    /// Drawable textures of the frames in use.
    pub(crate) frames: Mutex<SlotMap<marker::RenderTarget, Texture>>,
    pub(crate) table: Mutex<TextureTable>,
    /// Depth textures for `sample_compare`, at their slot numbers. `None` on tier 1.
    pub(crate) depth_table: Mutex<Option<TextureTable>>,
    pub(crate) level_views: Mutex<LevelViews>,
    /// All work given to `queue`.
    pub(crate) submissions: Submissions,
    /// Destroyed textures whose slots may still be read by work in flight.
    pub(crate) retired: Mutex<Retired>,
    /// The kernel count driven draws clamp their arguments with, built on first use.
    pub(crate) count_clamp: OnceLock<Option<ComputePipelineState>>,
    pub(crate) query_pools: Mutex<SlotMap<marker::QueryPool, MetalQueryPool>>,
    /// Nanoseconds a GPU timestamp tick lasts, measured on first use.
    pub(crate) tick_ns: OnceLock<f32>,
    /// Staging of `read_textures`.
    pub(crate) read_pool: Arc<ReadPool>,
    /// `None` unless the device was asked for one, and has it.
    pub(crate) video: Option<VideoUnit>,
    /// The device was asked for [`Features::SHARED_IMAGES`], and has them.
    pub(super) sharing: bool,
    pub(super) shared_lines: Mutex<SlotMap<marker::SharedTimeline, SharedLine>>,
}

/// A destroyed texture. Its slot index stays taken, and the texture alive, while a command list
/// that was open at the destroy may sample the slot, and until the point `after` is reached.
struct RetiredTexture {
    index: u32,
    _tex: Texture,
    /// The newest list opened before the destroy.
    lists: u64,
    after: u64,
}

/// Destroyed textures and the command lists being recorded, numbered as they open.
#[derive(Default)]
pub(crate) struct Retired {
    textures: Vec<RetiredTexture>,
    open: BTreeSet<u64>,
    opened: u64,
}

impl Retired {
    pub(super) fn open_list(&mut self) -> u64 {
        self.opened += 1;
        self.open.insert(self.opened);
        self.opened
    }

    /// `point`: where its work is done, if it was submitted.
    pub(super) fn close_list(&mut self, list: u64, point: Option<Point>) {
        self.open.remove(&list);
        let Some(point) = point else { return };
        for texture in self.textures.iter_mut().filter(|t| list <= t.lists) {
            texture.after = texture.after.max(point.value());
        }
    }

    /// Takes out the textures nothing can sample any more, and returns their slots.
    fn free(&mut self, done: u64) -> Vec<u32> {
        let oldest = self.open.first().copied().unwrap_or(u64::MAX);
        let free = |t: &mut RetiredTexture| t.lists < oldest && t.after <= done;
        self.textures
            .extract_if(.., free)
            .map(|t| t.index)
            .collect()
    }
}

// SAFETY: Metal objects are thread-safe. Rust-side tables sit behind a Mutex.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

/// Locks the table. A poisoned lock is treated as a lost device.
pub(crate) fn lock<T>(m: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    m.lock().map_err(|_| GpuError::DeviceLost)
}

/// The error for a handle `map` no longer holds: freed, or from another device.
pub(crate) fn stale<K, V>(handle: Handle<K>, map: &SlotMap<K, V>) -> GpuError {
    GpuError::InvalidUsage(UsageError::StaleHandle {
        index: handle.index(),
        expected_gen: handle.generation(),
        actual_gen: map.generation_at(handle.index()).unwrap_or(u32::MAX),
    })
}

impl Inner {
    /// A new command buffer, retained past the autorelease pool it came from.
    pub(crate) fn command_buffer(&self) -> CommandBuffer {
        autoreleasepool(|| self.queue.new_command_buffer().to_owned())
    }

    /// Destroys a texture handle. The slot index is not handed out again, and the texture lives,
    /// until work that may sample the slot is done.
    pub(crate) fn retire_texture(&self, handle: TextureHandle) -> Option<MetalTexture> {
        let removed = self.textures.lock().ok()?.retire(handle)?;
        if let Ok(mut table) = self.table.lock() {
            table.unbind(handle.index(), &removed.tex);
        }
        if let Ok(mut depth) = self.depth_table.lock()
            && let Some(depth) = depth.as_mut()
        {
            depth.unbind(handle.index(), &removed.tex);
        }
        if let Ok(mut retired) = self.retired.lock() {
            let lists = retired.opened;
            // under the lock: a list submitted before is counted in, and one after is still open
            let after = self.submissions.next() - 1;
            retired.textures.push(RetiredTexture {
                index: handle.index(),
                _tex: removed.tex.clone(),
                lists,
                after,
            });
        }
        self.reap_textures();
        Some(removed)
    }

    /// Frees the slots of retired textures that no work in flight can read.
    pub(crate) fn reap_textures(&self) {
        let done = self.submissions.done();
        let Ok(freed) = self.retired.lock().map(|mut retired| retired.free(done)) else {
            return;
        };
        for index in freed {
            if let Ok(mut table) = self.table.lock() {
                table.scrub(index);
            }
            if let Ok(mut depth) = self.depth_table.lock()
                && let Some(depth) = depth.as_mut()
            {
                depth.scrub(index);
            }
            if let Ok(mut textures) = self.textures.lock() {
                textures.release_retired(index);
            }
        }
    }

    fn texture_storage(&self, desc: &TextureDesc) -> MTLStorageMode {
        if desc.format.is_depth_stencil() || desc.samples > 1 {
            MTLStorageMode::Private
        } else if shared_textures(&self.device) {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        }
    }
}

/// Whether the CPU and GPU share memory. Always on iOS, which has no `Managed` mode: the simulator
/// reports no unified memory even so.
pub(super) fn shared_memory(device: &metal::DeviceRef) -> bool {
    cfg!(target_os = "ios") || device.has_unified_memory()
}

/// Whether textures can be `Shared`: Apple GPUs only. An Intel GPU shares memory too, but Metal's
/// validation refuses `Shared` textures there.
fn shared_textures(device: &metal::DeviceRef) -> bool {
    cfg!(target_os = "ios") || device.supports_family(MTLGPUFamily::Apple1)
}

/// Whether Metal is OpenCore Legacy Patcher's copy of an older Metal, for GPUs macOS dropped.
/// It reports argument buffers and then aborts making their encoder.
#[cfg(target_os = "macos")]
fn legacy_metal() -> bool {
    use std::ffi::{CStr, c_char};
    unsafe extern "C" {
        fn _dyld_image_count() -> u32;
        fn _dyld_get_image_name(index: u32) -> *const c_char;
    }
    // SAFETY: dyld's image list. A name is null only for an image unloaded meanwhile.
    (0..unsafe { _dyld_image_count() }).any(|i| {
        let name = unsafe { _dyld_get_image_name(i) };
        !name.is_null()
            && unsafe { CStr::from_ptr(name) }
                .to_bytes()
                .ends_with(b"/MetalOld.dylib")
    })
}

#[cfg(target_os = "ios")]
fn legacy_metal() -> bool {
    false
}

pub struct MetalDevice {
    pub(crate) inner: Arc<Inner>,
}

/// Compile options for a shader's math mode. Precise turns fast math off, so inf, NaN and the
/// sign of zero hold and division rounds correctly.
fn compile_options(math: MathMode) -> metal::CompileOptions {
    let options = metal::CompileOptions::new();
    options.set_fast_math_enabled(math == MathMode::Fast);
    options
}

impl MetalDevice {
    #[cfg(test)]
    #[cfg(target_os = "macos")]
    pub(crate) fn force_tier1(&self) {
        *self.inner.table.lock().expect("table") =
            TextureTable::with_tier(&self.inner.device, true).expect("tier 1 table");
    }

    /// `asked` turns on what costs something: the video unit and shared images.
    pub(crate) fn new(device: Device, asked: Features) -> Result<Self> {
        if legacy_metal() {
            return Err(GpuError::Unsupported(
                "metal: the legacy Metal of a patched macOS aborts on argument buffers".into(),
            ));
        }
        let queue = device.new_command_queue();
        let table = TextureTable::new(&device)?;
        let depth_table = TextureTable::depth(&device)?;
        let video = asked
            .contains(Features::VIDEO_DECODE)
            .then(|| VideoUnit::open(&device))
            .flatten();
        let sharing = asked.contains(Features::SHARED_IMAGES) && shared::supported(&device);
        Ok(Self {
            inner: Arc::new(Inner {
                device,
                queue,
                buffers: Mutex::new(SlotMap::default()),
                shaders: Mutex::new(SlotMap::default()),
                pipelines: Mutex::new(SlotMap::default()),
                textures: Mutex::new(SlotMap::default()),
                samplers: Mutex::new(SlotMap::default()),
                default_samplers: [const { OnceLock::new() }; 2],
                frames: Mutex::new(SlotMap::default()),
                table: Mutex::new(table),
                depth_table: Mutex::new(depth_table),
                level_views: Mutex::new(LevelViews::default()),
                submissions: Submissions::new(),
                retired: Mutex::default(),
                count_clamp: OnceLock::new(),
                query_pools: Mutex::new(SlotMap::default()),
                tick_ns: OnceLock::new(),
                read_pool: Arc::default(),
                video,
                sharing,
                shared_lines: Mutex::default(),
            }),
        })
    }

    pub fn raw_device(&self) -> &metal::DeviceRef {
        &self.inner.device
    }

    pub fn raw_queue(&self) -> &metal::CommandQueueRef {
        &self.inner.queue
    }

    pub fn wait_idle(&self) -> Result<()> {
        self.inner.submissions.wait_idle()
    }

    /// Submits `list` and waits for it.
    #[cfg(test)]
    pub(crate) fn run_list(&self, list: super::command::MetalCommandList) -> Result<()> {
        let point = list.submit(&[])?;
        self.inner.submissions.wait(point, Duration::MAX)
    }

    /// Puts `texture` at its own slot in the bindless table. Returns `None` for a stale handle or a
    /// slot past capacity. A depth texture reads through `sample_compare`, which tier 1 refuses.
    pub fn bind_texture(&self, texture: TextureHandle, sampler: SamplerHandle) -> Option<u32> {
        if texture.index() >= TABLE_CAPACITY {
            return None;
        }
        let (tex, depth) = {
            let textures = self.inner.textures.lock().ok()?;
            let t = textures.get(texture)?;
            (t.tex.clone(), t.desc.format.is_depth_stencil())
        };
        let smp = self.inner.samplers.lock().ok()?.get(sampler)?.clone();
        if depth {
            // sample_compare reads depth2d from its own table, same slot
            let mut table = self.inner.depth_table.lock().ok()?;
            return table
                .as_mut()?
                .bind(texture.index(), &tex, &smp)
                .then_some(texture.index());
        }
        let mut table = self.inner.table.lock().ok()?;
        table
            .bind(texture.index(), &tex, &smp)
            .then_some(texture.index())
    }

    fn default_sampler(&self, format: Format) -> Result<SamplerHandle> {
        let linear = self.format_caps(format).filterable;
        let kept = &self.inner.default_samplers[usize::from(linear)];
        if let Some(&sampler) = kept.get() {
            return Ok(sampler);
        }
        let made = self.create_sampler(if linear {
            SamplerDesc::default()
        } else {
            SamplerDesc::nearest()
        })?;
        let sampler = *kept.get_or_init(|| made);
        if sampler != made {
            // another thread was first
            self.destroy_sampler(made);
        }
        Ok(sampler)
    }

    pub fn bindless_texture_capacity(&self) -> u32 {
        TABLE_CAPACITY
    }

    pub fn bindless_texture_used(&self) -> u32 {
        self.inner.table.lock().map(|t| t.used()).unwrap_or(0)
    }

    pub(super) fn texture(&self, handle: TextureHandle) -> Result<(Texture, TextureDesc)> {
        lock(&self.inner.textures)?
            .get(handle)
            .map(|t| (t.tex.clone(), t.desc))
            .ok_or_else(|| GpuError::Backend("metal: invalid texture handle".into()))
    }

    /// Metal aborts the process on a descriptor it cannot create, so limits are checked first.
    fn check_texture(&self, desc: &TextureDesc) -> Result<()> {
        let unsupported = |what: String| Err(GpuError::Unsupported(format!("metal: {what}")));
        let (w, h) = (desc.width, desc.height);
        let depth = if desc.dimension == TexDim::D3 {
            desc.depth.max(1)
        } else {
            1
        };
        let layers = desc.array_layers.max(1);
        let samples = desc.samples.max(1);
        let max_extent = if desc.dimension == TexDim::D3 {
            MAX_TEXTURE_3D
        } else {
            MAX_TEXTURE_2D
        };
        if w.max(h).max(depth) > max_extent {
            return unsupported(format!(
                "{w}x{h}x{depth} texture exceeds {max_extent} per side"
            ));
        }
        if desc.dimension == TexDim::D2 && layers > MAX_TEXTURE_LAYERS {
            return unsupported(format!("{layers} array layers exceed {MAX_TEXTURE_LAYERS}"));
        }
        if desc.dimension == TexDim::Cube && (w != h || layers != 6) {
            return unsupported(format!(
                "a cube texture needs square faces and 6 layers, got {w}x{h} with {layers}"
            ));
        }
        let max_mips = 32 - w.max(h).max(depth).leading_zeros();
        if desc.mip_levels > max_mips {
            return unsupported(format!(
                "{} mip levels on a {w}x{h}x{depth} texture; at most {max_mips}",
                desc.mip_levels
            ));
        }
        if samples > 1 {
            if !self
                .inner
                .device
                .supports_texture_sample_count(u64::from(samples))
            {
                return unsupported(format!("{samples} samples per texel"));
            }
            if desc.dimension != TexDim::D2 || layers > 1 || desc.mip_levels > 1 {
                return unsupported(
                    "multisampled textures are single-layer 2D with one mip level".into(),
                );
            }
        }
        Ok(())
    }

    /// What Metal makes a texture of `desc` from.
    pub(super) fn texture_descriptor(&self, desc: &TextureDesc) -> Result<TextureDescriptor> {
        desc.check_transfer()?;
        if desc.width == 0 || desc.height == 0 {
            return Err(GpuError::Backend("metal: zero-sized texture".into()));
        }
        self.check_texture(desc)?;
        let td = TextureDescriptor::new();
        let layers = desc.array_layers.max(1);
        let (ty, depth, array) = match desc.dimension {
            TexDim::D2 if desc.samples > 1 => (MTLTextureType::D2Multisample, 1, 1),
            TexDim::D2 if layers > 1 => (MTLTextureType::D2Array, 1, layers),
            TexDim::D2 => (MTLTextureType::D2, 1, 1),
            TexDim::D3 => (MTLTextureType::D3, desc.depth.max(1), 1),
            TexDim::Cube => (MTLTextureType::Cube, 1, 1),
        };
        td.set_texture_type(ty);
        td.set_pixel_format(convert::pixel_format(desc.format));
        td.set_width(u64::from(desc.width));
        td.set_height(u64::from(desc.height));
        td.set_depth(u64::from(depth));
        td.set_array_length(u64::from(array));
        td.set_mipmap_level_count(u64::from(desc.mip_levels.max(1)));
        td.set_sample_count(u64::from(desc.samples.max(1)));
        let mut usage = MTLTextureUsage::empty();
        if desc.usage.contains(TextureUsage::SAMPLED) {
            usage |= MTLTextureUsage::ShaderRead;
        }
        if desc.usage.contains(TextureUsage::STORAGE) {
            usage |= MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite;
        }
        if desc.usage.contains(TextureUsage::RENDER_TARGET)
            || desc.usage.contains(TextureUsage::DEPTH_STENCIL)
        {
            usage |= MTLTextureUsage::RenderTarget;
        }
        if usage.is_empty() {
            usage = MTLTextureUsage::ShaderRead;
        }
        td.set_usage(usage);
        td.set_storage_mode(self.inner.texture_storage(desc));
        Ok(td)
    }

    fn in_bounds(offset: u64, len: u64, size: u64) -> Result<()> {
        match offset.checked_add(len) {
            Some(end) if end <= size => Ok(()),
            _ => Err(GpuError::Backend(
                "metal: buffer access out of bounds".into(),
            )),
        }
    }

    /// Runs a checked upload after earlier GPU reads.
    fn stage_into(
        &self,
        tex: &Texture,
        layout: &transfer::Layout,
        region: TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        let staging = self.stage_rows(layout, data)?;
        let cmd = self.inner.command_buffer();
        autoreleasepool(|| {
            let blit = cmd.new_blit_command_encoder();
            Self::encode_upload(blit, &staging, tex, layout, region);
            blit.end_encoding();
        });
        self.inner.submissions.run(cmd)
    }

    fn stage_rows(&self, layout: &transfer::Layout, data: &[u8]) -> Result<Buffer> {
        let row = layout.packed;
        let image_bytes = u64::from(row) * u64::from(layout.rows);
        if image_bytes > self.inner.device.max_buffer_length() {
            return Err(GpuError::Backend(
                "metal: staging upload exceeds buffer limit".into(),
            ));
        }
        let staging = self
            .inner
            .device
            .new_buffer(image_bytes, MTLResourceOptions::StorageModeShared);
        if layout.row_bytes == row {
            // SAFETY: validated source span equals the packed allocation size.
            unsafe {
                copy_nonoverlapping(
                    data.as_ptr(),
                    staging.contents().cast(),
                    image_bytes as usize,
                );
            }
        } else {
            for y in 0..layout.rows as usize {
                // SAFETY: layout checked per row. Staging has no GPU readers yet.
                unsafe {
                    copy_nonoverlapping(
                        data.as_ptr().add(y * layout.row_bytes as usize),
                        (staging.contents() as *mut u8).add(y * row as usize),
                        row as usize,
                    );
                }
            }
        }
        Ok(staging)
    }

    fn encode_upload(
        blit: &BlitCommandEncoderRef,
        staging: &Buffer,
        tex: &Texture,
        layout: &transfer::Layout,
        region: TextureRegion,
    ) {
        let row = layout.packed;
        let image_bytes = u64::from(row) * u64::from(layout.rows);
        blit.copy_from_buffer_to_texture(
            staging,
            0,
            u64::from(row),
            image_bytes,
            MTLSize::new(u64::from(region.width), u64::from(region.height), 1),
            tex,
            u64::from(region.layer),
            u64::from(region.mip_level),
            MTLOrigin {
                x: u64::from(region.x),
                y: u64::from(region.y),
                z: 0,
            },
            MTLBlitOption::empty(),
        );
    }

    /// Write `data` into `handle`'s region and wait until it has landed. Queue order and tracked
    /// hazards keep the copy after earlier readers, for any storage mode.
    fn write_region(
        &self,
        handle: TextureHandle,
        region: TextureRegion,
        data: &[u8],
        bytes_per_row: u32,
    ) -> Result<()> {
        let (tex, desc) = self.texture(handle)?;
        let layout = transfer::texture_layout(
            &desc,
            region,
            bytes_per_row,
            TextureUsage::TRANSFER_DST,
            true,
        )?;
        transfer::data_len(&layout, data.len() as u64)?;
        self.stage_into(&tex, &layout, region, data)
    }

    fn resolve_copy(&self, copy: &BufferCopyOp) -> Result<ResolvedCopy> {
        let buffers = lock(&self.inner.buffers)?;
        let (Some(src), Some(dst)) = (buffers.get(copy.src), buffers.get(copy.dst)) else {
            return Err(GpuError::Backend("metal: invalid buffer handle".into()));
        };
        Self::in_bounds(copy.src_offset, copy.len, src.size)?;
        Self::in_bounds(copy.dst_offset, copy.len, dst.size)?;
        Ok(ResolvedCopy {
            src: src.buf.clone(),
            src_offset: copy.src_offset,
            dst: dst.buf.clone(),
            dst_offset: copy.dst_offset,
            len: copy.len,
        })
    }

    /// Records ops into one command buffer and submits it after `waits`. All ops are checked
    /// before any is encoded.
    ///
    /// Dispatches share a serial encoder, so later ops see earlier writes without a barrier.
    fn submit_ops(&self, ops: &[Op<'_>], waits: &[Point]) -> Result<Point> {
        let resolved = ops
            .iter()
            .map(|op| match op {
                Op::Dispatch(d) => self.inner.resolve_dispatch(d).map(Resolved::Dispatch),
                Op::Copy(c) => self.resolve_copy(c).map(Resolved::Copy),
                Op::DispatchIndirect(d) => self.inner.resolve_indirect(d).map(Resolved::Dispatch),
                Op::Timestamp { pool, index } => self
                    .resolve_timestamp(*pool, *index)
                    .map(Resolved::Timestamp),
                _ => Err(GpuError::Unsupported("metal: unknown compute op".into())),
            })
            .collect::<Result<Vec<_>>>()?;
        let buffers = ops
            .iter()
            .flat_map(|op| match op {
                Op::Dispatch(d) => d.bindings.buffers.to_vec(),
                Op::DispatchIndirect(d) => {
                    let mut slots = d.bindings.buffers.to_vec();
                    slots.push(d.args.index());
                    slots
                }
                Op::Copy(c) => vec![c.src.index(), c.dst.index()],
                _ => Vec::new(),
            })
            .collect();
        let cmd = self.inner.command_buffer();
        autoreleasepool(|| {
            let mut rest = resolved.as_slice();
            while let Some(first) = rest.first() {
                let run = rest
                    .iter()
                    .position(|r| discriminant(r) != discriminant(first))
                    .unwrap_or(rest.len());
                let (group, tail) = rest.split_at(run);
                rest = tail;
                if matches!(first, Resolved::Timestamp(_)) {
                    for r in group {
                        if let Resolved::Timestamp((samples, index, _)) = r {
                            timestamps::sample(&self.inner.device, &cmd, samples, *index);
                        }
                    }
                } else if matches!(first, Resolved::Dispatch(_)) {
                    let enc = cmd.new_compute_command_encoder();
                    for r in group {
                        if let Resolved::Dispatch(d) = r {
                            d.encode(enc);
                        }
                    }
                    enc.end_encoding();
                } else {
                    let blit = cmd.new_blit_command_encoder();
                    for r in group {
                        if let Resolved::Copy(c) = r {
                            blit.copy_from_buffer(
                                &c.src,
                                c.src_offset,
                                &c.dst,
                                c.dst_offset,
                                c.len,
                            );
                        }
                    }
                    blit.end_encoding();
                }
            }
        });
        let (point, _) = self
            .inner
            .submissions
            .start(vec![cmd.clone()], buffers, waits)?;
        if let Ok(mut pools) = self.inner.query_pools.lock() {
            for r in &resolved {
                if let Resolved::Timestamp((_, index, pool)) = r
                    && let Some(p) = pools.get_mut(*pool)
                {
                    p.writers[*index as usize] = Some(cmd.clone());
                }
            }
        }
        Ok(point)
    }

    /// A timestamp op's samples, after checking the pool and index.
    fn resolve_timestamp(
        &self,
        pool: QueryPoolHandle,
        index: u32,
    ) -> Result<(CounterSampleBuffer, u32, QueryPoolHandle)> {
        let pools = lock(&self.inner.query_pools)?;
        let p = pools
            .get(pool)
            .ok_or_else(|| GpuError::Backend("metal: stale query pool handle".into()))?;
        if index as usize >= p.writers.len() {
            return Err(GpuError::Backend(format!(
                "metal: timestamp {index} past a pool of {}",
                p.writers.len()
            )));
        }
        Ok((p.samples.clone(), index, pool))
    }
}

/// Texture size limits on every Metal GPU family ZenGPU runs on (Apple3+ and Mac2).
const MAX_TEXTURE_2D: u32 = 16384;
const MAX_TEXTURE_3D: u32 = 2048;
const MAX_TEXTURE_LAYERS: u32 = 2048;

struct ResolvedCopy {
    src: Buffer,
    src_offset: u64,
    dst: Buffer,
    dst_offset: u64,
    len: u64,
}

enum Resolved {
    Dispatch(ResolvedDispatch),
    Copy(ResolvedCopy),
    Timestamp((CounterSampleBuffer, u32, QueryPoolHandle)),
}

/// Four bytes per scalar, in the field order of ZSL's MSL `struct Push`.
pub(crate) fn pack_scalars(scalars: &[Scalar]) -> Vec<u8> {
    let mut out = Vec::with_capacity(scalars.len() * 4);
    for s in scalars {
        match s {
            Scalar::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Scalar::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Scalar::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        }
    }
    out
}

pub(crate) fn capabilities() -> HalCapabilities {
    let mut transfers = TransferCaps::default();
    transfers.texture_region_write = true;
    transfers.buffer_texture_copy = true;
    transfers.async_transfers = true;
    let mut caps = HalCapabilities::default();
    caps.graphics = true;
    caps.compute = true;
    caps.features = Features::COMPUTE
        | Features::GRAPHICS
        | Features::DESCRIPTOR_INDEXING
        | Features::UNIFIED_MEMORY
        | Features::DRAW_INDIRECT_COUNT;
    caps.transfers = transfers;
    caps
}

impl GpuDevice for MetalDevice {
    fn backend(&self) -> BackendPreference {
        BackendPreference::Metal
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn capabilities(&self) -> HalCapabilities {
        let mut caps = capabilities();
        if !shared_memory(&self.inner.device) {
            caps.features = Features::COMPUTE
                | Features::GRAPHICS
                | Features::DESCRIPTOR_INDEXING
                | Features::DRAW_INDIRECT_COUNT;
        }
        if self.inner.video.is_some() {
            caps.features |= Features::VIDEO_DECODE;
        }
        if self.inner.sharing {
            caps.features |= Features::SHARED_IMAGES;
        }
        // atomic_ulong min and max need Apple8 (A15, M2) or later
        if self.inner.device.supports_family(MTLGPUFamily::Apple8) {
            caps.features |= Features::ATOMIC_U64;
        }
        caps
    }

    fn format_caps(&self, format: Format) -> FormatCaps {
        let device = &self.inner.device;
        let float32_filtering = device.supports_family(MTLGPUFamily::Apple7)
            || device.supports_family(MTLGPUFamily::Mac2);
        convert::format_caps(format, float32_filtering)
    }

    fn compute_caps(&self) -> ComputeCaps {
        let device = &self.inner.device;
        let mut mma = Vec::new();
        if device.supports_family(MTLGPUFamily::Apple7) {
            mma.push(MmaShape::new(
                (16, 16, 16),
                (DType::F16, DType::F16, DType::F32),
                32,
            ));
            // ZSL runs i8 operands as half tiles and keeps the i32 sum exact.
            mma.push(MmaShape::new(
                (16, 16, 16),
                (DType::I8, DType::I8, DType::I32),
                32,
            ));
            mma.push(MmaShape::new(
                (16, 16, 16),
                (DType::F32, DType::F32, DType::F32),
                32,
            ));
        }
        let mut caps = ComputeCaps::scalar_only();
        caps.subgroup_sizes = (32, 32);
        caps.default_subgroup = 32;
        caps.shared_bytes =
            u32::try_from(device.max_threadgroup_memory_length()).unwrap_or(u32::MAX);
        caps.max_workgroup = 1024;
        caps.mma = mma;
        caps
    }

    fn limits(&self) -> DeviceLimits {
        let max = self.inner.device.max_threads_per_threadgroup();
        let cap = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
        let timestamp_supported = timestamps::timestamp_set(&self.inner.device).is_some();
        let timestamp_period_ns = if timestamp_supported {
            *self
                .inner
                .tick_ns
                .get_or_init(|| timestamps::period_ns(&self.inner.device))
        } else {
            0.0
        };
        let mut limits = DeviceLimits::default();
        limits.max_workgroup_size = [cap(max.width), cap(max.height), cap(max.depth)];
        limits.max_workgroup_invocations = 1024;
        limits.max_storage_buffer_range = self.inner.device.max_buffer_length();
        limits.max_push_constant_size = 4096;
        limits.max_sampled_textures = TABLE_CAPACITY;
        limits.max_storage_textures = TABLE_CAPACITY;
        limits.timestamp_supported = timestamp_supported;
        limits.timestamp_period_ns = timestamp_period_ns;
        limits
    }

    fn is_lost(&self) -> bool {
        self.inner.submissions.is_lost()
    }

    fn create_buffer(&self, desc: BufferDesc) -> Result<BufferHandle> {
        let device = &self.inner.device;
        if desc.size > device.max_buffer_length() {
            return Err(GpuError::OutOfMemory(desc.memory));
        }
        let buf = device.new_buffer(desc.size.max(1), MTLResourceOptions::StorageModeShared);
        // A failed allocation is nil, and messaging nil returns 0.
        if buf.length() == 0 {
            return Err(GpuError::OutOfMemory(desc.memory));
        }
        Ok(lock(&self.inner.buffers)?.insert(MetalBuffer {
            buf,
            size: desc.size,
            usage: desc.usage,
        }))
    }

    fn buffer_size(&self, buffer: BufferHandle) -> Result<u64> {
        let buffers = lock(&self.inner.buffers)?;
        buffers
            .get(buffer)
            .map(|buffer| buffer.size)
            .ok_or_else(|| GpuError::Backend("metal: invalid buffer handle".into()))
    }

    fn buffer_usage(&self, buffer: BufferHandle) -> Result<BufferUsage> {
        let buffers = lock(&self.inner.buffers)?;
        let buffer = buffers.get(buffer).ok_or_else(|| stale(buffer, &buffers))?;
        Ok(buffer.usage)
    }

    fn texture_usage(&self, texture: TextureHandle) -> Result<TextureUsage> {
        let textures = lock(&self.inner.textures)?;
        let texture = textures
            .get(texture)
            .ok_or_else(|| stale(texture, &textures))?;
        Ok(texture.desc.usage)
    }

    fn buffer_busy(&self, buffer: BufferHandle) -> bool {
        let submissions = &self.inner.submissions;
        submissions.uses_buffer(buffer.index()).unwrap_or(false)
    }

    fn write_buffer(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.inner.submissions.wait_buffer(buffer.index())?;
        let buffers = lock(&self.inner.buffers)?;
        let b = buffers
            .get(buffer)
            .ok_or_else(|| GpuError::Backend("metal: invalid buffer handle".into()))?;
        Self::in_bounds(offset, data.len() as u64, b.size)?;
        // SAFETY: shared-storage `contents()` is valid for `size` bytes. Bounds checked above.
        unsafe {
            let ptr = (b.buf.contents() as *mut u8).add(offset as usize);
            copy_nonoverlapping(data.as_ptr(), ptr, data.len());
        }
        Ok(())
    }

    fn read_buffer(&self, buffer: BufferHandle, offset: u64, len: u64) -> Result<Vec<u8>> {
        let mut out = vec![
            0u8;
            usize::try_from(len)
                .map_err(|_| GpuError::Backend("metal: read too large".into()))?
        ];
        self.read_buffer_into(buffer, offset, &mut out)?;
        Ok(out)
    }

    fn read_buffer_into(&self, buffer: BufferHandle, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.inner.submissions.wait_buffer(buffer.index())?;
        let buffers = lock(&self.inner.buffers)?;
        let b = buffers
            .get(buffer)
            .ok_or_else(|| GpuError::Backend("metal: invalid buffer handle".into()))?;
        if !b.usage.contains(BufferUsage::READBACK) {
            return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                resource: "buffer",
                needed: "READBACK",
            }));
        }
        Self::in_bounds(offset, dst.len() as u64, b.size)?;
        // SAFETY: as above.
        unsafe {
            let ptr = (b.buf.contents() as *const u8).add(offset as usize);
            copy_nonoverlapping(ptr, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    fn copy_texture_to_buffer(&self, texture: TextureHandle, buffer: BufferHandle) -> Result<()> {
        let (_, desc) = self.texture(texture)?;
        let row = u32::try_from(desc.format.row_bytes(desc.width)).map_err(|_| {
            GpuError::from(UsageError::BindingMismatch(
                "metal: texture row size overflow".into(),
            ))
        })?;
        self.wait(
            self.copy_texture_region_to_buffer(
                texture,
                TextureRegion::rect(0, 0, desc.width, desc.height),
                buffer,
                0,
                row,
            )?,
            Duration::MAX,
        )
    }

    fn destroy_buffer(&self, buffer: BufferHandle) {
        if let Ok(mut buffers) = self.inner.buffers.lock() {
            buffers.remove(buffer);
        }
    }

    fn create_shared_texture(&self, desc: TextureDesc) -> Result<TextureHandle> {
        self.create_shared_texture_impl(desc)
    }

    fn export_texture(&self, texture: TextureHandle) -> Result<SharedTexture> {
        self.export_texture_impl(texture)
    }

    fn import_texture(&self, shared: SharedTexture) -> Result<TextureHandle> {
        self.import_texture_impl(shared)
    }

    fn create_shared_timeline(&self) -> Result<SharedTimelineHandle> {
        self.create_shared_timeline_impl()
    }

    fn export_timeline(&self, timeline: SharedTimelineHandle) -> Result<SharedTimeline> {
        self.export_timeline_impl(timeline)
    }

    fn import_timeline(&self, shared: SharedTimeline) -> Result<SharedTimelineHandle> {
        self.import_timeline_impl(shared)
    }

    /// Command buffers in flight keep the event.
    fn destroy_shared_timeline(&self, timeline: SharedTimelineHandle) {
        if let Ok(mut lines) = self.inner.shared_lines.lock() {
            lines.remove(timeline);
        }
    }

    fn shared_timeline_value(&self, timeline: SharedTimelineHandle) -> Result<u64> {
        self.shared_timeline_value_impl(timeline)
    }

    fn release_shared(
        &self,
        texture: TextureHandle,
        timeline: SharedTimelineHandle,
        value: u64,
        waits: &[Point],
    ) -> Result<Point> {
        self.hand_over(texture, timeline, value, waits, true)
    }

    fn acquire_shared(
        &self,
        texture: TextureHandle,
        timeline: SharedTimelineHandle,
        value: u64,
    ) -> Result<Point> {
        self.hand_over(texture, timeline, value, &[], false)
    }

    fn create_texture(&self, desc: TextureDesc) -> Result<TextureHandle> {
        let td = self.texture_descriptor(&desc)?;
        let tex = self.inner.device.new_texture(&td);
        self.inner.reap_textures();
        Ok(lock(&self.inner.textures)?.insert(MetalTexture {
            tex,
            desc,
            level_slots: Vec::new(),
            crossing: None,
        }))
    }

    fn upload_texture_data(&self, texture: TextureHandle, data: &[u8]) -> Result<()> {
        let (_, desc) = self.texture(texture)?;
        let region = TextureRegion::rect(0, 0, desc.width, desc.height);
        let layout = transfer::texture_layout(&desc, region, 0, TextureUsage::TRANSFER_DST, true)?;
        let layer_bytes = usize::try_from(layout.image_bytes).map_err(|_| {
            GpuError::from(UsageError::BindingMismatch(
                "metal: texture data size overflow".into(),
            ))
        })?;
        let layers = if desc.dimension == TexDim::Cube {
            6
        } else {
            desc.array_layers.max(1)
        };
        let total = layer_bytes.checked_mul(layers as usize).ok_or_else(|| {
            GpuError::from(UsageError::BindingMismatch(
                "metal: texture data size overflow".into(),
            ))
        })?;
        if data.len() < total {
            return Err(UsageError::BindingMismatch(
                "metal: texture data shorter than all its layers".into(),
            )
            .into());
        }
        let (tex, _) = self.texture(texture)?;
        let staged = (0..layers)
            .map(|layer| {
                let start = layer as usize * layer_bytes;
                let region = TextureRegion { layer, ..region };
                self.stage_rows(&layout, &data[start..start + layer_bytes])
                    .map(|staging| (staging, region))
            })
            .collect::<Result<Vec<_>>>()?;
        let cmd = self.inner.command_buffer();
        autoreleasepool(|| {
            let blit = cmd.new_blit_command_encoder();
            for (staging, region) in &staged {
                Self::encode_upload(blit, staging, &tex, &layout, *region);
            }
            blit.end_encoding();
        });
        self.inner.submissions.run(cmd)
    }

    fn upload_texture_data_region(
        &self,
        texture: TextureHandle,
        mip_level: u32,
        layer: u32,
        data: &[u8],
    ) -> Result<()> {
        let (_, desc) = self.texture(texture)?;
        if mip_level >= desc.mip_levels.max(1) || mip_level >= u32::BITS {
            return Err(GpuError::Backend("metal: texture mip out of bounds".into()));
        }
        let (w, h) = (
            (desc.width >> mip_level).max(1),
            (desc.height >> mip_level).max(1),
        );
        let region = TextureRegion {
            mip_level,
            layer,
            ..TextureRegion::rect(0, 0, w, h)
        };
        self.write_region(texture, region, data, 0)
    }

    fn write_textures(&self, writes: &[TextureWrite<'_>]) -> Result<Point> {
        if writes.is_empty() {
            return Err(UsageError::BindingMismatch(
                "metal: write_textures needs at least one write".into(),
            )
            .into());
        }
        let mut uploads = Vec::with_capacity(writes.len());
        for w in writes {
            let (tex, desc) = self.texture(w.texture)?;
            let layout = transfer::texture_layout(
                &desc,
                w.region,
                w.bytes_per_row,
                TextureUsage::TRANSFER_DST,
                false,
            )?;
            transfer::data_len(&layout, w.data.len() as u64)?;
            uploads.push((tex, layout, w));
        }
        let staging = uploads
            .iter()
            .map(|(_, layout, w)| self.stage_rows(layout, w.data))
            .collect::<Result<Vec<_>>>()?;
        let cmd = self.inner.command_buffer();
        autoreleasepool(|| {
            let blit = cmd.new_blit_command_encoder();
            for ((tex, layout, w), buffer) in uploads.iter().zip(&staging) {
                Self::encode_upload(blit, buffer, tex, layout, w.region);
            }
            blit.end_encoding();
        });
        self.inner.submissions.send(cmd)
    }

    fn video_decode_caps(&self, codec: VideoCodec) -> Option<VideoDecodeCaps> {
        self.video_decode_caps_impl(codec)
    }

    fn create_video_decoder(
        &self,
        codec: VideoCodec,
        units: &[&[u8]],
    ) -> Result<VideoDecoderHandle> {
        self.create_video_decoder_impl(codec, units)
    }

    fn video_info(&self, decoder: VideoDecoderHandle) -> Result<VideoInfo> {
        self.video_info_impl(decoder)
    }

    fn decode_video(
        &self,
        decoder: VideoDecoderHandle,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Point> {
        self.decode_video_impl(decoder, units, planes)
    }

    fn reset_video_decoder(&self, decoder: VideoDecoderHandle) -> Result<()> {
        self.reset_video_decoder_impl(decoder)
    }

    fn destroy_video_decoder(&self, decoder: VideoDecoderHandle) {
        self.destroy_video_decoder_impl(decoder);
    }

    fn read_textures(&self, reads: &[TextureRead]) -> Result<TextureReadback> {
        self.read_textures_impl(reads)
    }

    fn readback_stats(&self) -> ReadbackStats {
        self.inner.read_pool.stats()
    }

    fn trim_memory(&self) -> u64 {
        self.inner.read_pool.trim()
    }

    fn copy_buffer_to_texture(
        &self,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
        texture: TextureHandle,
        region: TextureRegion,
    ) -> Result<Point> {
        let (tex, desc) = self.texture(texture)?;
        let layout = transfer::texture_layout(
            &desc,
            region,
            bytes_per_row,
            TextureUsage::TRANSFER_DST,
            false,
        )?;
        let src = {
            let buffers = lock(&self.inner.buffers)?;
            let b = buffers
                .get(buffer)
                .ok_or_else(|| GpuError::Backend("metal: invalid buffer handle".into()))?;
            transfer::buffer_range(&layout, b.size, b.usage, offset, BufferUsage::TRANSFER_SRC)?;
            b.buf.clone()
        };
        let cmd = self.inner.command_buffer();
        autoreleasepool(|| {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer_to_texture(
                &src,
                offset,
                u64::from(layout.row_bytes),
                layout.image_bytes,
                MTLSize::new(u64::from(region.width), u64::from(region.height), 1),
                &tex,
                u64::from(region.layer),
                u64::from(region.mip_level),
                MTLOrigin {
                    x: u64::from(region.x),
                    y: u64::from(region.y),
                    z: 0,
                },
                MTLBlitOption::empty(),
            );
            blit.end_encoding();
        });
        self.inner.submissions.send(cmd)
    }

    fn copy_texture_region_to_buffer(
        &self,
        texture: TextureHandle,
        region: TextureRegion,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
    ) -> Result<Point> {
        let (tex, desc) = self.texture(texture)?;
        let layout = transfer::texture_layout(
            &desc,
            region,
            bytes_per_row,
            TextureUsage::TRANSFER_SRC,
            false,
        )?;
        let dst = {
            let buffers = lock(&self.inner.buffers)?;
            let b = buffers
                .get(buffer)
                .ok_or_else(|| GpuError::Backend("metal: invalid buffer handle".into()))?;
            transfer::buffer_range(&layout, b.size, b.usage, offset, BufferUsage::TRANSFER_DST)?;
            b.buf.clone()
        };
        let cmd = self.inner.command_buffer();
        autoreleasepool(|| {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_texture_to_buffer(
                &tex,
                u64::from(region.layer),
                u64::from(region.mip_level),
                MTLOrigin {
                    x: u64::from(region.x),
                    y: u64::from(region.y),
                    z: 0,
                },
                MTLSize::new(u64::from(region.width), u64::from(region.height), 1),
                &dst,
                offset,
                u64::from(layout.row_bytes),
                layout.image_bytes,
                MTLBlitOption::empty(),
            );
            blit.end_encoding();
        });
        self.inner.submissions.send(cmd)
    }

    fn generate_mipmaps(&self, texture: TextureHandle) -> Result<()> {
        let (tex, _) = self.texture(texture)?;
        let cmd = self.inner.command_buffer();
        autoreleasepool(|| {
            let blit = cmd.new_blit_command_encoder();
            blit.generate_mipmaps(&tex);
            blit.end_encoding();
        });
        self.inner.submissions.run(cmd)
    }

    fn release_storage_levels(&self, texture: TextureHandle) -> Result<()> {
        let mut textures = lock(&self.inner.textures)?;
        let Some(entry) = textures.get_mut(texture) else {
            return Ok(());
        };
        let slots = take(&mut entry.level_slots);
        let mut views = lock(&self.inner.level_views)?;
        for view in slots {
            views.release(view.slot);
        }
        Ok(())
    }

    fn release_storage_layer(&self, texture: TextureHandle, layer: u32) -> Result<()> {
        let mut textures = lock(&self.inner.textures)?;
        let Some(entry) = textures.get_mut(texture) else {
            return Ok(());
        };
        let mut views = lock(&self.inner.level_views)?;
        entry.level_slots.retain(|view| {
            if view.layer == layer {
                views.release(view.slot);
            }
            view.layer != layer
        });
        Ok(())
    }

    fn storage_level(&self, texture: TextureHandle, level: u32) -> Result<u32> {
        self.storage_layer_level(texture, 0, level)
    }

    fn storage_layer_level(&self, texture: TextureHandle, layer: u32, level: u32) -> Result<u32> {
        let mut textures = lock(&self.inner.textures)?;
        let entry = textures
            .get_mut(texture)
            .ok_or_else(|| GpuError::Backend("metal: invalid texture handle".into()))?;
        if !entry.desc.usage.contains(TextureUsage::STORAGE) {
            return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                resource: "texture",
                needed: "STORAGE",
            }));
        }
        let levels = entry.desc.mip_levels.max(1);
        if level >= levels {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!("mip level {level} out of range; the texture has {levels} levels"),
            )));
        }
        let layers = entry.desc.array_layers.max(1);
        if layer >= layers {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!("layer {layer} out of range; the texture has {layers} layers"),
            )));
        }
        if level == 0 && layer == 0 {
            return Ok(texture.index());
        }
        let mut made = entry.level_slots.iter();
        if let Some(view) = made.find(|view| view.level == level && view.layer == layer) {
            return Ok(view.slot);
        }
        let slot = lock(&self.inner.level_views)?
            .alloc(entry.level_view(layer, level))
            .ok_or_else(|| GpuError::Unsupported("metal: no free level-view slot".into()))?;
        entry.level_slots.push(LevelSlot { layer, level, slot });
        Ok(slot)
    }

    fn destroy_texture(&self, texture: TextureHandle) {
        let removed = self.inner.retire_texture(texture);
        if let Some(t) = &removed
            && let Ok(mut views) = self.inner.level_views.lock()
        {
            for view in &t.level_slots {
                views.release(view.slot);
            }
        }
    }

    fn create_sampler(&self, desc: SamplerDesc) -> Result<SamplerHandle> {
        if desc.reduction != Reduction::Average {
            return Err(GpuError::Unsupported("metal: reduction samplers".into()));
        }
        let sd = SamplerDescriptor::new();
        sd.set_min_filter(convert::min_mag_filter(desc.min_filter));
        sd.set_mag_filter(convert::min_mag_filter(desc.mag_filter));
        sd.set_mip_filter(convert::mip_filter(desc.mip_filter, desc.lod_max > 0.0));
        let address = convert::address(desc.address);
        sd.set_address_mode_s(address);
        sd.set_address_mode_t(address);
        sd.set_address_mode_r(address);
        sd.set_max_anisotropy(u64::from(desc.anisotropy.clamp(1, 16)));
        sd.set_lod_min_clamp(desc.lod_min);
        sd.set_lod_max_clamp(desc.lod_max);
        sd.set_border_color(convert::border(desc.border));
        if let Some(c) = desc.compare {
            sd.set_compare_function(convert::compare(c));
        }
        sd.set_support_argument_buffers(true);
        let state = self.inner.device.new_sampler(&sd);
        Ok(lock(&self.inner.samplers)?.insert(state))
    }

    fn destroy_sampler(&self, sampler: SamplerHandle) {
        if let Ok(mut samplers) = self.inner.samplers.lock() {
            samplers.remove(sampler);
        }
    }

    fn set_sampler(&self, texture: TextureHandle, sampler: Option<SamplerHandle>) -> Result<()> {
        let sampler = match sampler {
            Some(sampler) => sampler,
            None => self.default_sampler(self.texture(texture)?.1.format)?,
        };
        self.bind_texture(texture, sampler)
            .map(drop)
            .ok_or_else(|| {
                UsageError::BindingMismatch(
                    "metal: set_sampler: not a live texture and sampler, or the table is full"
                        .into(),
                )
                .into()
            })
    }

    fn supports_anisotropic_filtering(&self) -> bool {
        true
    }

    fn memory_budget(&self) -> Option<MemoryBudget> {
        let device = &self.inner.device;
        // iOS has the working set size from 16 on; before, nothing reports a budget.
        // SAFETY: `respondsToSelector:` is on every NSObject; the device is live.
        let known: BOOL = unsafe {
            msg_send![device.as_ref(), respondsToSelector: sel!(recommendedMaxWorkingSetSize)]
        };
        if known == NO {
            return None;
        }
        let budget = device.recommended_max_working_set_size();
        let mut out = MemoryBudget::default();
        out.device_local = budget;
        out.budget = budget;
        out.usage = device.current_allocated_size();
        Some(out)
    }

    fn create_shader(&self, desc: ShaderDesc<'_>) -> Result<ShaderHandle> {
        let bytes = match desc.source {
            ShaderSource::Msl(bytes) => bytes,
            ShaderSource::Spirv(_)
            | ShaderSource::Ptx(_)
            | ShaderSource::Hip(_)
            | ShaderSource::CudaSrc(_) => {
                return Err(GpuError::Unsupported(
                    "metal: only ShaderSource::Msl is supported (use zsl_shader!().msl)".into(),
                ));
            }
        };
        let source = from_utf8(bytes)
            .map_err(|_| GpuError::ShaderCompile("metal: MSL source is not valid UTF-8".into()))?;
        let tier1_source;
        let source = if lock(&self.inner.table)?.tier1 {
            if source.contains("ZSL_DEPTH_ARGS(") {
                return Err(GpuError::Unsupported(
                    "metal tier 1: sample_compare needs argument buffer tier 2".into(),
                ));
            }
            tier1_source = format!("#define ZSL_METAL_TIER1 1\n{source}");
            tier1_source.as_str()
        } else {
            source
        };
        let library = self
            .inner
            .device
            .new_library_with_source(source, &compile_options(desc.math))
            .map_err(|e| GpuError::ShaderCompile(format!("metal: MSL compile failed: {e}")))?;
        Ok(lock(&self.inner.shaders)?.insert(MetalShader {
            library,
            texture_table: source.contains("ZSL_TEXTURE_ARGS("),
        }))
    }

    fn destroy_shader(&self, shader: ShaderHandle) {
        if let Ok(mut shaders) = self.inner.shaders.lock() {
            shaders.remove(shader);
        }
    }

    fn create_compute_pipeline(&self, desc: ComputePipelineDesc<'_>) -> Result<PipelineHandle> {
        let function = {
            let shaders = lock(&self.inner.shaders)?;
            let library = shaders
                .get(desc.shader)
                .ok_or_else(|| GpuError::Backend("metal: invalid shader handle".into()))?;
            library
                .library
                .get_function(desc.entry, None)
                .map_err(|e| {
                    GpuError::PipelineCreation(format!("metal: function `{}`: {e}", desc.entry))
                })?
        };
        let state = self
            .inner
            .device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| GpuError::PipelineCreation(format!("metal: pipeline: {e}")))?;
        Ok(lock(&self.inner.pipelines)?.insert(MetalPipeline::Compute {
            state,
            block: desc.block,
        }))
    }

    fn destroy_pipeline(&self, pipeline: PipelineHandle) {
        if let Ok(mut pipelines) = self.inner.pipelines.lock() {
            pipelines.remove(pipeline);
        }
    }

    /// One queue runs everything in order, whichever was asked for.
    fn submit(&self, _queue: Queue, ops: &[Op<'_>], waits: &[Point]) -> Result<Point> {
        self.submit_ops(ops, waits)
    }

    fn is_done(&self, point: Point) -> Result<bool> {
        self.inner.submissions.is_done(point)
    }

    fn wait(&self, point: Point, timeout: Duration) -> Result<()> {
        self.inner.submissions.wait(point, timeout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_metal_refuses_the_device() {
        let Some(device) = Device::system_default() else {
            return;
        };
        assert_eq!(
            MetalDevice::new(device, Features::empty()).is_err(),
            legacy_metal()
        );
    }
}
