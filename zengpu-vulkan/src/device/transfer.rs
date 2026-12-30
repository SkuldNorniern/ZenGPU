//! Moves texels between host, buffers and texture parts without waiting for the GPU.
//!
//! Host data goes through a few reused staging blocks. A span returns once the submission reading
//! it finishes; a busy block makes the next one, and only writes past the blocks use the bounded
//! overflow pool. `queue_texture_writes` shares one submit among writes until a flush. Each copy
//! ends with a barrier for whatever reads next.

use std::collections::{HashSet, VecDeque};
use std::mem;
use std::ptr::copy_nonoverlapping;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::{Device, vk};
use zengpu_hal::{
    BufferDesc, BufferHandle, BufferUsage, Format, GpuDevice, GpuError, MemoryUsage, Point, Result,
    TextureHandle, TextureRegion, TextureWrite, UsageError,
};

use super::{VulkanDevice, VulkanTexture};
use crate::barrier;

/// Ring starts at this size and doubles up to `RING_MAX`.
const RING_START: u64 = 4 << 20;
/// Writes bigger than a block get their own buffer.
const RING_MAX: u64 = 64 << 20;
/// A busy block makes the next one, up to these. Idle blocks stay until `trim_staging_memory`.
const BLOCKS_MAX: usize = 8;
const BLOCKS_MAX_BYTES: u64 = 4 * RING_MAX;
/// Ring offsets are kept below this, which every copy accepts.
const RING_ALIGN: u64 = 16;
/// Bound retained overflow memory even after a burst of asynchronous uploads.
const SPARE_MAX_BYTES: u64 = 16 << 20;
const SPARE_MAX_BUFFERS: usize = 32;

#[derive(Clone, Copy, Debug)]
struct Span {
    start: u64,
    serial: u64,
}

struct Spare {
    buffer: BufferHandle,
    size: u64,
    serial: u64,
}

/// One staging buffer cut into spans, oldest first. Offsets wrap to the start when the tail is full.
#[derive(Default)]
struct Cursor {
    head: u64,
    in_use: VecDeque<Span>,
}

struct Block {
    buffer: BufferHandle,
    size: u64,
    cursor: Cursor,
}

#[derive(Default)]
pub(crate) struct StagingRing {
    blocks: Vec<Block>,
    spares: Vec<Spare>,
    submits: AtomicU64,
    created: AtomicU64,
}

impl StagingRing {
    fn take_spare(&mut self, len: u64, completed: u64) -> Option<BufferHandle> {
        let spare = self
            .spares
            .iter_mut()
            .filter(|s| s.serial != PENDING && s.serial <= completed && s.size >= len)
            .min_by_key(|s| s.size)?;
        spare.serial = PENDING;
        Some(spare.buffer)
    }

    fn can_keep_spare(&self, size: u64) -> bool {
        self.spares.len() < SPARE_MAX_BUFFERS
            && size <= SPARE_MAX_BYTES
            && self.spares.iter().map(|s| s.size).sum::<u64>() <= SPARE_MAX_BYTES - size
    }

    /// Replace idle undersized buffers when a changing workload fills the pool.
    /// Never remove reservations or buffers still being read by the GPU.
    fn make_spare_room(&mut self, size: u64, completed: u64) -> Vec<BufferHandle> {
        let mut released = Vec::new();
        if size > SPARE_MAX_BYTES {
            return released;
        }
        let busy = |s: &&Spare| s.serial == PENDING || s.serial > completed;
        if self.spares.iter().filter(busy).count() >= SPARE_MAX_BUFFERS
            || self.spares.iter().filter(busy).map(|s| s.size).sum::<u64>() > SPARE_MAX_BYTES - size
        {
            return released;
        }
        while !self.can_keep_spare(size) {
            let Some((index, _)) = self
                .spares
                .iter()
                .enumerate()
                .filter(|(_, s)| s.serial != PENDING && s.serial <= completed)
                .min_by_key(|(_, s)| s.size)
            else {
                break;
            };
            released.push(self.spares.swap_remove(index).buffer);
        }
        released
    }

    fn settle_spare(&mut self, buffer: BufferHandle, serial: u64) -> bool {
        let Some(spare) = self.spares.iter_mut().find(|s| s.buffer == buffer) else {
            return false;
        };
        spare.serial = serial;
        true
    }

    fn reclaim(&mut self, completed: u64) {
        for block in &mut self.blocks {
            block.cursor.reclaim(completed);
        }
    }

    /// Room for `len` bytes in the first block that has it.
    fn place(&mut self, len: u64) -> Option<(BufferHandle, u64)> {
        self.blocks.iter_mut().find_map(|block| {
            let at = block.cursor.place(len, block.size)?;
            block.cursor.take(at, len, PENDING);
            Some((block.buffer, at))
        })
    }

    /// Ties the span at `start` in `buffer` to the submission that reads it.
    fn settle(&mut self, buffer: BufferHandle, start: u64, serial: u64) {
        if let Some(block) = self.blocks.iter_mut().find(|b| b.buffer == buffer) {
            block.cursor.settle(start, serial);
        }
    }

    fn block_bytes(&self) -> u64 {
        self.blocks.iter().map(|b| b.size).sum()
    }
}

impl Cursor {
    fn reclaim(&mut self, completed: u64) {
        while self
            .in_use
            .front()
            .is_some_and(|span| span.serial <= completed)
        {
            self.in_use.pop_front();
        }
        if self.in_use.is_empty() {
            self.head = 0;
        }
    }

    fn place(&self, len: u64, size: u64) -> Option<u64> {
        let start = self.head.next_multiple_of(RING_ALIGN);
        let Some(oldest) = self.in_use.front() else {
            return (len <= size).then_some(0);
        };
        if oldest.start < self.head {
            if start + len <= size {
                return Some(start);
            }
            return (len <= oldest.start).then_some(0);
        }
        (start + len <= oldest.start).then_some(start)
    }

    fn take(&mut self, start: u64, len: u64, serial: u64) {
        self.head = start + len;
        self.in_use.push_back(Span { start, serial });
    }

    /// Ties the span at `start` to the submission that reads it. Serial `0` returns it at once, for
    /// a write never submitted.
    fn settle(&mut self, start: u64, serial: u64) {
        if let Some(span) = self
            .in_use
            .iter_mut()
            .find(|span| span.start == start && span.serial == PENDING)
        {
            span.serial = serial;
        }
    }
}

/// Texture writes copied into staging and waiting for one shared submission.
#[derive(Default)]
pub(crate) struct QueuedWrites {
    groups: Vec<QueuedGroup>,
    bytes: u64,
}

struct QueuedGroup {
    staging: BufferHandle,
    base: u64,
    own_buffer: bool,
    items: Vec<(TextureHandle, TextureRegion, u64)>,
}

/// Queued bytes that force a submit, so a long queue cannot pin unbounded staging.
const QUEUE_FLUSH_BYTES: u64 = 32 << 20;

/// Serial of a span reserved for a submission not yet made: never completes until settled.
const PENDING: u64 = u64::MAX;

struct Placed {
    image: vk::Image,
    resting: vk::ImageLayout,
    region: TextureRegion,
    format: Format,
    was_ready: bool,
    offset: u64,
    row_texels: u32,
}

/// A batch can initialize several regions of the same mip/layer. Only its first
/// write may discard undefined contents; later writes must preserve earlier ones.
fn batch_write_ready(
    initialized: &mut HashSet<(vk::Image, u32, u32)>,
    image: vk::Image,
    region: TextureRegion,
    was_ready: bool,
) -> bool {
    let first = initialized.insert((image, region.mip_level, region.layer));
    was_ready || !first
}

impl VulkanDevice {
    /// Releases idle upload staging buffers without waiting for GPU work. Returns
    /// their buffer capacities in bytes (the driver allocation can be larger).
    /// Busy spans and reservations currently being filled remain owned until a
    /// later call. The next upload lazily allocates staging again.
    pub fn trim_staging_memory(&self) -> u64 {
        // what a lost device still holds stays
        let _ = self.reap();
        let completed = self.inner.serials.completed();
        let mut ring = self.staging.lock().unwrap();
        ring.reclaim(completed);
        let mut released = Vec::new();
        ring.blocks.retain(|block| {
            if block.cursor.in_use.is_empty() {
                released.push((block.buffer, block.size));
                false
            } else {
                true
            }
        });
        ring.spares.retain(|spare| {
            if spare.serial != PENDING && spare.serial <= completed {
                released.push((spare.buffer, spare.size));
                false
            } else {
                true
            }
        });
        drop(ring);
        let bytes = released.iter().map(|(_, size)| size).sum();
        for (buffer, _) in released {
            self.destroy_buffer(buffer);
        }
        bytes
    }

    pub(crate) fn upload_stats_impl(&self) -> zengpu_hal::UploadStats {
        let ring = self.staging.lock().unwrap();
        zengpu_hal::UploadStats::new(
            ring.submits.load(Ordering::Relaxed),
            ring.created.load(Ordering::Relaxed),
            self.write_waits.load(Ordering::Relaxed),
        )
    }

    pub(crate) fn write_textures_impl(&self, writes: &[TextureWrite<'_>]) -> Result<Point> {
        if writes.is_empty() {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                "write_textures needs at least one write".into(),
            )));
        }
        for write in writes {
            reject_packed(self.texture_format(write.texture)?)?;
        }
        let mut sizes = Vec::with_capacity(writes.len());
        for write in writes {
            sizes.push(self.check_write(write)?);
        }
        let total: u64 = sizes.iter().map(|s| s.next_multiple_of(RING_ALIGN)).sum();
        self.flush_queued_writes()?;
        let (staging, base, own_buffer) = self.stage(total)?;
        let submitted = self.fill_and_submit(writes, &sizes, (staging, base));
        let serial = submitted.as_ref().map_or(0, |(_, serial)| *serial);
        if own_buffer {
            let kept = self.staging.lock().unwrap().settle_spare(staging, serial);
            if !kept {
                self.destroy_buffer(staging);
            }
        } else {
            self.staging.lock().unwrap().settle(staging, base, serial);
        }
        let (point, _) = submitted?;
        for write in writes {
            self.mark_ready(write.texture, write.region);
        }
        Ok(point)
    }

    /// Copies `writes` into staging now and records them at the next flush.
    pub(crate) fn queue_texture_writes_impl(&self, writes: &[TextureWrite<'_>]) -> Result<()> {
        if writes.is_empty() {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                "queue_texture_writes needs at least one write".into(),
            )));
        }
        for write in writes {
            reject_packed(self.texture_format(write.texture)?)?;
        }
        let mut sizes = Vec::with_capacity(writes.len());
        for write in writes {
            sizes.push(self.check_write(write)?);
        }
        let total: u64 = sizes.iter().map(|s| s.next_multiple_of(RING_ALIGN)).sum();
        let (staging, base, own_buffer) = self.stage(total)?;
        let mut items = Vec::with_capacity(writes.len());
        let mut at = base;
        let mut filled = Ok(());
        for (write, size) in writes.iter().zip(&sizes) {
            filled = self.copy_rows_into(staging, at, write);
            if filled.is_err() {
                break;
            }
            items.push((write.texture, write.region, at));
            at += size.next_multiple_of(RING_ALIGN);
        }
        if let Err(error) = filled {
            self.settle_staging(staging, base, own_buffer, 0);
            return Err(error);
        }
        let full = {
            let mut queued = self.queued.lock().unwrap();
            queued.groups.push(QueuedGroup {
                staging,
                base,
                own_buffer,
                items,
            });
            queued.bytes += total;
            queued.bytes >= QUEUE_FLUSH_BYTES
        };
        if full {
            self.flush_queued_writes()?;
        }
        Ok(())
    }

    pub(super) fn settle_staging(
        &self,
        staging: BufferHandle,
        base: u64,
        own_buffer: bool,
        serial: u64,
    ) {
        if own_buffer {
            let kept = self.staging.lock().unwrap().settle_spare(staging, serial);
            if !kept {
                self.destroy_buffer(staging);
            }
        } else {
            self.staging.lock().unwrap().settle(staging, base, serial);
        }
    }

    /// Submits every queued write in one command buffer. `Point::DONE` when none waited.
    pub(crate) fn flush_queued_writes(&self) -> Result<Point> {
        // held until the submit is out: a thread whose writes another one took must not go first
        let _flushing = self.flushing.lock().unwrap();
        let queued = mem::take(&mut *self.queued.lock().unwrap());
        if queued.groups.is_empty() {
            return Ok(Point::DONE);
        }
        let mut initialized = HashSet::new();
        let mut recorded: Vec<(vk::Buffer, Vec<Placed>)> = Vec::with_capacity(queued.groups.len());
        let mut uses = Vec::with_capacity(queued.groups.len());
        let mut done = Vec::new();
        for group in &queued.groups {
            let Ok(staging_vk) = self.vk_buffer(group.staging) else {
                continue;
            };
            uses.push(group.staging.index());
            let mut placed = Vec::with_capacity(group.items.len());
            for &(texture, region, offset) in &group.items {
                // A texture destroyed since it was queued has nothing left to write.
                let (Ok(format), Ok((image, resting))) =
                    (self.texture_format(texture), self.image_of(texture))
                else {
                    continue;
                };
                placed.push(Placed {
                    image,
                    resting,
                    region,
                    format,
                    was_ready: batch_write_ready(
                        &mut initialized,
                        image,
                        region,
                        self.is_ready(texture, region),
                    ),
                    offset,
                    row_texels: packed_row_texels(format, region.width),
                });
                done.push((texture, region));
            }
            recorded.push((staging_vk, placed));
        }
        let graphics = self.inner.graphics;
        self.staging
            .lock()
            .unwrap()
            .submits
            .fetch_add(1, Ordering::Relaxed);
        let submitted = self.submit_transfer(&uses, |dev, cmd| {
            for (buffer, placed) in &recorded {
                record_buffer_to_images(dev, cmd, *buffer, placed, graphics);
            }
            Ok(())
        });
        let serial = submitted.as_ref().map_or(0, |(_, serial)| *serial);
        for group in &queued.groups {
            self.settle_staging(group.staging, group.base, group.own_buffer, serial);
        }
        let (point, _) = submitted?;
        for (texture, region) in done {
            self.mark_ready(texture, region);
        }
        Ok(point)
    }

    fn fill_and_submit(
        &self,
        writes: &[TextureWrite<'_>],
        sizes: &[u64],
        (staging, base): (BufferHandle, u64),
    ) -> Result<(Point, u64)> {
        let mut placed = Vec::with_capacity(writes.len());
        let mut initialized = HashSet::with_capacity(writes.len());
        let mut at = base;
        for (write, size) in writes.iter().zip(sizes) {
            self.copy_rows_into(staging, at, write)?;
            let format = self.texture_format(write.texture)?;
            let (image, resting) = self.image_of(write.texture)?;
            placed.push(Placed {
                image,
                resting,
                region: write.region,
                format,
                was_ready: batch_write_ready(
                    &mut initialized,
                    image,
                    write.region,
                    self.is_ready(write.texture, write.region),
                ),
                offset: at,
                row_texels: packed_row_texels(format, write.region.width),
            });
            at += size.next_multiple_of(RING_ALIGN);
        }
        let staging_vk = self.vk_buffer(staging)?;
        let graphics = self.inner.graphics;
        self.staging
            .lock()
            .unwrap()
            .submits
            .fetch_add(1, Ordering::Relaxed);
        self.submit_transfer(&[staging.index()], |dev, cmd| {
            record_buffer_to_images(dev, cmd, staging_vk, &placed, graphics);
            Ok(())
        })
    }

    pub(crate) fn copy_buffer_to_texture_impl(
        &self,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
        texture: TextureHandle,
        region: TextureRegion,
    ) -> Result<Point> {
        self.flush_queued_writes()?;
        let format = self.texture_format(texture)?;
        reject_packed(format)?;
        self.check_region(texture, region, vk::ImageUsageFlags::TRANSFER_DST)?;
        let row_texels = rows_in_texels(format, bytes_per_row, region.width)?;
        let span = span_bytes(format, region, bytes_per_row);
        self.check_buffer(buffer, offset, span, BufferUsage::TRANSFER_SRC)?;
        let (image, resting) = self.image_of(texture)?;
        let placed = [Placed {
            image,
            resting,
            region,
            format,
            was_ready: self.is_ready(texture, region),
            offset,
            row_texels,
        }];
        let vk_buffer = self.vk_buffer(buffer)?;
        let graphics = self.inner.graphics;
        let (point, _) = self.submit_transfer(&[buffer.index()], |dev, cmd| {
            let staged = barrier::buffer(
                vk_buffer,
                offset,
                span,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            // Earlier writers of the source range are unknown here, so the source stage stays broad.
            unsafe {
                barrier::submit(
                    dev,
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    &[],
                    &[staged],
                    &[],
                );
            }
            record_buffer_to_images(dev, cmd, vk_buffer, &placed, graphics);
            Ok(())
        })?;
        self.mark_ready(texture, region);
        Ok(point)
    }

    pub(crate) fn copy_texture_region_to_buffer_impl(
        &self,
        texture: TextureHandle,
        region: TextureRegion,
        buffer: BufferHandle,
        offset: u64,
        bytes_per_row: u32,
    ) -> Result<Point> {
        self.flush_queued_writes()?;
        let format = self.texture_format(texture)?;
        reject_packed(format)?;
        self.check_region(texture, region, vk::ImageUsageFlags::TRANSFER_SRC)?;
        let row_texels = rows_in_texels(format, bytes_per_row, region.width)?;
        let span = span_bytes(format, region, bytes_per_row);
        self.check_buffer(buffer, offset, span, BufferUsage::TRANSFER_DST)?;
        let (image, resting) = self.image_of(texture)?;
        let was_ready = self.is_ready(texture, region);
        let vk_buffer = self.vk_buffer(buffer)?;
        let graphics = self.inner.graphics;
        let (point, _) = self.submit_transfer(&[buffer.index()], |dev, cmd| {
            let from = if was_ready {
                resting
            } else {
                vk::ImageLayout::UNDEFINED
            };
            image_barrier(
                dev,
                cmd,
                image,
                subresource(region, format),
                (from, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                (
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                ),
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                ),
            );
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk_buffer,
                    &[buffer_image_copy(region, format, offset, row_texels)],
                );
            }
            // One call for the image back to its resting layout and the host read of the copy.
            let (image_users, image_access) = barrier::image_users(graphics);
            let (buffer_users, _) = barrier::buffer_users(graphics);
            let back = barrier::image(
                image,
                subresource(region, format),
                (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, resting),
                vk::AccessFlags::TRANSFER_READ,
                image_access,
            );
            let host = barrier::buffer(
                vk_buffer,
                offset,
                span,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::HOST_READ | vk::AccessFlags::MEMORY_READ,
            );
            unsafe {
                barrier::submit(
                    dev,
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    image_users | buffer_users | vk::PipelineStageFlags::HOST,
                    &[],
                    &[host],
                    &[back],
                );
            }
            Ok(())
        })?;
        self.mark_ready(texture, region);
        Ok(point)
    }

    /// Copies layers `0..layers` of every mip the two share, on the device. Growing a layered
    /// texture is a new, bigger one plus this copy.
    pub(crate) fn copy_texture_layers_impl(
        &self,
        src: TextureHandle,
        dst: TextureHandle,
        layers: u32,
    ) -> Result<Point> {
        self.flush_queued_writes()?;
        let invalid = |msg: String| GpuError::InvalidUsage(UsageError::BindingMismatch(msg));
        let (src_image, src_resting, dst_image, dst_resting, format, extent, mips) = {
            let textures = self.textures.lock().unwrap();
            let s = textures.get(src).ok_or_else(stale_texture)?;
            let d = textures.get(dst).ok_or_else(stale_texture)?;
            reject_packed(s.hal_format)?;
            for (usage, flag, needed) in [
                (s.usage, vk::ImageUsageFlags::TRANSFER_SRC, "TRANSFER_SRC"),
                (d.usage, vk::ImageUsageFlags::TRANSFER_DST, "TRANSFER_DST"),
            ] {
                if !usage.contains(flag) {
                    return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                        resource: "texture",
                        needed,
                    }));
                }
            }
            if src == dst {
                return Err(invalid("a layer copy needs two different textures".into()));
            }
            if s.hal_format != d.hal_format || s.extent != d.extent || s.depth != 1 || d.depth != 1
            {
                return Err(invalid(
                    "layer copies need the same format and size on both sides".into(),
                ));
            }
            if layers == 0 || layers > s.array_layers.min(d.array_layers) {
                return Err(invalid(format!(
                    "{layers} layers from textures of {} and {} layers",
                    s.array_layers, d.array_layers
                )));
            }
            let mips = s.mip_levels.min(d.mip_levels);
            if !(0..layers).all(|l| (0..mips).all(|m| s.is_ready(m, l))) {
                return Err(invalid("the source layers hold no texels yet".into()));
            }
            (
                s.image,
                s.resting,
                d.image,
                d.resting,
                s.hal_format,
                s.extent,
                mips,
            )
        };
        let aspect = copy_aspect(format);
        let range = vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: mips,
            base_array_layer: 0,
            layer_count: layers,
        };
        let graphics = self.inner.graphics;
        let (point, _) = self.submit_transfer(&[], |dev, cmd| {
            let wide = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            let before = [
                barrier::image(
                    src_image,
                    range,
                    (src_resting, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                    wide,
                    vk::AccessFlags::TRANSFER_READ,
                ),
                // Every copied subresource is overwritten, so what it held does not matter.
                barrier::image(
                    dst_image,
                    range,
                    (
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ),
                    wide,
                    vk::AccessFlags::TRANSFER_WRITE,
                ),
            ];
            let copies: Vec<vk::ImageCopy> = (0..mips)
                .map(|mip| {
                    let level = vk::ImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: layers,
                    };
                    vk::ImageCopy {
                        src_subresource: level,
                        dst_subresource: level,
                        extent: vk::Extent3D {
                            width: extent.width.checked_shr(mip).unwrap_or(0).max(1),
                            height: extent.height.checked_shr(mip).unwrap_or(0).max(1),
                            depth: 1,
                        },
                        ..Default::default()
                    }
                })
                .collect();
            let (users, access) = barrier::image_users(graphics);
            let after = [
                barrier::image(
                    src_image,
                    range,
                    (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, src_resting),
                    vk::AccessFlags::TRANSFER_READ,
                    access,
                ),
                barrier::image(
                    dst_image,
                    range,
                    (vk::ImageLayout::TRANSFER_DST_OPTIMAL, dst_resting),
                    vk::AccessFlags::TRANSFER_WRITE,
                    access,
                ),
            ];
            unsafe {
                barrier::submit(
                    dev,
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    &[],
                    &[],
                    &before,
                );
                dev.cmd_copy_image(
                    cmd,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
                barrier::submit(
                    dev,
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    users,
                    &[],
                    &[],
                    &after,
                );
            }
            Ok(())
        })?;
        for layer in 0..layers {
            for mip in 0..mips {
                self.mark_ready(
                    dst,
                    TextureRegion {
                        mip_level: mip,
                        layer,
                        ..TextureRegion::rect(0, 0, 1, 1)
                    },
                );
            }
        }
        Ok(point)
    }

    /// Bytes a write takes in staging, rows packed.
    fn check_write(&self, write: &TextureWrite<'_>) -> Result<u64> {
        let format = self.texture_format(write.texture)?;
        self.check_region(
            write.texture,
            write.region,
            vk::ImageUsageFlags::TRANSFER_DST,
        )?;
        if format.is_compressed() && !write.bytes_per_row.is_multiple_of(format.block_bytes()) {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!(
                    "rows of {} bytes are not whole {:?} blocks",
                    write.bytes_per_row, format
                ),
            )));
        }
        let row = format.row_bytes(write.region.width);
        let need = span_bytes(format, write.region, write.bytes_per_row);
        if u64::from(write.bytes_per_row) < row || (write.data.len() as u64) < need {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!(
                    "texture write of {}x{} texels needs rows of {row} bytes and {need} bytes of data, got rows of {} and {}",
                    write.region.width,
                    write.region.height,
                    write.bytes_per_row,
                    write.data.len()
                ),
            )));
        }
        Ok(row * u64::from(format.block_rows(write.region.height)))
    }

    fn check_region(
        &self,
        texture: TextureHandle,
        region: TextureRegion,
        needed: vk::ImageUsageFlags,
    ) -> Result<()> {
        let textures = self.textures.lock().unwrap();
        let tex = textures.get(texture).ok_or_else(stale_texture)?;
        region_in(tex, region, needed)
    }

    fn check_buffer(
        &self,
        buffer: BufferHandle,
        offset: u64,
        len: u64,
        usage: BufferUsage,
    ) -> Result<()> {
        let buffers = self.buffers.lock().unwrap();
        let buf = buffers
            .get(buffer)
            .ok_or_else(|| GpuError::Backend("stale buffer handle".into()))?;
        if !buf.usage.contains(usage) {
            return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                resource: "buffer",
                needed: if usage == BufferUsage::TRANSFER_SRC {
                    "TRANSFER_SRC"
                } else {
                    "TRANSFER_DST"
                },
            }));
        }
        if offset.checked_add(len).is_none_or(|end| end > buf.size) {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!("{len} bytes at {offset} run past a buffer of {}", buf.size),
            )));
        }
        Ok(())
    }

    pub(super) fn texture_format(&self, texture: TextureHandle) -> Result<Format> {
        let textures = self.textures.lock().unwrap();
        textures
            .get(texture)
            .map(|tex| tex.hal_format)
            .ok_or_else(stale_texture)
    }

    fn image_of(&self, texture: TextureHandle) -> Result<(vk::Image, vk::ImageLayout)> {
        let textures = self.textures.lock().unwrap();
        textures
            .get(texture)
            .map(|tex| (tex.image, tex.resting))
            .ok_or_else(stale_texture)
    }

    /// Whether the region holds texels: a partial write must keep the rest.
    fn is_ready(&self, texture: TextureHandle, region: TextureRegion) -> bool {
        let textures = self.textures.lock().unwrap();
        textures
            .get(texture)
            .is_some_and(|tex| tex.is_ready(region.mip_level, region.layer))
    }

    pub(super) fn mark_ready(&self, texture: TextureHandle, region: TextureRegion) {
        let mut textures = self.textures.lock().unwrap();
        if let Some(tex) = textures.get_mut(texture) {
            tex.mark_ready(region.mip_level, region.layer);
        }
    }

    /// Room for `len` bytes: in the ring, an idle overflow buffer, or a new allocation.
    /// The boolean marks overflow buffers, which are settled separately from ring spans.
    pub(super) fn stage(&self, len: u64) -> Result<(BufferHandle, u64, bool)> {
        self.reap()?;
        let completed = self.inner.serials.completed();
        let mut ring = self.staging.lock().unwrap();
        ring.reclaim(completed);
        if let Some((buffer, at)) = ring.place(len) {
            return Ok((buffer, at, false));
        }
        let wanted = len.next_power_of_two().max(RING_START);
        if wanted <= RING_MAX {
            // An idle block that did not fit grows; with every block busy, another one joins.
            let idle = ring.blocks.iter().position(|b| b.cursor.in_use.is_empty());
            let old_size = idle.map_or(0, |i| ring.blocks[i].size);
            let grown = match idle {
                Some(_) => wanted.max(old_size * 2).min(RING_MAX),
                None => wanted
                    .max(ring.blocks.iter().map(|b| b.size).max().unwrap_or(0) * 2)
                    .min(RING_MAX),
            };
            let room = idle.is_some() || ring.blocks.len() < BLOCKS_MAX;
            if room && ring.block_bytes() - old_size + grown <= BLOCKS_MAX_BYTES {
                let fresh = self.create_staging(grown)?;
                ring.created.fetch_add(1, Ordering::Relaxed);
                let block = Block {
                    buffer: fresh,
                    size: grown,
                    cursor: Cursor::default(),
                };
                match idle {
                    Some(i) => self.destroy_buffer(mem::replace(&mut ring.blocks[i], block).buffer),
                    None => ring.blocks.push(block),
                }
                let at = ring.place(len);
                debug_assert!(at.is_some(), "a fresh block holds the write");
                return Ok((fresh, at.map_or(0, |(_, at)| at), false));
            }
        }
        if let Some(buffer) = ring.take_spare(len, completed) {
            return Ok((buffer, 0, true));
        }
        let buffer = self.create_staging(len)?;
        ring.created.fetch_add(1, Ordering::Relaxed);
        let released = ring.make_spare_room(len, completed);
        if ring.can_keep_spare(len) {
            ring.spares.push(Spare {
                buffer,
                size: len,
                serial: PENDING,
            });
        }
        drop(ring);
        for old in released {
            self.destroy_buffer(old);
        }
        Ok((buffer, 0, true))
    }

    fn create_staging(&self, size: u64) -> Result<BufferHandle> {
        self.create_buffer(BufferDesc {
            size,
            usage: BufferUsage::TRANSFER_SRC,
            memory: MemoryUsage::Upload,
        })
    }

    fn copy_rows_into(
        &self,
        staging: BufferHandle,
        at: u64,
        write: &TextureWrite<'_>,
    ) -> Result<()> {
        let format = self.texture_format(write.texture)?;
        let row = format.row_bytes(write.region.width) as usize;
        let rows = format.block_rows(write.region.height) as usize;
        let pitch = write.bytes_per_row as usize;
        let buffers = self.buffers.lock().unwrap();
        let buf = buffers
            .get(staging)
            .ok_or_else(|| GpuError::Backend("staging buffer went away".into()))?;
        if buf.mapped.is_null() {
            return Err(GpuError::Backend(
                "staging buffer is not host visible".into(),
            ));
        }
        if pitch == row {
            // SAFETY: check_write validated the packed source length, and stage
            // reserved the destination span. Host input and staging do not alias.
            unsafe {
                copy_nonoverlapping(write.data.as_ptr(), buf.mapped.add(at as usize), row * rows);
            }
            return Ok(());
        }
        for y in 0..rows {
            let src = &write.data[y * pitch..y * pitch + row];
            // SAFETY: the span [at, at + rows * row) was reserved for this write, inside the buffer
            unsafe {
                copy_nonoverlapping(src.as_ptr(), buf.mapped.add(at as usize + y * row), row);
            }
        }
        Ok(())
    }

    fn vk_buffer(&self, buffer: BufferHandle) -> Result<vk::Buffer> {
        let buffers = self.buffers.lock().unwrap();
        buffers
            .get(buffer)
            .map(|b| b.buffer)
            .ok_or_else(|| GpuError::Backend("stale buffer handle".into()))
    }
}

pub(super) fn stale_texture() -> GpuError {
    GpuError::Backend("stale texture handle".into())
}

/// `region` lies inside `tex`, which has the `needed` usage.
pub(super) fn region_in(
    tex: &VulkanTexture,
    region: TextureRegion,
    needed: vk::ImageUsageFlags,
) -> Result<()> {
    if !tex.usage.contains(needed) {
        return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
            resource: "texture",
            needed: if needed == vk::ImageUsageFlags::TRANSFER_DST {
                "TRANSFER_DST"
            } else {
                "TRANSFER_SRC"
            },
        }));
    }
    let mip_w = tex
        .extent
        .width
        .checked_shr(region.mip_level)
        .unwrap_or(0)
        .max(1);
    let mip_h = tex
        .extent
        .height
        .checked_shr(region.mip_level)
        .unwrap_or(0)
        .max(1);
    let (bw, bh) = tex.hal_format.block_size();
    let aligned = region.x.is_multiple_of(bw)
        && region.y.is_multiple_of(bh)
        && (region.width.is_multiple_of(bw) || region.x.saturating_add(region.width) == mip_w)
        && (region.height.is_multiple_of(bh) || region.y.saturating_add(region.height) == mip_h);
    let inside = region.mip_level < tex.mip_levels
        && region.layer < tex.array_layers
        && region.width > 0
        && region.height > 0
        && region
            .x
            .checked_add(region.width)
            .is_some_and(|r| r <= mip_w)
        && region
            .y
            .checked_add(region.height)
            .is_some_and(|b| b <= mip_h);
    if inside && !aligned {
        Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
            "block formats need block-aligned regions".into(),
        )))
    } else if inside {
        Ok(())
    } else {
        Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
            format!(
                "region {region:?} is outside the {mip_w}x{mip_h} mip {} of a texture with {} mips and {} layers",
                region.mip_level, tex.mip_levels, tex.array_layers
            ),
        )))
    }
}

/// Row pitch in texels, for a buffer-image copy. Block formats count whole blocks.
fn rows_in_texels(format: Format, bytes_per_row: u32, width: u32) -> Result<u32> {
    let block = format.block_bytes();
    if !bytes_per_row.is_multiple_of(block) || u64::from(bytes_per_row) < format.row_bytes(width) {
        return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
            format!("rows of {bytes_per_row} bytes do not hold {width} texels of {format:?}"),
        )));
    }
    Ok(bytes_per_row / block * format.block_size().0)
}

/// Texels in one packed row, rounded up to whole blocks.
fn packed_row_texels(format: Format, width: u32) -> u32 {
    let bw = format.block_size().0;
    width.div_ceil(bw) * bw
}

/// Bytes from the region's first texel to its last, rows `bytes_per_row` apart.
fn span_bytes(format: Format, region: TextureRegion, bytes_per_row: u32) -> u64 {
    u64::from(format.block_rows(region.height).saturating_sub(1)) * u64::from(bytes_per_row)
        + format.row_bytes(region.width)
}

/// Packed depth/stencil can't be copied yet. Same limit as metal.
pub(super) fn reject_packed(format: Format) -> Result<()> {
    if format == Format::Depth24PlusStencil8 {
        return Err(GpuError::Unsupported(
            "vulkan: packed depth/stencil transfers".into(),
        ));
    }
    Ok(())
}

/// Aspect a copy of `format` touches. Packed formats never get here.
pub(super) fn copy_aspect(format: Format) -> vk::ImageAspectFlags {
    if format == Format::Depth32Float {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

pub(super) fn subresource(region: TextureRegion, format: Format) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: copy_aspect(format),
        base_mip_level: region.mip_level,
        level_count: 1,
        base_array_layer: region.layer,
        layer_count: 1,
    }
}

pub(super) fn buffer_image_copy(
    region: TextureRegion,
    format: Format,
    offset: u64,
    row_texels: u32,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: offset,
        buffer_row_length: row_texels,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: copy_aspect(format),
            mip_level: region.mip_level,
            base_array_layer: region.layer,
            layer_count: 1,
        },
        image_offset: vk::Offset3D {
            x: i32::try_from(region.x).unwrap_or(i32::MAX),
            y: i32::try_from(region.y).unwrap_or(i32::MAX),
            z: 0,
        },
        image_extent: vk::Extent3D {
            width: region.width,
            height: region.height,
            depth: 1,
        },
    }
}

/// Layout change for `range`. `src_stage` and `src_access` cover the work before it. Its users
/// after it come from the `barrier` scope.
fn image_barrier(
    dev: &Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    layouts: (vk::ImageLayout, vk::ImageLayout),
    (src_stage, src_access): (vk::PipelineStageFlags, vk::AccessFlags),
    (dst_stage, dst_access): (vk::PipelineStageFlags, vk::AccessFlags),
) {
    let change = barrier::image(image, range, layouts, src_access, dst_access);
    unsafe {
        barrier::submit(dev, cmd, src_stage, dst_stage, &[], &[], &[change]);
    }
}

/// Copies each span of `buffer` into its image region. Keeps texels around it if the subresource
/// had some.
fn record_buffer_to_images(
    dev: &Device,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    placed: &[Placed],
    graphics: bool,
) {
    for p in placed {
        let from = if p.was_ready {
            p.resting
        } else {
            vk::ImageLayout::UNDEFINED
        };
        image_barrier(
            dev,
            cmd,
            p.image,
            subresource(p.region, p.format),
            (from, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
            (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            ),
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            ),
        );
        unsafe {
            dev.cmd_copy_buffer_to_image(
                cmd,
                buffer,
                p.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[buffer_image_copy(
                    p.region,
                    p.format,
                    p.offset,
                    p.row_texels,
                )],
            );
        }
        let back = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, p.resting);
        let (users, access) = barrier::image_users(graphics);
        image_barrier(
            dev,
            cmd,
            p.image,
            subresource(p.region, p.format),
            back,
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            ),
            (users, access),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_aspect_follows_the_format() {
        assert_eq!(
            copy_aspect(Format::Depth32Float),
            vk::ImageAspectFlags::DEPTH
        );
        assert_eq!(copy_aspect(Format::Rgba8Unorm), vk::ImageAspectFlags::COLOR);
        assert_eq!(copy_aspect(Format::R32Float), vk::ImageAspectFlags::COLOR);
    }

    #[test]
    fn packed_depth_stencil_is_refused_before_any_copy() {
        assert!(reject_packed(Format::Depth24PlusStencil8).is_err());
        assert!(reject_packed(Format::Depth32Float).is_ok());
        assert!(reject_packed(Format::Rgba8Unorm).is_ok());
    }

    #[test]
    fn only_the_first_write_to_a_fresh_subresource_discards_contents() {
        let mut initialized = HashSet::new();
        let image = vk::Image::null();
        let base = TextureRegion::rect(0, 0, 2, 2);
        assert!(!batch_write_ready(&mut initialized, image, base, false));
        let other_region = TextureRegion::rect(2, 0, 2, 2);
        assert!(batch_write_ready(
            &mut initialized,
            image,
            other_region,
            false
        ));
        assert!(!batch_write_ready(
            &mut initialized,
            image,
            TextureRegion {
                mip_level: 1,
                ..base
            },
            false
        ));
        assert!(!batch_write_ready(
            &mut initialized,
            image,
            TextureRegion { layer: 1, ..base },
            false
        ));
        assert!(batch_write_ready(
            &mut initialized,
            image,
            TextureRegion { layer: 2, ..base },
            true
        ));
    }

    #[test]
    fn overflow_buffers_wait_for_completion_and_choose_the_smallest_fit() {
        let mut ring = StagingRing::default();
        let a = BufferHandle::from_parts(1, 0);
        let b = BufferHandle::from_parts(2, 0);
        ring.spares = vec![
            Spare {
                buffer: a,
                size: 1024,
                serial: 3,
            },
            Spare {
                buffer: b,
                size: 512,
                serial: 4,
            },
        ];
        assert_eq!(ring.take_spare(256, 2), None);
        assert_eq!(ring.take_spare(256, 4), Some(b));
        assert_eq!(ring.take_spare(256, 4), Some(a));
        assert_eq!(
            ring.take_spare(256, 4),
            None,
            "reserved buffers cannot be reused"
        );
        assert!(ring.settle_spare(b, 5));
        assert_eq!(ring.take_spare(256, 4), None, "GPU still reads the buffer");
        assert_eq!(ring.take_spare(256, 5), Some(b));
        assert!(ring.settle_spare(b, 0));
        assert_eq!(
            ring.take_spare(256, 5),
            Some(b),
            "failed writes return their buffer"
        );
        assert!(!ring.settle_spare(BufferHandle::from_parts(9, 0), 0));
    }

    #[test]
    fn a_full_spare_pool_can_adapt_to_larger_uploads_without_reusing_busy_buffers() {
        let mut ring = StagingRing {
            spares: (0..SPARE_MAX_BUFFERS)
                .map(|i| Spare {
                    buffer: BufferHandle::from_parts(i as u32, 0),
                    size: 16,
                    serial: if i == 0 { PENDING } else { 4 },
                })
                .collect(),
            ..Default::default()
        };
        assert!(
            ring.make_spare_room(1024, 3).is_empty(),
            "every buffer is busy"
        );
        assert_eq!(ring.spares.len(), SPARE_MAX_BUFFERS);
        let released = ring.make_spare_room(1024, 4);
        assert_eq!(released.len(), 1);
        assert_ne!(
            released[0],
            BufferHandle::from_parts(0, 0),
            "a reservation stays alive"
        );
        assert!(ring.can_keep_spare(1024));
        assert!(ring.make_spare_room(SPARE_MAX_BYTES + 1, 4).is_empty());
        let count = ring.spares.len();
        assert!(
            ring.make_spare_room(SPARE_MAX_BYTES, 4).is_empty(),
            "busy bytes prevent retaining this size"
        );
        assert_eq!(
            ring.spares.len(),
            count,
            "do not discard spares when replacement cannot fit"
        );
        ring.spares[0].serial = 4;
        assert_eq!(ring.make_spare_room(SPARE_MAX_BYTES, 4).len(), count);
        assert!(ring.can_keep_spare(SPARE_MAX_BYTES));
    }

    #[test]
    fn overflow_retention_is_bounded_by_bytes_and_buffer_count() {
        let mut ring = StagingRing::default();
        assert!(ring.can_keep_spare(SPARE_MAX_BYTES));
        assert!(!ring.can_keep_spare(SPARE_MAX_BYTES + 1));
        ring.spares.push(Spare {
            buffer: BufferHandle::from_parts(1, 0),
            size: SPARE_MAX_BYTES,
            serial: 0,
        });
        assert!(!ring.can_keep_spare(1));
        ring.spares = (0..SPARE_MAX_BUFFERS)
            .map(|i| Spare {
                buffer: BufferHandle::from_parts(i as u32, 0),
                size: 16,
                serial: 0,
            })
            .collect();
        assert!(!ring.can_keep_spare(16));
    }

    #[test]
    fn busy_ring_uploads_reuse_one_extra_block_and_keep_their_texels() {
        use crate::instance::VulkanInstance;
        use std::time::Duration;
        use zengpu_hal::{
            AdapterRequest, DeviceRequest, Format, GpuInstance, TexDim, TextureDesc, TextureUsage,
        };

        let _guard = crate::test_gpu_lock();
        let Ok(instance) = VulkanInstance::new() else {
            return;
        };
        let Some(adapter) = instance.request_adapter(AdapterRequest::default()) else {
            eprintln!("no Vulkan adapter; skipping overflow upload test");
            return;
        };
        let device = adapter.open(DeviceRequest::default()).expect("device");
        let native = device
            .as_any()
            .downcast_ref::<VulkanDevice>()
            .expect("Vulkan");
        let (staged, base, overflow) = native.stage(RING_START).expect("reserve whole ring");
        assert!(!overflow);
        assert_eq!(device.trim_memory(), 0, "a caller still fills the ring");
        let texture = device
            .create_texture(TextureDesc {
                width: 2,
                height: 2,
                depth: 1,
                format: Format::Rgba8Unorm,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_DST
                    | TextureUsage::TRANSFER_SRC,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })
            .expect("texture");
        let readback = device
            .create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .expect("readback");
        let mut first = None;
        for value in 1..=16 {
            let data = [value; 16];
            let mut padded = [0xFF; 20];
            padded[..8].copy_from_slice(&data[..8]);
            padded[12..].copy_from_slice(&data[8..]);
            let (upload, pitch): (&[u8], u32) = if value % 2 == 0 {
                (&padded, 12) // No trailing padding is required after the last row.
            } else {
                (&data, 8)
            };
            device
                .wait(
                    device
                        .write_textures(&[TextureWrite {
                            texture,
                            region: TextureRegion::rect(0, 0, 2, 2),
                            data: upload,
                            bytes_per_row: pitch,
                        }])
                        .expect("upload"),
                    Duration::from_secs(5),
                )
                .expect("upload done");
            {
                let ring = native.staging.lock().unwrap();
                assert_eq!(
                    ring.blocks.len(),
                    2,
                    "one extra block across repeated uploads"
                );
                assert_eq!(
                    *first.get_or_insert(ring.blocks[1].buffer),
                    ring.blocks[1].buffer
                );
            }
            device
                .wait(
                    device
                        .copy_texture_region_to_buffer(
                            texture,
                            TextureRegion::rect(0, 0, 2, 2),
                            readback,
                            0,
                            8,
                        )
                        .expect("copy"),
                    Duration::from_secs(5),
                )
                .expect("readback done");
            assert_eq!(device.read_buffer(readback, 0, 16).expect("pixels"), data);
        }
        native.staging.lock().unwrap().settle(staged, base, 0);
        let held = native.staging.lock().unwrap().block_bytes();
        assert_eq!(device.trim_memory(), held);
        {
            let ring = native.staging.lock().unwrap();
            assert!(ring.blocks.is_empty() && ring.spares.is_empty());
        }
        device
            .wait(
                device
                    .write_textures(&[TextureWrite {
                        texture,
                        region: TextureRegion::rect(0, 0, 2, 2),
                        data: &[42; 16],
                        bytes_per_row: 8,
                    }])
                    .expect("upload after trimming"),
                Duration::from_secs(5),
            )
            .expect("done");
        device.destroy_buffer(readback);
        device.destroy_texture(texture);
    }

    fn ring(size: u64) -> (Cursor, u64) {
        (Cursor::default(), size)
    }

    #[test]
    fn spans_come_back_once_their_work_is_done() {
        let (mut ring, size) = ring(100);
        let a = ring.place(40, size).expect("room");
        ring.take(a, 40, 1);
        let b = ring.place(40, size).expect("room");
        ring.take(b, 40, 2);
        assert_eq!((a, b), (0, 48), "aligned after the first");
        assert_eq!(ring.place(40, size), None, "no room while both are read");
        ring.reclaim(1);
        assert_eq!(ring.place(40, size), Some(0), "the first span came back");
        ring.reclaim(2);
        assert_eq!(ring.head, 0, "an idle ring starts over");
    }

    #[test]
    fn a_wrapped_ring_stops_at_its_oldest_span() {
        let (mut ring, size) = ring(100);
        ring.take(0, 40, 1);
        ring.take(48, 40, 2);
        ring.reclaim(1);
        let c = ring.place(30, size).expect("room at the start");
        assert_eq!(c, 0);
        ring.take(c, 30, 3);
        assert_eq!(
            ring.place(20, size),
            None,
            "only 16 bytes to the oldest span"
        );
        assert!(ring.place(10, size).is_some());
    }

    #[test]
    fn a_reserved_span_waits_for_its_submission() {
        let (mut ring, size) = ring(100);
        ring.take(0, 40, PENDING);
        ring.reclaim(5);
        assert_eq!(ring.in_use.len(), 1, "not reclaimed before it is settled");
        ring.settle(0, 3);
        ring.reclaim(5);
        assert!(ring.in_use.is_empty());
        assert_eq!(ring.place(90, size), Some(0));
    }

    #[test]
    fn spans_and_pitches_are_measured() {
        let region = TextureRegion::rect(0, 0, 3, 2);
        let rgba8 = Format::Rgba8Unorm;
        assert_eq!(span_bytes(rgba8, region, 64), 64 + 12);
        assert_eq!(rows_in_texels(rgba8, 64, 3).expect("fits"), 16);
        assert!(rows_in_texels(rgba8, 10, 3).is_err());
        assert!(rows_in_texels(rgba8, 66, 3).is_err());
    }

    #[test]
    fn block_rows_are_counted_in_blocks() {
        let bc1 = Format::Bc1RgbaUnorm;
        let region = TextureRegion::rect(0, 0, 5, 5);
        assert_eq!(packed_row_texels(bc1, 5), 8);
        assert_eq!(rows_in_texels(bc1, 16, 5).expect("two blocks"), 8);
        assert!(rows_in_texels(bc1, 8, 5).is_err());
        assert!(rows_in_texels(bc1, 12, 4).is_err(), "not whole blocks");
        assert_eq!(span_bytes(bc1, region, 16), 16 + 16);
    }

    #[test]
    fn queued_writes_share_one_submit_and_a_steady_pattern_allocates_nothing() {
        use crate::instance::VulkanInstance;
        use std::time::Duration;
        use zengpu_hal::{
            AdapterRequest, DeviceRequest, Format, GpuInstance, TexDim, TextureDesc, TextureUsage,
        };

        let _guard = crate::test_gpu_lock();
        let Ok(instance) = VulkanInstance::new() else {
            return;
        };
        let Some(adapter) = instance.request_adapter(AdapterRequest::default()) else {
            return;
        };
        let device = adapter.open(DeviceRequest::default()).expect("device");
        let desc = TextureDesc {
            width: 32,
            height: 32,
            depth: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST | TextureUsage::TRANSFER_SRC,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        };
        let textures: Vec<_> = (0..20)
            .map(|_| device.create_texture(desc).expect("texture"))
            .collect();
        let region = TextureRegion::rect(0, 0, 32, 32);
        let readback = device
            .create_buffer(BufferDesc {
                size: 32 * 32 * 4,
                usage: BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                memory: MemoryUsage::Readback,
            })
            .expect("readback");
        let mut after_warmup = None;
        for round in 0..6u8 {
            let data: Vec<Vec<u8>> = (0..20u8)
                .map(|i| vec![round.wrapping_mul(31).wrapping_add(i); 32 * 32 * 4])
                .collect();
            let before = device.upload_stats();
            for (texture, bytes) in textures.iter().zip(&data) {
                device
                    .queue_texture_writes(&[TextureWrite {
                        texture: *texture,
                        region,
                        data: bytes,
                        bytes_per_row: 128,
                    }])
                    .expect("queue");
            }
            assert_eq!(
                device.upload_stats().submits,
                before.submits,
                "nothing sent"
            );
            // The readback flushes what it must see.
            for (texture, bytes) in textures.iter().zip(&data) {
                device
                    .wait(
                        device
                            .copy_texture_region_to_buffer(*texture, region, readback, 0, 128)
                            .expect("copy"),
                        Duration::from_secs(5),
                    )
                    .expect("done");
                assert_eq!(
                    device.read_buffer(readback, 0, 4096).expect("pixels"),
                    *bytes
                );
            }
            assert_eq!(
                device.upload_stats().submits - before.submits,
                1,
                "twenty writes, one submit"
            );
            if round == 1 {
                after_warmup = Some(device.upload_stats().staging_buffers);
            }
        }
        assert_eq!(
            Some(device.upload_stats().staging_buffers),
            after_warmup,
            "steady uploads reuse their staging"
        );
        assert!(device.flush_texture_writes().expect("flush") == Point::DONE);
        device.destroy_buffer(readback);
        for texture in textures {
            device.destroy_texture(texture);
        }
    }

    #[test]
    fn a_thread_sees_its_queued_writes_while_others_flush() {
        use crate::instance::VulkanInstance;
        use std::thread;
        use std::time::Duration;
        use zengpu_hal::{
            AdapterRequest, DeviceRequest, Format, GpuInstance, TexDim, TextureDesc, TextureUsage,
        };

        let _guard = crate::test_gpu_lock();
        let Ok(instance) = VulkanInstance::new() else {
            return;
        };
        let Some(adapter) = instance.request_adapter(AdapterRequest::default()) else {
            return;
        };
        let device = adapter.open(DeviceRequest::default()).expect("device");
        let region = TextureRegion::rect(0, 0, 32, 32);
        let rounds = |thread: u8| {
            let texture = device
                .create_texture(TextureDesc {
                    width: 32,
                    height: 32,
                    depth: 1,
                    format: Format::Rgba8Unorm,
                    usage: TextureUsage::SAMPLED
                        | TextureUsage::TRANSFER_DST
                        | TextureUsage::TRANSFER_SRC,
                    samples: 1,
                    dimension: TexDim::D2,
                    mip_levels: 1,
                    array_layers: 1,
                })
                .expect("texture");
            let readback = device
                .create_buffer(BufferDesc {
                    size: 32 * 32 * 4,
                    usage: BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                    memory: MemoryUsage::Readback,
                })
                .expect("readback");
            for round in 0..200u8 {
                let data = vec![round.wrapping_mul(4).wrapping_add(thread); 32 * 32 * 4];
                device
                    .queue_texture_writes(&[TextureWrite {
                        texture,
                        region,
                        data: &data,
                        bytes_per_row: 128,
                    }])
                    .expect("queue");
                device
                    .wait(
                        device
                            .copy_texture_region_to_buffer(texture, region, readback, 0, 128)
                            .expect("copy"),
                        Duration::from_secs(5),
                    )
                    .expect("done");
                let got = device.read_buffer(readback, 0, 4096).expect("pixels");
                assert!(got == data, "thread {thread} round {round}");
            }
            device.destroy_buffer(readback);
            device.destroy_texture(texture);
        };
        thread::scope(|scope| {
            for thread in 0..4 {
                let rounds = &rounds;
                scope.spawn(move || rounds(thread));
            }
        });
    }
}
