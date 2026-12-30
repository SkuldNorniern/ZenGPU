//! Host-cached staging of async reads, from a pool, and `read_textures`: many regions through one
//! submission and one staging buffer.

use std::collections::HashMap;
use std::result::Result as StdResult;
use std::slice::from_raw_parts;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use ash::vk;
use zengpu_hal::{
    GpuError, GpuTextureReadback, MemoryUsage, Pending, Point, ReadbackStats, Result, TextureRead,
    TextureReadback, TextureRegion, UsageError,
};

use super::submission::MainWork;
use super::transfer::{buffer_image_copy, region_in, reject_packed, stale_texture, subresource};
use super::{VulkanDevice, VulkanDeviceInner};
use crate::barrier;
use crate::swapchain::map_vk_err;

/// Idle staging kept for the next read.
const IDLE_MAX_BYTES: u64 = 256 << 20;
const IDLE_MAX_BUFFERS: usize = 8;
const SIZE_GRAIN: u64 = 64 << 10;
/// A multiple of every texel size, as `bufferOffset` needs.
const REGION_ALIGN: u64 = 16;

/// A persistently mapped transfer target.
struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    size: u64,
    coherent: bool,
    /// Main queue value of the last copy into it. Reusable once that is done.
    last: u64,
}

// SAFETY: owned handles and a mapping. Only the GPU writes it, and the host reads it after.
unsafe impl Send for Staging {}
// SAFETY: as above, shared access only reads.
unsafe impl Sync for Staging {}

impl Staging {
    fn new(inner: &VulkanDeviceInner, size: u64) -> Result<Self> {
        let dev = &inner.device;
        let (sharing_mode, families) = inner.sharing();
        let buffer = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(sharing_mode)
                    .queue_family_indices(families),
                None,
            )
        }
        .map_err(|e| map_vk_err("vkCreateBuffer (readback)", e))?;
        let reqs = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let memory_types = &inner.memory_properties.memory_types
            [..inner.memory_properties.memory_type_count as usize];
        let visible = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let cached = visible | vk::MemoryPropertyFlags::HOST_CACHED;
        let coherent = vk::MemoryPropertyFlags::HOST_COHERENT;
        // cached first, coherent or not: uncached host reads cost more than an invalidate
        let chosen = [cached | coherent, cached, visible | coherent]
            .into_iter()
            .find_map(|wanted| {
                (0u32..)
                    .zip(memory_types)
                    .find(|(i, t)| {
                        reqs.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(wanted)
                    })
                    .map(|(i, t)| (i, t.property_flags.contains(coherent)))
            });
        let allocated = chosen.and_then(|(memory_type_index, coherent)| {
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(memory_type_index);
            unsafe { dev.allocate_memory(&info, None) }
                .ok()
                .map(|memory| (memory, coherent))
        });
        let Some((memory, coherent)) = allocated else {
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(GpuError::OutOfMemory(MemoryUsage::Readback));
        };
        let mapped = unsafe {
            dev.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
                dev.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            })
        };
        match mapped {
            Ok(mapped) => Ok(Self {
                buffer,
                memory,
                mapped: mapped.cast(),
                size,
                coherent,
                last: 0,
            }),
            Err(e) => {
                unsafe {
                    dev.destroy_buffer(buffer, None);
                    dev.free_memory(memory, None);
                }
                Err(map_vk_err("readback staging", e))
            }
        }
    }

    fn destroy(self, inner: &VulkanDeviceInner) {
        unsafe {
            inner.device.unmap_memory(self.memory);
            inner.device.destroy_buffer(self.buffer, None);
            inner.device.free_memory(self.memory, None);
        }
    }
}

pub(super) struct ReadPool {
    inner: Arc<VulkanDeviceInner>,
    idle: Mutex<Vec<Staging>>,
    submits: AtomicU64,
    created: AtomicU64,
}

impl ReadPool {
    pub(super) fn new(inner: Arc<VulkanDeviceInner>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            idle: Mutex::new(Vec::new()),
            submits: AtomicU64::new(0),
            created: AtomicU64::new(0),
        })
    }

    pub(super) fn stats(&self) -> ReadbackStats {
        ReadbackStats::new(
            self.submits.load(Ordering::Relaxed),
            self.created.load(Ordering::Relaxed),
        )
    }

    /// How far the main queue is. Nothing more finishes on a lost device.
    fn done(&self) -> u64 {
        self.inner.reached(self.inner.timeline).unwrap_or(0)
    }

    /// The smallest finished buffer that holds `len`, else a new one.
    fn take(&self, len: u64) -> Result<Staging> {
        let done = self.done();
        {
            let mut idle = self.idle.lock().unwrap();
            let best = idle
                .iter()
                .enumerate()
                .filter(|(_, s)| s.last <= done && s.size >= len)
                .min_by_key(|(_, s)| s.size)
                .map(|(i, _)| i);
            if let Some(i) = best {
                return Ok(idle.remove(i));
            }
        }
        let staging = Staging::new(&self.inner, len.next_multiple_of(SIZE_GRAIN))?;
        self.created.fetch_add(1, Ordering::Relaxed);
        Ok(staging)
    }

    /// Takes a buffer back, dropping the oldest finished ones past the cap.
    fn give(&self, staging: Staging) {
        let done = self.done();
        let mut idle = self.idle.lock().unwrap();
        idle.push(staging);
        while idle.len() > IDLE_MAX_BUFFERS
            || idle.iter().map(|s| s.size).sum::<u64>() > IDLE_MAX_BYTES
        {
            let Some(oldest) = idle.iter().position(|s| s.last <= done) else {
                break;
            };
            idle.remove(oldest).destroy(&self.inner);
        }
    }

    /// Frees finished idle buffers and returns their bytes.
    pub(super) fn trim(&self) -> u64 {
        let done = self.done();
        let mut idle = self.idle.lock().unwrap();
        let (free, busy): (Vec<_>, Vec<_>) = idle.drain(..).partition(|s| s.last <= done);
        *idle = busy;
        free.into_iter()
            .map(|s| {
                let size = s.size;
                s.destroy(&self.inner);
                size
            })
            .sum()
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        // the device waited idle before it let go of the pool, and each read holds the pool
        if let Ok(idle) = self.idle.get_mut() {
            for staging in idle.drain(..) {
                staging.destroy(&self.inner);
            }
        }
    }
}

/// Staging a submitted copy writes. Back to its pool on drop, where it waits for the copy.
pub(super) struct Landing {
    work: MainWork,
    pool: Arc<ReadPool>,
    /// `Some` until drop.
    staging: Option<Staging>,
    invalidated: OnceLock<StdResult<(), vk::Result>>,
}

impl Landing {
    /// `len` bytes from `offset`, once the copy is done.
    pub(super) fn bytes(&self, offset: u64, len: usize) -> Result<&[u8]> {
        self.work.wait(Duration::MAX)?;
        let staging = self.staging.as_ref().ok_or(GpuError::DeviceLost)?;
        if !staging.coherent {
            self.invalidated
                .get_or_init(|| {
                    let range = vk::MappedMemoryRange::default()
                        .memory(staging.memory)
                        .size(vk::WHOLE_SIZE);
                    unsafe {
                        self.pool
                            .inner
                            .device
                            .invalidate_mapped_memory_ranges(&[range])
                    }
                })
                .map_err(|e| map_vk_err("vkInvalidateMappedMemoryRanges", e))?;
        }
        assert!(offset + len as u64 <= staging.size);
        // SAFETY: the range lies in the mapping, the GPU is done writing it, and the staging buffer
        // is not reused while `self` holds it.
        Ok(unsafe { from_raw_parts(staging.mapped.add(offset as usize), len) })
    }
}

impl Pending for Landing {
    fn is_done(&self) -> Result<bool> {
        self.work.is_done()
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        self.work.wait(timeout)
    }
}

impl Drop for Landing {
    fn drop(&mut self) {
        if let Some(staging) = self.staging.take() {
            self.pool.give(staging);
        }
    }
}

struct VulkanTextureReadback {
    landing: Landing,
    /// Offset and length of each region.
    spans: Vec<(u64, usize)>,
}

impl Pending for VulkanTextureReadback {
    fn is_done(&self) -> Result<bool> {
        self.landing.is_done()
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        self.landing.wait(timeout)
    }
}

impl GpuTextureReadback for VulkanTextureReadback {
    fn region_count(&self) -> usize {
        self.spans.len()
    }

    fn bytes(&self, index: usize) -> Result<&[u8]> {
        let &(offset, len) = self.spans.get(index).ok_or_else(|| {
            GpuError::InvalidUsage(UsageError::BindingMismatch(format!(
                "region {index} of a read of {}",
                self.spans.len()
            )))
        })?;
        self.landing.bytes(offset, len)
    }
}

struct Source {
    image: vk::Image,
    resting: vk::ImageLayout,
    was_ready: bool,
    range: vk::ImageSubresourceRange,
}

impl VulkanDevice {
    pub(super) fn read_textures_impl(&self, reads: &[TextureRead]) -> Result<TextureReadback> {
        if reads.is_empty() {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                "read_textures needs at least one region".into(),
            )));
        }
        // size and check everything before anything is allocated or submitted
        let (spans, total) = {
            let textures = self.textures.lock().unwrap();
            let mut spans = Vec::with_capacity(reads.len());
            let mut end = 0u64;
            for read in reads {
                let tex = textures.get(read.texture).ok_or_else(stale_texture)?;
                let format = tex.hal_format;
                reject_packed(format)?;
                if format.is_compressed() {
                    return Err(GpuError::Unsupported(format!(
                        "vulkan: reading back {format:?} texels"
                    )));
                }
                region_in(tex, read.region, vk::ImageUsageFlags::TRANSFER_SRC)?;
                let len = format.row_bytes(read.region.width) * u64::from(read.region.height);
                let offset = end.next_multiple_of(REGION_ALIGN);
                end = offset
                    .checked_add(len)
                    .filter(|&end| end <= isize::MAX as u64)
                    .ok_or(GpuError::OutOfMemory(MemoryUsage::Readback))?;
                spans.push((offset, len as usize));
            }
            (spans, end)
        };
        self.flush_queued_writes()?;
        let landing = self.land(total, |staging| {
            self.read_pool.submits.fetch_add(1, Ordering::Relaxed);
            self.submit_reads(reads, &spans, staging, total)
        })?;
        Ok(Box::new(VulkanTextureReadback { landing, spans }))
    }

    /// Staging of at least `len` bytes, which the work of `submit` writes. Takes table locks.
    pub(super) fn land(
        &self,
        len: u64,
        submit: impl FnOnce(vk::Buffer) -> Result<Point>,
    ) -> Result<Landing> {
        self.reap()?;
        let mut staging = self.read_pool.take(len)?;
        match submit(staging.buffer) {
            Ok(point) => {
                staging.last = point.value();
                Ok(Landing {
                    work: MainWork::new(&self.inner, point),
                    pool: Arc::clone(&self.read_pool),
                    staging: Some(staging),
                    invalidated: OnceLock::new(),
                })
            }
            Err(error) => {
                self.read_pool.give(staging);
                Err(error)
            }
        }
    }

    fn submit_reads(
        &self,
        reads: &[TextureRead],
        spans: &[(u64, usize)],
        buffer: vk::Buffer,
        total: u64,
    ) -> Result<Point> {
        // held through the submit, so a destroy on another thread cannot free an image first
        let mut textures = self.textures.lock().unwrap();
        let mut sources: Vec<Source> = Vec::new();
        let mut seen = HashMap::new();
        let mut copies: Vec<(vk::Image, Vec<vk::BufferImageCopy>)> = Vec::new();
        let mut copy_of = HashMap::new();
        for (read, &(offset, _)) in reads.iter().zip(spans) {
            let tex = textures.get(read.texture).ok_or_else(stale_texture)?;
            let TextureRegion {
                mip_level, layer, ..
            } = read.region;
            seen.entry((tex.image, mip_level, layer))
                .or_insert_with(|| {
                    sources.push(Source {
                        image: tex.image,
                        resting: tex.resting,
                        was_ready: tex.is_ready(mip_level, layer),
                        range: subresource(read.region, tex.hal_format),
                    });
                });
            let at = *copy_of.entry(tex.image).or_insert_with(|| {
                copies.push((tex.image, Vec::new()));
                copies.len() - 1
            });
            copies[at].1.push(buffer_image_copy(
                read.region,
                tex.hal_format,
                offset,
                read.region.width,
            ));
        }

        let graphics = self.inner.graphics;
        let submitted = self.submit_recorded(&[], |dev, cmd| {
            let wide = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            let before: Vec<_> = sources
                .iter()
                .map(|s| {
                    let from = if s.was_ready {
                        s.resting
                    } else {
                        vk::ImageLayout::UNDEFINED
                    };
                    barrier::image(
                        s.image,
                        s.range,
                        (from, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                        wide,
                        vk::AccessFlags::TRANSFER_READ,
                    )
                })
                .collect();
            let (image_users, image_access) = barrier::image_users(graphics);
            let back: Vec<_> = sources
                .iter()
                .map(|s| {
                    barrier::image(
                        s.image,
                        s.range,
                        (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, s.resting),
                        vk::AccessFlags::TRANSFER_READ,
                        image_access,
                    )
                })
                .collect();
            let host = barrier::buffer(
                buffer,
                0,
                total,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::HOST_READ,
            );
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
                for (image, regions) in &copies {
                    dev.cmd_copy_image_to_buffer(
                        cmd,
                        *image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffer,
                        regions,
                    );
                }
                barrier::submit(
                    dev,
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    image_users | vk::PipelineStageFlags::HOST,
                    &[],
                    &[host],
                    &back,
                );
            }
            Ok(())
        })?;
        // every subresource read is in its resting layout now
        for read in reads {
            if let Some(tex) = textures.get_mut(read.texture) {
                tex.mark_ready(read.region.mip_level, read.region.layer);
            }
        }
        Ok(submitted)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::MutexGuard;

    use zengpu_hal::{
        AdapterRequest, Bindings, BufferDesc, BufferUsage, ComputePipelineDesc, DeviceRequest,
        DispatchOp, Format, GpuDevice, GpuInstance, Op, TexDim, TextureDesc, TextureHandle,
        TextureUsage, TextureWrite, TimingDetail,
    };
    use zengpu_shader::{ZslShader, zsl_shader};

    use super::*;
    use crate::instance::VulkanInstance;

    fn device() -> Option<(Box<dyn GpuDevice>, MutexGuard<'static, ()>)> {
        let guard = crate::test_gpu_lock();
        let instance = VulkanInstance::new().ok()?;
        let adapter = instance.request_adapter(AdapterRequest::default())?;
        Some((adapter.open(DeviceRequest::default()).ok()?, guard))
    }

    fn plain() -> TextureUsage {
        TextureUsage::SAMPLED | TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST
    }

    fn desc(format: Format, usage: TextureUsage) -> TextureDesc {
        TextureDesc {
            width: 16,
            height: 16,
            depth: 1,
            format,
            usage,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 2,
            array_layers: 3,
        }
    }

    fn pattern(len: usize, seed: usize) -> Vec<u8> {
        // below 64, so float formats get no NaN
        (0..len).map(|i| ((i * 7 + seed) % 63) as u8).collect()
    }

    fn fill(dev: &dyn GpuDevice, texture: TextureHandle, format: Format, queued: bool) {
        for mip in 0..2 {
            for layer in 0..3 {
                let side = 16 >> mip;
                let row = format.row_bytes(side) as u32;
                let data = pattern((row * side) as usize, (mip * 3 + layer) as usize);
                let write = [TextureWrite {
                    texture,
                    region: TextureRegion {
                        mip_level: mip,
                        layer,
                        ..TextureRegion::rect(0, 0, side, side)
                    },
                    data: &data,
                    bytes_per_row: row,
                }];
                if queued {
                    dev.queue_texture_writes(&write).unwrap();
                } else {
                    dev.write_textures(&write).unwrap();
                }
            }
        }
    }

    fn read_one(dev: &dyn GpuDevice, read: TextureRead, format: Format) -> Vec<u8> {
        let row = format.row_bytes(read.region.width) as u32;
        let size = u64::from(row) * u64::from(read.region.height);
        let buffer = dev
            .create_buffer(BufferDesc {
                size,
                usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        dev.wait(
            dev.copy_texture_region_to_buffer(read.texture, read.region, buffer, 0, row)
                .unwrap(),
            Duration::MAX,
        )
        .unwrap();
        let bytes = dev.read_buffer(buffer, 0, size).unwrap();
        dev.destroy_buffer(buffer);
        bytes
    }

    #[test]
    fn a_batch_reads_what_single_reads_do_and_reuses_its_staging() {
        let Some((dev, _guard)) = device() else {
            return;
        };
        let dev = dev.as_ref();
        let formats = [
            Format::R8Unorm,
            Format::Rg8Unorm,
            Format::Rgba8Unorm,
            Format::R32Float,
            Format::Rgba32Float,
        ];
        let mut reads = Vec::new();
        let mut kinds = Vec::new();
        for format in formats {
            let texture = dev.create_texture(desc(format, plain())).unwrap();
            // queued, so the read below is what flushes them
            fill(dev, texture, format, true);
            let whole = TextureRegion::rect(0, 0, 16, 16);
            for region in [
                whole,
                TextureRegion::rect(3, 5, 7, 9),
                TextureRegion::rect(4, 4, 7, 9),
                TextureRegion {
                    mip_level: 1,
                    layer: 2,
                    ..TextureRegion::rect(1, 1, 5, 3)
                },
                TextureRegion { layer: 1, ..whole },
            ] {
                reads.push(TextureRead::new(texture, region));
                kinds.push(format);
            }
        }
        let batch = dev.read_textures(&reads).unwrap();
        assert_eq!(batch.region_count(), reads.len());
        for (i, (&read, &format)) in reads.iter().zip(&kinds).enumerate() {
            let single = read_one(dev, read, format);
            assert_eq!(batch.bytes(i).unwrap(), single, "region {i}");
            let mut copy = vec![0; single.len()];
            batch.read_into(i, &mut copy).unwrap();
            assert_eq!(copy, single);
            assert!(batch.read_into(i, &mut copy[1..]).is_err());
        }
        assert!(batch.bytes(reads.len()).is_err());
        drop(batch);
        let before = dev.readback_stats();
        for _ in 0..3 {
            dev.read_textures(&reads)
                .unwrap()
                .wait(Duration::MAX)
                .unwrap();
        }
        let after = dev.readback_stats();
        assert_eq!(after.submits, before.submits + 3);
        assert_eq!(after.staging_buffers, before.staging_buffers);
        // a live read keeps its staging to itself
        let held = dev.read_textures(&reads).unwrap();
        let other = dev.read_textures(&reads[..1]).unwrap();
        assert_eq!(
            dev.readback_stats().staging_buffers,
            after.staging_buffers + 1
        );
        assert_eq!(held.bytes(0).unwrap(), other.bytes(0).unwrap());
    }

    #[test]
    fn bad_reads_fail_without_a_submit() {
        let Some((dev, _guard)) = device() else {
            return;
        };
        let good = dev
            .create_texture(desc(Format::Rgba8Unorm, plain()))
            .unwrap();
        let unreadable = dev
            .create_texture(desc(
                Format::Rgba8Unorm,
                TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
            ))
            .unwrap();
        let whole = TextureRegion::rect(0, 0, 16, 16);
        let ok = TextureRead::new(good, whole);
        let mut bad = vec![
            TextureRead::new(good, TextureRegion::rect(1, 0, 16, 16)),
            TextureRead::new(good, TextureRegion::rect(0, 0, 0, 4)),
            TextureRead::new(
                good,
                TextureRegion {
                    mip_level: 2,
                    ..whole
                },
            ),
            TextureRead::new(good, TextureRegion { layer: 3, ..whole }),
            TextureRead::new(unreadable, whole),
        ];
        if dev.format_caps(Format::Bc1RgbaUnorm).sampled {
            let compressed = dev
                .create_texture(desc(Format::Bc1RgbaUnorm, plain()))
                .unwrap();
            bad.push(TextureRead::new(compressed, whole));
        }
        let gone = dev
            .create_texture(desc(Format::Rgba8Unorm, plain()))
            .unwrap();
        dev.destroy_texture(gone);
        bad.push(TextureRead::new(gone, whole));
        assert!(dev.read_textures(&[]).is_err());
        for read in bad {
            assert!(dev.read_textures(&[ok, read]).is_err(), "{read:?}");
        }
        assert_eq!(dev.readback_stats(), ReadbackStats::default());
    }

    #[test]
    fn a_copy_to_a_buffer_sees_queued_writes() {
        let Some((dev, _guard)) = device() else {
            return;
        };
        let dev = dev.as_ref();
        let texture = dev
            .create_texture(TextureDesc {
                mip_levels: 1,
                array_layers: 1,
                ..desc(Format::Rgba32Float, plain())
            })
            .unwrap();
        let data = [7u8; 16 * 16 * 16];
        dev.queue_texture_writes(&[TextureWrite {
            texture,
            region: TextureRegion::rect(0, 0, 16, 16),
            data: &data,
            bytes_per_row: 256,
        }])
        .unwrap();
        let buffer = dev
            .create_buffer(zengpu_hal::BufferDesc {
                size: data.len() as u64,
                usage: zengpu_hal::BufferUsage::READBACK | zengpu_hal::BufferUsage::TRANSFER_DST,
                memory: zengpu_hal::MemoryUsage::Readback,
            })
            .unwrap();
        dev.copy_texture_to_buffer(texture, buffer).unwrap();
        assert!(dev.read_buffer(buffer, 0, data.len() as u64).unwrap() == data);
        dev.destroy_buffer(buffer);
        dev.destroy_texture(texture);
    }

    #[test]
    fn a_read_sees_a_queued_write_and_an_earlier_timed_dispatch() {
        const PAINT: ZslShader = zsl_shader!(
            @workgroup_size(8, 8)
            kernel paint(src: image, dst: image, id: global_id) {
                let x = id.x
                let y = id.y
                dst.store(x, y, src.load(x, y).r * 2.0, 0.25, 0.5, 1.0)
            }
        );
        let Some((dev, _guard)) = device() else {
            return;
        };
        let dev = dev.as_ref();
        let usage = plain() | TextureUsage::STORAGE;
        let storage = TextureDesc {
            mip_levels: 1,
            array_layers: 1,
            ..desc(Format::Rgba32Float, usage)
        };
        let src = dev.create_texture(storage).unwrap();
        let dst = dev.create_texture(storage).unwrap();
        let data: Vec<u8> = [0.125f32; 16 * 16 * 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        dev.queue_texture_writes(&[TextureWrite {
            texture: src,
            region: TextureRegion::rect(0, 0, 16, 16),
            data: &data,
            bytes_per_row: 256,
        }])
        .unwrap();
        let shader = dev.create_shader(PAINT.spirv_desc().unwrap()).unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "main",
                block: [8, 8, 1],
            })
            .unwrap();
        let images = [src.index(), dst.index()];
        let op = Op::Dispatch(DispatchOp {
            pipeline,
            bindings: Bindings {
                images: &images,
                ..Default::default()
            },
            grid: [2, 2, 1],
        });
        let batch = dev.submit_timed(&[op, op], TimingDetail::PerOp).unwrap();
        // not waited on: the read has to order itself after the dispatch
        let read = dev
            .read_textures(&[TextureRead::new(dst, TextureRegion::rect(0, 0, 16, 16))])
            .unwrap();
        let texel: Vec<u8> = [0.25f32, 0.25, 0.5, 1.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(read.bytes(0).unwrap(), texel.repeat(16 * 16));

        batch.wait(Duration::MAX).unwrap();
        let times = batch.times().unwrap();
        assert_eq!(times.is_some(), dev.limits().timestamp_supported);
        if let Some(times) = times {
            assert_eq!(times.op_ns.len(), 2);
            let sum: u64 = times.op_ns.iter().sum();
            assert!(sum.abs_diff(times.total_ns) <= 2, "{times:?}");
        }
        let whole = dev.submit_timed(&[op], TimingDetail::Batch).unwrap();
        whole.wait(Duration::MAX).unwrap();
        if let Some(times) = whole.times().unwrap() {
            assert!(times.op_ns.is_empty());
        }
        let empty = dev.submit_timed(&[], TimingDetail::Batch).unwrap();
        assert_eq!(empty.times().unwrap(), None);
        drop((batch, whole, empty));
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
    }
}
