//! `read_textures`: every region through one blit encoder into one pooled shared buffer.

use std::slice::from_raw_parts;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use metal::{Buffer, MTLBlitOption, MTLOrigin, MTLResourceOptions, MTLSize, Texture};
use objc::rc::autoreleasepool;
use zengpu_hal::{
    GpuError, GpuSubmission, GpuTextureReadback, MemoryUsage, ReadbackStats, Result, Submission,
    SubmissionStatus, TextureRead, TextureReadback, TextureUsage, UsageError,
};

use super::device::{MetalDevice, MetalSubmission};
use crate::transfer;

/// Idle staging kept for the next read.
const IDLE_MAX_BYTES: u64 = 256 << 20;
const IDLE_MAX_BUFFERS: usize = 8;
const SIZE_GRAIN: u64 = 64 << 10;
/// A multiple of every texel size, as the destination offset needs.
const REGION_ALIGN: u64 = 16;

#[derive(Default)]
pub(crate) struct ReadPool {
    idle: Mutex<Vec<Buffer>>,
    submits: AtomicU64,
    created: AtomicU64,
}

impl ReadPool {
    pub(crate) fn stats(&self) -> ReadbackStats {
        ReadbackStats::new(
            self.submits.load(Ordering::Relaxed),
            self.created.load(Ordering::Relaxed),
        )
    }

    /// Frees the idle buffers and returns their bytes.
    pub(crate) fn trim(&self) -> u64 {
        self.idle
            .lock()
            .map_or(0, |mut idle| idle.drain(..).map(|b| b.length()).sum())
    }

    /// The smallest idle buffer that holds `len`.
    fn reuse(&self, len: u64) -> Option<Buffer> {
        let mut idle = self.idle.lock().ok()?;
        let best = idle
            .iter()
            .enumerate()
            .filter(|(_, b)| b.length() >= len)
            .min_by_key(|(_, b)| b.length())
            .map(|(i, _)| i)?;
        Some(idle.remove(best))
    }

    fn give(&self, buffer: Buffer) {
        let Ok(mut idle) = self.idle.lock() else {
            return;
        };
        idle.push(buffer);
        while idle.len() > IDLE_MAX_BUFFERS
            || idle.iter().map(|b| b.length()).sum::<u64>() > IDLE_MAX_BYTES
        {
            idle.remove(0);
        }
    }
}

struct MetalTextureReadback {
    work: Submission,
    pool: Arc<ReadPool>,
    buffer: Buffer,
    /// Offset and length of each region.
    spans: Vec<(u64, usize)>,
}

impl GpuSubmission for MetalTextureReadback {
    fn cycle_id(&self) -> u64 {
        self.work.cycle_id()
    }

    fn poll(&self) -> Result<SubmissionStatus> {
        self.work.poll()
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        self.work.wait(timeout)
    }
}

impl GpuTextureReadback for MetalTextureReadback {
    fn region_count(&self) -> usize {
        self.spans.len()
    }

    fn bytes(&self, index: usize) -> Result<&[u8]> {
        let &(offset, len) = self.spans.get(index).ok_or_else(|| {
            GpuError::InvalidUsage(UsageError::BindingMismatch(format!(
                "metal: region {index} of a read of {}",
                self.spans.len()
            )))
        })?;
        self.work.wait(Duration::MAX)?;
        // SAFETY: a shared buffer holds the span, the blit that wrote it has completed, and the
        // buffer is not reused while `self` holds it.
        Ok(unsafe {
            from_raw_parts(
                self.buffer.contents().cast::<u8>().add(offset as usize),
                len,
            )
        })
    }
}

impl Drop for MetalTextureReadback {
    fn drop(&mut self) {
        // a pending buffer is left to its command buffer, which keeps it alive
        if matches!(self.work.poll(), Ok(SubmissionStatus::Complete)) {
            self.pool.give(self.buffer.clone());
        }
    }
}

struct Source {
    tex: Texture,
    read: TextureRead,
    layout: transfer::Layout,
    offset: u64,
}

impl MetalDevice {
    pub(crate) fn read_textures_impl(&self, reads: &[TextureRead]) -> Result<TextureReadback> {
        if reads.is_empty() {
            return Err(UsageError::BindingMismatch(
                "metal: read_textures needs at least one region".into(),
            )
            .into());
        }
        let mut sources = Vec::with_capacity(reads.len());
        let mut total = 0u64;
        for &read in reads {
            let (tex, desc) = self.texture(read.texture)?;
            if desc.format.is_compressed() {
                return Err(GpuError::Unsupported(format!(
                    "metal: reading back {:?} texels",
                    desc.format
                )));
            }
            let layout =
                transfer::texture_layout(&desc, read.region, 0, TextureUsage::TRANSFER_SRC, true)?;
            let offset = total.next_multiple_of(REGION_ALIGN);
            total = offset
                .checked_add(layout.image_bytes)
                .ok_or(GpuError::OutOfMemory(MemoryUsage::Readback))?;
            sources.push(Source {
                tex,
                read,
                layout,
                offset,
            });
        }
        if total > self.inner.device.max_buffer_length() {
            return Err(GpuError::OutOfMemory(MemoryUsage::Readback));
        }
        let pool = Arc::clone(&self.inner.read_pool);
        let buffer = pool.reuse(total).unwrap_or_else(|| {
            pool.created.fetch_add(1, Ordering::Relaxed);
            let size = total
                .next_multiple_of(SIZE_GRAIN)
                .min(self.inner.device.max_buffer_length());
            self.inner
                .device
                .new_buffer(size, MTLResourceOptions::StorageModeShared)
        });
        let cmd = self.inner.command_buffer();
        autoreleasepool(|| {
            let blit = cmd.new_blit_command_encoder();
            for source in &sources {
                let region = source.read.region;
                blit.copy_from_texture_to_buffer(
                    &source.tex,
                    u64::from(region.layer),
                    u64::from(region.mip_level),
                    MTLOrigin {
                        x: u64::from(region.x),
                        y: u64::from(region.y),
                        z: 0,
                    },
                    MTLSize::new(u64::from(region.width), u64::from(region.height), 1),
                    &buffer,
                    source.offset,
                    u64::from(source.layout.row_bytes),
                    source.layout.image_bytes,
                    MTLBlitOption::empty(),
                );
            }
            blit.end_encoding();
        });
        self.inner.commit(&cmd);
        pool.submits.fetch_add(1, Ordering::Relaxed);
        let spans = sources
            .iter()
            .map(|s| (s.offset, s.layout.image_bytes as usize))
            .collect();
        Ok(Box::new(MetalTextureReadback {
            work: MetalSubmission::boxed(&self.inner, vec![cmd]),
            pool,
            buffer,
            spans,
        }))
    }
}
