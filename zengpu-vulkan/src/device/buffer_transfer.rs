//! Async buffer writes and reads, through the staging pools textures use.

use super::readback::Landing;
use super::*;
use crate::barrier;
use zengpu_hal::{CompletedReadback, GpuReadback, Readback};

struct VulkanReadback {
    landing: Landing,
    skip: usize,
    len: usize,
}

impl Pending for VulkanReadback {
    fn is_done(&self) -> Result<bool> {
        self.landing.is_done()
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        self.landing.wait(timeout)
    }
}

impl GpuReadback for VulkanReadback {
    fn into_bytes(self: Box<Self>) -> Result<Vec<u8>> {
        let bytes = self.landing.bytes(self.skip as u64, self.len)?;
        let mut out = Vec::new();
        out.try_reserve_exact(self.len)
            .map_err(|_| GpuError::OutOfMemory(MemoryUsage::Readback))?;
        out.extend_from_slice(bytes);
        Ok(out)
    }

    fn read_into(self: Box<Self>, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.len {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!(
                    "readback has {} bytes, destination has {}",
                    self.len,
                    dst.len()
                ),
            )));
        }
        dst.copy_from_slice(self.landing.bytes(self.skip as u64, self.len)?);
        Ok(())
    }
}

fn copy_span(offset: u64, len: u64, size: u64) -> Result<(u64, u64, usize)> {
    let end = offset
        .checked_add(len)
        .filter(|&end| end <= size)
        .ok_or_else(|| {
            GpuError::InvalidUsage(UsageError::BindingMismatch(format!(
                "readback range {offset} + {len} exceeds buffer size {size}"
            )))
        })?;
    let start = offset & !3;
    let aligned_end = end.checked_add(3).map(|end| end & !3).ok_or_else(|| {
        GpuError::InvalidUsage(UsageError::BindingMismatch(
            "readback alignment overflow".into(),
        ))
    })?;
    let span = aligned_end - start;
    if span > isize::MAX as u64 {
        return Err(GpuError::OutOfMemory(MemoryUsage::Readback));
    }
    Ok((start, span, (offset - start) as usize))
}

impl VulkanDevice {
    /// Holds a blocking read or write back until the work that uses `buffer` is done. Mapped
    /// memory is touched right after. Other memory goes through a copy on the main queue, which
    /// follows what runs there without a wait. True if it waited.
    pub(super) fn settle_host_access(&self, buffer: BufferHandle) -> Result<bool> {
        let mapped = {
            let buffers = self.buffers.lock().unwrap();
            let buffer = buffers.get(buffer).ok_or_else(|| stale(buffer, &buffers))?;
            !buffer.mapped.is_null()
        };
        if mapped {
            self.wait_use(buffer.index())
        } else {
            self.wait_async_use(buffer.index())
        }
    }

    /// Copies `data` into staging and queues the copy into `target`, without
    /// waiting. A buffer the host maps is written straight away. Later submits see the data.
    pub(super) fn submit_write_buffer_impl(
        &self,
        target: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<Point> {
        self.reap()?;
        let (mapped, size) = {
            let buffers = self.buffers.lock().unwrap();
            let buffer = buffers.get(target).ok_or_else(|| stale(target, &buffers))?;
            (!buffer.mapped.is_null(), buffer.size)
        };
        let fits = offset
            .checked_add(data.len() as u64)
            .is_some_and(|end| end <= size);
        if !fits {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!(
                    "write of {} bytes at {offset} exceeds buffer size {size}",
                    data.len()
                ),
            )));
        }
        // a busy mapped target takes the queued copy, which runs after the work still reading it
        if data.is_empty() || (mapped && !self.slot_busy(target.index())) {
            self.write_buffer(target, offset, data)?;
            return Ok(Point::DONE);
        }
        let len = data.len() as u64;
        let (staging, at, own_buffer) = self.stage(len)?;
        let submitted = self.copy_staged(target, offset, data, (staging, at));
        let serial = submitted.as_ref().map_or(0, |(_, serial)| *serial);
        self.settle_staging(staging, at, own_buffer, serial);
        submitted.map(|(point, _)| point)
    }

    /// Fills the staging span at `staging` with `data` and queues its copy into `target`.
    fn copy_staged(
        &self,
        target: BufferHandle,
        offset: u64,
        data: &[u8],
        (staging, at): (BufferHandle, u64),
    ) -> Result<(Point, u64)> {
        let len = data.len() as u64;
        let (input, mapped) = {
            let buffers = self.buffers.lock().unwrap();
            let staged = buffers.get(staging).filter(|b| !b.mapped.is_null());
            staged
                .map(|b| (b.buffer, b.mapped))
                .ok_or_else(|| GpuError::Backend("upload memory is not host visible".into()))?
        };
        // SAFETY: the span [at, at + len) of this mapping is reserved for `data` until it settles,
        // which keeps the buffer too.
        unsafe {
            copy_nonoverlapping(data.as_ptr(), mapped.add(at as usize), data.len());
        }
        self.wait_async_use(target.index())?;
        let buffers = self.buffers.lock().unwrap();
        let output = buffers
            .get(target)
            .ok_or_else(|| stale(target, &buffers))?
            .buffer;
        let graphics = self.inner.graphics;
        self.submit_recorded(&[target.index(), staging.index()], None, |device, cmd| {
            let (users, access) = barrier::buffer_users(graphics);
            barrier::before_write(device, cmd, output, offset, len);
            let after =
                barrier::buffer(output, offset, len, vk::AccessFlags::TRANSFER_WRITE, access);
            unsafe {
                device.cmd_copy_buffer(
                    cmd,
                    input,
                    output,
                    &[vk::BufferCopy {
                        src_offset: at,
                        dst_offset: offset,
                        size: len,
                    }],
                );
                barrier::submit(
                    device,
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    users,
                    &[],
                    &[after],
                    &[],
                );
            }
            Ok(())
        })
    }

    pub(super) fn submit_read_buffer_impl(
        &self,
        source: BufferHandle,
        offset: u64,
        len: u64,
    ) -> Result<Readback> {
        // Validate before allocating. Recheck the full handle after allocation,
        // and keep the table locked through queue submission and lifetime tracking.
        let validate =
            |buffers: &SlotMap<marker::Buffer, VulkanBuffer>| -> Result<(u64, u64, usize)> {
                let buffer = buffers.get(source).ok_or_else(|| stale(source, buffers))?;
                if !buffer.usage.contains(BufferUsage::READBACK) {
                    return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                        resource: "buffer",
                        needed: "READBACK",
                    }));
                }
                copy_span(offset, len, buffer.size)
            };
        let (start, span, skip) = validate(&self.buffers.lock().unwrap())?;
        if len == 0 {
            return Ok(Box::new(CompletedReadback::new(Vec::new())));
        }
        let landing = self.land(span, |output| {
            self.wait_async_use(source.index())?;
            let buffers = self.buffers.lock().unwrap();
            validate(&buffers)?;
            let input = buffers.get(source).expect("source was validated").buffer;
            self.submit_recorded(&[source.index()], None, |device, cmd| {
                // Earlier writers of the source range are unknown here, so the source stage stays broad.
                let before = barrier::buffer(
                    input,
                    start,
                    span,
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
                let after = barrier::buffer(
                    output,
                    0,
                    span,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
                unsafe {
                    barrier::submit(
                        device,
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        &[],
                        &[before],
                        &[],
                    );
                    device.cmd_copy_buffer(
                        cmd,
                        input,
                        output,
                        &[vk::BufferCopy {
                            src_offset: start,
                            dst_offset: 0,
                            size: span,
                        }],
                    );
                    barrier::submit(
                        device,
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        &[],
                        &[after],
                        &[],
                    );
                }
                Ok(())
            })
        })?;
        Ok(Box::new(VulkanReadback {
            landing,
            skip,
            len: len as usize,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instance::VulkanInstance;
    use std::slice;
    use zengpu_hal::{AdapterRequest, BufferCopyOp, DeviceRequest, GpuInstance};

    fn device() -> Option<Box<dyn GpuDevice>> {
        let instance = VulkanInstance::new().ok()?;
        instance
            .request_adapter(AdapterRequest::default())?
            .open(DeviceRequest::default())
            .ok()
    }

    fn buffer(
        device: &dyn GpuDevice,
        size: u64,
        usage: BufferUsage,
        memory: MemoryUsage,
    ) -> BufferHandle {
        device
            .create_buffer(BufferDesc {
                size,
                usage,
                memory,
            })
            .unwrap()
    }

    #[test]
    fn readback_spans_align_copies_without_exposing_padding() {
        assert_eq!(copy_span(3, 5, 9).unwrap(), (0, 8, 3));
        assert_eq!(copy_span(8, 1, 9).unwrap(), (8, 4, 0));
        assert!(copy_span(8, 2, 9).is_err());
        assert!(copy_span(u64::MAX, 1, u64::MAX).is_err());
    }

    #[test]
    fn host_buffer_round_trips_through_device_memory() {
        let _guard = crate::test_gpu_lock();
        let Some(device) = device() else { return };
        let both = BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST | BufferUsage::READBACK;
        let host = buffer(&*device, 1 << 20, both, MemoryUsage::Host);
        let vram = buffer(&*device, 1 << 20, both, MemoryUsage::GpuOnly);
        let data: Vec<u8> = (0..1u32 << 20).map(|i| (i * 7) as u8).collect();
        device.write_buffer(host, 0, &data).unwrap();
        device
            .copy_buffer(BufferCopyOp::new(host, vram, 1 << 20))
            .unwrap();
        device.write_buffer(host, 0, &vec![0; 1 << 20]).unwrap();
        device
            .copy_buffer(BufferCopyOp::new(vram, host, 1 << 20))
            .unwrap();
        assert_eq!(device.read_buffer(host, 0, 1 << 20).unwrap(), data);
        if let Some((at, len)) = device.host_address(host) {
            // SAFETY: the buffer is alive and no device work is pending on it.
            let seen = unsafe { slice::from_raw_parts(at.as_ptr(), len) };
            assert_eq!(seen, &data[..]);
        }
        assert!(device.host_address(vram).is_none());
        device.destroy_buffer(host);
        device.destroy_buffer(vram);
    }

    #[test]
    fn async_reads_preserve_unaligned_ranges_and_validate_requests() {
        let _guard = crate::test_gpu_lock();
        let Some(device) = device() else { return };
        let source = buffer(&*device, 17, BufferUsage::READBACK, MemoryUsage::Upload);
        let data: Vec<u8> = (0..17).collect();
        device.write_buffer(source, 0, &data).unwrap();
        for (offset, len) in [(0u64, 17u64), (3, 5), (16, 1), (17, 0)] {
            let read = device.submit_read_buffer(source, offset, len).unwrap();
            assert_eq!(
                read.into_bytes().unwrap(),
                data[offset as usize..(offset + len) as usize]
            );
        }
        let read = device.submit_read_buffer(source, 1, 3).unwrap();
        let mut bytes = [0; 3];
        read.read_into(&mut bytes).unwrap();
        assert_eq!(bytes, [1, 2, 3]);
        assert!(device.submit_read_buffer(source, 16, 2).is_err());
        assert!(device.submit_read_buffer(source, u64::MAX, 1).is_err());
        let read = device.submit_read_buffer(source, 0, 4).unwrap();
        assert!(read.read_into(&mut [0; 3]).is_err());
        let forbidden = buffer(&*device, 4, BufferUsage::STORAGE, MemoryUsage::Upload);
        assert!(device.submit_read_buffer(forbidden, 0, 4).is_err());
        device.destroy_buffer(forbidden);
        device.destroy_buffer(source);
        assert!(device.submit_read_buffer(source, 0, 0).is_err());
    }

    #[test]
    fn async_read_observes_a_queued_producer_and_survives_source_destruction() {
        let _guard = crate::test_gpu_lock();
        let Some(device) = device() else { return };
        let input = buffer(&*device, 16, BufferUsage::TRANSFER_SRC, MemoryUsage::Upload);
        let output = buffer(
            &*device,
            16,
            BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
            MemoryUsage::GpuOnly,
        );
        let data: Vec<u8> = (40..56).collect();
        device.write_buffer(input, 0, &data).unwrap();
        let copy = Op::Copy(BufferCopyOp::new(input, output, 16));
        device.submit(Queue::Main, &[copy], &[]).unwrap();
        // Do not wait for the copy. A synchronous read currently rejects
        // this busy handle; the async path must enqueue after its GPU write.
        let read = device.submit_read_buffer(output, 3, 9).unwrap();
        device.destroy_buffer(input);
        device.destroy_buffer(output);
        assert_eq!(read.into_bytes().unwrap(), data[3..12]);
    }

    #[test]
    fn dropping_async_reads_keeps_staging_alive_until_completion() {
        let _guard = crate::test_gpu_lock();
        let Some(device) = device() else { return };
        let source = buffer(
            &*device,
            4 << 20,
            BufferUsage::READBACK,
            MemoryUsage::GpuOnly,
        );
        for _ in 0..16 {
            drop(device.submit_read_buffer(source, 1, (4 << 20) - 2).unwrap());
        }
        device.destroy_buffer(source);
        let native = device.as_any().downcast_ref::<VulkanDevice>().unwrap();
        native.wait_idle().unwrap();
        assert_eq!(native.points.last(Queue::Main), Point::DONE);
    }
}
