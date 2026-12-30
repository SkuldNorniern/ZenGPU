use super::*;
use crate::barrier;

/// Largest device-local host-visible heap treated as the legacy BAR aperture, not Resizable BAR
/// (which spans VRAM).
const SMALL_BAR_HEAP: u64 = 512 << 20;

impl VulkanDevice {
    pub fn context(&self) -> DeviceContext {
        DeviceContext::new(Arc::clone(&self.queues))
    }

    pub fn wait_idle(&self) -> Result<()> {
        self.queues.wait_idle()?;
        self.collect_garbage();
        Ok(())
    }

    pub(super) fn find_memory_type(
        &self,
        type_bits: u32,
        props: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let mem_props = &self.inner.memory_properties;
        (0..mem_props.memory_type_count).find(|&i| {
            type_bits & (1 << i) != 0
                && mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(props)
        })
    }

    /// Writes to buffers the host cannot map (device-local VRAM) through a temporary
    /// host-visible buffer.
    pub(super) fn staged_write(&self, dst: vk::Buffer, offset: u64, data: &[u8]) -> Result<()> {
        let graphics = self.inner.graphics;
        if data.len() as u64 <= INLINE_UPDATE_MAX
            && offset.is_multiple_of(4)
            && data.len().is_multiple_of(4)
        {
            return self.queues.run(|dev, cmd| {
                let (users, access) = barrier::buffer_users(graphics);
                let range = barrier::buffer(
                    dst,
                    offset,
                    data.len() as u64,
                    vk::AccessFlags::TRANSFER_WRITE,
                    access,
                );
                barrier::before_write(dev, cmd, dst, offset, data.len() as u64);
                unsafe {
                    dev.cmd_update_buffer(cmd, dst, offset, data);
                    barrier::submit(
                        dev,
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        users,
                        &[],
                        &[range],
                        &[],
                    );
                }
                Ok(())
            });
        }
        let mut slots = self.transfer_slots.lock().unwrap();
        let slots = transfer_slots(self, &mut slots, false, data.len() as u64)?;
        for (i, chunk) in data.chunks(STAGING_CHUNK as usize).enumerate() {
            let slot = &mut slots[i % 2];
            self.queues.wait(slot.last, Duration::MAX)?;
            unsafe { copy_nonoverlapping(chunk.as_ptr(), slot.mapped, chunk.len()) };
            let dst_offset = offset + (i as u64) * STAGING_CHUNK;
            let len = chunk.len() as u64;
            slot.last = self.queues.send(|dev, cmd| {
                let (users, access) = barrier::buffer_users(graphics);
                let range = barrier::buffer(
                    dst,
                    dst_offset,
                    len,
                    vk::AccessFlags::TRANSFER_WRITE,
                    access,
                );
                barrier::before_write(dev, cmd, dst, dst_offset, len);
                unsafe {
                    dev.cmd_copy_buffer(
                        cmd,
                        slot.buffer,
                        dst,
                        &[vk::BufferCopy {
                            src_offset: 0,
                            dst_offset,
                            size: len,
                        }],
                    );
                    barrier::submit(
                        dev,
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        users,
                        &[],
                        &[range],
                        &[],
                    );
                }
                Ok(())
            })?;
        }
        for slot in slots {
            self.queues.wait(slot.last, Duration::MAX)?;
        }
        Ok(())
    }

    pub(super) fn staged_read(&self, src: vk::Buffer, offset: u64, out: &mut [u8]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let mut slots = self.transfer_slots.lock().unwrap();
        let slots = transfer_slots(self, &mut slots, true, out.len() as u64)?;
        let total = out.len() as u64;
        let chunks = total.div_ceil(STAGING_CHUNK) as usize;
        let enqueue = |slot: &mut HostSlot, i: usize| -> Result<()> {
            let src_offset = offset + i as u64 * STAGING_CHUNK;
            let len = STAGING_CHUNK.min(total - i as u64 * STAGING_CHUNK);
            slot.last = self.queues.send(|dev, cmd| {
                // Earlier writers of the source range are unknown here, so the source stage stays broad.
                let range = barrier::buffer(
                    src,
                    src_offset,
                    len,
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
                unsafe {
                    barrier::submit(
                        dev,
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        &[],
                        &[range],
                        &[],
                    );
                    dev.cmd_copy_buffer(
                        cmd,
                        src,
                        slot.buffer,
                        &[vk::BufferCopy {
                            src_offset,
                            dst_offset: 0,
                            size: len,
                        }],
                    );
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier {
                            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                            dst_access_mask: vk::AccessFlags::HOST_READ,
                            ..Default::default()
                        }],
                        &[],
                        &[],
                    );
                }
                Ok(())
            })?;
            Ok(())
        };
        enqueue(&mut slots[0], 0)?;
        for (i, chunk) in out.chunks_mut(STAGING_CHUNK as usize).enumerate() {
            if i + 1 < chunks {
                enqueue(&mut slots[(i + 1) % 2], i + 1)?;
            }
            let slot = &slots[i % 2];
            self.queues.wait(slot.last, Duration::MAX)?;
            unsafe { copy_nonoverlapping(slot.mapped, chunk.as_mut_ptr(), chunk.len()) };
        }
        Ok(())
    }

    /// Memory types for a buffer of `size` bytes, best first.
    ///
    /// Without ReBAR the only device-local host-visible heap is the 256 MiB legacy aperture, often
    /// with a few MiB free (4.6 MiB on an RX 9060 XT under RADV). Large `CpuToGpu` buffers skip it.
    /// With ReBAR the heap spans VRAM.
    pub(super) fn memory_type_candidates(
        &self,
        type_bits: u32,
        usage: MemoryUsage,
        size: u64,
    ) -> Vec<u32> {
        let mem_props = &self.inner.memory_properties;
        if usage == MemoryUsage::Host {
            let wanted = memory_usage_to_vk(usage);
            let mut types: Vec<u32> = (0..mem_props.memory_type_count)
                .filter(|&i| {
                    let flags = mem_props.memory_types[i as usize].property_flags;
                    type_bits & (1 << i) != 0
                        && flags.contains(wanted)
                        && !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .collect();
            // Cached first, so the host reads its own buffers at memory speed.
            types.sort_by_key(|&i| {
                !mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_CACHED)
            });
            return types;
        }
        let mut candidates = Vec::with_capacity(2);
        if let Some(preferred) = self.find_memory_type(type_bits, memory_usage_to_vk(usage)) {
            let heap = mem_props.memory_heaps
                [mem_props.memory_types[preferred as usize].heap_index as usize];
            let flags = mem_props.memory_types[preferred as usize].property_flags;
            let small_bar = flags.contains(
                vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE,
            ) && heap.size <= SMALL_BAR_HEAP;
            if !(small_bar && size > heap.size / 16) {
                candidates.push(preferred);
            }
        }
        if let Some(fallback) =
            memory_usage_fallback(usage).and_then(|props| self.find_memory_type(type_bits, props))
            && !candidates.contains(&fallback)
        {
            candidates.push(fallback);
        }
        candidates
    }

    pub(super) fn memory_type_flags(&self, type_index: u32) -> vk::MemoryPropertyFlags {
        self.inner.memory_properties.memory_types[type_index as usize].property_flags
    }

    /// Pooled [`VulkanCommandList`], already recording.
    pub(crate) fn create_command_list_impl(&self) -> Result<VulkanCommandList> {
        let cmd = self.queues.pool(Lane::Main).acquire()?;
        Ok(VulkanCommandList::new(
            Arc::clone(&self.inner),
            Arc::clone(&self.queues),
            cmd,
            Arc::clone(&self.pipelines),
            Arc::clone(&self.render_targets),
            Arc::clone(&self.textures),
            Arc::clone(&self.buffers),
            Arc::clone(&self.query_pools),
            self.bindless.set,
            Arc::clone(&self.bindless.level_slots),
        ))
    }
}

impl VulkanDevice {
    pub(super) fn check_texel_bindings(
        &self,
        bindings: &Bindings<'_>,
        textures: &SlotMap<marker::Texture, VulkanTexture>,
        bound_textures: &[bool],
    ) -> Result<()> {
        for &idx in bindings.textures {
            if idx >= self.bindless.texture_capacity
                || textures.get_by_slot_index(idx).is_none()
                || !bound_textures[idx as usize]
            {
                return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                    format!("texture binding index {idx} is not live and bound"),
                )));
            }
        }
        for &idx in bindings.images {
            // Level-view slots map to their parent texture's slot.
            let owner = if idx < self.bindless.storage_capacity {
                Some(idx)
            } else {
                self.bindless.level_slots.lock().unwrap().owner(idx)
            };
            let texture = owner
                .and_then(|owner| textures.get_by_slot_index(owner))
                .ok_or_else(|| {
                    GpuError::InvalidUsage(UsageError::BindingMismatch(format!(
                        "image binding index {idx} is not a live texture"
                    )))
                })?;
            if !texture.usage.contains(vk::ImageUsageFlags::STORAGE) {
                return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                    resource: "bound image",
                    needed: "STORAGE",
                }));
            }
        }
        Ok(())
    }
}

/// Push-constant layout that ZSL kernels expect: buffers, textures, images, then scalars, 4
/// bytes each.
pub(crate) fn push_constants(
    bindings: &Bindings<'_>,
) -> Result<([u8; COMPUTE_PUSH_CONSTANT_BYTES], usize)> {
    let mut pc = [0u8; COMPUTE_PUSH_CONSTANT_BYTES];
    let mut pc_len = 0usize;
    let slots = bindings
        .buffers
        .iter()
        .chain(bindings.textures)
        .chain(bindings.images)
        .map(|v| v.to_ne_bytes());
    let scalars = bindings.scalars.iter().map(|scalar| match scalar {
        Scalar::U32(v) => v.to_ne_bytes(),
        Scalar::I32(v) => v.to_ne_bytes(),
        Scalar::F32(v) => v.to_bits().to_ne_bytes(),
    });
    for bytes in slots.chain(scalars) {
        if pc_len + 4 > pc.len() {
            return Err(GpuError::Dispatch(format!(
                "push constants exceed {} bytes",
                pc.len()
            )));
        }
        pc[pc_len..pc_len + 4].copy_from_slice(&bytes);
        pc_len += 4;
    }
    Ok((pc, pc_len))
}

/// Largest write sent inline with vkCmdUpdateBuffer (the Vulkan limit).
const INLINE_UPDATE_MAX: u64 = 65536;

const STAGING_CHUNK: u64 = 8 << 20;

/// A persistently mapped host-visible transfer buffer.
pub(crate) struct HostSlot {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    /// The last copy from or to it. The host waits for that before it touches the memory.
    last: Point,
}

/// Staging for buffers the host cannot map: two write-combined upload slots, two host-cached
/// readback slots, allocated only for the direction and chunk count needed. Kept after first
/// use: allocating and zeroing 8 MiB per transfer costs more than the transfer.
#[derive(Default)]
pub(crate) struct TransferSlots {
    upload: Vec<HostSlot>,
    readback: Vec<HostSlot>,
}

// SAFETY: raw handles and mapped pointers, used only under the device's transfer_slots mutex.
unsafe impl Send for TransferSlots {}

impl TransferSlots {
    /// Free every slot; the device must be idle.
    pub(crate) fn destroy(self, dev: &Device) {
        for slot in self.upload.into_iter().chain(self.readback) {
            slot.destroy(dev);
        }
    }
}

impl VulkanDevice {
    /// Submits without waiting. Errors as [`GraphicsDevice::submit_list`].
    pub(super) fn submit_list_impl(
        &self,
        mut list: VulkanCommandList,
        waits: &[Point],
    ) -> Result<Point> {
        self.flush_queued_writes()?;
        let recorded = list.take_error();
        self.reap()?;
        let point = list.submit(waits, None)?;
        recorded.map_or(Ok(point), Err)
    }

    /// Submits `list` and waits for it.
    #[cfg(test)]
    pub(crate) fn run_list(&self, list: VulkanCommandList) -> Result<()> {
        let point = self.submit_list_impl(list, &[])?;
        self.wait_point(point, Duration::MAX)
    }

    /// Releases idle synchronous buffer staging without waiting for an active transfer. Returns
    /// buffer capacities in bytes.
    pub(crate) fn trim_buffer_staging(&self) -> u64 {
        let Ok(mut slots) = self.transfer_slots.try_lock() else {
            return 0;
        };
        let done = self.queues.done();
        let idle = |slots: &mut TransferSlots| {
            let mut all = slots.upload.iter().chain(&slots.readback);
            all.all(|slot| Stamp::of(slot.last).reached_by(done))
        };
        let Some(slots) = slots.take_if(idle) else {
            return 0;
        };
        let bytes = (slots.upload.len() + slots.readback.len()) as u64 * STAGING_CHUNK;
        slots.destroy(&self.inner.device);
        bytes
    }
}

fn transfer_slots<'a>(
    device: &VulkanDevice,
    slots: &'a mut Option<TransferSlots>,
    readback: bool,
    bytes: u64,
) -> Result<&'a mut [HostSlot]> {
    let slots = slots.get_or_insert_with(TransferSlots::default);
    let direction = if readback {
        &mut slots.readback
    } else {
        &mut slots.upload
    };
    let needed = bytes.div_ceil(STAGING_CHUNK).min(2) as usize;
    while direction.len() < needed {
        // Keep successfully created slots if a later allocation fails. No GPU work
        // has been submitted yet, and the next transfer can reuse them.
        direction.push(HostSlot::new(device, readback)?);
    }
    // left open only by a transfer that failed half way
    for slot in &*direction {
        device.queues.wait(slot.last, Duration::MAX)?;
    }
    Ok(direction)
}

impl HostSlot {
    /// `readback` prefers host-cached memory, which the CPU reads far faster.
    fn new(device: &VulkanDevice, readback: bool) -> Result<Self> {
        let dev = &device.inner.device;
        let buffer = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo {
                    size: STAGING_CHUNK,
                    usage: vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| GpuError::Backend(format!("vkCreateBuffer (staging): {e}")))?;
        let reqs = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let type_index = readback
            .then(|| {
                device.find_memory_type(
                    reqs.memory_type_bits,
                    coherent | vk::MemoryPropertyFlags::HOST_CACHED,
                )
            })
            .flatten()
            .or_else(|| device.find_memory_type(reqs.memory_type_bits, coherent));
        let memory = type_index.and_then(|memory_type_index| {
            unsafe {
                dev.allocate_memory(
                    &vk::MemoryAllocateInfo {
                        allocation_size: reqs.size,
                        memory_type_index,
                        ..Default::default()
                    },
                    None,
                )
            }
            .ok()
        });
        let Some(memory) = memory else {
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(GpuError::OutOfMemory(MemoryUsage::Upload));
        };
        let mapped = unsafe {
            dev.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
                dev.map_memory(memory, 0, STAGING_CHUNK, vk::MemoryMapFlags::empty())
            })
        };
        match mapped {
            Ok(mapped) => Ok(Self {
                buffer,
                memory,
                mapped: mapped as *mut u8,
                last: Point::DONE,
            }),
            Err(e) => {
                unsafe {
                    dev.destroy_buffer(buffer, None);
                    dev.free_memory(memory, None);
                }
                Err(GpuError::Backend(format!("staging buffer: {e}")))
            }
        }
    }

    fn destroy(self, dev: &Device) {
        unsafe {
            dev.unmap_memory(self.memory);
            dev.destroy_buffer(self.buffer, None);
            dev.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod transfer_slot_tests {
    use super::*;
    use crate::instance::VulkanInstance;
    use zengpu_hal::{AdapterRequest, BufferDesc, DeviceRequest, GpuInstance};

    #[test]
    fn buffer_transfer_slots_grow_only_for_the_direction_and_chunks_used() {
        let _guard = crate::test_gpu_lock();
        let Ok(instance) = VulkanInstance::new() else {
            return;
        };
        let Some(adapter) = instance.request_adapter(AdapterRequest::default()) else {
            eprintln!("no Vulkan adapter; skipping transfer slot test");
            return;
        };
        let device = adapter.open(DeviceRequest::default()).expect("device");
        let native = device
            .as_any()
            .downcast_ref::<VulkanDevice>()
            .expect("Vulkan");
        // Empty reads must neither allocate nor enqueue a zero-size Vulkan copy.
        native
            .staged_read(vk::Buffer::null(), 0, &mut [])
            .expect("empty read");
        assert!(native.transfer_slots.lock().unwrap().is_none());
        let size = STAGING_CHUNK + 4;
        let buffer = device
            .create_buffer(BufferDesc {
                size,
                usage: BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::GpuOnly,
            })
            .expect("buffer");
        let raw = native
            .buffers
            .lock()
            .unwrap()
            .get(buffer)
            .expect("live buffer")
            .buffer;
        let data: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        // Force staging even on a device that exposes host-mappable GPU memory.
        native
            .staged_write(raw, 0, &data[..65540])
            .expect("small upload");
        let upload = {
            let slots = native.transfer_slots.lock().unwrap();
            let slots = slots.as_ref().expect("upload staging");
            assert_eq!((slots.upload.len(), slots.readback.len()), (1, 0));
            slots.upload[0].buffer
        };
        let mut back = vec![0; 65540];
        native
            .staged_read(raw, 0, &mut back)
            .expect("small readback");
        assert_eq!(back, data[..65540]);
        // a slot the GPU may still copy from stays
        let open = native.queues.pretend_work();
        native
            .transfer_slots
            .lock()
            .unwrap()
            .as_mut()
            .expect("slots")
            .upload[0]
            .last = open;
        assert_eq!(native.trim_buffer_staging(), 0);
        native.queues.pretend_done(open);
        {
            let slots = native.transfer_slots.lock().unwrap();
            let slots = slots.as_ref().expect("readback staging");
            assert_eq!((slots.upload.len(), slots.readback.len()), (1, 1));
        }
        native
            .staged_write(raw, 0, &data)
            .expect("two-chunk upload");
        back.resize(size as usize, 0);
        native
            .staged_read(raw, 0, &mut back)
            .expect("two-chunk readback");
        assert_eq!(back, data);
        {
            let slots = native.transfer_slots.lock().unwrap();
            let slots = slots.as_ref().expect("both directions");
            assert_eq!((slots.upload.len(), slots.readback.len()), (2, 2));
            assert_eq!(
                slots.upload[0].buffer, upload,
                "growth reuses the first slot"
            );
        }
        assert_eq!(device.trim_memory(), STAGING_CHUNK * 4);
        assert!(native.transfer_slots.lock().unwrap().is_none());
        native
            .staged_write(raw, 0, &data[..65540])
            .expect("upload after trim");
        assert_eq!(device.trim_memory(), STAGING_CHUNK);
        device.destroy_buffer(buffer);
    }
}
