use std::mem;

use super::*;
use crate::barrier;

/// Largest device-local host-visible heap treated as the legacy BAR aperture, not Resizable BAR
/// (which spans VRAM).
const SMALL_BAR_HEAP: u64 = 512 << 20;

#[cfg(test)]
static FORCED_RAW_WAIT_ERROR: Mutex<Option<vk::Result>> = Mutex::new(None);

impl VulkanDevice {
    pub fn context(&self) -> DeviceContext {
        DeviceContext::from_inner(Arc::clone(&self.inner))
    }

    pub fn wait_idle(&self) -> Result<()> {
        self.wait_idle_then(|| {})
    }

    /// `wait_idle` with `between` run after the serials it may complete are read, before the
    /// wait. Async submissions on a dedicated queue don't take `queue_lock`, so one can be
    /// numbered during the wait. Only serials read first were submitted before the wait.
    pub(crate) fn wait_idle_then(&self, between: impl FnOnce()) -> Result<()> {
        let idle_through = self.inner.serials.submitted();
        between();
        {
            let _queue = self.inner.queue_lock.lock().unwrap();
            unsafe {
                self.inner
                    .device
                    .device_wait_idle()
                    .map_err(|e| GpuError::Backend(format!("device_wait_idle: {e}")))?;
            }
            self.inner.serials.complete_all(idle_through);
        }
        self.drain_in_flight(idle_through);
        self.settle_reached()?;
        self.recover_raw_waits()?;
        self.reap_orphans();
        self.collect_garbage();
        Ok(())
    }

    /// Submits without waiting and returns its serial for [`Self::wait_serial`]. The queue runs
    /// work in order, so later submits and presents see it finished. Its command buffer and
    /// fence come back on a later `submit_list` or [`Self::wait_idle`].
    ///
    /// A command the list could not record, or a handle destroyed since, is returned as the
    /// error, after what was recorded is submitted. Resources the list recorded against stay
    /// alive until the work is done, even if destroyed before the submit.
    pub fn submit_list(&self, mut list: VulkanCommandList) -> Result<u64> {
        self.flush_queued_writes()?;
        let recorded = list.take_error();
        let uses = list.used_buffers();
        self.reap_in_flight()?;
        let cmd = list.take_cmd();
        let pool = Arc::clone(&list.pool);
        let ended = unsafe { self.inner.device.end_command_buffer(cmd) }
            .map_err(|e| map_vk_err("vkEndCommandBuffer", e));
        if let Err(error) = ended {
            pool.release(cmd);
            return Err(error);
        }
        let fence = match self.fence_pool.acquire() {
            Ok(fence) => fence,
            Err(error) => {
                pool.release(cmd);
                return Err(error);
            }
        };
        let locks = match list.lock_targets() {
            Ok(locks) => locks,
            Err(error) => {
                self.fence_pool.release(fence);
                pool.release(cmd);
                return Err(error);
            }
        };
        let pre = locks.fixup;
        let cmds = [pre.unwrap_or(cmd), cmd];
        let submit_info = vk::SubmitInfo {
            command_buffer_count: if pre.is_some() { 2 } else { 1 },
            p_command_buffers: cmds[usize::from(pre.is_none())..].as_ptr(),
            ..Default::default()
        };
        let submitted = {
            let _queue = self.inner.queue_lock.lock().unwrap();
            unsafe {
                self.inner
                    .device
                    .queue_submit(self.inner.queue, &[submit_info], fence)
            }
            .map_err(|e| map_vk_err("vkQueueSubmit", e))
            .map(|()| self.inner.serials.next())
        };
        match submitted {
            Ok(serial) => {
                locks.commit();
                self.lifetime.lock().unwrap().mark_used(&uses, serial);
                self.in_flight.lock().unwrap().push(RawSubmit {
                    cmd,
                    pre,
                    fence,
                    serial,
                    pool,
                });
                recorded.map_or(Ok(serial), Err)
            }
            Err(error) => {
                locks.abort();
                self.fence_pool.release(fence);
                pool.release(cmd);
                Err(error)
            }
        }
    }

    /// Blocks until the list `submit_list` gave `serial` for, and all before it, are done.
    pub fn wait_serial(&self, serial: u64) -> Result<()> {
        // registered under the in-flight lock, so a reap that recycles one of these fences
        // afterwards parks it until this wait is over
        let fences: Vec<vk::Fence> = {
            let pending = self.in_flight.lock().unwrap();
            self.fence_pool.begin_wait();
            pending
                .iter()
                .filter(|pending| pending.serial <= serial)
                .map(|pending| pending.fence)
                .collect()
        };
        let waited = if fences.is_empty() {
            Ok(())
        } else {
            unsafe {
                self.inner
                    .device
                    .wait_for_fences(&fences, true, u64::MAX)
                    .map_err(|e| map_vk_err("vkWaitForFences", e))
            }
        };
        self.fence_pool.end_wait();
        waited?;
        self.reap_in_flight()
    }

    /// Takes back finished lists from [`Self::submit_list`] without blocking.
    pub(super) fn reap_in_flight(&self) -> Result<()> {
        let mut pending = self.in_flight.lock().unwrap();
        let mut index = 0;
        while index < pending.len() {
            let status = unsafe { self.inner.device.get_fence_status(pending[index].fence) };
            match status {
                Ok(true) => {
                    let done = pending.swap_remove(index);
                    self.recycle_raw(done);
                }
                Ok(false) => index += 1,
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    let lost = pending.swap_remove(index);
                    self.abandon_raw(lost);
                    return Err(GpuError::DeviceLost);
                }
                Err(e) => return Err(map_vk_err("vkGetFenceStatus", e)),
            }
        }
        Ok(())
    }

    /// After the device is idle every list from [`Self::submit_list`] is done.
    pub(super) fn drain_in_flight(&self, through: u64) {
        // a list another thread submitted after the wait may still run: it stays for the reap
        let done: Vec<RawSubmit> = {
            let mut pending = self.in_flight.lock().unwrap();
            let (done, later) = mem::take(&mut *pending)
                .into_iter()
                .partition(|submit| submit.serial <= through);
            *pending = later;
            done
        };
        for pending in done {
            self.recycle_raw(pending);
        }
    }

    #[cfg(test)]
    pub(crate) fn in_flight_count(&self) -> usize {
        self.in_flight.lock().unwrap().len()
    }

    /// Blocks until the GPU finishes it. Errors as [`Self::submit_list`].
    pub fn submit_and_wait(&self, mut list: VulkanCommandList) -> Result<()> {
        self.flush_queued_writes()?;
        let recorded = list.take_error();
        let uses = list.used_buffers();
        let cmd = list.take_cmd();
        let pool = Arc::clone(&list.pool);
        let ended = unsafe { self.inner.device.end_command_buffer(cmd) }
            .map_err(|e| map_vk_err("vkEndCommandBuffer", e));
        if let Err(error) = ended {
            pool.release(cmd);
            return Err(error);
        }
        let fence = match self.fence_pool.acquire() {
            Ok(fence) => fence,
            Err(error) => {
                pool.release(cmd);
                return Err(error);
            }
        };
        let locks = match list.lock_targets() {
            Ok(locks) => locks,
            Err(error) => {
                self.fence_pool.release(fence);
                pool.release(cmd);
                return Err(error);
            }
        };
        let pre = locks.fixup;
        let cmds = [pre.unwrap_or(cmd), cmd];
        let submit_info = vk::SubmitInfo {
            command_buffer_count: if pre.is_some() { 2 } else { 1 },
            p_command_buffers: cmds[usize::from(pre.is_none())..].as_ptr(),
            ..Default::default()
        };
        let submitted = {
            let _queue = self.inner.queue_lock.lock().unwrap();
            unsafe {
                self.inner
                    .device
                    .queue_submit(self.inner.queue, &[submit_info], fence)
            }
            .map_err(|e| map_vk_err("vkQueueSubmit", e))
            .map(|()| self.inner.serials.next())
        };
        match submitted {
            Ok(serial) => {
                locks.commit();
                self.lifetime.lock().unwrap().mark_used(&uses, serial);
                self.finish_raw(RawSubmit {
                    cmd,
                    pre,
                    fence,
                    serial,
                    pool,
                })?;
                recorded.map_or(Ok(()), Err)
            }
            Err(error) => {
                locks.abort();
                self.fence_pool.release(fence);
                pool.release(cmd);
                Err(error)
            }
        }
    }

    /// Records a one-shot command buffer with `f` and waits for it to complete.
    ///
    /// For staging uploads and layout transitions.
    pub(crate) fn one_shot_submit<F>(&self, record: F) -> Result<()>
    where
        F: FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    {
        let pending = self.submit_raw(record)?;
        self.finish_raw(pending)
    }

    /// A command buffer of `pool`, filled by `record` and ended.
    pub(super) fn record<F>(&self, pool: &CmdListPool, record: F) -> Result<vk::CommandBuffer>
    where
        F: FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    {
        let cmd = pool.acquire()?;
        let recorded = record(&self.inner.device, cmd);
        let ended = unsafe { self.inner.device.end_command_buffer(cmd) }
            .map_err(|e| GpuError::Backend(format!("vkEndCommandBuffer: {e}")));
        match recorded.and(ended) {
            Ok(()) => Ok(cmd),
            Err(e) => {
                pool.release(cmd);
                Err(e)
            }
        }
    }

    /// Submits a one-shot command buffer without waiting.
    ///
    /// Completion never destroys deferred resources, so it is safe while resource
    /// tables are locked.
    pub(crate) fn submit_raw<F>(&self, record: F) -> Result<RawSubmit>
    where
        F: FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    {
        self.recover_raw_waits()?;
        let cmd = self.record(&self.cmd_list_pool, record)?;
        let fence = match self.fence_pool.acquire() {
            Ok(fence) => fence,
            Err(e) => {
                self.cmd_list_pool.release(cmd);
                return Err(e);
            }
        };
        let submit_info = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            ..Default::default()
        };
        let submitted = {
            let _queue = self.inner.queue_lock.lock().unwrap();
            unsafe {
                self.inner
                    .device
                    .queue_submit(self.inner.queue, &[submit_info], fence)
                    .map_err(|e| map_vk_err("vkQueueSubmit", e))
            }
            .map(|()| self.inner.serials.next())
        };
        match submitted {
            Ok(serial) => Ok(RawSubmit {
                cmd,
                pre: None,
                fence,
                serial,
                pool: Arc::clone(&self.cmd_list_pool),
            }),
            Err(e) => {
                self.fence_pool.release(fence);
                self.cmd_list_pool.release(cmd);
                Err(e)
            }
        }
    }

    pub(crate) fn finish_raw(&self, pending: RawSubmit) -> Result<()> {
        match self.wait_raw(&pending) {
            Ok(()) => {
                self.recycle_raw(pending);
                Ok(())
            }
            Err(GpuError::DeviceLost) => {
                self.abandon_raw(pending);
                Err(GpuError::DeviceLost)
            }
            Err(e) => {
                self.failed_raw.lock().unwrap().push(pending);
                Err(e)
            }
        }
    }

    fn wait_raw(&self, pending: &RawSubmit) -> Result<()> {
        if self.inner.serials.completed() >= pending.serial {
            return Ok(());
        }
        #[cfg(test)]
        if let Some(error) = FORCED_RAW_WAIT_ERROR.lock().unwrap().take() {
            return Err(map_vk_err("vkWaitForFences", error));
        }
        unsafe {
            self.inner
                .device
                .wait_for_fences(&[pending.fence], true, u64::MAX)
                .map_err(|e| map_vk_err("vkWaitForFences", e))
        }
    }

    fn recycle_raw(&self, pending: RawSubmit) {
        self.inner.serials.complete(pending.serial);
        self.fence_pool.release(pending.fence);
        pending.pool.release(pending.cmd);
        if let Some(pre) = pending.pre {
            pending.pool.release(pre);
        }
    }

    fn abandon_raw(&self, pending: RawSubmit) {
        // Device loss stops its work; unlike a transient host error it cannot
        // recover. Do not keep shared pool owners alive through device teardown.
        self.inner.lost.store(true, Ordering::Release);
        self.inner.serials.complete(pending.serial);
        unsafe { self.inner.device.destroy_fence(pending.fence, None) };
        pending.pool.release(pending.cmd);
        if let Some(pre) = pending.pre {
            pending.pool.release(pre);
        }
    }

    /// Does not touch resource tables or deferred frees: callers can hold their
    /// buffer-table / transfer-slot locks while establishing safe host access.
    pub(super) fn recover_raw_waits(&self) -> Result<()> {
        let mut pending = self.failed_raw.lock().unwrap();
        while let Some(work) = pending.last() {
            if let Err(error) = self.wait_raw(work) {
                if matches!(error, GpuError::DeviceLost) {
                    for work in pending.drain(..) {
                        self.abandon_raw(work);
                    }
                }
                return Err(error);
            }
            self.recycle_raw(pending.pop().expect("last entry exists"));
        }
        Ok(())
    }

    pub(crate) fn one_shot_submit_tracked<F>(
        &self,
        uses: &[u32],
        record: F,
    ) -> Result<(Submission, u64)>
    where
        F: FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    {
        self.reap_orphans();
        self.submit_tracked(uses, None, None, record)
    }

    /// Records `record` and submits it to the main queue, in turn with the video queue if `link`
    /// says so. Returns the submission and its serial.
    pub(super) fn submit_tracked<F>(
        &self,
        uses: &[u32],
        retained: Option<Arc<buffer_transfer::AsyncBuffer>>,
        link: Option<video::Link>,
        record: F,
    ) -> Result<(Submission, u64)>
    where
        F: FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    {
        let cmd = self.record(&self.cmd_list_pool, record)?;
        let fence = match self.fence_pool.acquire() {
            Ok(fence) => fence,
            Err(error) => {
                self.cmd_list_pool.release(cmd);
                return Err(error);
            }
        };
        let cmds = [cmd];
        let mut submit_info = vk::SubmitInfo::default().command_buffers(&cmds);
        let (timeline, wait, signal) = link.map_or(Default::default(), |link| {
            ([link.timeline], [link.wait], [link.signal])
        });
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait)
            .signal_semaphore_values(&signal);
        if link.is_some() {
            submit_info = submit_info
                .wait_semaphores(&timeline)
                .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])
                .signal_semaphores(&timeline)
                .push_next(&mut timeline_info);
        }
        let submitted = {
            let _queue = self.inner.queue_lock.lock().unwrap();
            unsafe {
                self.inner
                    .device
                    .queue_submit(self.inner.queue, &[submit_info], fence)
            }
            .map_err(|e| map_vk_err("vkQueueSubmit", e))
            .map(|()| self.inner.serials.next())
        };
        let serial = match submitted {
            Ok(serial) => serial,
            Err(e) => {
                self.fence_pool.release(fence);
                self.cmd_list_pool.release(cmd);
                return Err(e);
            }
        };
        self.lifetime.lock().unwrap().mark_used(uses, serial);

        let submission: Submission = Box::new(VulkanSubmission {
            serial,
            inner: Arc::clone(&self.inner),
            fence_pool: Arc::clone(&self.fence_pool),
            cmd_pool: Arc::clone(&self.cmd_list_pool),
            buffers: Arc::clone(&self.buffers),
            textures: Arc::clone(&self.textures),
            samplers: Arc::clone(&self.samplers),
            pipelines: Arc::clone(&self.pipelines),
            level_slots: Arc::clone(&self.bindless.level_slots),
            stand_in: Arc::clone(&self.stand_in),
            lifetime: Arc::clone(&self.lifetime),
            orphans: Arc::clone(&self.orphans),
            state: Mutex::new(VulkanSubmissionState {
                fence: Some(fence),
                cmd: Some(cmd),
                retained,
            }),
        });
        Ok((submission, serial))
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
            return self.one_shot_submit(|dev, cmd| {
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
        self.recover_raw_waits()?;
        let slots = transfer_slots(self, &mut slots, false, data.len() as u64)?;
        let mut in_flight: [Option<RawSubmit>; 2] = [None, None];
        let result = (|| {
            for (i, chunk) in data.chunks(STAGING_CHUNK as usize).enumerate() {
                let slot = &slots[i % 2];
                if let Some(pending) = in_flight[i % 2].take() {
                    self.finish_raw(pending)?;
                }
                unsafe { copy_nonoverlapping(chunk.as_ptr(), slot.mapped, chunk.len()) };
                let dst_offset = offset + (i as u64) * STAGING_CHUNK;
                let len = chunk.len() as u64;
                in_flight[i % 2] = Some(self.submit_raw(|dev, cmd| {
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
                })?);
            }
            Ok(())
        })();
        let drained = in_flight
            .into_iter()
            .flatten()
            .map(|pending| self.finish_raw(pending))
            .fold(Ok(()), Result::and);
        result.and(drained)
    }

    pub(super) fn staged_read(&self, src: vk::Buffer, offset: u64, out: &mut [u8]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let mut slots = self.transfer_slots.lock().unwrap();
        self.recover_raw_waits()?;
        let slots = transfer_slots(self, &mut slots, true, out.len() as u64)?;
        let total = out.len() as u64;
        let chunks = total.div_ceil(STAGING_CHUNK) as usize;
        let enqueue = |i: usize| -> Result<RawSubmit> {
            let slot = &slots[i % 2];
            let src_offset = offset + i as u64 * STAGING_CHUNK;
            let len = STAGING_CHUNK.min(total - i as u64 * STAGING_CHUNK);
            self.submit_raw(|dev, cmd| {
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
            })
        };
        let mut in_flight: [Option<RawSubmit>; 2] = [None, None];
        let result = (|| {
            in_flight[0] = Some(enqueue(0)?);
            for (i, chunk) in out.chunks_mut(STAGING_CHUNK as usize).enumerate() {
                if i + 1 < chunks {
                    in_flight[(i + 1) % 2] = Some(enqueue(i + 1)?);
                }
                if let Some(pending) = in_flight[i % 2].take() {
                    self.finish_raw(pending)?;
                }
                let slot = &slots[i % 2];
                unsafe { copy_nonoverlapping(slot.mapped, chunk.as_mut_ptr(), chunk.len()) };
            }
            Ok(())
        })();
        let drained = in_flight
            .into_iter()
            .flatten()
            .map(|pending| self.finish_raw(pending))
            .fold(Ok(()), Result::and);
        result.and(drained)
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
        let cmd = self.cmd_list_pool.acquire()?;
        Ok(VulkanCommandList::new(
            Arc::clone(&self.inner),
            Arc::clone(&self.cmd_list_pool),
            cmd,
            Arc::clone(&self.pipelines),
            Arc::clone(&self.render_targets),
            Arc::clone(&self.textures),
            Arc::clone(&self.buffers),
            Arc::clone(&self.query_pools),
            self.bindless.set,
            Arc::clone(&self.lifetime),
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

/// Makes compute and copy writes visible to the next reader: a later dispatch, a sampling render
/// pass, a copy, or the host.
///
/// # Safety
/// `cmd` must be recording on `dev`.
pub(super) unsafe fn hand_off(dev: &Device, cmd: vk::CommandBuffer, graphics: bool) {
    // Later users are buffers or images, so the stage set covers both. Access stays broad.
    let (buffer_stages, _) = barrier::buffer_users(graphics);
    let (image_stages, _) = barrier::image_users(graphics);
    let memory = vk::MemoryBarrier {
        src_access_mask: vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
        dst_access_mask: vk::AccessFlags::MEMORY_READ
            | vk::AccessFlags::MEMORY_WRITE
            | vk::AccessFlags::HOST_READ,
        ..Default::default()
    };
    unsafe {
        barrier::submit(
            dev,
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            buffer_stages | image_stages | vk::PipelineStageFlags::HOST,
            &[memory],
            &[],
            &[],
        );
    }
}

pub(crate) struct RawSubmit {
    cmd: vk::CommandBuffer,
    /// Layout fix-up buffer submitted ahead of `cmd`.
    pre: Option<vk::CommandBuffer>,
    fence: vk::Fence,
    serial: u64,
    pool: Arc<CmdListPool>,
}

/// Largest write sent inline with vkCmdUpdateBuffer (the Vulkan limit).
const INLINE_UPDATE_MAX: u64 = 65536;

const STAGING_CHUNK: u64 = 8 << 20;

/// A persistently mapped host-visible transfer buffer.
pub(crate) struct HostSlot {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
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
    /// Releases idle synchronous buffer staging without waiting for an active
    /// transfer or for a failed fence wait. Returns buffer capacities in bytes.
    pub(crate) fn trim_buffer_staging(&self) -> u64 {
        let Ok(mut slots) = self.transfer_slots.try_lock() else {
            return 0;
        };
        let Ok(pending) = self.failed_raw.try_lock() else {
            return 0;
        };
        if pending
            .iter()
            .any(|work| work.serial > self.inner.serials.completed())
        {
            return 0;
        }
        let Some(slots) = slots.take() else { return 0 };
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
) -> Result<&'a [HostSlot]> {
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
    fn a_lost_device_does_not_retain_raw_pool_owners() {
        let _guard = crate::test_gpu_lock();
        let Ok(instance) = VulkanInstance::new() else {
            return;
        };
        let Some(adapter) = instance.request_adapter(AdapterRequest::default()) else {
            return;
        };
        let device = adapter.open(DeviceRequest::default()).expect("device");
        let native = device
            .as_any()
            .downcast_ref::<VulkanDevice>()
            .expect("Vulkan");
        let work = native.submit_raw(|_, _| Ok(())).expect("submit");
        // Make the injected loss safe on real hardware without publishing the
        // completed serial: the error branch must still dispose of this work.
        unsafe {
            native
                .inner
                .device
                .wait_for_fences(&[work.fence], true, u64::MAX)
                .expect("GPU idle");
        }
        *FORCED_RAW_WAIT_ERROR.lock().unwrap() = Some(vk::Result::ERROR_DEVICE_LOST);
        assert!(matches!(native.finish_raw(work), Err(GpuError::DeviceLost)));
        assert!(native.failed_raw.lock().unwrap().is_empty());
        assert!(native.is_lost());
    }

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
        // A transient wait error must retain the live fence/command buffer and
        // prevent both slot reuse and mapped public buffer access until recovery.
        *FORCED_RAW_WAIT_ERROR.lock().unwrap() = Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        assert!(native.staged_write(raw, 0, &data[..65540]).is_err());
        assert_eq!(native.failed_raw.lock().unwrap().len(), 1);
        assert_eq!(
            native.trim_buffer_staging(),
            0,
            "failed waits still own staging"
        );
        *FORCED_RAW_WAIT_ERROR.lock().unwrap() = Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        assert!(device.write_buffer(buffer, 0, &[42; 4]).is_err());
        assert_eq!(native.failed_raw.lock().unwrap().len(), 1);
        native.recover_raw_waits().expect("retry the fence wait");
        assert!(native.failed_raw.lock().unwrap().is_empty());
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
