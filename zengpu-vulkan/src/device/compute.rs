//! Compute work and the points it ends at. Each lane signals its timeline semaphore with the
//! values of its points, so one counter read settles all that finished.

use std::hint::spin_loop;
use std::time::Instant;

use super::*;

/// One submission behind a point.
#[derive(Clone, Copy)]
pub(super) struct Work {
    serial: u64,
    cmd: vk::CommandBuffer,
}

/// Time a wait polls before it blocks. Waking from a block costs more than most small kernels.
const WAIT_SPIN: Duration = Duration::from_micros(100);

enum ResolvedOp {
    Copy {
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        len: u64,
    },
    Dispatch {
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        pc: [u8; COMPUTE_PUSH_CONSTANT_BYTES],
        pc_len: usize,
        grid: [u32; 3],
        /// Group counts read from here instead of `grid`.
        indirect: Option<(vk::Buffer, u64)>,
    },
    Timestamp {
        pool: vk::QueryPool,
        index: u32,
    },
}

impl Lane {
    /// Queue its points are on.
    fn queue(self) -> Queue {
        match self {
            Lane::Main => Queue::Main,
            Lane::Async => Queue::Compute,
        }
    }
}

impl VulkanDevice {
    fn cmd_pool(&self, lane: Lane) -> &CmdListPool {
        match (lane, &self.async_cmd_pool) {
            (Lane::Async, Some(pool)) => pool,
            _ => &self.cmd_list_pool,
        }
    }

    /// Takes back the command buffers of `point` and all before it. Needs no table lock.
    fn settle(&self, point: Point) -> bool {
        let work = self.points.settle(point);
        let Some(last) = work.last() else {
            return false;
        };
        let lane = match point.queue() {
            Queue::Main => Lane::Main,
            _ => Lane::Async,
        };
        for one in &work {
            self.cmd_pool(lane).release(one.cmd);
        }
        match lane {
            Lane::Main => self.inner.serials.complete(last.serial),
            Lane::Async => {
                for one in &work {
                    self.inner.serials.complete_async(one.serial);
                }
            }
        }
        true
    }

    fn reached(&self, timeline: vk::Semaphore) -> Result<u64> {
        match unsafe { self.inner.device.get_semaphore_counter_value(timeline) } {
            // what a driver may report once the device is gone
            Ok(u64::MAX) => Err(GpuError::DeviceLost),
            Ok(value) => Ok(value),
            Err(e) => Err(map_vk_err("vkGetSemaphoreCounterValue", e)),
        }
    }

    /// Settles every point the GPU has reached. True if there was one.
    pub(super) fn settle_reached(&self) -> Result<bool> {
        let mut any = false;
        for lane in [Lane::Main, Lane::Async] {
            if self.points.last(lane.queue()) == Point::DONE {
                continue;
            }
            let (_, _, timeline) = self.inner.lane(lane);
            let reached = self.reached(timeline)?;
            any |= self.settle(self.points.at(lane.queue(), reached));
        }
        Ok(any)
    }

    /// The last open point of `lane` whose serial is at most `serial`.
    fn point_before(&self, lane: Lane, serial: u64) -> Result<Option<Point>> {
        let last = self.points.last(lane.queue());
        let open = self.points.up_to(last)?;
        let count = open.partition_point(|work| work.serial <= serial);
        let later = (open.len() - count) as u64;
        Ok((count > 0).then(|| self.points.at(lane.queue(), last.value() - later)))
    }

    /// Waits for the async work that uses buffer slot `index`. What is left runs on the main
    /// queue, so a copy submitted there follows it. Takes table locks.
    pub(super) fn wait_async_use(&self, index: u32) -> Result<()> {
        if self.inner.async_lane.is_none() || self.points.last(Queue::Compute) == Point::DONE {
            return Ok(());
        }
        let used = self.lifetime.lock().unwrap().last_use(index);
        if let Some(serial) = used
            && let Some(point) = self.point_before(Lane::Async, serial)?
        {
            self.wait_point(point, Duration::MAX)?;
        }
        Ok(())
    }

    /// Waits for all work that uses buffer slot `index`, so the host may touch its memory. Takes
    /// table locks.
    pub(super) fn wait_use(&self, index: u32) -> Result<()> {
        if !self.slot_busy(index) {
            return Ok(());
        }
        self.wait_async_use(index)?;
        let used = self.lifetime.lock().unwrap().last_use(index);
        if let Some(serial) = used
            && let Some(point) = self.point_before(Lane::Main, serial)?
        {
            self.wait_point(point, Duration::MAX)?;
        }
        if self.slot_busy(index) {
            // used by a list, a frame or a transfer, which have no point: they end before this does
            self.one_shot_submit(|_, _| Ok(()))?;
        }
        Ok(())
    }

    /// For a device with no work left running: settles all, reached or not.
    pub(super) fn settle_all(&self) {
        for lane in [Lane::Main, Lane::Async] {
            self.settle(self.points.last(lane.queue()));
        }
    }

    pub(super) fn point_done(&self, point: Point) -> Result<bool> {
        if self.points.find(point)?.is_none() {
            return Ok(true);
        }
        if self.settle_reached()? {
            self.collect_garbage();
        }
        Ok(self.points.find(point)?.is_none())
    }

    pub(super) fn wait_point(&self, point: Point, timeout: Duration) -> Result<()> {
        if self.points.find(point)?.is_none() {
            return Ok(());
        }
        let lane = match point.queue() {
            Queue::Main => Lane::Main,
            _ => Lane::Async,
        };
        let (_, _, timeline) = self.inner.lane(lane);
        let start = Instant::now();
        while start.elapsed() < WAIT_SPIN.min(timeout) {
            if self.reached(timeline)? >= point.value() {
                if self.settle(point) {
                    self.collect_garbage();
                }
                return Ok(());
            }
            spin_loop();
        }
        let (semaphores, values) = ([timeline], [point.value()]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let timeout = VulkanSubmission::timeout_ns(timeout);
        match unsafe { self.inner.device.wait_semaphores(&info, timeout) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => return Err(GpuError::Timeout),
            Err(e) => return Err(map_vk_err("vkWaitSemaphores", e)),
        }
        if self.settle(point) {
            self.collect_garbage();
        }
        Ok(())
    }

    /// Submits `cmd` to `lane` after `waits`.
    fn submit_cmd(
        &self,
        lane: Lane,
        cmd: vk::CommandBuffer,
        waits: &[Point],
    ) -> Result<(Point, u64)> {
        let (queue, lock, timeline) = self.inner.lane(lane);
        let (mut wait_for, mut wait_values) = (Vec::new(), Vec::new());
        for &point in waits {
            // one queue already runs in order
            if self.points.find(point)?.is_some() && point.queue() != lane.queue() {
                let other = match lane {
                    Lane::Main => Lane::Async,
                    Lane::Async => Lane::Main,
                };
                wait_for.push(self.inner.lane(other).2);
                wait_values.push(point.value());
            }
        }
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_for.len()];
        let (cmds, signals) = ([cmd], [timeline]);
        let _queue = lock.lock().unwrap();
        let values = [self.points.next(lane.queue())];
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&values);
        let submit_info = vk::SubmitInfo::default()
            .command_buffers(&cmds)
            .wait_semaphores(&wait_for)
            .wait_dst_stage_mask(&stages)
            .signal_semaphores(&signals)
            .push_next(&mut timeline_info);
        unsafe {
            self.inner
                .device
                .queue_submit(queue, &[submit_info], vk::Fence::null())
        }
        .map_err(|e| map_vk_err("vkQueueSubmit", e))?;
        let serial = match lane {
            Lane::Main => self.inner.serials.next(),
            Lane::Async => self.inner.serials.next_async(),
        };
        Ok((self.points.push(lane.queue(), Work { serial, cmd }), serial))
    }

    pub(super) fn submit_ops(
        &self,
        queue: Queue,
        ops: &[Op<'_>],
        waits: &[Point],
    ) -> Result<Point> {
        self.flush_queued_writes()?;
        self.reap_orphans();
        if self.settle_reached()? {
            self.collect_garbage();
        }
        let lane = if queue == Queue::Main || self.inner.async_lane.is_none() {
            Lane::Main
        } else {
            Lane::Async
        };
        let graphics = lane == Lane::Main && self.inner.graphics;

        // held until the submit, so nothing named here is destroyed in between
        let buffers = self.buffers.lock().unwrap();
        let textures = self.textures.lock().unwrap();
        let bound_textures = self.bindless.bound_textures.lock().unwrap();
        let pipelines = self.pipelines.lock().unwrap();
        let _samplers = self.samplers.lock().unwrap();
        let query_pools = self.query_pools.lock().unwrap();
        let mut resolved = Vec::with_capacity(ops.len());

        for op in ops {
            match op {
                Op::Copy(copy) => {
                    let src = buffers
                        .get(copy.src)
                        .ok_or_else(|| stale(copy.src, &buffers))?;
                    let dst = buffers
                        .get(copy.dst)
                        .ok_or_else(|| stale(copy.dst, &buffers))?;
                    if copy.src == copy.dst {
                        return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                            "copy_buffer requires distinct source and destination buffers".into(),
                        )));
                    }
                    if !src.usage.contains(BufferUsage::TRANSFER_SRC) {
                        return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                            resource: "source buffer",
                            needed: "TRANSFER_SRC",
                        }));
                    }
                    if !dst.usage.contains(BufferUsage::TRANSFER_DST) {
                        return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                            resource: "destination buffer",
                            needed: "TRANSFER_DST",
                        }));
                    }
                    let src_end = copy.src_offset.checked_add(copy.len).ok_or_else(|| {
                        GpuError::InvalidUsage(UsageError::BindingMismatch(
                            "source copy range overflows u64".into(),
                        ))
                    })?;
                    let dst_end = copy.dst_offset.checked_add(copy.len).ok_or_else(|| {
                        GpuError::InvalidUsage(UsageError::BindingMismatch(
                            "destination copy range overflows u64".into(),
                        ))
                    })?;
                    if src_end > src.size || dst_end > dst.size {
                        return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                            format!(
                                "copy ranges src {}..{src_end}/{} dst {}..{dst_end}/{}",
                                copy.src_offset, src.size, copy.dst_offset, dst.size
                            ),
                        )));
                    }
                    resolved.push(ResolvedOp::Copy {
                        src: src.buffer,
                        src_offset: copy.src_offset,
                        dst: dst.buffer,
                        dst_offset: copy.dst_offset,
                        len: copy.len,
                    });
                }
                Op::Timestamp { pool, index } => {
                    let query_pool = query_pools
                        .get(*pool)
                        .ok_or_else(|| GpuError::Backend("stale query pool handle".to_string()))?;
                    if *index >= query_pool.count {
                        return Err(GpuError::Backend(format!(
                            "timestamp index {index} is outside a pool of {}",
                            query_pool.count
                        )));
                    }
                    resolved.push(ResolvedOp::Timestamp {
                        pool: query_pool.pool,
                        index: *index,
                    });
                }
                Op::Dispatch(_) | Op::DispatchIndirect(_) => {
                    let (pipeline_handle, bindings, grid, indirect) = match op {
                        Op::Dispatch(op) => (op.pipeline, op.bindings, op.grid, None),
                        Op::DispatchIndirect(op) => {
                            let args = buffers
                                .get(op.args)
                                .ok_or_else(|| stale(op.args, &buffers))?;
                            if !args.usage.contains(BufferUsage::INDIRECT) {
                                return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                                    resource: "indirect dispatch arguments",
                                    needed: "INDIRECT",
                                }));
                            }
                            let fits = op.offset.is_multiple_of(4)
                                && op
                                    .offset
                                    .checked_add(12)
                                    .is_some_and(|end| end <= args.size);
                            if !fits {
                                return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                                    format!(
                                        "indirect dispatch arguments at {} do not fit {} bytes, 4 aligned",
                                        op.offset, args.size
                                    ),
                                )));
                            }
                            (
                                op.pipeline,
                                op.bindings,
                                [1, 1, 1],
                                Some((args.buffer, op.offset)),
                            )
                        }
                        _ => unreachable!(),
                    };
                    let op = DispatchOp {
                        pipeline: pipeline_handle,
                        bindings,
                        grid,
                    };
                    if op.grid.contains(&0)
                        || op
                            .grid
                            .iter()
                            .zip(self.inner.limits.max_dispatch_size)
                            .any(|(requested, limit)| *requested > limit)
                    {
                        return Err(GpuError::Dispatch(format!(
                            "invalid dispatch grid {:?}; device limit {:?}",
                            op.grid, self.inner.limits.max_dispatch_size
                        )));
                    }
                    for &idx in op.bindings.buffers {
                        let buffer = buffers.get_by_slot_index(idx).ok_or_else(|| {
                            GpuError::InvalidUsage(UsageError::BindingMismatch(format!(
                                "buffer binding index {idx} is not live"
                            )))
                        })?;
                        if idx >= self.bindless.buffer_capacity {
                            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                                format!("buffer binding index {idx} exceeds bindless capacity"),
                            )));
                        }
                        if !buffer.usage.contains(BufferUsage::STORAGE) {
                            return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                                resource: "bound buffer",
                                needed: "STORAGE",
                            }));
                        }
                    }
                    self.check_texel_bindings(&op.bindings, &textures, &bound_textures)?;
                    let (pipeline, layout) = match pipelines
                        .get(op.pipeline)
                        .ok_or_else(|| GpuError::Dispatch("stale pipeline handle".to_string()))?
                    {
                        VulkanPipeline::Compute { layout, pipeline } => (*pipeline, *layout),
                        VulkanPipeline::Graphics { .. } => {
                            return Err(GpuError::Dispatch(
                                "dispatch called with a graphics pipeline handle".into(),
                            ));
                        }
                    };
                    let (pc, pc_len) = dispatch::push_constants(&op.bindings)?;
                    resolved.push(ResolvedOp::Dispatch {
                        pipeline,
                        layout,
                        pc,
                        pc_len,
                        grid: op.grid,
                        indirect,
                    });
                }
                _ => return Err(GpuError::Unsupported("vulkan: unknown op".into())),
            }
        }

        let bindless_set = self.bindless.set;
        let cmd = self.record(self.cmd_pool(lane), |dev, cmd| {
            let mut bound = vk::Pipeline::null();
            unsafe {
                for (index, op) in resolved.iter().enumerate() {
                    if index != 0 {
                        between(dev, cmd, &resolved[index - 1], op);
                    }
                    match op {
                        ResolvedOp::Copy {
                            src,
                            src_offset,
                            dst,
                            dst_offset,
                            len,
                        } => {
                            if *len != 0 {
                                dev.cmd_copy_buffer(
                                    cmd,
                                    *src,
                                    *dst,
                                    &[vk::BufferCopy {
                                        src_offset: *src_offset,
                                        dst_offset: *dst_offset,
                                        size: *len,
                                    }],
                                );
                            }
                        }
                        ResolvedOp::Dispatch {
                            pipeline,
                            layout,
                            pc,
                            pc_len,
                            grid,
                            indirect,
                        } => {
                            if bound != *pipeline {
                                bound = *pipeline;
                                let point = vk::PipelineBindPoint::COMPUTE;
                                dev.cmd_bind_pipeline(cmd, point, bound);
                                dev.cmd_bind_descriptor_sets(
                                    cmd,
                                    point,
                                    *layout,
                                    0,
                                    &[bindless_set],
                                    &[],
                                );
                            }
                            if *pc_len != 0 {
                                dev.cmd_push_constants(
                                    cmd,
                                    *layout,
                                    vk::ShaderStageFlags::COMPUTE,
                                    0,
                                    &pc[..*pc_len],
                                );
                            }
                            match indirect {
                                Some((args, offset)) => {
                                    dev.cmd_dispatch_indirect(cmd, *args, *offset)
                                }
                                None => dev.cmd_dispatch(cmd, grid[0], grid[1], grid[2]),
                            }
                        }
                        ResolvedOp::Timestamp { pool, index } => {
                            dev.cmd_reset_query_pool(cmd, *pool, *index, 1);
                            dev.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                *pool,
                                *index,
                            );
                        }
                    }
                }
                dispatch::hand_off(dev, cmd, graphics);
            }
            Ok(())
        })?;
        let (point, serial) = match self.submit_cmd(lane, cmd, waits) {
            Ok(done) => done,
            Err(error) => {
                self.cmd_pool(lane).release(cmd);
                return Err(error);
            }
        };
        let uses = buffer_uses(ops);
        self.lifetime.lock().unwrap().mark_used(&uses, serial);
        Ok(point)
    }
}

/// Orders `next` after `last`. Only what the two can touch: dispatch to dispatch stays inside
/// the compute stage.
///
/// # Safety
/// `cmd` must be recording on `dev`.
unsafe fn between(dev: &Device, cmd: vk::CommandBuffer, last: &ResolvedOp, next: &ResolvedOp) {
    let plain = |op: &ResolvedOp| matches!(op, ResolvedOp::Dispatch { indirect: None, .. });
    let (compute, transfer) = (
        vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::PipelineStageFlags::TRANSFER,
    );
    let shader = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
    let (from, to, written, seen) = if plain(last) && plain(next) {
        (compute, compute, vk::AccessFlags::SHADER_WRITE, shader)
    } else {
        (
            compute | transfer,
            compute | transfer | vk::PipelineStageFlags::DRAW_INDIRECT,
            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
            shader
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE
                | vk::AccessFlags::INDIRECT_COMMAND_READ,
        )
    };
    let barrier = vk::MemoryBarrier {
        src_access_mask: written,
        dst_access_mask: seen,
        ..Default::default()
    };
    let none = vk::DependencyFlags::empty();
    unsafe { dev.cmd_pipeline_barrier(cmd, from, to, none, &[barrier], &[], &[]) };
}

/// Buffers `ops` read or write, by bindless index: dispatch bindings and both ends of
/// each copy.
fn buffer_uses(ops: &[Op<'_>]) -> Vec<u32> {
    let mut uses = Vec::new();
    for op in ops {
        match op {
            Op::Dispatch(dispatch) => uses.extend_from_slice(dispatch.bindings.buffers),
            Op::DispatchIndirect(dispatch) => {
                uses.extend_from_slice(dispatch.bindings.buffers);
                uses.push(dispatch.args.index());
            }
            Op::Copy(copy) => uses.extend([copy.src.index(), copy.dst.index()]),
            _ => {}
        }
    }
    uses
}
