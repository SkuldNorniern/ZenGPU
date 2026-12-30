//! Batches of ops, and waits for the points of this device.

use super::*;
use crate::order;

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

impl VulkanDevice {
    /// Settles what the GPU has reached and frees what waited for it. Takes table locks.
    pub(super) fn reap(&self) -> Result<()> {
        if self.queues.settle_reached()? {
            self.collect_garbage();
        }
        Ok(())
    }

    /// Waits for the async work that uses buffer slot `index`. What is left runs on the main
    /// queue, so a copy submitted there follows it. Takes table locks. True if there was some.
    pub(super) fn wait_async_use(&self, index: u32) -> Result<bool> {
        self.wait_use_on(index, &[Lane::Async])
    }

    /// Waits for all work that uses buffer slot `index`, so the host may touch its memory. Takes
    /// table locks. True if there was some.
    pub(super) fn wait_use(&self, index: u32) -> Result<bool> {
        self.wait_use_on(index, &[Lane::Main, Lane::Async])
    }

    fn wait_use_on(&self, index: u32, lanes: &[Lane]) -> Result<bool> {
        let mut waited = false;
        for &lane in lanes {
            if let Some(point) = self.queues.open_use(index, lane)
                && !self.point_done(point)?
            {
                self.wait_point(point, Duration::MAX)?;
                waited = true;
            }
        }
        Ok(waited)
    }

    pub(super) fn point_done(&self, point: Point) -> Result<bool> {
        if self.queues.is_settled(point)? {
            return Ok(true);
        }
        self.reap()?;
        self.queues.is_settled(point)
    }

    pub(super) fn wait_point(&self, point: Point, timeout: Duration) -> Result<()> {
        if self.queues.wait(point, timeout)? {
            self.collect_garbage();
        }
        Ok(())
    }

    /// Records `record` and submits it to the main queue. `uses` are the buffer slots it touches.
    /// Takes table locks.
    pub(super) fn submit_transfer(
        &self,
        uses: &[u32],
        record: impl FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    ) -> Result<Point> {
        self.reap()?;
        self.submit_recorded(uses, record)
    }

    /// As `submit_transfer`, for a caller that holds table locks and reaped before.
    pub(super) fn submit_recorded(
        &self,
        uses: &[u32],
        record: impl FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    ) -> Result<Point> {
        let point = self.queues.send(record)?;
        self.queues.mark_used(uses, point);
        Ok(point)
    }

    pub(super) fn submit_ops(
        &self,
        queue: Queue,
        ops: &[Op<'_>],
        waits: &[Point],
    ) -> Result<Point> {
        self.flush_queued_writes()?;
        self.reap()?;
        let lane = match queue {
            Queue::Compute | Queue::Copy if self.inner.async_lane.is_some() => Lane::Async,
            _ => Lane::Main,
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
        // a batch hands its own work on, but what a list draws from is only waited for here
        let mut order = Order::new(graphics);
        let mut uses = Vec::new();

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
                    let step = [(copy.src, false), (copy.dst, true)].map(|(buffer, write)| Use {
                        key: Key::Buffer(buffer.index()),
                        scope: Scope::Transfer,
                        write,
                    });
                    let waits = order.step(if copy.len == 0 { &[] } else { &step });
                    let copy = ResolvedOp::Copy {
                        src: src.buffer,
                        src_offset: copy.src_offset,
                        dst: dst.buffer,
                        dst_offset: copy.dst_offset,
                        len: copy.len,
                    };
                    resolved.push((waits, copy));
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
                    // between all before it and all after it
                    let step = [
                        (Scope::Compute, true),
                        (Scope::Transfer, true),
                        (Scope::Indirect, false),
                    ];
                    let waits = order.step(&step.map(|(scope, write)| Use {
                        key: Key::Any,
                        scope,
                        write,
                    }));
                    let timestamp = ResolvedOp::Timestamp {
                        pool: query_pool.pool,
                        index: *index,
                    };
                    resolved.push((waits, timestamp));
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
                    let args = match op {
                        Op::DispatchIndirect(op) => Some(op.args),
                        _ => None,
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
                    let (pipeline, layout, access) = match pipelines
                        .get(op.pipeline)
                        .ok_or_else(|| GpuError::Dispatch("stale pipeline handle".to_string()))?
                    {
                        VulkanPipeline::Compute {
                            layout,
                            pipeline,
                            buffers,
                        } => (*pipeline, *layout, buffers),
                        VulkanPipeline::Graphics { .. } => {
                            return Err(GpuError::Dispatch(
                                "dispatch called with a graphics pipeline handle".into(),
                            ));
                        }
                    };
                    let (pc, pc_len) = dispatch::push_constants(&op.bindings)?;
                    uses.clear();
                    kernel_buffers(access, op.bindings.buffers, &mut uses);
                    kernel_textures(&self.bindless.level_slots, &op.bindings, &mut uses);
                    if let Some(args) = args {
                        uses.push(Use {
                            key: Key::Buffer(args.index()),
                            scope: Scope::Indirect,
                            write: false,
                        });
                    }
                    let dispatch = ResolvedOp::Dispatch {
                        pipeline,
                        layout,
                        pc,
                        pc_len,
                        grid: op.grid,
                        indirect,
                    };
                    resolved.push((order.step(&uses), dispatch));
                }
                _ => return Err(GpuError::Unsupported("vulkan: unknown op".into())),
            }
        }

        let bindless_set = self.bindless.set;
        let sync2 = self.inner.sync2.as_ref();
        let cmd = self.queues.record(lane, |dev, cmd| {
            let mut bound = vk::Pipeline::null();
            unsafe {
                for (waits, op) in &resolved {
                    waits.record(dev, sync2, cmd, &[]);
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
                if let Some(barrier) = order.close(graphics) {
                    order::record(dev, sync2, cmd, &[barrier], &[]);
                }
            }
            Ok(())
        })?;
        let point = self.queues.submit(lane, cmd, waits, None)?;
        self.queues.mark_used(&buffer_uses(ops), point);
        Ok(point)
    }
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
