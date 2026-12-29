//! Several kernel calls in one submit.

use std::ops::Range;

use zengpu_hal::{
    Bindings, BufferCopyOp, DispatchOp, Op, PipelineHandle, Pod, Point, Queue, Result, Scalar,
};

use crate::buffer::Buffer;
#[cfg(feature = "index-checks")]
use crate::checks::Report;
use crate::device::{DeviceRef, SharedDevice, foreign, same};
use crate::kernel::{Bind, Count, ItemKernel, Kernel, KernelDef, Launch};

enum Step {
    Run {
        pipeline: PipelineHandle,
        grid: [u32; 3],
        /// Of `Batch::slots`: buffers, then textures, then images.
        slots: Range<usize>,
        buffers: usize,
        textures: usize,
        /// Of `Batch::scalars`.
        scalars: Range<usize>,
    },
    Copy(BufferCopyOp),
}

/// Kernel calls recorded one after another and submitted as one, which costs much less than a
/// submit each. Every call sees what the ones before it wrote.
///
/// It borrows what the calls use until [`Self::submit`].
///
/// ```ignore
/// let mut batch = Batch::new(&device);
/// batch.run(&scale, n, scale::Args { x: &x, k: 0.5 })?;
/// batch.run(&add, n, add::Args { a: &x, b: &y, out: &z })?;
/// batch.submit()?;
/// ```
pub struct Batch<'a> {
    device: &'a SharedDevice,
    slots: Vec<u32>,
    scalars: Vec<Scalar>,
    steps: Vec<Step>,
    #[cfg(feature = "index-checks")]
    reports: Vec<Report>,
}

impl<'a> Batch<'a> {
    pub fn new(device: &'a impl DeviceRef) -> Self {
        Self {
            device: device.shared(),
            slots: Vec::new(),
            scalars: Vec::new(),
            steps: Vec::new(),
            #[cfg(feature = "index-checks")]
            reports: Vec::new(),
        }
    }

    /// Records [`Kernel::run`].
    pub fn run<D: ItemKernel>(
        &mut self,
        kernel: &'a Kernel<D>,
        items: impl Count,
        args: D::Args<'a>,
    ) -> Result<()> {
        self.push(kernel, &kernel.over_items(items)?, &args)
    }

    /// Records [`Kernel::run_groups`].
    pub fn run_groups<D: KernelDef>(
        &mut self,
        kernel: &'a Kernel<D>,
        groups: impl Count,
        args: D::Args<'a>,
    ) -> Result<()> {
        self.push(kernel, &kernel.over_groups(groups)?, &args)
    }

    /// Records a copy of all of `src` to the start of `dst`.
    pub fn copy<T: Pod>(&mut self, src: &'a Buffer<T>, dst: &'a Buffer<T>) -> Result<()> {
        self.copy_range(src, 0..src.len(), dst, 0)
    }

    /// Records a copy of `range` of `src` to `dst`, from the value at `start` on.
    pub fn copy_range<T: Pod>(
        &mut self,
        src: &'a Buffer<T>,
        range: Range<usize>,
        dst: &'a Buffer<T>,
        start: usize,
    ) -> Result<()> {
        src.slot(self.device, "src")?;
        dst.slot(self.device, "dst")?;
        let copy = BufferCopyOp {
            src: src.handle(),
            src_offset: src.offset(range.start, range.len())?,
            dst: dst.handle(),
            dst_offset: dst.offset(start, range.len())?,
            len: (range.len() * size_of::<T>()) as u64,
        };
        if copy.len > 0 {
            self.steps.push(Step::Copy(copy));
        }
        Ok(())
    }

    /// Starts the calls on the main queue after the work before, and does not wait.
    pub fn submit(self) -> Result<Point> {
        self.submit_on(Queue::Main, &[])
    }

    /// Starts the calls on `queue` once `waits` are reached. Queues run beside each other: only
    /// `waits` put this after work of another one, so pass the points of what wrote the inputs.
    pub fn submit_on(self, queue: Queue, waits: &[Point]) -> Result<Point> {
        let ops: Vec<Op<'_>> = self.steps.iter().map(|step| self.op(step)).collect();
        let done = self.device.submit(queue, &ops, waits)?;
        #[cfg(feature = "index-checks")]
        for report in &self.reports {
            report.check(self.device, done)?;
        }
        Ok(done)
    }

    fn push<D: KernelDef>(
        &mut self,
        kernel: &Kernel<D>,
        launch: &Launch,
        args: &D::Args<'_>,
    ) -> Result<()> {
        if !same(kernel.device(), self.device) {
            return Err(foreign(D::SHADER.name));
        }
        let bound = D::bind(args, self.device)?;
        if launch.is_empty() {
            return Ok(());
        }
        let bindings = bound.bindings();
        let (slot, scalar) = (self.slots.len(), self.scalars.len());
        self.slots.extend_from_slice(bindings.buffers);
        #[cfg(feature = "index-checks")]
        {
            let report = kernel.report(args)?;
            self.slots.push(report.slot(self.device)?);
            self.reports.push(report);
        }
        let buffers = self.slots.len() - slot;
        self.slots.extend_from_slice(bindings.textures);
        self.slots.extend_from_slice(bindings.images);
        self.scalars.extend_from_slice(bindings.scalars);
        self.scalars.extend_from_slice(launch.ends());
        self.steps.push(Step::Run {
            pipeline: launch.pipeline,
            grid: launch.grid,
            slots: slot..self.slots.len(),
            buffers,
            textures: bindings.textures.len(),
            scalars: scalar..self.scalars.len(),
        });
        Ok(())
    }

    fn op(&self, step: &Step) -> Op<'_> {
        match step {
            Step::Copy(copy) => Op::Copy(*copy),
            Step::Run {
                pipeline,
                grid,
                slots,
                buffers,
                textures,
                scalars,
            } => {
                let (buffers, rest) = self.slots[slots.clone()].split_at(*buffers);
                let (textures, images) = rest.split_at(*textures);
                Op::Dispatch(DispatchOp {
                    pipeline: *pipeline,
                    bindings: Bindings {
                        buffers,
                        textures,
                        images,
                        scalars: &self.scalars[scalars.clone()],
                    },
                    grid: *grid,
                })
            }
        }
    }
}
