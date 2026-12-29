//! Recorded kernel launches that run together.
//!
//! One-at-a-time launches wait for the GPU after each op (~29 µs on HIP, ~50 µs on Vulkan, even for
//! tiny ops). An [`OpList`] records launches and submits them as one batch: each op sees the
//! previous one's writes, and the list waits once.
//!
//! A list can run repeatedly with the same arrays (e.g. once per token). Scratch arrays (split-K
//! workspaces etc.) are held by the list and returned to the pool on clear or drop, after its
//! submissions finish.

use std::mem::take;
use std::ptr::addr_eq;
use std::sync::Mutex;
use std::time::Duration;

use zengpu_hal::{
    Bindings, BufferHandle, DType, DispatchOp, GpuDevice, Op, PipelineHandle, Point, Queue, Result,
    Scalar, UsageError,
};

use crate::pool::{Checkout, Lease};
use crate::{BufferPool, DeviceArray};

/// One recorded launch, owning the args [`DispatchOp`] borrows.
#[derive(Debug, Clone)]
struct Recorded {
    pipeline: PipelineHandle,
    buffers: Vec<u32>,
    scalars: Vec<Scalar>,
    grid: [u32; 3],
}

/// A buffer the list's launches read or write, and the pool checkout it belongs to.
struct Required {
    buffer: BufferHandle,
    bytes: u64,
    checkout: Option<Checkout>,
}

/// Launches recorded for one submission, with their scratch arrays.
pub struct OpList<'p> {
    pool: &'p BufferPool,
    ops: Vec<Recorded>,
    temporaries: Vec<DeviceArray>,
    required_buffers: Vec<Required>,
    /// End of the last submission, waited for before the scratch goes back to the pool.
    last: Mutex<Point>,
}

impl<'p> OpList<'p> {
    /// Empty list. Scratch arrays come from and return to `pool`.
    pub fn new(pool: &'p BufferPool) -> Self {
        Self {
            pool,
            ops: Vec::new(),
            temporaries: Vec::new(),
            required_buffers: Vec::new(),
            last: Mutex::new(Point::DONE),
        }
    }

    pub fn pool(&self) -> &'p BufferPool {
        self.pool
    }

    /// Record a launch of `pipeline` over `grid` workgroups. `buffers` are bindless
    /// slots ([`zengpu_hal::Handle::index`]).
    pub fn dispatch(
        &mut self,
        pipeline: PipelineHandle,
        buffers: &[u32],
        scalars: &[Scalar],
        grid: [u32; 3],
    ) {
        self.ops.push(Recorded {
            pipeline,
            buffers: buffers.to_vec(),
            scalars: scalars.to_vec(),
            grid,
        });
    }

    /// Keep this handle and byte capacity valid until the list runs. Raw bindless slots carry
    /// no lifetime.
    pub fn require_buffer(&mut self, buffer: BufferHandle, bytes: u64) {
        self.required_buffers.push(Required {
            buffer,
            bytes,
            checkout: None,
        });
    }

    /// As [`Self::require_buffer`] for an array, whose pool checkout must also still be live.
    pub(crate) fn require_array(&mut self, array: &DeviceArray) {
        self.required_buffers.push(Required {
            buffer: array.buffer,
            bytes: array.size_bytes(),
            checkout: array.pool_allocation.clone(),
        });
    }

    /// Validates `array` immediately and keeps its full handle and pool checkout, so `submit` can
    /// re-check them before slot indices reach the GPU.
    pub fn validate_array(&mut self, array: &DeviceArray) -> Result<u32> {
        let len = array.validate_contiguous(self.pool.device())?;
        self.require_array(array);
        Ok(len)
    }

    /// Keeps `array` alive until the list is cleared or dropped. Use this for scratch that the ops
    /// need only while they run.
    pub fn keep(&mut self, array: DeviceArray) {
        self.required_buffers.push(Required {
            buffer: array.buffer,
            bytes: array.allocation_size_bytes(),
            checkout: array.pool_allocation.clone(),
        });
        self.temporaries.push(array);
    }

    pub fn scratch(&mut self, shape: Vec<u32>, dtype: DType) -> Result<u32> {
        let array = self.pool.alloc(shape, dtype)?;
        let slot = array.buffer.index();
        self.keep(array);
        Ok(slot)
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Appends a recording atomically. On error, discards this attempt's launches and requirements,
    /// and returns its scratch arrays to the pool.
    ///
    /// The closure must only record. It must not clear or run the list.
    pub fn transaction<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let checkpoint = (
            self.ops.len(),
            self.temporaries.len(),
            self.required_buffers.len(),
        );
        let result = record(self);
        if result.is_err() {
            self.ops.truncate(checkpoint.0);
            self.required_buffers.truncate(checkpoint.2);
            for array in self.temporaries.drain(checkpoint.1..) {
                self.pool.free(array);
            }
        }
        result
    }

    fn with_ops<T>(&self, run: impl FnOnce(&[Op<'_>]) -> T) -> T {
        let ops: Vec<Op<'_>> = self
            .ops
            .iter()
            .map(|op| {
                Op::Dispatch(DispatchOp {
                    pipeline: op.pipeline,
                    bindings: Bindings {
                        buffers: &op.buffers,
                        textures: &[],
                        images: &[],
                        scalars: &op.scalars,
                    },
                    grid: op.grid,
                })
            })
            .collect();
        run(&ops)
    }

    /// Run all launches as one batch and wait. The list keeps its launches and scratch, so it can
    /// run again.
    pub fn run(&self, device: &dyn GpuDevice) -> Result<()> {
        let done = self.submit(device)?;
        device.wait(done, Duration::MAX)
    }

    /// Submit as one batch without waiting, and return the point where it is done. A clear or drop
    /// waits for it before scratch goes back to the pool. Pooled arrays stay out of reuse, even if
    /// freed meanwhile, until then.
    pub fn submit(&self, device: &dyn GpuDevice) -> Result<Point> {
        let leases = self.validate_and_lease(device)?;
        if self.ops.is_empty() {
            return Ok(Point::DONE);
        }
        let done = self.with_ops(|ops| device.submit(Queue::Main, ops, &[]))?;
        for lease in leases {
            lease.until(done);
        }
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if done.value() > last.value() {
            *last = done;
        }
        Ok(done)
    }

    /// Checks the device and sizes, and leases every pooled array in one pass. A free racing this
    /// either lands first, so the lease fails, or sees the lease and retires the buffer.
    fn validate_and_lease(&self, device: &dyn GpuDevice) -> Result<Vec<Lease>> {
        if !addr_eq(device.as_any(), self.pool.device().as_any()) {
            return Err(UsageError::BindingMismatch(
                "operation list must run on its pool device".into(),
            )
            .into());
        }
        let mut leases = Vec::new();
        for required in &self.required_buffers {
            if let Some(checkout) = &required.checkout {
                let Some(lease) = checkout.try_lease() else {
                    return Err(UsageError::BindingMismatch(
                        "recorded array was returned to its pool".into(),
                    )
                    .into());
                };
                leases.push(lease);
            }
            if device.buffer_size(required.buffer)? < required.bytes {
                return Err(
                    UsageError::BindingMismatch("recorded buffer is too small".into()).into(),
                );
            }
        }
        Ok(leases)
    }

    /// Forget the launches and return scratch arrays to the pool, once the list's submissions
    /// finish.
    pub fn clear(&mut self) {
        let last = take(self.last.get_mut().unwrap_or_else(|e| e.into_inner()));
        // an error, like a lost device, means the work is not running either
        let _ = self.pool.device().wait(last, Duration::MAX);
        self.ops.clear();
        self.required_buffers.clear();
        for array in take(&mut self.temporaries) {
            self.pool.free(array);
        }
    }
}

impl Drop for OpList<'_> {
    fn drop(&mut self) {
        self.clear();
    }
}
