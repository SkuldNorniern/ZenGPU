//! Compute work and the points it ends at.

use std::sync::Arc;
use std::time::Duration;

use zengpu_hal::{GpuError, Op, Point, Queue, Result, Timelines};

use crate::ffi::*;
use crate::{BufferTable, HipCore, Lane, OwnedEvent, accesses, lock, pinned::PinnedLease};

/// Open submissions of a queue before a submit looks for finished ones.
const OPEN_SUBMITS: usize = 32;

/// One submission behind a point.
#[derive(Clone)]
pub(crate) struct Work {
    pub(crate) serial: u64,
    pub(crate) event: Arc<OwnedEvent>,
    /// Staging of a host write or a copy between devices.
    pub(crate) _lease: Option<Arc<PinnedLease>>,
}

/// Open devices, so one can wait for a point of another.
pub(crate) static TIMELINES: Timelines<Work> = Timelines::new();

impl Lane {
    /// The queue whose points stand for `asked`, and its lane.
    fn of(asked: Queue) -> (Queue, Lane) {
        match asked {
            Queue::Compute => (Queue::Compute, Lane::Async),
            Queue::Copy => (Queue::Copy, Lane::Copy),
            _ => (Queue::Main, Lane::Compute),
        }
    }
}

impl HipCore {
    /// Closes finished work of each queue with at least `long` open submissions.
    pub(crate) fn reap(&self, long: usize) -> Result<()> {
        for queue in Queue::ALL {
            let done = |work: &Work| self.reached(&work.event);
            for work in self.timeline.settle_done(queue, long, done)? {
                self.finish(work.serial);
            }
        }
        Ok(())
    }

    fn settle(&self, point: Point) {
        for work in self.timeline.settle(point) {
            self.finish(work.serial);
        }
    }

    pub(crate) fn point_done(&self, point: Point) -> Result<bool> {
        let Some(work) = self.timeline.find(point)? else {
            return Ok(true);
        };
        let done = self.reached(&work.event)?;
        if done {
            self.settle(point);
        }
        Ok(done)
    }

    pub(crate) fn wait_point(&self, point: Point, timeout: Duration) -> Result<()> {
        if let Some(work) = self.timeline.find(point)? {
            self.wait_for(&work.event, timeout)?;
            self.settle(point);
        }
        Ok(())
    }

    /// Open work among `waits` that `queue` does not already run after.
    pub(crate) fn before(&self, queue: Queue, waits: &[Point]) -> Result<Vec<Work>> {
        let mut before = Vec::new();
        for &point in waits {
            if !(self.timeline.owns(point) && point.queue() == queue) {
                before.extend(TIMELINES.find(point)?);
            }
        }
        Ok(before)
    }

    /// Makes later work on `stream` wait for `event`, of any device.
    pub(crate) fn stream_wait(&self, stream: HipStream, event: &OwnedEvent) -> Result<()> {
        // SAFETY: both are live; the wait captures the event's current record.
        unsafe {
            self.check(
                hipStreamWaitEvent(stream, event.raw, 0),
                "hipStreamWaitEvent",
            )
        }
    }

    /// Resources destroyed while the work is in flight stay alive until it completes. The tables
    /// are locked once per submit.
    pub(crate) fn submit(&self, queue: Queue, ops: &[Op<'_>], waits: &[Point]) -> Result<Point> {
        self.reap(OPEN_SUBMITS)?;
        if queue == Queue::Upload && ops.is_empty() {
            for work in self.before(queue, waits)? {
                self.activate()?;
                self.stream_wait(self.upload, &work.event)?;
            }
            return Ok(self.timeline.last(queue));
        }
        let (queue, lane) = Lane::of(queue);
        let before = self.before(queue, waits)?;
        let mut touched = Vec::new();
        {
            let buffers = lock(&self.buffers)?;
            for op in ops {
                touches(&buffers, op, &mut touched);
            }
        }
        let stream = self.lane_stream(lane);
        let _queue = lock(&self.queue)?;
        let (serial, event) = self.enqueue(lane, &accesses(touched), |core| {
            for work in &before {
                core.stream_wait(stream, &work.event)?;
            }
            let pipelines = lock(&core.pipelines)?;
            let buffers = lock(&core.buffers)?;
            ops.iter().try_for_each(|op| match op {
                Op::Copy(copy) => core.enqueue_copy(stream, &buffers, copy),
                Op::Dispatch(op) => core.launch(stream, &pipelines, &buffers, op),
                Op::Timestamp { pool, index } => core.record_timestamp(stream, *pool, *index),
                _ => Err(GpuError::Unsupported("hip: indirect dispatch".into())),
            })
        })?;
        Ok(self.timeline.push(
            queue,
            Work {
                serial,
                event,
                _lease: None,
            },
        ))
    }
}

/// Buffers `op` uses, as `(pointer, written)`. Dispatch bindings are all taken as written.
fn touches(buffers: &BufferTable, op: &Op<'_>, out: &mut Vec<(usize, bool)>) {
    match op {
        Op::Copy(copy) => {
            for (handle, written) in [(copy.src, false), (copy.dst, true)] {
                out.extend(buffers.get(handle).map(|b| (b.ptr as usize, written)));
            }
        }
        Op::Dispatch(op) => {
            for &slot in op.bindings.buffers {
                let buffer = buffers.get_by_slot_index(slot);
                out.extend(buffer.map(|b| (b.ptr as usize, true)));
            }
        }
        _ => {}
    }
}
