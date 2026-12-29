//! GPU times for a compute batch, over the backend's timestamp pools.

use core::time::Duration;

use crate::command::Op;
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};
use crate::handle::QueryPoolHandle;
use crate::point::{Point, Queue};

/// What `submit_timed` measures.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TimingDetail {
    /// The whole batch only, with two timestamps.
    Batch,
    /// Each op and the whole batch. An op's time includes the barrier before it.
    PerOp,
}

/// GPU time of a finished batch, in nanoseconds.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct BatchTimes {
    /// From before the first op to after the last.
    pub total_ns: u64,
    /// One per op, in order. Empty for `TimingDetail::Batch`.
    pub op_ns: Vec<u64>,
}

/// A submitted compute batch that may carry GPU times. It owns its timestamps and frees them on
/// drop.
///
/// ```rust,no_run
/// # use core::time::Duration;
/// # use zengpu_hal::{GpuDevice, Op, Result, TimingDetail};
/// # fn example(dev: &dyn GpuDevice, ops: &[Op<'_>]) -> Result<()> {
/// let batch = dev.submit_timed(ops, TimingDetail::PerOp)?;
/// batch.wait(Duration::MAX)?;
/// if let Some(times) = batch.times()? {
///     println!("{} ns, {:?}", times.total_ns, times.op_ns);
/// }
/// # Ok(())
/// # }
/// ```
pub struct TimedBatch<'d> {
    device: &'d dyn GpuDevice,
    done: Point,
    pool: Option<QueryPoolHandle>,
    detail: TimingDetail,
}

impl TimedBatch<'_> {
    /// Where the batch is done, for later submits to wait on.
    pub fn point(&self) -> Point {
        self.done
    }

    pub fn is_done(&self) -> Result<bool> {
        self.device.is_done(self.done)
    }

    /// As `GpuDevice::wait`.
    pub fn wait(&self, timeout: Duration) -> Result<()> {
        self.device.wait(self.done, timeout)
    }

    /// `None` while the batch is pending, and always where the device cannot time it. Never
    /// waits. Fails on device loss or a failed timestamp read.
    pub fn times(&self) -> Result<Option<BatchTimes>> {
        let Some(pool) = self.pool else {
            return Ok(None);
        };
        if !self.is_done()? {
            return Ok(None);
        }
        let Some(ticks) = self.device.read_timestamp_pool(pool)? else {
            return Ok(None);
        };
        Ok(batch_times(
            &ticks,
            self.detail,
            self.device.limits().timestamp_period_ns,
            self.device.timestamp_valid_bits(),
        ))
    }
}

impl Drop for TimedBatch<'_> {
    fn drop(&mut self) {
        if let Some(pool) = self.pool {
            self.device.destroy_timestamp_pool(pool);
        }
    }
}

impl dyn GpuDevice + '_ {
    /// `submit` on the main queue with GPU times, read through [`TimedBatch::times`]. Where the
    /// device cannot time, the batch still runs and reports `None`. Fails as `submit` does.
    pub fn submit_timed(&self, ops: &[Op<'_>], detail: TimingDetail) -> Result<TimedBatch<'_>> {
        let untimed = || {
            Ok(TimedBatch {
                device: self,
                done: self.submit(Queue::Main, ops, &[])?,
                pool: None,
                detail,
            })
        };
        if ops.is_empty() || !self.limits().timestamp_supported {
            return untimed();
        }
        let stamps = match detail {
            TimingDetail::Batch => 2,
            TimingDetail::PerOp => ops.len() + 1,
        };
        let Ok(count) = u32::try_from(stamps) else {
            return untimed();
        };
        let pool = match self.create_batch_timestamps(count) {
            Ok(pool) => pool,
            Err(GpuError::Unsupported(_)) => return untimed(),
            Err(error) => return Err(error),
        };
        let mut timed = Vec::with_capacity(ops.len() + stamps);
        let mut index = 0;
        let mut stamp = |timed: &mut Vec<Op<'_>>| {
            timed.push(Op::Timestamp { pool, index });
            index += 1;
        };
        stamp(&mut timed);
        for &op in ops {
            timed.push(op);
            if detail == TimingDetail::PerOp {
                stamp(&mut timed);
            }
        }
        if detail == TimingDetail::Batch {
            stamp(&mut timed);
        }
        match self.submit(Queue::Main, &timed, &[]) {
            Ok(done) => Ok(TimedBatch {
                device: self,
                done,
                pool: Some(pool),
                detail,
            }),
            Err(error) => {
                self.destroy_timestamp_pool(pool);
                Err(error)
            }
        }
    }
}

/// `None` when a tick is missing or runs backwards, so no wrong time is reported.
fn batch_times(
    ticks: &[u64],
    detail: TimingDetail,
    period_ns: f32,
    valid_bits: u32,
) -> Option<BatchTimes> {
    if period_ns <= 0.0 || valid_bits == 0 || ticks.contains(&u64::MAX) {
        return None;
    }
    let mask = u64::MAX >> 64u32.saturating_sub(valid_bits);
    let between = |start: u64, end: u64| {
        let delta = end.wrapping_sub(start) & mask;
        (delta <= mask >> 1).then(|| (delta as f64 * f64::from(period_ns)).round() as u64)
    };
    let op_ns = match detail {
        TimingDetail::Batch => Vec::new(),
        TimingDetail::PerOp => ticks
            .windows(2)
            .map(|pair| between(pair[0], pair[1]))
            .collect::<Option<_>>()?,
    };
    Some(BatchTimes {
        total_ns: between(*ticks.first()?, *ticks.last()?)?,
        op_ns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_wrap_at_the_valid_bits_and_bad_ones_give_nothing() {
        let wrapped = batch_times(&[250, 4], TimingDetail::PerOp, 2.0, 8);
        assert_eq!(wrapped.map(|t| (t.total_ns, t.op_ns)), Some((20, vec![20])));
        assert_eq!(batch_times(&[9, 4], TimingDetail::Batch, 1.0, 64), None);
        assert_eq!(
            batch_times(&[1, u64::MAX], TimingDetail::Batch, 1.0, 64),
            None
        );
        assert_eq!(batch_times(&[1, 2], TimingDetail::Batch, 0.0, 64), None);
    }
}
