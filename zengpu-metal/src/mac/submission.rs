//! The one way onto the queue. Lists, frames, batches and transfers all go through
//! [`Submissions::start`] and end at a point, and the timeline is the only record of what is open.

use std::slice::from_ref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use block::ConcreteBlock;
use metal::{CommandBuffer, CommandBufferRef, MTLCommandBufferStatus};
use objc::runtime::Object;
use objc::{msg_send, sel, sel_impl};
use zengpu_hal::{GpuError, Pending, Point, Queue, Result, Timeline, Timelines};

use super::device::{Inner, lock};

/// Open devices, so one can wait for a point of another.
static TIMELINES: Timelines<Arc<Work>> = Timelines::new();

/// `MTLCommandBufferErrorDeviceRemoved`.
const DEVICE_REMOVED: i64 = 11;

/// Command buffers committed together, done when all of them are.
pub(crate) struct Work {
    cmds: Vec<CommandBuffer>,
    /// Slots of the buffers it uses. The host must not touch those until it is done.
    buffers: Vec<u32>,
    /// Someone has seen its failure.
    reported: AtomicBool,
}

impl Work {
    fn new(cmds: Vec<CommandBuffer>, buffers: Vec<u32>) -> Self {
        Self {
            cmds,
            buffers,
            reported: AtomicBool::new(false),
        }
    }

    fn is_done(&self) -> bool {
        self.cmds.iter().all(|cmd| {
            matches!(
                cmd.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            )
        })
    }

    fn wait(&self) {
        self.cmds.iter().for_each(|cmd| cmd.wait_until_completed());
    }

    /// Error code of the first command buffer that failed.
    fn failure(&self) -> Option<i64> {
        let failed = self
            .cmds
            .iter()
            .find(|cmd| cmd.status() == MTLCommandBufferStatus::Error)?;
        // SAFETY: `error` is an NSError or nil on a finished command buffer.
        Some(unsafe {
            let error: *mut Object = msg_send![&**failed, error];
            if error.is_null() {
                0
            } else {
                msg_send![error, code]
            }
        })
    }

    /// GPU faults are errors. Some mean the device is lost.
    fn check(&self) -> Result<()> {
        let Some(code) = self.failure() else {
            return Ok(());
        };
        self.reported.store(true, Ordering::Release);
        Err(if code == DEVICE_REMOVED {
            GpuError::DeviceLost
        } else {
            GpuError::Backend(format!(
                "metal: command buffer failed (MTLCommandBufferError {code})"
            ))
        })
    }
}

/// Rings as command buffers complete, so waits with a timeout block instead of polling.
#[derive(Default)]
struct Bell {
    rings: Mutex<u64>,
    rung: Condvar,
}

impl Bell {
    fn ring(&self) {
        if let Ok(mut rings) = self.rings.lock() {
            *rings += 1;
        }
        self.rung.notify_all();
    }

    /// Waits for all of `work`. A timeout too long to add to the clock waits with no deadline.
    fn wait(&self, work: &[Arc<Work>], timeout: Duration) -> Result<()> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            work.iter().for_each(|work| work.wait());
            return Ok(());
        };
        let mut rings = lock(&self.rings)?;
        while !work.iter().all(|work| work.is_done()) {
            let seen = *rings;
            while *rings == seen {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(GpuError::Timeout);
                }
                rings = self
                    .rung
                    .wait_timeout(rings, left)
                    .map_err(|_| GpuError::DeviceLost)?
                    .0;
            }
        }
        Ok(())
    }
}

/// Everything given to the device's queue, by point. One queue runs it all, so all points are on
/// [`Queue::Main`].
pub(crate) struct Submissions {
    points: Arc<Timeline<Arc<Work>>>,
    /// Held from a commit to its point: points follow commit order, and no thread that looks for
    /// open work misses what is just being committed.
    order: Mutex<()>,
    bell: Arc<Bell>,
    /// Failed work by point value, oldest first, until a wait reports it.
    failed: Mutex<Vec<(u64, Arc<Work>)>>,
    lost: AtomicBool,
}

impl Submissions {
    pub(crate) fn new() -> Self {
        Self {
            points: TIMELINES.open(),
            order: Mutex::default(),
            bell: Arc::default(),
            failed: Mutex::default(),
            lost: AtomicBool::new(false),
        }
    }

    pub(crate) fn is_lost(&self) -> bool {
        // a poisoned lock only hides a fault until the next submit
        let _ = self.settle();
        self.lost.load(Ordering::Acquire)
    }

    /// Commits `cmds` in order after every point in `waits`, as one piece of work which uses the
    /// buffers at the slots `buffers`. Only points of another device make the host wait.
    pub(crate) fn start(
        &self,
        cmds: Vec<CommandBuffer>,
        buffers: Vec<u32>,
        waits: &[Point],
    ) -> Result<(Point, Arc<Work>)> {
        if self.is_lost() {
            return Err(GpuError::DeviceLost);
        }
        for &point in waits {
            // the queue runs its own work in order
            if point == Point::DONE || self.points.owns(point) {
                continue;
            }
            if let Some(other) = TIMELINES.of(point)? {
                other.up_to(point)?.iter().for_each(|work| work.wait());
            }
        }
        let bell = Arc::clone(&self.bell);
        let ring = ConcreteBlock::new(move |_: &CommandBufferRef| bell.ring()).copy();
        let work = Arc::new(Work::new(cmds, buffers));
        let _order = lock(&self.order)?;
        for cmd in &work.cmds {
            cmd.add_completed_handler(&ring);
            cmd.commit();
        }
        let point = self.points.push(Queue::Main, Arc::clone(&work));
        Ok((point, work))
    }

    /// Commits one command buffer and returns the point where it is done.
    pub(crate) fn send(&self, cmd: CommandBuffer) -> Result<Point> {
        Ok(self.start(vec![cmd], Vec::new(), &[])?.0)
    }

    /// Commits one command buffer and waits for it.
    pub(crate) fn run(&self, cmd: CommandBuffer) -> Result<()> {
        let (_, work) = self.start(vec![cmd], Vec::new(), &[])?;
        work.wait();
        self.settle()?;
        work.check()
    }

    /// Closes the oldest work that is done, up to the first still running. Command buffers that
    /// share nothing may finish out of order.
    fn settle(&self) -> Result<()> {
        // held over both steps: whoever sees the work closed also finds its failure
        let mut failed = lock(&self.failed)?;
        let open = self.points.up_to(self.points.last(Queue::Main))?;
        let finished = open.iter().take_while(|work| work.is_done()).count();
        let Some(newest) = finished.checked_sub(1) else {
            return Ok(());
        };
        // only this closes work, so the first open one is right after the last closed
        let first = self.points.done(Queue::Main) + 1;
        let value = first + newest as u64;
        for (value, work) in (first..).zip(self.points.settle(self.points.at(Queue::Main, value))) {
            if let Some(code) = work.failure() {
                if code == DEVICE_REMOVED {
                    self.lost.store(true, Ordering::Release);
                }
                failed.push((value, work));
            }
        }
        Ok(())
    }

    /// Reports the oldest failure up to `point` that nobody has seen, and forgets the others.
    fn report(&self, point: Point) -> Result<()> {
        let mut failed = lock(&self.failed)?;
        let later = failed.partition_point(|(value, _)| *value <= point.value());
        let seen = |work: &Arc<Work>| work.reported.load(Ordering::Acquire);
        failed
            .drain(..later)
            .find(|(_, work)| !seen(work))
            .map_or(Ok(()), |(_, work)| work.check())
    }

    pub(crate) fn is_done(&self, point: Point) -> Result<bool> {
        self.settle()?;
        let done = self.points.find(point)?.is_none();
        if done {
            self.report(point)?;
        }
        Ok(done)
    }

    pub(crate) fn wait(&self, point: Point, timeout: Duration) -> Result<()> {
        self.bell.wait(&self.points.up_to(point)?, timeout)?;
        self.settle()?;
        self.report(point)
    }

    pub(crate) fn wait_idle(&self) -> Result<()> {
        let last = self.points.next(Queue::Main) - 1;
        self.wait(self.points.at(Queue::Main, last), Duration::MAX)
    }

    /// Value the next submission gets. One being committed right now already has its own.
    pub(crate) fn next(&self) -> u64 {
        let _order = self.order.lock();
        self.points.next(Queue::Main)
    }

    /// Value of the last point reached.
    pub(crate) fn done(&self) -> u64 {
        // a poisoned lock only delays what waits for this
        let _ = self.settle();
        self.points.done(Queue::Main)
    }

    /// Unfinished work that uses the buffer at `slot`.
    fn users(&self, slot: u32) -> Result<Vec<Arc<Work>>> {
        let _order = lock(&self.order)?;
        let mut open = self.points.up_to(self.points.last(Queue::Main))?;
        open.retain(|work| work.buffers.contains(&slot) && !work.is_done());
        Ok(open)
    }

    pub(crate) fn uses_buffer(&self, slot: u32) -> Result<bool> {
        Ok(!self.users(slot)?.is_empty())
    }

    /// Blocks until the work that uses the buffer at `slot` is done.
    pub(crate) fn wait_buffer(&self, slot: u32) -> Result<()> {
        self.users(slot)?.iter().for_each(|work| work.wait());
        Ok(())
    }
}

impl Drop for Submissions {
    /// Points of a closed device count as reached for the others, so its work ends first.
    fn drop(&mut self) {
        let _ = self.wait_idle();
    }
}

/// One submission and the device it runs on. Its failure stays readable, unlike that of a point,
/// which the first wait takes. Dropping one never waits, unless it is the last user of the device.
pub(crate) struct MetalSubmission {
    pub(crate) inner: Arc<Inner>,
    pub(crate) work: Arc<Work>,
}

impl Pending for MetalSubmission {
    fn is_done(&self) -> Result<bool> {
        if !self.work.is_done() {
            return Ok(false);
        }
        self.work.check().map(|()| true)
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        let bell = &self.inner.submissions.bell;
        bell.wait(from_ref(&self.work), timeout)?;
        self.work.check()
    }
}

#[cfg(test)]
mod tests {
    use metal::Device;

    use super::*;

    #[test]
    fn a_buffer_is_busy_until_the_work_that_uses_it_finishes() {
        let Some(device) = Device::system_default() else {
            return;
        };
        let queue = device.new_command_queue();
        let submissions = Submissions::new();
        let cmd = queue.new_command_buffer().to_owned();
        // not committed yet, so it cannot be done
        let work = Arc::new(Work::new(vec![cmd.clone()], vec![3]));
        let point = submissions.points.push(Queue::Main, work);
        assert!(submissions.uses_buffer(3).unwrap());
        assert!(!submissions.uses_buffer(4).unwrap());
        assert!(!submissions.is_done(point).unwrap());
        cmd.commit();
        submissions.wait_buffer(3).unwrap();
        assert!(!submissions.uses_buffer(3).unwrap());
        assert!(submissions.is_done(point).unwrap());
    }
}
