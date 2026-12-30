//! Queues, points on them, and the open work a backend keeps behind each point.

use std::array::from_fn;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use crate::{GpuError, Result, UsageError};

/// Where work runs. Work on one queue runs in order; queues run beside each other. A device
/// without a queue of its own for `Compute` or `Copy` runs that work on `Main`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum Queue {
    #[default]
    Main,
    Compute,
    Copy,
    /// Host writes, on a backend that runs them beside the others. Ops given to it run on `Main`.
    Upload,
}

impl Queue {
    pub const ALL: [Self; 4] = [Self::Main, Self::Compute, Self::Copy, Self::Upload];
}

/// The end of one submission, from `GpuDevice::submit`. Plain data: copy it, keep it, drop it.
/// Wait for it on the host, or hand it to a later submit to wait on the GPU.
///
/// Reached only after everything given to its queue before it. The default is [`Point::DONE`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Point {
    device: u32,
    queue: Queue,
    value: u64,
}

impl Point {
    /// Reached from the start, on every device.
    pub const DONE: Self = Self {
        device: 0,
        queue: Queue::Main,
        value: 0,
    };

    /// Queue the work went to, which may not be the one asked for.
    pub const fn queue(self) -> Queue {
        self.queue
    }

    /// Place on the queue. Later points of one queue have larger values.
    pub const fn value(self) -> u64 {
        self.value
    }
}

struct Open<W> {
    last: u64,
    /// Work of `last - len + 1 ..= last`, with no gaps.
    work: VecDeque<W>,
}

impl<W> Open<W> {
    fn first(&self) -> u64 {
        self.last - self.work.len() as u64 + 1
    }
}

struct Lane<W> {
    /// Highest value known to be reached.
    done: AtomicU64,
    open: Mutex<Open<W>>,
}

/// Open submissions of one device, by [`Point`]. For backends: `W` is what tells that a
/// submission has finished, like an event or a fence.
pub struct Timeline<W> {
    device: u32,
    lanes: [Lane<W>; Queue::ALL.len()],
}

impl<W: Clone> Timeline<W> {
    pub fn new() -> Self {
        static DEVICES: AtomicU32 = AtomicU32::new(1);
        Self {
            device: DEVICES.fetch_add(1, Ordering::Relaxed),
            lanes: from_fn(|_| Lane {
                done: AtomicU64::new(0),
                open: Mutex::new(Open {
                    last: 0,
                    work: VecDeque::new(),
                }),
            }),
        }
    }

    fn point(&self, queue: Queue, value: u64) -> Point {
        Point {
            device: self.device,
            queue,
            value,
        }
    }

    fn open(&self, queue: Queue) -> MutexGuard<'_, Open<W>> {
        let open = &self.lanes[queue as usize].open;
        open.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Whether `point` was issued here.
    pub fn owns(&self, point: Point) -> bool {
        point.device == self.device
    }

    /// The value the next [`Self::push`] gives, for work that must signal it. Hold the same lock
    /// from here to the push.
    pub fn next(&self, queue: Queue) -> u64 {
        self.open(queue).last + 1
    }

    /// The point with `value` on `queue`, for a backend whose device reports values.
    pub fn at(&self, queue: Queue, value: u64) -> Point {
        self.point(queue, value)
    }

    /// Adds submitted work. Hold the lock that orders native submission on `queue`, so points
    /// follow the order the device sees.
    pub fn push(&self, queue: Queue, work: W) -> Point {
        let mut open = self.open(queue);
        open.last += 1;
        open.work.push_back(work);
        self.point(queue, open.last)
    }

    /// Work behind `point`, or `None` once it is settled. Fails for a point of another device.
    pub fn find(&self, point: Point) -> Result<Option<W>> {
        if point == Point::DONE {
            return Ok(None);
        }
        if !self.owns(point) {
            return Err(foreign());
        }
        if point.value
            <= self.lanes[point.queue as usize]
                .done
                .load(Ordering::Acquire)
        {
            return Ok(None);
        }
        let open = self.open(point.queue);
        // settled since the check above
        let Some(at) = point.value.checked_sub(open.first()) else {
            return Ok(None);
        };
        Ok(open.work.get(at as usize).cloned())
    }

    /// Open work up to and including `point`, oldest first. For a device whose work may finish out
    /// of order: the point is done once all of it is.
    pub fn up_to(&self, point: Point) -> Result<Vec<W>> {
        if point == Point::DONE {
            return Ok(Vec::new());
        }
        if !self.owns(point) {
            return Err(foreign());
        }
        let open = self.open(point.queue);
        let count = (point.value + 1).saturating_sub(open.first()) as usize;
        Ok(open.work.iter().take(count).cloned().collect())
    }

    /// Closes `point` and all work before it on its queue, and returns that work, oldest first.
    /// Each piece comes back once, however many callers saw it finish.
    #[must_use = "the returned work holds resources to free"]
    pub fn settle(&self, point: Point) -> Vec<W> {
        if !self.owns(point) {
            return Vec::new();
        }
        let mut open = self.open(point.queue);
        let value = point.value.min(open.last);
        let count = (value + 1).saturating_sub(open.first()) as usize;
        if count == 0 {
            return Vec::new();
        }
        let settled = open.work.drain(..count).collect();
        self.lanes[point.queue as usize]
            .done
            .store(value, Ordering::Release);
        settled
    }

    /// Highest value on `queue` known to be reached.
    pub fn done(&self, queue: Queue) -> u64 {
        self.lanes[queue as usize].done.load(Ordering::Acquire)
    }

    /// Last point issued on `queue`, or [`Point::DONE`] with nothing open there.
    pub fn last(&self, queue: Queue) -> Point {
        let open = self.open(queue);
        if open.work.is_empty() {
            Point::DONE
        } else {
            self.point(queue, open.last)
        }
    }

    /// Settles all work on `queue` that `done` says has finished, once at least `long` pieces are
    /// open. Work finishes in order, so this asks about few of them, and about one if the oldest
    /// still runs.
    pub fn settle_done(
        &self,
        queue: Queue,
        long: usize,
        mut done: impl FnMut(&W) -> Result<bool>,
    ) -> Result<Vec<W>> {
        let mut open = self.open(queue);
        if open.work.len() < long.max(1) || !done(&open.work[0])? {
            return Ok(Vec::new());
        }
        let (mut finished, mut end) = (1, open.work.len());
        while finished < end {
            let middle = finished + (end - finished) / 2;
            if done(&open.work[middle])? {
                finished = middle + 1;
            } else {
                end = middle;
            }
        }
        let value = open.first() + finished as u64 - 1;
        let settled = open.work.drain(..finished).collect();
        self.lanes[queue as usize]
            .done
            .store(value, Ordering::Release);
        Ok(settled)
    }
}

impl<W: Clone> Default for Timeline<W> {
    fn default() -> Self {
        Self::new()
    }
}

fn foreign() -> GpuError {
    GpuError::InvalidUsage(UsageError::BindingMismatch(
        "point is from another device".into(),
    ))
}

/// Timelines of all open devices of a backend whose devices can wait for each other.
pub struct Timelines<W>(Mutex<Vec<(u32, Weak<Timeline<W>>)>>);

impl<W: Clone> Timelines<W> {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// Opens a timeline the others can find.
    pub fn open(&self) -> Arc<Timeline<W>> {
        let timeline = Arc::new(Timeline::new());
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|(_, timeline)| timeline.strong_count() > 0);
        all.push((timeline.device, Arc::downgrade(&timeline)));
        timeline
    }

    /// The timeline that issued `point`, or `None` once its device has closed, which finished its
    /// work first. Fails for a point of another backend.
    pub fn of(&self, point: Point) -> Result<Option<Arc<Timeline<W>>>> {
        let all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let found = all.iter().find(|(device, _)| *device == point.device);
        Ok(found.ok_or_else(foreign)?.1.upgrade())
    }

    /// Work behind a point of any device here, or `None` once it is settled.
    pub fn find(&self, point: Point) -> Result<Option<W>> {
        if point == Point::DONE {
            return Ok(None);
        }
        self.of(point)?
            .map_or(Ok(None), |timeline| timeline.find(point))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settling_a_point_closes_all_before_it_once() {
        let line = Timeline::new();
        let points = ["a", "b", "c"].map(|work| line.push(Queue::Main, work));
        let other = line.push(Queue::Compute, "d");
        assert_eq!(line.find(points[1]).unwrap(), Some("b"));
        assert_eq!(line.settle(points[1]), ["a", "b"]);
        assert!(line.settle(points[0]).is_empty());
        assert_eq!(line.find(points[0]).unwrap(), None);
        // queues are apart
        assert_eq!(line.find(other).unwrap(), Some("d"));
        assert_eq!(line.settle(points[2]), ["c"]);
        assert_eq!(line.last(Queue::Main), Point::DONE);
        assert!(line.push(Queue::Main, "e").value() > points[2].value());
    }

    #[test]
    fn finished_work_settles_up_to_the_first_still_running() {
        for finished in 0..=5u64 {
            let line = Timeline::new();
            let points: Vec<_> = (1..=5u64).map(|n| line.push(Queue::Main, n)).collect();
            let done = |n: &u64| Ok(*n <= finished);
            assert!(line.settle_done(Queue::Main, 6, done).unwrap().is_empty());
            let settled = line.settle_done(Queue::Main, 1, done).unwrap();
            assert_eq!(settled, (1..=finished).collect::<Vec<_>>());
            for (point, n) in points.iter().zip(1..) {
                let open = line.find(*point).unwrap();
                assert_eq!(open, (n > finished).then_some(n));
            }
        }
    }

    #[test]
    fn points_of_other_devices_are_refused() {
        let (one, two) = (Timeline::new(), Timeline::<()>::new());
        let point = one.push(Queue::Main, ());
        assert!(two.find(point).is_err());
        assert!(two.settle(point).is_empty());
        assert!(two.find(Point::DONE).unwrap().is_none());
    }

    #[test]
    fn a_closed_device_has_reached_its_points() {
        let all = Timelines::new();
        let one = all.open();
        let point = one.push(Queue::Main, 7);
        assert_eq!(all.find(point).unwrap(), Some(7));
        drop(one);
        assert_eq!(all.find(point).unwrap(), None);
        assert!(all.find(Timeline::new().push(Queue::Main, 1)).is_err());
    }
}
