//! The one way onto the queues. Batches, lists, frames and transfers all go through
//! [`Queues::submit`] and end at a point. Each lane signals its timeline semaphore with the values
//! of its points, so one counter read settles all that finished.

use std::hint::spin_loop;
use std::time::Instant;

use super::*;

/// Time a wait polls before it blocks. Waking from a block costs more than most small kernels.
const WAIT_SPIN: Duration = Duration::from_micros(100);

/// Which queue work goes to. `Async` only on a GPU with a compute family of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Main,
    Async,
}

impl Lane {
    const ALL: [Self; 2] = [Self::Main, Self::Async];

    /// Queue its points are on.
    pub(super) fn queue(self) -> Queue {
        match self {
            Lane::Main => Queue::Main,
            Lane::Async => Queue::Compute,
        }
    }

    fn of(point: Point) -> Self {
        match point.queue() {
            Queue::Main => Lane::Main,
            _ => Lane::Async,
        }
    }
}

/// Compute queue beside the main one. Its timeline carries the values of its points.
pub(crate) struct AsyncLane {
    pub queue: vk::Queue,
    pub lock: Mutex<()>,
    pub timeline: vk::Semaphore,
}

/// A place on both lanes, by point value. Lanes finish apart from each other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stamp {
    pub main: u64,
    pub compute: u64,
}

impl Stamp {
    pub(crate) fn of(point: Point) -> Self {
        match Lane::of(point) {
            Lane::Main => Self {
                main: point.value(),
                compute: 0,
            },
            Lane::Async => Self {
                main: 0,
                compute: point.value(),
            },
        }
    }

    fn on(self, lane: Lane) -> u64 {
        match lane {
            Lane::Main => self.main,
            Lane::Async => self.compute,
        }
    }

    /// The later place on each lane.
    pub(crate) fn latest(self, other: Self) -> Self {
        Self {
            main: self.main.max(other.main),
            compute: self.compute.max(other.compute),
        }
    }

    pub(crate) fn reached_by(self, done: Self) -> bool {
        self.main <= done.main && self.compute <= done.compute
    }
}

/// Semaphores besides the lane's own that one submission waits for, before the given stages, and
/// signals. Values are for timeline semaphores, others ignore them.
#[derive(Clone, Copy)]
pub(crate) struct Handoff {
    pub wait: Option<((vk::Semaphore, u64), vk::PipelineStageFlags)>,
    pub signal: Option<(vk::Semaphore, u64)>,
}

/// New images nobody has moved to their resting layout yet. The next submit on either lane does.
#[derive(Default)]
struct Fresh {
    parts: Vec<Part>,
    /// The last submission that moved some.
    prepared: Point,
}

/// Command buffers behind a point, back to their pool when it settles. Null for none.
#[derive(Clone, Copy, Default)]
struct Work {
    cmds: [vk::CommandBuffer; 2],
}

impl VulkanDeviceInner {
    /// The error of `op`. A lost device is remembered.
    fn failed(&self, op: &str, e: vk::Result) -> GpuError {
        if e == vk::Result::ERROR_DEVICE_LOST {
            self.lost.store(true, Ordering::Release);
        }
        map_vk_err(op, e)
    }

    /// The value `timeline` is at.
    pub(super) fn reached(&self, timeline: vk::Semaphore) -> Result<u64> {
        match unsafe { self.device.get_semaphore_counter_value(timeline) } {
            // what a driver may report once the device is gone
            Ok(u64::MAX) => Err(self.failed("", vk::Result::ERROR_DEVICE_LOST)),
            Ok(value) => Ok(value),
            Err(e) => Err(self.failed("vkGetSemaphoreCounterValue", e)),
        }
    }

    /// Blocks until `timeline` is at `value`.
    pub(super) fn wait_reached(
        &self,
        timeline: vk::Semaphore,
        value: u64,
        timeout: Duration,
    ) -> Result<()> {
        let start = Instant::now();
        while start.elapsed() < WAIT_SPIN.min(timeout) {
            if self.reached(timeline)? >= value {
                return Ok(());
            }
            spin_loop();
        }
        let (semaphores, values) = ([timeline], [value]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let timeout = timeout.as_nanos().min(u128::from(u64::MAX)) as u64;
        match unsafe { self.device.wait_semaphores(&info, timeout) } {
            Ok(()) => Ok(()),
            Err(vk::Result::TIMEOUT) => Err(GpuError::Timeout),
            Err(e) => Err(self.failed("vkWaitSemaphores", e)),
        }
    }
}

/// Both lanes: what runs on them, the command buffers for it, and what must outlive it. Takes no
/// table lock, so it may be used with tables locked.
pub(crate) struct Queues {
    inner: Arc<VulkanDeviceInner>,
    points: Timeline<Work>,
    main_pool: CmdListPool,
    /// Command buffers for the async queue's family.
    async_pool: Option<CmdListPool>,
    /// Lock order: a lane, then this. Held until the work that prepares them has its point.
    fresh: Mutex<Fresh>,
    pub(crate) lifetime: Mutex<VulkanLifetimeState>,
}

impl Queues {
    pub(super) fn new(inner: &Arc<VulkanDeviceInner>, async_family: Option<u32>) -> Self {
        let pool = |family| CmdListPool::new(Arc::clone(inner), family);
        Self {
            inner: Arc::clone(inner),
            points: Timeline::new(),
            main_pool: pool(inner.queue_family),
            async_pool: async_family.map(pool),
            fresh: Mutex::default(),
            lifetime: Mutex::default(),
        }
    }

    pub(crate) fn device(&self) -> Arc<VulkanDeviceInner> {
        Arc::clone(&self.inner)
    }

    pub(crate) fn pool(&self, lane: Lane) -> &CmdListPool {
        match (lane, &self.async_pool) {
            (Lane::Async, Some(pool)) => pool,
            _ => &self.main_pool,
        }
    }

    /// Puts a new image in its resting layout before any work submitted from now on.
    pub(crate) fn prepare(&self, part: Part) {
        self.fresh.lock().unwrap().parts.push(part);
    }

    /// Drops `image` from those to prepare. Call before looking at what is submitted, to destroy it
    /// after that.
    pub(crate) fn forget(&self, image: vk::Image) {
        let mut fresh = self.fresh.lock().unwrap();
        fresh.parts.retain(|part| part.image != image);
    }

    /// The end of all work submitted so far. A lane with nothing open counts as 0.
    pub(crate) fn submitted(&self) -> Stamp {
        let [main, compute] = Lane::ALL.map(|lane| self.points.last(lane.queue()).value());
        Stamp { main, compute }
    }

    /// How far each lane was last seen.
    pub(crate) fn done(&self) -> Stamp {
        let [main, compute] = Lane::ALL.map(|lane| self.points.done(lane.queue()));
        Stamp { main, compute }
    }

    /// No work was open when last looked.
    pub(crate) fn idle(&self) -> bool {
        self.submitted() == Stamp::default()
    }

    /// Takes back the command buffers of `point` and all before it. True if there was open work.
    fn settle(&self, point: Point) -> bool {
        let work = self.points.settle(point);
        let pool = self.pool(Lane::of(point));
        for cmd in work.iter().flat_map(|one| one.cmds) {
            if cmd != vk::CommandBuffer::null() {
                pool.release(cmd);
            }
        }
        !work.is_empty()
    }

    /// Settles every point the GPU has reached. True if there was one.
    pub(crate) fn settle_reached(&self) -> Result<bool> {
        let mut any = false;
        for lane in Lane::ALL {
            if self.points.last(lane.queue()) == Point::DONE {
                continue;
            }
            let (_, _, timeline) = self.inner.lane(lane);
            let reached = self.inner.reached(timeline)?;
            any |= self.settle(self.points.at(lane.queue(), reached));
        }
        Ok(any)
    }

    /// For a device with no work left running: settles all, reached or not.
    pub(super) fn settle_all(&self) {
        for lane in Lane::ALL {
            self.settle(self.points.last(lane.queue()));
        }
    }

    /// Whether `point` is settled. Does not ask the GPU.
    pub(crate) fn is_settled(&self, point: Point) -> Result<bool> {
        Ok(self.points.find(point)?.is_none())
    }

    /// Blocks until the GPU reaches `point`. True if that settled some work.
    pub(crate) fn wait(&self, point: Point, timeout: Duration) -> Result<bool> {
        if self.is_settled(point)? {
            return Ok(false);
        }
        let (_, _, timeline) = self.inner.lane(Lane::of(point));
        self.inner.wait_reached(timeline, point.value(), timeout)?;
        Ok(self.settle(point))
    }

    /// Waits for everything the device was given, on every queue.
    pub(crate) fn wait_idle(&self) -> Result<()> {
        // Vulkan wants every queue left alone meanwhile, so what is open under the locks is done
        let _main = self.inner.queue_lock.lock().unwrap();
        let _async = self
            .inner
            .async_lane
            .as_ref()
            .map(|lane| lane.lock.lock().unwrap());
        let _video = self
            .inner
            .video_lane
            .as_ref()
            .map(|lane| lane.lock.lock().unwrap());
        unsafe { self.inner.device.device_wait_idle() }
            .map_err(|e| self.inner.failed("vkDeviceWaitIdle", e))?;
        self.settle_all();
        Ok(())
    }

    /// Work on buffer slot `index` that is still open on `lane`.
    pub(super) fn open_use(&self, index: u32, lane: Lane) -> Option<Point> {
        let used = self.lifetime.lock().unwrap().last_use(index).on(lane);
        (used > self.done().on(lane)).then(|| self.points.at(lane.queue(), used))
    }

    /// Notes that the work up to `point` uses the buffer slots `uses`.
    pub(crate) fn mark_used(&self, uses: &[u32], point: Point) {
        if !uses.is_empty() {
            let mut lifetime = self.lifetime.lock().unwrap();
            lifetime.mark_used(uses, Stamp::of(point));
        }
    }

    /// A command buffer for `lane`, filled by `record` and ended.
    pub(crate) fn record(
        &self,
        lane: Lane,
        record: impl FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    ) -> Result<vk::CommandBuffer> {
        let pool = self.pool(lane);
        let cmd = pool.acquire()?;
        let recorded = record(&self.inner.device, cmd);
        let ended = unsafe { self.inner.device.end_command_buffer(cmd) }
            .map_err(|e| map_vk_err("vkEndCommandBuffer", e));
        match recorded.and(ended) {
            Ok(()) => Ok(cmd),
            Err(e) => {
                pool.release(cmd);
                Err(e)
            }
        }
    }

    /// Records `record` and submits it to the main queue.
    pub(crate) fn send(
        &self,
        record: impl FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    ) -> Result<Point> {
        let cmd = self.record(Lane::Main, record)?;
        self.submit(Lane::Main, cmd, &[], None)
    }

    /// [`Self::send`], then waits for it.
    pub(crate) fn run(
        &self,
        record: impl FnOnce(&Device, vk::CommandBuffer) -> Result<()>,
    ) -> Result<()> {
        let point = self.send(record)?;
        self.wait(point, Duration::MAX).map(drop)
    }

    /// Submits `cmd`, an ended buffer of the lane's pool, after `waits`. It goes back to the pool
    /// once the work is done, or now if the submit fails.
    pub(crate) fn submit(
        &self,
        lane: Lane,
        cmd: vk::CommandBuffer,
        waits: &[Point],
        handoff: Option<Handoff>,
    ) -> Result<Point> {
        let submitted = self.enqueue(lane, Some(cmd), true, waits, handoff);
        if submitted.is_err() {
            self.pool(lane).release(cmd);
        }
        submitted
    }

    /// [`Self::submit`] on the main queue for a command buffer the caller keeps.
    pub(crate) fn submit_borrowed(
        &self,
        cmd: vk::CommandBuffer,
        handoff: Option<Handoff>,
    ) -> Result<Point> {
        self.enqueue(Lane::Main, Some(cmd), false, &[], handoff)
    }

    /// The point that prepared the last new images, which work on the async lane has to wait for:
    /// the main queue prepares them, as its family can handle every format.
    fn prepared(&self) -> Result<Point> {
        let last = {
            let fresh = self.fresh.lock().unwrap();
            fresh.parts.is_empty().then_some(fresh.prepared)
        };
        last.map_or_else(|| self.enqueue(Lane::Main, None, false, &[], None), Ok)
    }

    /// Moves the new images in `fresh` to their resting layouts.
    fn record_fresh(&self, fresh: &Fresh) -> Result<Option<vk::CommandBuffer>> {
        if fresh.parts.is_empty() {
            return Ok(None);
        }
        let all: Vec<_> = fresh
            .parts
            .iter()
            .map(|part| {
                barrier::image(
                    part.image,
                    part.range,
                    (vk::ImageLayout::UNDEFINED, part.rest),
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                )
            })
            .collect();
        self.record(Lane::Main, |dev, cmd| {
            let (none, any) = (
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
            );
            unsafe { barrier::submit(dev, cmd, none, any, &[], &[], &all) };
            Ok(())
        })
        .map(Some)
    }

    /// `pooled`: `cmd` goes back to the pool when its work settles.
    fn enqueue(
        &self,
        lane: Lane,
        cmd: Option<vk::CommandBuffer>,
        pooled: bool,
        waits: &[Point],
        handoff: Option<Handoff>,
    ) -> Result<Point> {
        let mut before = Vec::new();
        let mut before_values = Vec::new();
        let mut stages = Vec::new();
        if let Some(((semaphore, value), stage)) = handoff.and_then(|handoff| handoff.wait) {
            before.push(semaphore);
            before_values.push(value);
            stages.push(stage);
        }
        let prepared = match lane {
            Lane::Main => Point::DONE,
            Lane::Async => self.prepared()?,
        };
        for &point in waits.iter().chain([&prepared]) {
            // one queue already runs in order
            if !self.is_settled(point)? && Lane::of(point) != lane {
                before.push(self.inner.lane(Lane::of(point)).2);
                before_values.push(point.value());
                stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
            }
        }
        let (queue, lock, timeline) = self.inner.lane(lane);
        // held until the point is out, so points follow queue order
        let _queue = lock.lock().unwrap();
        let mut fresh = (lane == Lane::Main).then(|| self.fresh.lock().unwrap());
        let before_it = match &fresh {
            Some(fresh) => self.record_fresh(fresh)?,
            None => None,
        };
        let cmds: Vec<_> = before_it.into_iter().chain(cmd).collect();
        let next = self.points.next(lane.queue());
        let signal = handoff.and_then(|handoff| handoff.signal);
        let (other, value) = signal.unwrap_or_default();
        let (signals, values) = ([timeline, other], [next, value]);
        let count = 1 + usize::from(signal.is_some());
        let mut timelines = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&before_values)
            .signal_semaphore_values(&values[..count]);
        let info = vk::SubmitInfo::default()
            .command_buffers(&cmds)
            .wait_semaphores(&before)
            .wait_dst_stage_mask(&stages)
            .signal_semaphores(&signals[..count])
            .push_next(&mut timelines);
        let submitted = unsafe {
            self.inner
                .device
                .queue_submit(queue, &[info], vk::Fence::null())
        };
        if let Err(e) = submitted {
            if let Some(cmd) = before_it {
                self.main_pool.release(cmd);
            }
            return Err(self.inner.failed("vkQueueSubmit", e));
        }
        let cmds = [before_it, cmd.filter(|_| pooled)].map(Option::unwrap_or_default);
        let point = self.points.push(lane.queue(), Work { cmds });
        if let Some(fresh) = &mut fresh
            && before_it.is_some()
        {
            fresh.parts.clear();
            fresh.prepared = point;
        }
        Ok(point)
    }

    /// A point no work reaches, for tests of what waits for one.
    #[cfg(test)]
    pub(crate) fn pretend_work(&self) -> Point {
        self.points.push(Queue::Main, Work::default())
    }

    #[cfg(test)]
    pub(crate) fn pretend_done(&self, point: Point) {
        self.settle(point);
    }

    /// Main queue submissions not settled yet.
    #[cfg(test)]
    pub(crate) fn open_count(&self) -> usize {
        self.points
            .up_to(self.points.last(Queue::Main))
            .unwrap()
            .len()
    }
}

/// Main-queue work behind a readback, which outlives no more than the Vulkan device itself. The
/// device settles the point on its own.
pub(super) struct MainWork {
    inner: Arc<VulkanDeviceInner>,
    value: u64,
}

impl MainWork {
    pub(super) fn new(inner: &Arc<VulkanDeviceInner>, point: Point) -> Self {
        Self {
            inner: Arc::clone(inner),
            value: point.value(),
        }
    }
}

impl Pending for MainWork {
    fn is_done(&self) -> Result<bool> {
        Ok(self.inner.reached(self.inner.timeline)? >= self.value)
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        self.inner
            .wait_reached(self.inner.timeline, self.value, timeout)
    }
}
