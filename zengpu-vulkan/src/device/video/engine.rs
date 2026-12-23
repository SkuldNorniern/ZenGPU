//! What every codec's decoder has: a session, uploads, and the timeline that keeps the queues in
//! turn.

use super::record::Picture;
use super::upload::Uploads;
use super::*;

/// Waits for `value` on `timeline`.
fn wait(device: &VulkanDevice, timeline: vk::Semaphore, value: u64) -> Result<()> {
    let (semaphores, values) = ([timeline], [value]);
    let info = vk::SemaphoreWaitInfo::default()
        .semaphores(&semaphores)
        .values(&values);
    unsafe { device.inner.device.wait_semaphores(&info, u64::MAX) }
        .map_err(|e| map_vk_err("vkWaitSemaphores", e))
}

pub(super) struct Engine {
    pub(super) session: Session,
    uploads: Uploads,
    timeline: vk::Semaphore,
    /// The last value the timeline is to reach.
    submitted: u64,
}

impl Engine {
    pub(super) fn new(device: &VulkanDevice, lane: &VideoLane, session: Session) -> Result<Self> {
        let uploads = match Uploads::new(device, lane) {
            Ok(uploads) => uploads,
            Err(error) => {
                session.destroy(device, lane);
                return Err(error);
            }
        };
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        match unsafe { device.inner.device.create_semaphore(&info, None) } {
            Ok(timeline) => Ok(Self {
                session,
                uploads,
                timeline,
                submitted: 0,
            }),
            Err(error) => {
                uploads.destroy(device);
                session.destroy(device, lane);
                Err(map_vk_err("vkCreateSemaphore", error))
            }
        }
    }

    /// Waits until the GPU is done with all that was asked so far.
    pub(super) fn wait(&self, device: &VulkanDevice) -> Result<()> {
        wait(device, self.timeline, self.submitted)
    }

    /// Goes on with `session`. The pictures of the one before are gone.
    pub(super) fn replace(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        session: Session,
    ) -> Result<()> {
        if let Err(error) = self.wait(device) {
            session.destroy(device, lane);
            return Err(error);
        }
        mem::replace(&mut self.session, session).destroy(device, lane);
        Ok(())
    }

    /// Decodes `picture` from `data`, given in parts.
    pub(super) fn decode(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        data: &[&[u8]],
        picture: &Picture<'_>,
    ) -> Result<()> {
        let upload = self.uploads.next();
        wait(device, self.timeline, upload.done)?;
        self.session.check(&device.inner.device)?;
        upload.fill(device, &self.session, data)?;
        let dev = &device.inner.device;
        self.session.record(dev, lane, upload, picture)?;
        let link = Link {
            timeline: self.timeline,
            wait: self.submitted,
            signal: self.submitted + 1,
        };
        lane.submit(dev, upload.cmd, link)?;
        upload.done = link.signal;
        self.submitted = link.signal;
        self.session.fresh = false;
        if let Some(statuses) = &mut self.session.statuses {
            statuses.ask(upload.index);
        }
        Ok(())
    }

    /// Copies the picture in `slot`, from `origin` on, to `targets`.
    pub(super) fn show(
        &mut self,
        device: &VulkanDevice,
        slot: usize,
        origin: (u32, u32),
        targets: &[Target; 2],
    ) -> Result<Submission> {
        let link = Link {
            timeline: self.timeline,
            wait: self.submitted,
            signal: self.submitted + 1,
        };
        let submission = device.copy_picture(&self.session, slot, origin, targets, link)?;
        self.submitted = link.signal;
        Ok(submission)
    }

    /// Frees everything. The GPU must be done with it.
    pub(super) fn destroy(self, device: &VulkanDevice, lane: &VideoLane) {
        self.uploads.destroy(device);
        self.session.destroy(device, lane);
        unsafe { device.inner.device.destroy_semaphore(self.timeline, None) };
    }
}
