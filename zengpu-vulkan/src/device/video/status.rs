//! Asks the hardware whether pictures were decoded right.

use super::*;

/// One query for each picture on its way.
pub(super) struct Statuses {
    pool: vk::QueryPool,
    /// Queries that wait for an answer.
    asked: Vec<bool>,
}

impl Statuses {
    pub(super) fn new(device: &VulkanDevice, profile: Profile, count: usize) -> Result<Self> {
        let pool = with_profile(profile, |profile| {
            let info = vk::QueryPoolCreateInfo {
                p_next: (&raw const *profile).cast(),
                ..vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::RESULT_STATUS_ONLY_KHR)
                    .query_count(count as u32)
            };
            unsafe { device.inner.device.create_query_pool(&info, None) }
        })
        .map_err(|e| map_vk_err("vkCreateQueryPool", e))?;
        Ok(Self {
            pool,
            asked: vec![false; count],
        })
    }

    /// Records a reset of query `at`. It goes before the coding scope.
    pub(super) fn reset(&self, dev: &Device, cmd: vk::CommandBuffer, at: usize) {
        unsafe { dev.cmd_reset_query_pool(cmd, self.pool, at as u32, 1) };
    }

    pub(super) fn begin(&self, dev: &Device, cmd: vk::CommandBuffer, at: usize) {
        let flags = vk::QueryControlFlags::empty();
        unsafe { dev.cmd_begin_query(cmd, self.pool, at as u32, flags) };
    }

    pub(super) fn end(&self, dev: &Device, cmd: vk::CommandBuffer, at: usize) {
        unsafe { dev.cmd_end_query(cmd, self.pool, at as u32) };
    }

    /// Query `at` was submitted.
    pub(super) fn ask(&mut self, at: usize) {
        self.asked[at] = true;
    }

    /// Whether a picture failed, of those done since the last call.
    pub(super) fn failed(&mut self, dev: &Device) -> bool {
        let flags = vk::QueryResultFlags::WITH_STATUS_KHR;
        let mut failed = false;
        for (at, asked) in self
            .asked
            .iter_mut()
            .enumerate()
            .filter(|(_, asked)| **asked)
        {
            let mut status = [vk::QueryResultStatusKHR::NOT_READY];
            let read =
                unsafe { dev.get_query_pool_results(self.pool, at as u32, &mut status, flags) };
            if read.is_ok() && status[0] != vk::QueryResultStatusKHR::NOT_READY {
                *asked = false;
                // NVIDIA's tells of a timeout with a value above 0, which should mean success
                failed |= status[0] != vk::QueryResultStatusKHR::COMPLETE;
            }
        }
        failed
    }

    pub(super) fn destroy(&self, dev: &Device) {
        unsafe { dev.destroy_query_pool(self.pool, None) };
    }
}
