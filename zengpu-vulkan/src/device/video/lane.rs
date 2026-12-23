//! The video decode queue.

use super::*;

/// What a device needs on for video decoding.
pub(in crate::device) const EXTENSIONS: [&CStr; 4] = [
    khr::video_queue::NAME,
    khr::video_decode_queue::NAME,
    khr::video_decode_h264::NAME,
    khr::synchronization2::NAME,
];

/// The video decode queue and the commands for it.
pub(crate) struct VideoLane {
    pub(super) family: u32,
    queue: vk::Queue,
    lock: Mutex<()>,
    pub(super) instance: khr::video_queue::Instance,
    pub(super) coding: khr::video_queue::Device,
    pub(super) decoding: khr::video_decode_queue::Device,
}

impl VideoLane {
    /// `device` was made with [`EXTENSIONS`] and a queue of `family`.
    pub(in crate::device) fn new(shared: &VulkanShared, device: &Device, family: u32) -> Self {
        let instance = &shared.instance;
        Self {
            family,
            queue: unsafe { device.get_device_queue(family, 0) },
            lock: Mutex::new(()),
            instance: khr::video_queue::Instance::new(&shared.entry, instance),
            coding: khr::video_queue::Device::new(instance, device),
            decoding: khr::video_decode_queue::Device::new(instance, device),
        }
    }

    pub(super) fn submit(&self, device: &Device, cmd: vk::CommandBuffer, link: Link) -> Result<()> {
        let (commands, semaphores) = ([cmd], [link.timeline]);
        let (waits, signals) = ([link.wait], [link.signal]);
        let mut values = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&waits)
            .signal_semaphore_values(&signals);
        let info = vk::SubmitInfo::default()
            .command_buffers(&commands)
            .wait_semaphores(&semaphores)
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])
            .signal_semaphores(&semaphores)
            .push_next(&mut values);
        let _queue = self.lock.lock().unwrap();
        unsafe { device.queue_submit(self.queue, &[info], vk::Fence::null()) }
            .map_err(|e| map_vk_err("vkQueueSubmit", e))
    }
}

/// The queue family that decodes H.264, when the device has one.
pub(in crate::device) fn decode_family(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Option<u32> {
    let count = unsafe { instance.get_physical_device_queue_family_properties2_len(physical) };
    let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); count];
    let mut families: Vec<_> = video
        .iter_mut()
        .map(|video| vk::QueueFamilyProperties2::default().push_next(video))
        .collect();
    unsafe { instance.get_physical_device_queue_family_properties2(physical, &mut families) };
    let decodes: Vec<bool> = families
        .iter()
        .map(|family| {
            let flags = family.queue_family_properties.queue_flags;
            flags.contains(vk::QueueFlags::VIDEO_DECODE_KHR)
        })
        .collect();
    let h264 = vk::VideoCodecOperationFlagsKHR::DECODE_H264;
    let mut both = decodes.iter().zip(&video);
    let found = both.position(|(&on, video)| on && video.video_codec_operations.contains(h264));
    found.map(|family| family as u32)
}
