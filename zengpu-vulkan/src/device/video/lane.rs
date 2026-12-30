//! The video decode queue.

use super::*;
use super::{av1, ffi, h264, vp9};

/// What a device needs on for any codec.
const EXTENSIONS: [&CStr; 3] = [
    khr::video_queue::NAME,
    khr::video_decode_queue::NAME,
    khr::synchronization2::NAME,
];

const H264: vk::VideoCodecOperationFlagsKHR = vk::VideoCodecOperationFlagsKHR::DECODE_H264;
const AV1: vk::VideoCodecOperationFlagsKHR = vk::VideoCodecOperationFlagsKHR::DECODE_AV1;
/// The codecs known here, with their extensions and whether this build has them.
const CODECS: [(vk::VideoCodecOperationFlagsKHR, &CStr, bool); 3] = [
    (H264, khr::video_decode_h264::NAME, h264::BUILT),
    (ffi::OPERATION, ffi::NAME, vp9::BUILT),
    (AV1, khr::video_decode_av1::NAME, av1::BUILT),
];

/// The queue family that decodes video on a device, and which codecs.
#[derive(Clone, Copy)]
pub(in crate::device) struct Support {
    pub(in crate::device) family: u32,
    codecs: vk::VideoCodecOperationFlagsKHR,
    tells_status: bool,
}

impl Support {
    /// `None` when `physical` decodes no codec known here. `has` tells which extensions it has.
    pub(in crate::device) fn query(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        has: impl Fn(&CStr) -> bool,
    ) -> Option<Self> {
        if !EXTENSIONS.into_iter().all(&has) {
            return None;
        }
        let mut known = vk::VideoCodecOperationFlagsKHR::empty();
        for (codec, extension, built) in CODECS {
            if built && has(extension) {
                known |= codec;
            }
        }
        let count = unsafe { instance.get_physical_device_queue_family_properties2_len(physical) };
        let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); count];
        let mut status = vec![vk::QueueFamilyQueryResultStatusPropertiesKHR::default(); count];
        let mut families: Vec<_> = video
            .iter_mut()
            .zip(&mut status)
            .map(|(video, status)| {
                vk::QueueFamilyProperties2::default()
                    .push_next(video)
                    .push_next(status)
            })
            .collect();
        unsafe { instance.get_physical_device_queue_family_properties2(physical, &mut families) };
        let decodes: Vec<bool> = families
            .iter()
            .map(|family| {
                let flags = family.queue_family_properties.queue_flags;
                flags.contains(vk::QueueFlags::VIDEO_DECODE_KHR)
            })
            .collect();
        let families = (0..).zip(decodes.iter().zip(video.iter().zip(&status)));
        families
            .filter(|(_, (decodes, _))| **decodes)
            .map(|(family, (_, (video, status)))| Self {
                family,
                codecs: video.video_codec_operations & known,
                tells_status: status.query_result_status_support == vk::TRUE,
            })
            .filter(|support| !support.codecs.is_empty())
            .max_by_key(|support| support.codecs.as_raw().count_ones())
    }

    /// The extensions to turn on.
    pub(in crate::device) fn extensions(self) -> impl Iterator<Item = &'static CStr> {
        let codecs = CODECS.into_iter();
        let codecs = codecs.filter(move |(codec, ..)| self.codecs.contains(*codec));
        EXTENSIONS
            .into_iter()
            .chain(codecs.map(|(_, extension, _)| extension))
    }

    pub(in crate::device) fn vp9(self) -> bool {
        self.codecs.contains(ffi::OPERATION)
    }
}

/// The video decode queue and the commands for it.
pub(crate) struct VideoLane {
    pub(super) family: u32,
    codecs: vk::VideoCodecOperationFlagsKHR,
    /// Whether it answers how a picture went.
    pub(super) tells_status: bool,
    queue: vk::Queue,
    pub(in crate::device) lock: Mutex<()>,
    pub(super) instance: khr::video_queue::Instance,
    pub(super) coding: khr::video_queue::Device,
    pub(super) decoding: khr::video_decode_queue::Device,
}

impl VideoLane {
    /// `device` was made with the extensions and a queue of `support`.
    pub(in crate::device) fn new(shared: &VulkanShared, device: &Device, support: Support) -> Self {
        let instance = &shared.instance;
        let Support {
            family,
            codecs,
            tells_status,
        } = support;
        Self {
            family,
            codecs,
            tells_status,
            queue: unsafe { device.get_device_queue(family, 0) },
            lock: Mutex::new(()),
            instance: khr::video_queue::Instance::new(&shared.entry, instance),
            coding: khr::video_queue::Device::new(instance, device),
            decoding: khr::video_decode_queue::Device::new(instance, device),
        }
    }

    pub(super) fn decodes(&self, codec: VideoCodec) -> bool {
        match codec {
            VideoCodec::H264 => self.codecs.contains(H264),
            VideoCodec::Vp9 => self.codecs.contains(ffi::OPERATION),
            VideoCodec::Av1 => self.codecs.contains(AV1),
            _ => false,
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
