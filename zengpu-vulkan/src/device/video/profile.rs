//! Video profiles and what a device decodes of them.

use super::*;

/// Samples of every picture: 8-bit luma, then Cb and Cr side by side.
pub(super) const FORMAT: vk::Format = vk::Format::G8_B8R8_2PLANE_420_UNORM;

/// The H.264 profile that covers the most.
pub(super) const HIGH: u8 = 100;

/// Runs `f` with the description of an H.264 profile, whose parts point at each other.
pub(super) fn with_profile<T>(profile: u8, f: impl FnOnce(&vk::VideoProfileInfoKHR<'_>) -> T) -> T {
    let mut h264 = vk::VideoDecodeH264ProfileInfoKHR::default()
        .std_profile_idc(u32::from(profile))
        .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
    let eight = vk::VideoComponentBitDepthFlagsKHR::TYPE_8;
    let info = vk::VideoProfileInfoKHR::default()
        .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H264)
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(eight)
        .chroma_bit_depth(eight)
        .push_next(&mut h264);
    f(&info)
}

/// What a device decodes of a profile, and how.
pub(super) struct Caps {
    pub(super) min: vk::Extent2D,
    pub(super) max: vk::Extent2D,
    /// Sides of the blocks pictures are read and written in.
    pub(super) granularity: vk::Extent2D,
    pub(super) size_alignment: u64,
    pub(super) max_slots: u32,
    pub(super) max_references: u32,
    /// Decodes straight into a reference picture. Without, the output is a picture of its own.
    pub(super) coincide: bool,
    pub(super) header: vk::ExtensionProperties,
}

impl Caps {
    /// `None` when `profile` is not decoded.
    pub(super) fn query(device: &VulkanDevice, lane: &VideoLane, profile: u8) -> Option<Self> {
        let mut h264 = vk::VideoDecodeH264CapabilitiesKHR::default();
        let mut decode = vk::VideoDecodeCapabilitiesKHR {
            p_next: (&raw mut h264).cast(),
            ..Default::default()
        };
        let mut caps = vk::VideoCapabilitiesKHR {
            p_next: (&raw mut decode).cast(),
            ..Default::default()
        };
        let query = lane
            .instance
            .fp()
            .get_physical_device_video_capabilities_khr;
        let result = with_profile(profile, |info| unsafe {
            query(device.inner.physical, info, &mut caps)
        });
        if result != vk::Result::SUCCESS {
            return None;
        }
        let found = Self {
            min: caps.min_coded_extent,
            max: caps.max_coded_extent,
            granularity: caps.picture_access_granularity,
            size_alignment: caps.min_bitstream_buffer_size_alignment.max(1),
            max_slots: caps.max_dpb_slots,
            max_references: caps.max_active_reference_pictures,
            coincide: false,
            header: caps.std_header_version,
        };
        use vk::VideoDecodeCapabilityFlagsKHR as Way;
        let coincide = decode.flags.contains(Way::DPB_AND_OUTPUT_COINCIDE)
            && found.has_format(device, lane, profile, usage::REFERENCE | usage::OUTPUT);
        let distinct = decode.flags.contains(Way::DPB_AND_OUTPUT_DISTINCT)
            && found.has_format(device, lane, profile, usage::OUTPUT)
            && found.has_format(device, lane, profile, usage::REFERENCE);
        (coincide || distinct).then_some(Self { coincide, ..found })
    }

    /// Whether pictures of [`FORMAT`] are made for `usage`.
    fn has_format(
        &self,
        device: &VulkanDevice,
        lane: &VideoLane,
        profile: u8,
        usage: vk::ImageUsageFlags,
    ) -> bool {
        let query = lane
            .instance
            .fp()
            .get_physical_device_video_format_properties_khr;
        with_profile(profile, |profile| {
            let mut profiles = vk::VideoProfileListInfoKHR {
                profile_count: 1,
                p_profiles: profile,
                ..Default::default()
            };
            let info = vk::PhysicalDeviceVideoFormatInfoKHR::default()
                .image_usage(usage)
                .push_next(&mut profiles);
            let mut count = 0;
            let physical = device.inner.physical;
            let mut result = unsafe { query(physical, &info, &mut count, null_mut()) };
            let mut formats = vec![vk::VideoFormatPropertiesKHR::default(); count as usize];
            if result == vk::Result::SUCCESS && count > 0 {
                result = unsafe { query(physical, &info, &mut count, formats.as_mut_ptr()) };
            }
            let optimal = vk::ImageTiling::OPTIMAL;
            result == vk::Result::SUCCESS
                && formats
                    .iter()
                    .any(|found| found.format == FORMAT && found.image_tiling == optimal)
        })
    }
}

/// How pictures are used.
pub(super) mod usage {
    use super::vk::ImageUsageFlags as Usage;

    pub(in super::super) const REFERENCE: Usage = Usage::VIDEO_DECODE_DPB_KHR;
    pub(in super::super) const OUTPUT: Usage =
        Usage::from_raw(Usage::VIDEO_DECODE_DST_KHR.as_raw() | Usage::TRANSFER_SRC.as_raw());
}
