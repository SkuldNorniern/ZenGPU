//! Video profiles and what a device decodes of them.

use std::fmt;

use super::vp9::ffi;
use super::*;

/// A codec's profile.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Profile {
    /// By the number in the stream.
    H264(u8),
    /// Profile 0, or 2 for 10 bits.
    Vp9 { depth: u8 },
    /// Profile 0, and whether film grain is put on.
    Av1 { depth: u8, grain: bool },
}

impl Profile {
    /// The one that covers the most of `codec`.
    pub(super) fn widest(codec: VideoCodec) -> Option<Self> {
        const HIGH: u8 = 100;
        match codec {
            VideoCodec::H264 => Some(Self::H264(HIGH)),
            VideoCodec::Vp9 => Some(Self::Vp9 { depth: 8 }),
            VideoCodec::Av1 => Some(Self::Av1 {
                depth: 8,
                grain: false,
            }),
            _ => None,
        }
    }

    fn depth(self) -> u8 {
        match self {
            Self::H264(_) => 8,
            Self::Vp9 { depth } | Self::Av1 { depth, .. } => depth,
        }
    }

    /// Samples of its pictures: luma, then Cb and Cr side by side.
    pub(super) fn format(self) -> vk::Format {
        if self.depth() > 8 {
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
        } else {
            vk::Format::G8_B8R8_2PLANE_420_UNORM
        }
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::H264(profile) => write!(f, "H.264 profile {profile}"),
            Self::Vp9 { depth } => write!(f, "{depth}-bit VP9"),
            Self::Av1 { depth, .. } => write!(f, "{depth}-bit AV1"),
        }
    }
}

/// Runs `f` with the description of a profile, whose parts point at each other.
pub(super) fn with_profile<T>(
    profile: Profile,
    f: impl FnOnce(&vk::VideoProfileInfoKHR<'_>) -> T,
) -> T {
    let depth = if profile.depth() > 8 {
        vk::VideoComponentBitDepthFlagsKHR::TYPE_10
    } else {
        vk::VideoComponentBitDepthFlagsKHR::TYPE_8
    };
    let info = vk::VideoProfileInfoKHR::default()
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(depth)
        .chroma_bit_depth(depth);
    match profile {
        Profile::H264(profile) => {
            let mut h264 = vk::VideoDecodeH264ProfileInfoKHR::default()
                .std_profile_idc(u32::from(profile))
                .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
            f(&info
                .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H264)
                .push_next(&mut h264))
        }
        Profile::Vp9 { depth } => {
            let vp9 = ffi::ProfileInfo::new(depth);
            f(&vk::VideoProfileInfoKHR {
                p_next: (&raw const vp9).cast(),
                video_codec_operation: ffi::OPERATION,
                ..info
            })
        }
        Profile::Av1 { grain, .. } => {
            let mut av1 = vk::VideoDecodeAV1ProfileInfoKHR::default().film_grain_support(grain);
            f(&info
                .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_AV1)
                .push_next(&mut av1))
        }
    }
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
    pub(super) fn query(device: &VulkanDevice, lane: &VideoLane, profile: Profile) -> Option<Self> {
        let mut h264 = vk::VideoDecodeH264CapabilitiesKHR::default();
        let mut vp9 = ffi::Capabilities::default();
        let mut av1 = vk::VideoDecodeAV1CapabilitiesKHR::default();
        let mut decode = vk::VideoDecodeCapabilitiesKHR {
            p_next: match profile {
                Profile::H264(_) => (&raw mut h264).cast(),
                Profile::Vp9 { .. } => (&raw mut vp9).cast(),
                Profile::Av1 { .. } => (&raw mut av1).cast(),
            },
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
        // references are kept without the grain
        let apart = matches!(profile, Profile::Av1 { grain: true, .. });
        let coincide = !apart
            && decode.flags.contains(Way::DPB_AND_OUTPUT_COINCIDE)
            && found.has_format(device, lane, profile, usage::REFERENCE | usage::OUTPUT);
        let distinct = decode.flags.contains(Way::DPB_AND_OUTPUT_DISTINCT)
            && found.has_format(device, lane, profile, usage::OUTPUT)
            && found.has_format(device, lane, profile, usage::REFERENCE);
        (coincide || distinct).then_some(Self { coincide, ..found })
    }

    /// Whether pictures of its format are made for `usage`.
    fn has_format(
        &self,
        device: &VulkanDevice,
        lane: &VideoLane,
        profile: Profile,
        usage: vk::ImageUsageFlags,
    ) -> bool {
        let query = lane
            .instance
            .fp()
            .get_physical_device_video_format_properties_khr;
        let format = profile.format();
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
                    .any(|found| found.format == format && found.image_tiling == optimal)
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
