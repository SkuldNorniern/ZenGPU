//! `VK_KHR_video_decode_vp9`, which `ash` 0.38 does not have: what finding and opening the
//! decoder takes.

use std::ffi::{CStr, c_void};
use std::ptr::{null, null_mut};

use ash::vk;

pub(super) const NAME: &CStr = c"VK_KHR_video_decode_vp9";
pub(super) const OPERATION: vk::VideoCodecOperationFlagsKHR =
    vk::VideoCodecOperationFlagsKHR::from_raw(8);

const FEATURES: i32 = 1_000_514_000;
const CAPABILITIES: i32 = 1_000_514_001;
const PROFILE_INFO: i32 = 1_000_514_003;

#[repr(C)]
pub(in crate::device) struct Features {
    s_type: vk::StructureType,
    pub(in crate::device) p_next: *mut c_void,
    decode: vk::Bool32,
}

impl Default for Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(FEATURES),
            p_next: null_mut(),
            decode: vk::TRUE,
        }
    }
}

#[repr(C)]
pub(super) struct ProfileInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    profile: u32,
}

/// The number of the profile with so many bits, in 4:2:0.
pub(super) fn number(depth: u8) -> u32 {
    if depth > 8 { 2 } else { 0 }
}

impl ProfileInfo {
    pub(super) fn new(depth: u8) -> Self {
        Self {
            s_type: vk::StructureType::from_raw(PROFILE_INFO),
            p_next: null(),
            profile: number(depth),
        }
    }
}

#[repr(C)]
pub(super) struct Capabilities {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    max_level: u32,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(CAPABILITIES),
            p_next: null_mut(),
            max_level: 0,
        }
    }
}
