//! The `VK_KHR_video_decode_vp9` picture headers, which `ash` 0.38 does not have.

use std::ffi::c_void;
use std::ptr::null;

use ash::vk;

const PICTURE_INFO: i32 = 1_000_514_002;

#[repr(C)]
pub(super) struct PictureInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    picture: *const StdPicture,
    slots: [i32; 3],
    header_offset: u32,
    compressed_offset: u32,
    tiles_offset: u32,
}

impl PictureInfo {
    /// `slots` of the references by name, -1 for none. The frame starts at the buffer's.
    pub(super) fn new(
        picture: &StdPicture,
        slots: [i32; 3],
        compressed_offset: u32,
        tiles_offset: u32,
    ) -> Self {
        Self {
            s_type: vk::StructureType::from_raw(PICTURE_INFO),
            p_next: null(),
            picture,
            slots,
            header_offset: 0,
            compressed_offset,
            tiles_offset,
        }
    }
}

/// `StdVideoDecodeVP9PictureInfo`.
#[repr(C)]
pub(super) struct StdPicture {
    pub(super) flags: u32,
    pub(super) profile: u32,
    pub(super) frame_type: u32,
    pub(super) context: u8,
    pub(super) reset_context: u8,
    pub(super) refresh: u8,
    pub(super) sign_bias: u8,
    pub(super) interpolation: u32,
    pub(super) base_q: u8,
    pub(super) delta_q: [i8; 3],
    pub(super) tile_columns: u8,
    pub(super) tile_rows: u8,
    pub(super) reserved: [u16; 3],
    pub(super) color: *const StdColor,
    pub(super) filter: *const StdLoopFilter,
    pub(super) segmentation: *const StdSegmentation,
}

/// `StdVideoVP9ColorConfig`.
#[repr(C)]
pub(super) struct StdColor {
    pub(super) flags: u32,
    pub(super) bit_depth: u8,
    pub(super) subsampling: [u8; 2],
    pub(super) reserved: u8,
    pub(super) space: u32,
}

/// `StdVideoVP9LoopFilter`.
#[repr(C)]
pub(super) struct StdLoopFilter {
    pub(super) flags: u32,
    pub(super) level: u8,
    pub(super) sharpness: u8,
    pub(super) ref_updates: u8,
    pub(super) ref_deltas: [i8; 4],
    pub(super) mode_updates: u8,
    pub(super) mode_deltas: [i8; 2],
}

/// `StdVideoVP9Segmentation`.
#[repr(C)]
pub(super) struct StdSegmentation {
    pub(super) flags: u32,
    pub(super) tree_probs: [u8; 7],
    pub(super) pred_probs: [u8; 3],
    pub(super) enabled: [u8; 8],
    pub(super) features: [[i16; 4]; 8],
}
