//! Parsed H.264 headers in the form Vulkan Video takes.

use std::ptr::null;

use ash::vk::native;
use native::{
    StdVideoDecodeH264PictureInfo, StdVideoDecodeH264PictureInfoFlags,
    StdVideoDecodeH264ReferenceInfo, StdVideoDecodeH264ReferenceInfoFlags,
    StdVideoH264PictureParameterSet, StdVideoH264PpsFlags, StdVideoH264ScalingLists,
    StdVideoH264SequenceParameterSet, StdVideoH264SpsFlags,
};

use zengpu_video::h264::{PicOrder, Pps, Reference, ScalingLists, SliceHeader, Sps};

/// Levels in the order of `StdVideoH264LevelIdc`.
const LEVELS: [u8; 19] = [
    10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62,
];

/// Level 1b, in the High profiles.
const LEVEL_1B: u8 = 9;

fn level(idc: u8) -> native::StdVideoH264LevelIdc {
    let idc = if idc == LEVEL_1B { 11 } else { idc };
    let at = LEVELS.iter().position(|&level| level >= idc);
    at.unwrap_or(LEVELS.len() - 1) as native::StdVideoH264LevelIdc
}

fn scaling(lists: &ScalingLists) -> Box<StdVideoH264ScalingLists> {
    Box::new(StdVideoH264ScalingLists {
        scaling_list_present_mask: lists.present,
        use_default_scaling_matrix_mask: lists.default,
        ScalingList4x4: lists.small,
        ScalingList8x8: lists.large,
    })
}

fn pointer<T>(value: &Option<Box<T>>) -> *const T {
    value.as_deref().map_or(null(), |value| value)
}

/// A sequence set, with what it points to.
pub(super) struct StdSps {
    pub(super) set: StdVideoH264SequenceParameterSet,
    _scaling: Option<Box<StdVideoH264ScalingLists>>,
    _offsets: Vec<i32>,
}

impl StdSps {
    pub(super) fn new(sps: &Sps) -> Self {
        let constraint = |set: u32| u32::from(sps.constraints >> set & 1);
        let mut offsets = Vec::new();
        let mut log2_max_lsb = 4;
        let (mut non_ref, mut top_to_bottom, mut always_zero) = (0, 0, false);
        let order_type = match &sps.pic_order {
            PicOrder::Lsb { log2_max } => {
                log2_max_lsb = *log2_max;
                0
            }
            PicOrder::Cycle {
                delta_always_zero,
                non_ref: from_ref,
                top_to_bottom: from_top,
                refs,
            } => {
                (non_ref, top_to_bottom, always_zero) = (*from_ref, *from_top, *delta_always_zero);
                offsets.clone_from(refs);
                1
            }
            PicOrder::DecodeOrder => 2,
        };
        let lists = sps.scaling.as_ref().map(scaling);
        let [left, right, top, bottom] = sps.crop.unwrap_or_default();
        let flags = StdVideoH264SpsFlags {
            _bitfield_align_1: [],
            _bitfield_1: StdVideoH264SpsFlags::new_bitfield_1(
                constraint(0),
                constraint(1),
                constraint(2),
                constraint(3),
                constraint(4),
                constraint(5),
                u32::from(sps.direct_8x8),
                0,
                1,
                u32::from(always_zero),
                0,
                u32::from(sps.gaps_allowed),
                u32::from(sps.lossless),
                u32::from(sps.crop.is_some()),
                u32::from(lists.is_some()),
                0,
            ),
            __bindgen_padding_0: 0,
        };
        let set = StdVideoH264SequenceParameterSet {
            flags,
            profile_idc: native::StdVideoH264ProfileIdc::from(sps.profile),
            level_idc: level(sps.level),
            chroma_format_idc:
                native::StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_420,
            seq_parameter_set_id: sps.id,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            log2_max_frame_num_minus4: sps.log2_max_frame_num as u8 - 4,
            pic_order_cnt_type: order_type,
            offset_for_non_ref_pic: non_ref,
            offset_for_top_to_bottom_field: top_to_bottom,
            log2_max_pic_order_cnt_lsb_minus4: log2_max_lsb as u8 - 4,
            num_ref_frames_in_pic_order_cnt_cycle: offsets.len() as u8,
            max_num_ref_frames: sps.max_refs,
            reserved1: 0,
            pic_width_in_mbs_minus1: sps.width_mbs - 1,
            pic_height_in_map_units_minus1: sps.height_mbs - 1,
            frame_crop_left_offset: left,
            frame_crop_right_offset: right,
            frame_crop_top_offset: top,
            frame_crop_bottom_offset: bottom,
            reserved2: 0,
            pOffsetForRefFrame: if offsets.is_empty() {
                null()
            } else {
                offsets.as_ptr()
            },
            pScalingLists: pointer(&lists),
            pSequenceParameterSetVui: null(),
        };
        Self {
            set,
            _scaling: lists,
            _offsets: offsets,
        }
    }
}

/// A picture set, with what it points to.
pub(super) struct StdPps {
    pub(super) set: StdVideoH264PictureParameterSet,
    _scaling: Option<Box<StdVideoH264ScalingLists>>,
}

impl StdPps {
    pub(super) fn new(pps: &Pps) -> Self {
        let lists = pps.scaling.as_ref().map(scaling);
        let flags = StdVideoH264PpsFlags {
            _bitfield_align_1: [],
            _bitfield_1: StdVideoH264PpsFlags::new_bitfield_1(
                u32::from(pps.transform_8x8),
                u32::from(pps.redundant),
                u32::from(pps.constrained_intra),
                u32::from(pps.deblocking_control),
                u32::from(pps.weighted),
                u32::from(pps.bottom_order),
                u32::from(pps.cabac),
                u32::from(lists.is_some()),
            ),
            __bindgen_padding_0: [0; 3],
        };
        let set = StdVideoH264PictureParameterSet {
            flags,
            seq_parameter_set_id: pps.sps,
            pic_parameter_set_id: pps.id,
            num_ref_idx_l0_default_active_minus1: pps.list_sizes[0],
            num_ref_idx_l1_default_active_minus1: pps.list_sizes[1],
            weighted_bipred_idc: native::StdVideoH264WeightedBipredIdc::from(pps.weighted_bi),
            pic_init_qp_minus26: pps.init_qp,
            pic_init_qs_minus26: pps.init_qs,
            chroma_qp_index_offset: pps.chroma_qp[0],
            second_chroma_qp_index_offset: pps.chroma_qp[1],
            pScalingLists: pointer(&lists),
        };
        Self {
            set,
            _scaling: lists,
        }
    }
}

pub(super) fn picture(
    header: &SliceHeader,
    sps: u8,
    order: [i32; 2],
) -> StdVideoDecodeH264PictureInfo {
    StdVideoDecodeH264PictureInfo {
        flags: StdVideoDecodeH264PictureInfoFlags {
            _bitfield_align_1: [],
            _bitfield_1: StdVideoDecodeH264PictureInfoFlags::new_bitfield_1(
                0,
                u32::from(header.intra),
                u32::from(header.is_idr()),
                0,
                u32::from(header.is_reference()),
                0,
            ),
            __bindgen_padding_0: [0; 3],
        },
        seq_parameter_set_id: sps,
        pic_parameter_set_id: header.pps,
        reserved1: 0,
        reserved2: 0,
        frame_num: header.frame_num as u16,
        idr_pic_id: header.idr_id,
        PicOrderCnt: order,
    }
}

pub(super) fn reference(reference: &Reference) -> StdVideoDecodeH264ReferenceInfo {
    StdVideoDecodeH264ReferenceInfo {
        flags: StdVideoDecodeH264ReferenceInfoFlags {
            _bitfield_align_1: [],
            _bitfield_1: StdVideoDecodeH264ReferenceInfoFlags::new_bitfield_1(
                0,
                0,
                u32::from(reference.long.is_some()),
                0,
            ),
            __bindgen_padding_0: [0; 3],
        },
        FrameNum: reference.long.unwrap_or(reference.frame_num) as u16,
        reserved: 0,
        PicOrderCnt: reference.order,
    }
}
