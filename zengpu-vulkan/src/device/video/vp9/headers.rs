//! Parsed VP9 headers in the form Vulkan Video takes.

use std::ptr::null;

use zengpu_video::vp9::{FrameHeader, Interpolation};

use super::super::ffi::number;
use super::ffi::{StdColor, StdLoopFilter, StdPicture, StdSegmentation};

/// The flags of a C bit field, the first one lowest.
fn bits(flags: &[bool]) -> u32 {
    let set = flags.iter().enumerate();
    set.fold(0, |bits, (at, &on)| bits | u32::from(on) << at)
}

/// What a picture's header points to.
pub(super) struct Parts {
    color: StdColor,
    filter: StdLoopFilter,
    segmentation: StdSegmentation,
}

impl Parts {
    pub(super) fn new(header: &FrameHeader) -> Self {
        let (filter, segments) = (&header.filter, &header.segmentation);
        Self {
            color: StdColor {
                flags: bits(&[header.color.full_range]),
                bit_depth: header.color.depth,
                subsampling: [1, 1],
                reserved: 0,
                space: header.color.space.into(),
            },
            filter: StdLoopFilter {
                flags: bits(&[filter.delta_enabled, filter.delta_update]),
                level: filter.level,
                sharpness: filter.sharpness,
                ref_updates: filter.ref_updates,
                ref_deltas: filter.ref_deltas,
                mode_updates: filter.mode_updates,
                mode_deltas: filter.mode_deltas,
            },
            segmentation: StdSegmentation {
                flags: bits(&[
                    segments.update_map,
                    segments.temporal,
                    segments.update_data,
                    segments.absolute,
                ]),
                tree_probs: segments.tree_probs,
                pred_probs: segments.pred_probs,
                enabled: segments.enabled_features,
                features: segments.features,
            },
        }
    }
}

/// The picture of `header`. It points to `parts`.
pub(super) fn picture(header: &FrameHeader, parts: &Parts) -> StdPicture {
    let segmentation = header.segmentation.enabled;
    StdPicture {
        flags: bits(&[
            header.error_resilient,
            header.intra_only,
            header.high_precision,
            header.refresh_context,
            header.parallel,
            segmentation,
            header.show,
            header.previous_motion,
        ]),
        profile: number(header.color.depth),
        frame_type: u32::from(!header.key),
        context: header.context,
        reset_context: header.reset_context,
        refresh: header.refresh,
        sign_bias: header.sign_bias,
        interpolation: match header.interpolation {
            Interpolation::EightTap => 0,
            Interpolation::Smooth => 1,
            Interpolation::Sharp => 2,
            Interpolation::Bilinear => 3,
            Interpolation::Switchable => 4,
        },
        base_q: header.base_q,
        delta_q: header.delta_q,
        tile_columns: header.tiles.0,
        tile_rows: header.tiles.1,
        reserved: [0; 3],
        color: &raw const parts.color,
        filter: &raw const parts.filter,
        segmentation: if segmentation {
            &raw const parts.segmentation
        } else {
            null()
        },
    }
}
