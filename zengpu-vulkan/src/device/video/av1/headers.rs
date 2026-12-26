//! Parsed AV1 headers in the form Vulkan Video takes.

use std::array::from_fn;
use std::ptr::null;

use ash::vk::native;
use native::{
    __BindgenBitfieldUnit, StdVideoAV1CDEF, StdVideoAV1ColorConfig, StdVideoAV1ColorConfigFlags,
    StdVideoAV1FilmGrain, StdVideoAV1FilmGrainFlags, StdVideoAV1GlobalMotion,
    StdVideoAV1LoopFilter, StdVideoAV1LoopFilterFlags, StdVideoAV1LoopRestoration,
    StdVideoAV1Quantization, StdVideoAV1QuantizationFlags, StdVideoAV1Segmentation,
    StdVideoAV1SequenceHeader, StdVideoAV1SequenceHeaderFlags, StdVideoAV1TileInfo,
    StdVideoAV1TileInfoFlags, StdVideoDecodeAV1PictureInfo, StdVideoDecodeAV1PictureInfoFlags,
    StdVideoDecodeAV1ReferenceInfo, StdVideoDecodeAV1ReferenceInfoFlags,
};

use zengpu_video::av1::{
    Cdef, Choice, Color, FilmGrain, FrameHeader, FrameKind, GlobalMotion, GrainPoint,
    Interpolation, LoopFilter, MotionKind, Quantizer, Restoration, RestorationKind, Segmentation,
    Sequence, Tiles, TransformMode,
};

/// The flags of a C bit field, the first one lowest.
fn bits(flags: &[bool]) -> __BindgenBitfieldUnit<[u8; 4]> {
    let set = flags.iter().enumerate();
    let bits = set.fold(0, |bits, (at, &on)| bits | u32::from(on) << at);
    __BindgenBitfieldUnit::new(bits.to_le_bytes())
}

/// A value for each name, after one for blocks without a reference.
fn by_name<T: Copy>(first: T, names: [T; 7]) -> [T; 8] {
    from_fn(|name| name.checked_sub(1).map_or(first, |name| names[name]))
}

/// A sequence header, with what it points to.
pub(super) struct StdSequence {
    pub(super) header: Box<StdVideoAV1SequenceHeader>,
    _color: Box<StdVideoAV1ColorConfig>,
}

// SAFETY: the pointers go to what it owns.
unsafe impl Send for StdSequence {}

impl StdSequence {
    pub(super) fn new(sequence: &Sequence) -> Self {
        let color = Box::new(color(&sequence.color));
        let ids = sequence.frame_ids;
        let header = StdVideoAV1SequenceHeader {
            flags: sequence_flags(sequence),
            seq_profile: native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN,
            frame_width_bits_minus_1: sequence.size_bits.0 - 1,
            frame_height_bits_minus_1: sequence.size_bits.1 - 1,
            max_frame_width_minus_1: (sequence.max_size.0 - 1) as u16,
            max_frame_height_minus_1: (sequence.max_size.1 - 1) as u16,
            delta_frame_id_length_minus_2: ids.map_or(0, |ids| ids.delta_bits - 2),
            additional_frame_id_length_minus_1: ids.map_or(0, |ids| ids.additional_bits - 1),
            order_hint_bits_minus_1: sequence.order_hint_bits.saturating_sub(1),
            seq_force_integer_mv: choice(sequence.integer_motion),
            seq_force_screen_content_tools: choice(sequence.screen_content),
            reserved1: [0; 5],
            pColorConfig: &raw const *color,
            pTimingInfo: null(),
        };
        Self {
            header: Box::new(header),
            _color: color,
        }
    }
}

fn sequence_flags(sequence: &Sequence) -> StdVideoAV1SequenceHeaderFlags {
    StdVideoAV1SequenceHeaderFlags {
        _bitfield_align_1: [],
        _bitfield_1: bits(&[
            sequence.still_picture,
            sequence.reduced,
            sequence.large_blocks,
            sequence.filter_intra,
            sequence.intra_edge_filter,
            sequence.interintra_compound,
            sequence.masked_compound,
            sequence.warped_motion,
            sequence.dual_filter,
            sequence.order_hint_bits > 0,
            sequence.joint_compound,
            sequence.reference_motion,
            sequence.frame_ids.is_some(),
            sequence.superres,
            sequence.cdef,
            sequence.restoration,
            sequence.film_grain,
        ]),
    }
}

fn choice(choice: Choice) -> u8 {
    match choice {
        Choice::Always(on) => on.into(),
        Choice::PerFrame => 2,
    }
}

fn color(color: &Color) -> StdVideoAV1ColorConfig {
    StdVideoAV1ColorConfig {
        flags: StdVideoAV1ColorConfigFlags {
            _bitfield_align_1: [],
            _bitfield_1: bits(&[
                false,
                color.full_range,
                color.separate_chroma_q,
                color.described,
            ]),
        },
        BitDepth: color.depth,
        subsampling_x: 1,
        subsampling_y: 1,
        reserved1: 0,
        color_primaries: color.primaries.into(),
        transfer_characteristics: color.transfer.into(),
        matrix_coefficients: color.matrix.into(),
        chroma_sample_position: color.chroma_position.into(),
    }
}

/// What a picture's header points to.
pub(super) struct Parts {
    tiles: StdVideoAV1TileInfo,
    quantizer: StdVideoAV1Quantization,
    segmentation: StdVideoAV1Segmentation,
    filter: StdVideoAV1LoopFilter,
    cdef: StdVideoAV1CDEF,
    restoration: StdVideoAV1LoopRestoration,
    motion: StdVideoAV1GlobalMotion,
    grain: Option<StdVideoAV1FilmGrain>,
}

impl Parts {
    /// They point into `header`. Without `grain` the picture is decoded as if it had none.
    pub(super) fn new(header: &FrameHeader, grain: bool) -> Self {
        let film = header.grain.as_ref().filter(|_| grain);
        Self {
            tiles: tiles(&header.tiles),
            quantizer: quantizer(&header.quantizer),
            segmentation: segmentation(&header.segmentation),
            filter: loop_filter(&header.filter),
            cdef: cdef(&header.cdef),
            restoration: restoration(&header.restoration),
            motion: motion(&header.global_motion),
            grain: film.map(film_grain),
        }
    }
}

fn tiles(tiles: &Tiles) -> StdVideoAV1TileInfo {
    StdVideoAV1TileInfo {
        flags: StdVideoAV1TileInfoFlags {
            _bitfield_align_1: [],
            _bitfield_1: bits(&[tiles.uniform]),
        },
        TileCols: tiles.columns.count() as u8,
        TileRows: tiles.rows.count() as u8,
        context_update_tile_id: tiles.context,
        tile_size_bytes_minus_1: tiles.size_bytes.saturating_sub(1),
        reserved1: [0; 7],
        pMiColStarts: tiles.columns.starts.as_ptr(),
        pMiRowStarts: tiles.rows.starts.as_ptr(),
        pWidthInSbsMinus1: tiles.columns.sizes.as_ptr(),
        pHeightInSbsMinus1: tiles.rows.sizes.as_ptr(),
    }
}

fn quantizer(quantizer: &Quantizer) -> StdVideoAV1Quantization {
    let [cb, cr] = quantizer.chroma;
    let [luma, chroma_b, chroma_r] = quantizer.matrices.unwrap_or_default();
    StdVideoAV1Quantization {
        flags: StdVideoAV1QuantizationFlags {
            _bitfield_align_1: [],
            _bitfield_1: bits(&[quantizer.matrices.is_some(), quantizer.chroma_differs]),
        },
        base_q_idx: quantizer.base,
        DeltaQYDc: quantizer.luma_dc,
        DeltaQUDc: cb[0],
        DeltaQUAc: cb[1],
        DeltaQVDc: cr[0],
        DeltaQVAc: cr[1],
        qm_y: luma,
        qm_u: chroma_b,
        qm_v: chroma_r,
    }
}

fn segmentation(segmentation: &Segmentation) -> StdVideoAV1Segmentation {
    StdVideoAV1Segmentation {
        FeatureEnabled: segmentation.enabled_features,
        FeatureData: segmentation.features,
    }
}

fn loop_filter(filter: &LoopFilter) -> StdVideoAV1LoopFilter {
    StdVideoAV1LoopFilter {
        flags: StdVideoAV1LoopFilterFlags {
            _bitfield_align_1: [],
            _bitfield_1: bits(&[filter.delta_enabled, filter.delta_update]),
        },
        loop_filter_level: filter.levels,
        loop_filter_sharpness: filter.sharpness,
        update_ref_delta: filter.reference_updates,
        loop_filter_ref_deltas: filter.reference_deltas,
        update_mode_delta: filter.mode_updates,
        loop_filter_mode_deltas: filter.mode_deltas,
    }
}

fn cdef(cdef: &Cdef) -> StdVideoAV1CDEF {
    StdVideoAV1CDEF {
        cdef_damping_minus_3: cdef.damping,
        cdef_bits: cdef.bits,
        cdef_y_pri_strength: cdef.luma.map(|strength| strength.primary),
        cdef_y_sec_strength: cdef.luma.map(|strength| strength.secondary),
        cdef_uv_pri_strength: cdef.chroma.map(|strength| strength.primary),
        cdef_uv_sec_strength: cdef.chroma.map(|strength| strength.secondary),
    }
}

fn restoration(restoration: &Restoration) -> StdVideoAV1LoopRestoration {
    StdVideoAV1LoopRestoration {
        FrameRestorationType: restoration.kinds.map(|kind| match kind {
            RestorationKind::None => 0,
            RestorationKind::Wiener => 1,
            RestorationKind::SelfGuided => 2,
            RestorationKind::Switchable => 3,
        }),
        // drivers take the power of two, less 5
        LoopRestorationSize: restoration.shifts.map(|shift| u16::from(shift) + 1),
    }
}

fn motion(motion: &[GlobalMotion; 7]) -> StdVideoAV1GlobalMotion {
    let none = GlobalMotion::default();
    StdVideoAV1GlobalMotion {
        GmType: by_name(none, *motion).map(|motion| match motion.kind {
            MotionKind::None => 0,
            MotionKind::Translation => 1,
            MotionKind::Similarity => 2,
            MotionKind::Affine => 3,
        }),
        gm_params: by_name(none, *motion).map(|motion| motion.matrix),
    }
}

/// The values and strengths of `points`.
fn points<const N: usize>(points: &[GrainPoint]) -> ([u8; N], [u8; N]) {
    let at = |at: usize| points.get(at).copied().unwrap_or_default();
    (from_fn(|i| at(i).value), from_fn(|i| at(i).scaling))
}

fn coefficients<const N: usize>(coefficients: &[u8]) -> [i8; N] {
    from_fn(|at| coefficients.get(at).map_or(0, |&value| value as i8))
}

fn film_grain(grain: &FilmGrain) -> StdVideoAV1FilmGrain {
    let [cb_points, cr_points] = &grain.chroma_points;
    let [cb, cr] = grain.chroma;
    let (point_y_value, point_y_scaling) = points(&grain.luma_points);
    let (point_cb_value, point_cb_scaling) = points(cb_points);
    let (point_cr_value, point_cr_scaling) = points(cr_points);
    StdVideoAV1FilmGrain {
        flags: StdVideoAV1FilmGrainFlags {
            _bitfield_align_1: [],
            _bitfield_1: bits(&[
                grain.chroma_from_luma,
                grain.overlap,
                grain.clip,
                grain.taken_from.is_none(),
            ]),
        },
        grain_scaling_minus_8: grain.scaling,
        ar_coeff_lag: grain.lag,
        ar_coeff_shift_minus_6: grain.coefficient_shift,
        grain_scale_shift: grain.scale_shift,
        grain_seed: grain.seed,
        film_grain_params_ref_idx: grain.taken_from.unwrap_or_default(),
        num_y_points: grain.luma_points.len() as u8,
        point_y_value,
        point_y_scaling,
        num_cb_points: cb_points.len() as u8,
        point_cb_value,
        point_cb_scaling,
        num_cr_points: cr_points.len() as u8,
        point_cr_value,
        point_cr_scaling,
        ar_coeffs_y_plus_128: coefficients(&grain.luma_coefficients),
        ar_coeffs_cb_plus_128: coefficients(&grain.chroma_coefficients[0]),
        ar_coeffs_cr_plus_128: coefficients(&grain.chroma_coefficients[1]),
        cb_mult: cb.factor,
        cb_luma_mult: cb.luma_factor,
        cb_offset: cb.offset,
        cr_mult: cr.factor,
        cr_luma_mult: cr.luma_factor,
        cr_offset: cr.offset,
    }
}

fn frame_type(kind: FrameKind) -> u8 {
    match kind {
        FrameKind::Key => 0,
        FrameKind::Inter => 1,
        FrameKind::IntraOnly => 2,
        FrameKind::Switch => 3,
    }
}

/// The picture of `header`. It points to `parts`.
pub(super) fn picture(header: &FrameHeader, parts: &Parts) -> StdVideoDecodeAV1PictureInfo {
    StdVideoDecodeAV1PictureInfo {
        flags: picture_flags(header, parts.grain.is_some()),
        frame_type: frame_type(header.kind).into(),
        current_frame_id: header.id,
        OrderHint: header.order_hint,
        primary_ref_frame: header.primary_reference,
        refresh_frame_flags: header.refresh,
        reserved1: 0,
        interpolation_filter: match header.interpolation {
            Interpolation::EightTap => 0,
            Interpolation::Smooth => 1,
            Interpolation::Sharp => 2,
            Interpolation::Bilinear => 3,
            Interpolation::Switchable => 4,
        },
        TxMode: match header.transform_mode {
            TransformMode::Only4x4 => 0,
            TransformMode::Largest => 1,
            TransformMode::Select => 2,
        },
        delta_q_res: header.block_deltas.quantizer.unwrap_or_default(),
        delta_lf_res: header.block_deltas.filter.unwrap_or_default(),
        SkipModeFrame: header.skip_references.unwrap_or_default(),
        coded_denom: header.size.superres.unwrap_or_default(),
        reserved2: [0; 3],
        OrderHints: by_name(0, header.order_hints),
        expectedFrameId: by_name(0, header.expected_ids),
        pTileInfo: &raw const parts.tiles,
        pQuantization: &raw const parts.quantizer,
        pSegmentation: &raw const parts.segmentation,
        pLoopFilter: &raw const parts.filter,
        pCDEF: &raw const parts.cdef,
        pLoopRestoration: &raw const parts.restoration,
        pGlobalMotion: &raw const parts.motion,
        pFilmGrain: parts.grain.as_ref().map_or(null(), |grain| grain),
    }
}

fn picture_flags(header: &FrameHeader, grain: bool) -> StdVideoDecodeAV1PictureInfoFlags {
    let (segments, deltas) = (&header.segmentation, &header.block_deltas);
    StdVideoDecodeAV1PictureInfoFlags {
        _bitfield_align_1: [],
        _bitfield_1: bits(&[
            header.error_resilient,
            header.disable_cdf_update,
            header.size.superres.is_some(),
            header.size.render.is_some(),
            header.screen_content,
            header.interpolation == Interpolation::Switchable,
            header.integer_motion,
            header.size_override,
            header.removal_times,
            header.intra_block_copy,
            header.short_signaling,
            header.high_precision,
            header.switchable_motion,
            header.reference_motion,
            header.disable_frame_end_cdf_update,
            header.warped_motion,
            header.reduced_transforms,
            header.compound,
            header.skip_mode,
            deltas.quantizer.is_some(),
            deltas.filter.is_some(),
            deltas.filter_multi,
            segments.enabled,
            segments.update_map,
            segments.temporal,
            segments.update_data,
            header.restoration.is_on(),
            header.restoration.is_on_chroma(),
            grain,
        ]),
    }
}

/// What later frames need to know of the one with `header`.
pub(super) fn reference(header: &FrameHeader) -> StdVideoDecodeAV1ReferenceInfo {
    StdVideoDecodeAV1ReferenceInfo {
        flags: StdVideoDecodeAV1ReferenceInfoFlags {
            _bitfield_align_1: [],
            _bitfield_1: bits(&[
                header.disable_frame_end_cdf_update,
                header.segmentation.enabled,
            ]),
        },
        frame_type: frame_type(header.kind),
        RefFrameSignBias: header.sign_bias,
        OrderHint: header.order_hint,
        SavedOrderHints: by_name(0, header.order_hints),
    }
}
