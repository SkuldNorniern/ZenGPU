//! The header of a frame (5.9 of the specification).

mod filters;
mod grain;
mod motion;
mod quant;
mod references;
mod size;
mod tiles;

use zengpu_hal::Result;

use super::bits::Bits;
use super::obu::Layer;
use super::sequence::{Choice, Color, Sequence};
use super::{Picture, damaged};

pub use filters::{Cdef, CdefStrength, LoopFilter, Restoration, RestorationKind};
pub use grain::{ChromaGrain, FilmGrain, GrainPoint};
pub use motion::{GlobalMotion, MotionKind};
pub use quant::{BlockDeltas, Quantizer, Segmentation};
pub use size::FrameSize;
pub use tiles::{Cuts, Tiles};

/// `primary_ref_frame` of a frame that takes nothing over from another.
pub const NO_PRIMARY: u8 = 7;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrameKind {
    #[default]
    Key,
    Inter,
    IntraOnly,
    Switch,
}

/// How motion between pixels is filtered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Interpolation {
    #[default]
    EightTap,
    Smooth,
    Sharp,
    Bilinear,
    /// Told by each block.
    Switchable,
}

/// Which sizes of transform blocks have.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransformMode {
    #[default]
    Only4x4,
    Largest,
    Select,
}

/// A frame's header. References go by name: last, last 2, last 3, golden, backward, alternate 2
/// and alternate.
#[derive(Clone, Debug, Default)]
pub struct FrameHeader {
    pub kind: FrameKind,
    pub show: bool,
    /// Whether a later packet may show it.
    pub showable: bool,
    pub error_resilient: bool,
    pub disable_cdf_update: bool,
    pub disable_frame_end_cdf_update: bool,
    pub screen_content: bool,
    pub integer_motion: bool,
    pub id: u32,
    pub size_override: bool,
    pub order_hint: u8,
    pub primary_reference: u8,
    pub removal_times: bool,
    /// Which references the frame replaces, by bit.
    pub refresh: u8,
    pub size: FrameSize,
    pub intra_block_copy: bool,
    pub short_signaling: bool,
    /// The references it is predicted from, by name. Not for an intra frame.
    pub references: [usize; 7],
    pub expected_ids: [u32; 7],
    /// Order hints of the references, by name.
    pub order_hints: [u8; 7],
    /// Which references come later in display order, by name from bit 1 up.
    pub sign_bias: u8,
    pub high_precision: bool,
    pub interpolation: Interpolation,
    pub switchable_motion: bool,
    pub reference_motion: bool,
    pub tiles: Tiles,
    pub quantizer: Quantizer,
    pub segmentation: Segmentation,
    pub block_deltas: BlockDeltas,
    pub filter: LoopFilter,
    pub cdef: Cdef,
    pub restoration: Restoration,
    pub transform_mode: TransformMode,
    /// Whether blocks may be predicted from two references.
    pub compound: bool,
    /// The two references skipped blocks are predicted from, by name from 1 up.
    pub skip_references: Option<[u8; 2]>,
    pub skip_mode: bool,
    pub warped_motion: bool,
    pub reduced_transforms: bool,
    pub global_motion: [GlobalMotion; 7],
    pub grain: Option<FilmGrain>,
    pub color: Color,
}

impl FrameHeader {
    /// Whether it needs no other picture.
    pub fn is_intra(&self) -> bool {
        matches!(self.kind, FrameKind::Key | FrameKind::IntraOnly)
    }
}

/// What a frame's header asks for.
pub(super) enum Request {
    /// To show a reference again.
    Show(usize),
    Decode(Box<FrameHeader>),
}

/// What a header is read with.
pub(super) struct Context<'a> {
    pub(super) sequence: &'a Sequence,
    pub(super) references: &'a [Option<Picture>; 8],
    pub(super) layer: Layer,
}

impl Context<'_> {
    fn reference(&self, at: usize) -> Result<&FrameHeader> {
        let picture = self.references[at].as_ref();
        let picture = picture.ok_or_else(|| damaged("stream: a reference is missing"))?;
        Ok(&picture.header)
    }

    /// The frame `header` takes settings over from.
    fn primary(&self, header: &FrameHeader) -> Result<Option<&FrameHeader>> {
        if header.primary_reference == NO_PRIMARY {
            return Ok(None);
        }
        let at = header.references[usize::from(header.primary_reference)];
        self.reference(at).map(Some)
    }
}

/// Reads a header.
pub(super) fn read(bits: &mut Bits<'_>, context: &Context<'_>) -> Result<Request> {
    let sequence = context.sequence;
    let mut header = FrameHeader {
        color: sequence.color,
        ..FrameHeader::default()
    };
    if sequence.reduced {
        header.show = true;
        header.error_resilient = true;
    } else {
        if bits.flag()? {
            return Ok(Request::Show(usize::from(bits.byte(3)?)));
        }
        kind(bits, &mut header, sequence)?;
    }
    tools(bits, &mut header, sequence)?;
    order(bits, &mut header, context)?;
    if header.is_intra() {
        size::read(bits, &mut header, sequence)?;
        header.intra_block_copy =
            header.screen_content && !header.size.is_scaled() && bits.flag()?;
    } else {
        predicted(bits, &mut header, context)?;
    }
    header.disable_frame_end_cdf_update =
        sequence.reduced || header.disable_cdf_update || bits.flag()?;
    header.tiles = Tiles::read(bits, header.size.coded(), sequence.large_blocks)?;
    let primary = context.primary(&header)?;
    header.quantizer = Quantizer::read(bits, sequence.color.separate_chroma_q)?;
    header.segmentation = Segmentation::read(bits, primary.map(|primary| &primary.segmentation))?;
    header.block_deltas = BlockDeltas::read(bits, &header)?;
    filters::read(bits, &mut header, primary, sequence)?;
    modes(bits, &mut header, context)?;
    header.global_motion = motion::read(bits, &header, primary)?;
    if sequence.film_grain && (header.show || header.showable) {
        header.grain = grain::read(bits, &header, context)?;
    }
    Ok(Request::Decode(Box::new(header)))
}

/// What the frame is, and whether it is shown.
fn kind(bits: &mut Bits<'_>, header: &mut FrameHeader, sequence: &Sequence) -> Result<()> {
    header.kind = match bits.bits(2)? {
        0 => FrameKind::Key,
        1 => FrameKind::Inter,
        2 => FrameKind::IntraOnly,
        _ => FrameKind::Switch,
    };
    let key = header.kind == FrameKind::Key;
    header.show = bits.flag()?;
    if header.show {
        bits.skip(sequence.presentation_bits());
        header.showable = !key;
    } else {
        header.showable = bits.flag()?;
    }
    let starts = header.kind == FrameKind::Switch || (key && header.show);
    header.error_resilient = starts || bits.flag()?;
    Ok(())
}

fn choose(bits: &mut Bits<'_>, choice: Choice) -> Result<bool> {
    match choice {
        Choice::PerFrame => bits.flag(),
        Choice::Always(on) => Ok(on),
    }
}

fn tools(bits: &mut Bits<'_>, header: &mut FrameHeader, sequence: &Sequence) -> Result<()> {
    header.disable_cdf_update = bits.flag()?;
    header.screen_content = choose(bits, sequence.screen_content)?;
    if header.screen_content {
        header.integer_motion = choose(bits, sequence.integer_motion)?;
    }
    header.integer_motion |= header.is_intra();
    if let Some(ids) = sequence.frame_ids {
        header.id = bits.bits(ids.bits())?;
    }
    let switch = header.kind == FrameKind::Switch;
    header.size_override = switch || (!sequence.reduced && bits.flag()?);
    Ok(())
}

/// Where the frame is in display order, and what it replaces.
fn order(bits: &mut Bits<'_>, header: &mut FrameHeader, context: &Context<'_>) -> Result<()> {
    let sequence = context.sequence;
    let hint_bits = u32::from(sequence.order_hint_bits);
    header.order_hint = bits.byte(hint_bits)?;
    header.primary_reference = if header.is_intra() || header.error_resilient {
        NO_PRIMARY
    } else {
        bits.byte(3)?
    };
    if let Some(times) = sequence.removal_bits(context.layer) {
        header.removal_times = bits.flag()?;
        if header.removal_times {
            bits.skip(times);
        }
    }
    let all = match header.kind {
        FrameKind::Key => header.show,
        FrameKind::Switch => true,
        _ => false,
    };
    header.refresh = if all { 0xFF } else { bits.byte(8)? };
    if header.kind == FrameKind::IntraOnly && header.refresh == 0xFF {
        return Err(damaged("frame: replaces every reference"));
    }
    if header.error_resilient && !(header.is_intra() && header.refresh == 0xFF) {
        // the order hints of all references, to notice lost ones
        bits.skip(8 * hint_bits as usize);
    }
    Ok(())
}

/// What only a frame predicted from others has.
fn predicted(bits: &mut Bits<'_>, header: &mut FrameHeader, context: &Context<'_>) -> Result<()> {
    let sequence = context.sequence;
    references::read(bits, header, context)?;
    if header.size_override && !header.error_resilient {
        size::read_like(bits, header, context)?;
    } else {
        size::read(bits, header, sequence)?;
    }
    for at in header.references {
        if !size::scales(&header.size, &context.reference(at)?.size) {
            return Err(damaged("frame: too far from the size of a reference"));
        }
    }
    header.high_precision = !header.integer_motion && bits.flag()?;
    header.interpolation = interpolation(bits)?;
    header.switchable_motion = bits.flag()?;
    header.reference_motion =
        !header.error_resilient && sequence.reference_motion && bits.flag()?;
    Ok(())
}

fn interpolation(bits: &mut Bits<'_>) -> Result<Interpolation> {
    if bits.flag()? {
        return Ok(Interpolation::Switchable);
    }
    Ok(match bits.bits(2)? {
        0 => Interpolation::EightTap,
        1 => Interpolation::Smooth,
        2 => Interpolation::Sharp,
        _ => Interpolation::Bilinear,
    })
}

/// Transforms, and how blocks are predicted.
fn modes(bits: &mut Bits<'_>, header: &mut FrameHeader, context: &Context<'_>) -> Result<()> {
    header.transform_mode = if header.is_lossless() {
        TransformMode::Only4x4
    } else if bits.flag()? {
        TransformMode::Select
    } else {
        TransformMode::Largest
    };
    let inter = !header.is_intra();
    header.compound = inter && bits.flag()?;
    if header.compound {
        header.skip_references = references::skipped(header, context.sequence);
    }
    header.skip_mode = header.skip_references.is_some() && bits.flag()?;
    header.warped_motion =
        inter && !header.error_resilient && context.sequence.warped_motion && bits.flag()?;
    header.reduced_transforms = bits.flag()?;
    Ok(())
}
