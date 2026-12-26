//! The uncompressed header of a frame (6.2 of the VP9 specification).

use zengpu_hal::{Result, VideoMatrix};

use super::bits::Bits;
use super::{damaged, unsupported};

const FRAME_MARKER: u8 = 0b10;
const SYNC_CODE: [u8; 3] = [0x49, 0x83, 0x42];
/// Bits of each segment feature, and whether a sign follows.
const FEATURES: [(u32, bool); 4] = [(8, true), (6, true), (2, false), (0, false)];
/// Most and fewest 64-pixel blocks across a tile.
const TILE_BLOCKS: (u32, u32) = (64, 4);

/// Colours of the samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color {
    /// Bits of a sample, 8 or 10.
    pub depth: u8,
    /// The code in the stream.
    pub space: u8,
    pub full_range: bool,
}

impl Default for Color {
    fn default() -> Self {
        Self {
            depth: 8,
            space: 0,
            full_range: false,
        }
    }
}

impl Color {
    pub(super) fn matrix(self) -> VideoMatrix {
        match self.space {
            1 | 3 => VideoMatrix::Bt601,
            2 => VideoMatrix::Bt709,
            5 => VideoMatrix::Bt2020,
            _ => VideoMatrix::Unspecified,
        }
    }
}

/// Loop filter settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopFilter {
    pub level: u8,
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub delta_update: bool,
    /// Which of the reference deltas the frame sets, by bit.
    pub ref_updates: u8,
    pub ref_deltas: [i8; 4],
    /// Which of the mode deltas the frame sets, by bit.
    pub mode_updates: u8,
    pub mode_deltas: [i8; 2],
}

impl Default for LoopFilter {
    fn default() -> Self {
        Self {
            level: 0,
            sharpness: 0,
            delta_enabled: true,
            delta_update: false,
            ref_updates: 0,
            ref_deltas: [1, 0, -1, -1],
            mode_updates: 0,
            mode_deltas: [0; 2],
        }
    }
}

/// Settings by segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal: bool,
    pub update_data: bool,
    /// The features hold values, not differences.
    pub absolute: bool,
    pub tree_probs: [u8; 7],
    pub pred_probs: [u8; 3],
    /// Which features each segment has, by bit.
    pub enabled_features: [u8; 8],
    pub features: [[i16; 4]; 8],
}

/// What a frame leaves for the next ones, besides its picture.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Carried {
    pub(super) color: Color,
    pub(super) filter: LoopFilter,
    pub(super) segmentation: Segmentation,
    /// Size of the last frame, and whether it was shown.
    pub(super) last: Option<((u32, u32), bool)>,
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

/// A frame's header.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameHeader {
    pub key: bool,
    pub show: bool,
    pub error_resilient: bool,
    pub intra_only: bool,
    pub reset_context: u8,
    /// Which references the frame replaces, by bit.
    pub refresh: u8,
    /// The references it is predicted from: last, golden and alternate. Not for an intra frame.
    pub references: [usize; 3],
    /// Which of the three run against time, by bit from 1 up.
    pub sign_bias: u8,
    pub size: (u32, u32),
    pub high_precision: bool,
    pub interpolation: Interpolation,
    pub refresh_context: bool,
    pub parallel: bool,
    pub context: u8,
    pub color: Color,
    pub filter: LoopFilter,
    pub base_q: u8,
    /// Quantizer differences: luma DC, chroma DC, chroma AC.
    pub delta_q: [i8; 3],
    pub segmentation: Segmentation,
    /// Tile columns and rows, as powers of two.
    pub tiles: (u8, u8),
    /// Whether motion vectors are predicted from the frame before.
    pub previous_motion: bool,
    /// Bytes of this header.
    pub len: usize,
    /// Bytes of the compressed header after it.
    pub compressed_len: usize,
}

/// What a frame's header asks for.
pub(super) enum Request {
    /// To show a reference again.
    Show(usize),
    Decode(Box<FrameHeader>),
}

/// Reads the header of `frame`. `sizes` are those of the references.
pub(super) fn read(
    frame: &[u8],
    carried: &mut Carried,
    sizes: &[Option<(u32, u32)>; 8],
) -> Result<Request> {
    let bits = &mut Bits::new(frame);
    if bits.byte(2)? != FRAME_MARKER {
        return Err(damaged("frame"));
    }
    let profile = u8::from(bits.bit()?) | u8::from(bits.bit()?) << 1;
    if profile & 1 == 1 {
        return Err(unsupported(&format!("profile {profile}")));
    }
    if bits.bit()? {
        return Ok(Request::Show(usize::from(bits.byte(3)?)));
    }
    let mut header = FrameHeader {
        key: !bits.bit()?,
        show: bits.bit()?,
        error_resilient: bits.bit()?,
        ..FrameHeader::default()
    };
    if header.key {
        sync(bits)?;
        carried.color = color(bits, profile)?;
        header.refresh = 0xFF;
        header.size = frame_size(bits)?;
        render_size(bits)?;
    } else {
        predicted(bits, &mut header, sizes, (profile, &mut carried.color))?;
    }
    header.color = carried.color;
    contexts(bits, &mut header)?;
    let intra = header.is_intra();
    if intra || header.error_resilient {
        carried.filter = LoopFilter::default();
        carried.segmentation = Segmentation::default();
    }
    loop_filter(bits, &mut carried.filter)?;
    header.filter = carried.filter;
    header.base_q = bits.byte(8)?;
    for delta in &mut header.delta_q {
        *delta = bits.optional(|bits| bits.signed(4))?.unwrap_or(0) as i8;
    }
    segmentation(bits, &mut carried.segmentation)?;
    header.segmentation = carried.segmentation;
    header.tiles = tiles(bits, header.size.0)?;
    header.compressed_len = usize::from(bits.bits(16)?);
    header.len = bits.bytes();
    if header.compressed_len == 0 || header.len + header.compressed_len >= frame.len() {
        return Err(damaged("frame: cut short"));
    }
    header.previous_motion =
        !intra && !header.error_resilient && carried.last == Some((header.size, true));
    carried.last = Some((header.size, header.show));
    Ok(Request::Decode(Box::new(header)))
}

impl FrameHeader {
    /// Whether it needs no other picture.
    pub fn is_intra(&self) -> bool {
        self.key || self.intra_only
    }
}

fn sync(bits: &mut Bits<'_>) -> Result<()> {
    for byte in SYNC_CODE {
        if bits.byte(8)? != byte {
            return Err(damaged("frame"));
        }
    }
    Ok(())
}

/// Colours in profile 0, which has no RGB.
/// Colours of an even `profile`, whose chroma has half the samples.
fn color(bits: &mut Bits<'_>, profile: u8) -> Result<Color> {
    const RGB: u8 = 7;
    let depth = if profile < 2 { 8 } else { 10 };
    if profile >= 2 && bits.bit()? {
        return Err(unsupported("with 12 bits"));
    }
    let space = bits.byte(3)?;
    if space == RGB {
        return Err(damaged("colours"));
    }
    Ok(Color {
        depth,
        space,
        full_range: bits.bit()?,
    })
}

fn frame_size(bits: &mut Bits<'_>) -> Result<(u32, u32)> {
    let (width, height) = (bits.bits(16)?, bits.bits(16)?);
    Ok((u32::from(width) + 1, u32::from(height) + 1))
}

/// Passes over the size to show it at, a hint.
fn render_size(bits: &mut Bits<'_>) -> Result<()> {
    bits.optional(frame_size).map(drop)
}

/// The part of a header only a frame that is no key frame has.
fn predicted(
    bits: &mut Bits<'_>,
    header: &mut FrameHeader,
    sizes: &[Option<(u32, u32)>; 8],
    (profile, colors): (u8, &mut Color),
) -> Result<()> {
    header.intra_only = !header.show && bits.bit()?;
    if !header.error_resilient {
        header.reset_context = bits.byte(2)?;
    }
    if header.intra_only {
        sync(bits)?;
        *colors = if profile == 0 {
            Color::default()
        } else {
            color(bits, profile)?
        };
        header.refresh = bits.byte(8)?;
        header.size = frame_size(bits)?;
        return render_size(bits);
    }
    header.refresh = bits.byte(8)?;
    let mut found = [(0, 0); 3];
    for (at, reference) in header.references.iter_mut().enumerate() {
        *reference = usize::from(bits.byte(3)?);
        header.sign_bias |= u8::from(bits.bit()?) << (at + 1);
        found[at] = sizes[*reference].ok_or_else(|| damaged("stream: a reference is missing"))?;
    }
    header.size = size_with_references(bits, found)?;
    if !found.iter().any(|&size| scales(size, header.size)) {
        return Err(damaged("frame size"));
    }
    header.high_precision = bits.bit()?;
    header.interpolation = if bits.bit()? {
        Interpolation::Switchable
    } else {
        match bits.byte(2)? {
            0 => Interpolation::Smooth,
            1 => Interpolation::EightTap,
            2 => Interpolation::Sharp,
            _ => Interpolation::Bilinear,
        }
    };
    Ok(())
}

fn size_with_references(bits: &mut Bits<'_>, sizes: [(u32, u32); 3]) -> Result<(u32, u32)> {
    let mut size = None;
    for found in sizes {
        if bits.bit()? {
            size = Some(found);
            break;
        }
    }
    let size = match size {
        Some(size) => size,
        None => frame_size(bits)?,
    };
    render_size(bits)?;
    Ok(size)
}

/// Whether a reference of size `from` can predict a frame of size `to`.
fn scales(from: (u32, u32), to: (u32, u32)) -> bool {
    let side = |from: u32, to: u32| 2 * to >= from && to <= 16 * from;
    side(from.0, to.0) && side(from.1, to.1)
}

fn contexts(bits: &mut Bits<'_>, header: &mut FrameHeader) -> Result<()> {
    if header.error_resilient {
        header.parallel = true;
    } else {
        header.refresh_context = bits.bit()?;
        header.parallel = bits.bit()?;
    }
    header.context = bits.byte(2)?;
    Ok(())
}

fn loop_filter(bits: &mut Bits<'_>, filter: &mut LoopFilter) -> Result<()> {
    filter.level = bits.byte(6)?;
    filter.sharpness = bits.byte(3)?;
    filter.delta_enabled = bits.bit()?;
    filter.delta_update = filter.delta_enabled && bits.bit()?;
    (filter.ref_updates, filter.mode_updates) = (0, 0);
    if filter.delta_update {
        filter.ref_updates = deltas(bits, &mut filter.ref_deltas)?;
        filter.mode_updates = deltas(bits, &mut filter.mode_deltas)?;
    }
    Ok(())
}

/// Reads the deltas that change, and gives which ones by bit.
fn deltas(bits: &mut Bits<'_>, deltas: &mut [i8]) -> Result<u8> {
    let mut updates = 0;
    for (at, delta) in deltas.iter_mut().enumerate() {
        if let Some(value) = bits.optional(|bits| bits.signed(6))? {
            *delta = value as i8;
            updates |= 1 << at;
        }
    }
    Ok(updates)
}

fn segmentation(bits: &mut Bits<'_>, segments: &mut Segmentation) -> Result<()> {
    segments.enabled = bits.bit()?;
    segments.update_map = segments.enabled && bits.bit()?;
    segments.temporal = false;
    (segments.tree_probs, segments.pred_probs) = ([255; 7], [255; 3]);
    if segments.update_map {
        for prob in &mut segments.tree_probs {
            *prob = bits.optional(|bits| bits.byte(8))?.unwrap_or(255);
        }
        segments.temporal = bits.bit()?;
        if segments.temporal {
            for prob in &mut segments.pred_probs {
                *prob = bits.optional(|bits| bits.byte(8))?.unwrap_or(255);
            }
        }
    }
    segments.update_data = segments.enabled && bits.bit()?;
    if segments.update_data {
        segments.absolute = bits.bit()?;
        for (enabled, values) in segments
            .enabled_features
            .iter_mut()
            .zip(&mut segments.features)
        {
            (*enabled, *values) = features(bits)?;
        }
    }
    Ok(())
}

/// The features of one segment, and which it has by bit.
fn features(bits: &mut Bits<'_>) -> Result<(u8, [i16; 4])> {
    let (mut enabled, mut values) = (0, [0; 4]);
    for (at, (count, signed)) in FEATURES.into_iter().enumerate() {
        if bits.bit()? {
            enabled |= 1 << at;
            values[at] = if signed {
                bits.signed(count)?
            } else {
                bits.bits(count)? as i16
            };
        }
    }
    Ok((enabled, values))
}

/// Tile columns and rows of a frame `width` pixels wide, as powers of two.
fn tiles(bits: &mut Bits<'_>, width: u32) -> Result<(u8, u8)> {
    let blocks = width.div_ceil(64);
    let (most, fewest) = TILE_BLOCKS;
    let mut columns = 0;
    while most << columns < blocks {
        columns += 1;
    }
    while blocks >> (columns + 1) >= fewest && bits.bit()? {
        columns += 1;
    }
    let rows = if bits.bit()? {
        1 + u8::from(bits.bit()?)
    } else {
        0
    };
    Ok((columns, rows))
}
