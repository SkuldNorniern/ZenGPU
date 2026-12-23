//! Frame sizes (5.9.5 to 5.9.9).

use zengpu_hal::Result;

use super::super::bits::Bits;
use super::super::sequence::Sequence;
use super::{Context, FrameHeader};

/// Eighths a frame is coded at its full width with.
const FULL: u32 = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameSize {
    pub width: u32,
    pub height: u32,
    /// Set when the frame is coded narrower: by 8 over this plus 9.
    pub superres: Option<u8>,
    /// Size to show it at, when that differs.
    pub render: Option<(u32, u32)>,
}

impl FrameSize {
    /// Whether the frame is coded narrower than it is.
    pub fn is_scaled(&self) -> bool {
        self.coded().0 != self.width
    }

    /// The size the blocks are coded in.
    pub fn coded(&self) -> (u32, u32) {
        let eighths = self
            .superres
            .map_or(FULL, |denominator| u32::from(denominator) + 9);
        ((self.width * FULL + eighths / 2) / eighths, self.height)
    }
}

/// Whether a frame of `size` can be predicted from one of `reference`: at most twice as large, or
/// 16 times smaller.
pub(super) fn scales(size: &FrameSize, reference: &FrameSize) -> bool {
    let fits = |own: u32, other: u32| 2 * own >= other && own <= 16 * other;
    let (width, height) = size.coded();
    fits(width, reference.width) && fits(height, reference.height)
}

/// The size of a frame that tells its own.
pub(super) fn read(
    bits: &mut Bits<'_>,
    header: &mut FrameHeader,
    sequence: &Sequence,
) -> Result<()> {
    let (width, height) = if header.size_override {
        let (width, height) = sequence.size_bits;
        (bits.bits(width.into())? + 1, bits.bits(height.into())? + 1)
    } else {
        sequence.max_size
    };
    header.size = FrameSize {
        width,
        height,
        superres: superres(bits, sequence)?,
        render: None,
    };
    if bits.flag()? {
        header.size.render = Some((bits.bits(16)? + 1, bits.bits(16)? + 1));
    }
    Ok(())
}

/// The size of a frame that may have that of a reference.
pub(super) fn read_like(
    bits: &mut Bits<'_>,
    header: &mut FrameHeader,
    context: &Context<'_>,
) -> Result<()> {
    for at in header.references {
        if bits.flag()? {
            header.size = context.reference(at)?.size;
            header.size.superres = superres(bits, context.sequence)?;
            return Ok(());
        }
    }
    read(bits, header, context.sequence)
}

fn superres(bits: &mut Bits<'_>, sequence: &Sequence) -> Result<Option<u8>> {
    if sequence.superres && bits.flag()? {
        return bits.byte(3).map(Some);
    }
    Ok(None)
}
