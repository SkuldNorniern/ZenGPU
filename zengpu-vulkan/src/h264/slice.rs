//! Slice headers, up to the marking of reference pictures.

use zengpu_hal::Result;

use super::bits::Bits;
use super::params::{ParameterSets, PicOrder, Pps, Sps};
use super::{damaged, nal, unit_type, unsupported};

/// More than any slice header takes.
const HEADER_BYTES: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    P,
    B,
    I,
}

/// One change to the pictures kept for reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark {
    /// Drops the picture this far back, less one, in decoding order.
    Drop(u32),
    /// Drops the long-term picture of this number.
    DropLong(u32),
    /// Makes the picture this far back, less one, long-term under an index.
    MakeLong(u32, u32),
    /// Keeps long-term indices below this one.
    LimitLong(u32),
    /// Drops all, and starts numbering anew.
    Reset,
    /// Makes this picture long-term under an index.
    KeepLong(u32),
}

/// What happens to the reference pictures after a picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Marking {
    /// Not a reference itself, and it changes none.
    None,
    /// An instant refresh, itself long-term or not.
    Refresh {
        long: bool,
    },
    /// The oldest short-term one goes when there are too many.
    Sliding,
    Adaptive(Vec<Mark>),
}

/// The header of a slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SliceHeader {
    pub(crate) intra: bool,
    pub(crate) pps: u8,
    pub(crate) frame_num: u32,
    pub(crate) idr_id: u16,
    /// The low bits of the picture order, or 0.
    pub(crate) order_lsb: u32,
    /// The picture order of the bottom field from the top one's, or the two deltas of a cycle.
    pub(crate) order_deltas: [i32; 2],
    /// Not zero for a copy of a slice sent before.
    pub(crate) redundant: u32,
    pub(crate) marking: Marking,
}

impl SliceHeader {
    pub(crate) fn is_idr(&self) -> bool {
        matches!(self.marking, Marking::Refresh { .. })
    }

    pub(crate) fn is_reference(&self) -> bool {
        self.marking != Marking::None
    }

    pub(crate) fn read(unit: &[u8], sets: &ParameterSets) -> Result<Self> {
        let mut bits = Bits::first(unit, HEADER_BYTES, "slice header");
        let idr = unit_type(unit) == nal::IDR_SLICE;
        let reference = unit.first().is_some_and(|byte| byte >> 5 & 3 != 0);
        bits.ue()?;
        let kind = match bits.ue_max(9)? % 5 {
            0 => Kind::P,
            1 => Kind::B,
            2 => Kind::I,
            _ => return Err(unsupported("switching slices")),
        };
        let id = bits.ue8(255)?;
        let (sps, pps) = sets.of(id)?;
        let frame_num = bits.bits(sps.log2_max_frame_num)?;
        let idr_id = if idr { bits.ue_max(65535)? as u16 } else { 0 };
        let (order_lsb, order_deltas) = read_order(&mut bits, sps, pps)?;
        let redundant = if pps.redundant { bits.ue()? } else { 0 };
        let mut header = Self {
            intra: kind == Kind::I,
            pps: id,
            frame_num,
            idr_id,
            order_lsb,
            order_deltas,
            redundant,
            marking: Marking::None,
        };
        if reference {
            skip_lists(&mut bits, kind, pps)?;
            header.marking = read_marking(&mut bits, idr)?;
        } else if idr {
            return Err(damaged("slice header"));
        }
        Ok(header)
    }
}

fn read_order(bits: &mut Bits, sps: &Sps, pps: &Pps) -> Result<(u32, [i32; 2])> {
    let mut lsb = 0;
    let mut deltas = [0; 2];
    match &sps.pic_order {
        PicOrder::Lsb { log2_max } => {
            lsb = bits.bits(*log2_max)?;
            if pps.bottom_order {
                deltas[0] = bits.se()?;
            }
        }
        PicOrder::Cycle {
            delta_always_zero: false,
            ..
        } => {
            deltas[0] = bits.se()?;
            if pps.bottom_order {
                deltas[1] = bits.se()?;
            }
        }
        PicOrder::Cycle { .. } | PicOrder::DecodeOrder => {}
    }
    Ok((lsb, deltas))
}

/// Skips the reference lists and the prediction weights: the driver reads them itself.
fn skip_lists(bits: &mut Bits, kind: Kind, pps: &Pps) -> Result<()> {
    let lists = match kind {
        Kind::I => return Ok(()),
        Kind::P => 1,
        Kind::B => 2,
    };
    if kind == Kind::B {
        bits.bit()?;
    }
    let mut sizes = pps.list_sizes;
    if bits.bit()? {
        for size in &mut sizes[..lists] {
            *size = bits.ue8(31)?;
        }
    }
    for _ in 0..lists {
        if bits.bit()? {
            while bits.ue_max(3)? != 3 {
                bits.ue()?;
            }
        }
    }
    let weights = match kind {
        Kind::B => pps.weighted_bi == 1,
        _ => pps.weighted,
    };
    if weights {
        bits.ue()?;
        bits.ue()?;
        for &size in &sizes[..lists] {
            for _ in 0..=size {
                skip_weights(bits)?;
            }
        }
    }
    Ok(())
}

/// A weight and an offset for luma, and for each chroma plane.
fn skip_weights(bits: &mut Bits) -> Result<()> {
    for codes in [2, 4] {
        if bits.bit()? {
            for _ in 0..codes {
                bits.se()?;
            }
        }
    }
    Ok(())
}

fn read_marking(bits: &mut Bits, idr: bool) -> Result<Marking> {
    if idr {
        bits.bit()?;
        return Ok(Marking::Refresh { long: bits.bit()? });
    }
    if !bits.bit()? {
        return Ok(Marking::Sliding);
    }
    let mut marks = Vec::new();
    loop {
        marks.push(match bits.ue_max(6)? {
            0 => return Ok(Marking::Adaptive(marks)),
            1 => Mark::Drop(bits.ue()?),
            2 => Mark::DropLong(bits.ue()?),
            3 => Mark::MakeLong(bits.ue()?, bits.ue_max(15)?),
            4 => Mark::LimitLong(bits.ue_max(16)?),
            5 => Mark::Reset,
            _ => Mark::KeepLong(bits.ue_max(15)?),
        });
    }
}
