//! What is done to a frame after its blocks (5.9.11, 5.9.19 and 5.9.20).

use zengpu_hal::Result;

use super::super::bits::Bits;
use super::super::sequence::Sequence;
use super::FrameHeader;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopFilter {
    /// Luma across and down, Cb, Cr.
    pub levels: [u8; 4],
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub delta_update: bool,
    /// Which of the reference deltas the frame sets, by bit.
    pub reference_updates: u8,
    /// Of blocks without a reference, then by name.
    pub reference_deltas: [i8; 8],
    /// Which of the mode deltas the frame sets, by bit.
    pub mode_updates: u8,
    pub mode_deltas: [i8; 2],
}

impl Default for LoopFilter {
    fn default() -> Self {
        Self {
            levels: [0; 4],
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            reference_updates: 0,
            reference_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            mode_updates: 0,
            mode_deltas: [0; 2],
        }
    }
}

impl LoopFilter {
    fn read(bits: &mut Bits<'_>, previous: Option<&Self>) -> Result<Self> {
        let mut filter = Self::default();
        if let Some(previous) = previous {
            filter.reference_deltas = previous.reference_deltas;
            filter.mode_deltas = previous.mode_deltas;
        }
        filter.levels[0] = bits.byte(6)?;
        filter.levels[1] = bits.byte(6)?;
        if filter.levels != [0; 4] {
            filter.levels[2] = bits.byte(6)?;
            filter.levels[3] = bits.byte(6)?;
        }
        filter.sharpness = bits.byte(3)?;
        filter.delta_enabled = bits.flag()?;
        filter.delta_update = filter.delta_enabled && bits.flag()?;
        if filter.delta_update {
            filter.reference_updates = deltas(bits, &mut filter.reference_deltas)?;
            filter.mode_updates = deltas(bits, &mut filter.mode_deltas)?;
        }
        Ok(filter)
    }
}

/// Changes `deltas`, and tells which by bit.
fn deltas(bits: &mut Bits<'_>, deltas: &mut [i8]) -> Result<u8> {
    let mut updates = 0;
    for (at, delta) in deltas.iter_mut().enumerate() {
        if bits.flag()? {
            updates |= 1 << at;
            *delta = bits.signed(7)? as i8;
        }
    }
    Ok(updates)
}

/// Strengths of the directional filter, as they are in the stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CdefStrength {
    pub primary: u8,
    pub secondary: u8,
}

/// The constrained directional enhancement filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cdef {
    /// Less 3.
    pub damping: u8,
    /// Bits a block chooses its strengths with.
    pub bits: u8,
    pub luma: [CdefStrength; 8],
    pub chroma: [CdefStrength; 8],
}

impl Cdef {
    fn read(bits: &mut Bits<'_>) -> Result<Self> {
        let mut cdef = Self {
            damping: bits.byte(2)?,
            bits: bits.byte(2)?,
            ..Self::default()
        };
        let strength = |bits: &mut Bits<'_>| -> Result<CdefStrength> {
            Ok(CdefStrength {
                primary: bits.byte(4)?,
                secondary: bits.byte(2)?,
            })
        };
        for at in 0..1 << cdef.bits {
            cdef.luma[at] = strength(bits)?;
            cdef.chroma[at] = strength(bits)?;
        }
        Ok(cdef)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RestorationKind {
    #[default]
    None,
    Wiener,
    SelfGuided,
    /// Told by each unit.
    Switchable,
}

/// The loop restoration filter, for luma, Cb and Cr.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Restoration {
    pub kinds: [RestorationKind; 3],
    /// Pixels across a unit: 64 shifted left by this.
    pub shifts: [u8; 3],
}

impl Restoration {
    fn read(bits: &mut Bits<'_>, large_blocks: bool) -> Result<Self> {
        let mut restoration = Self::default();
        for kind in &mut restoration.kinds {
            *kind = match bits.bits(2)? {
                0 => RestorationKind::None,
                1 => RestorationKind::Switchable,
                2 => RestorationKind::Wiener,
                _ => RestorationKind::SelfGuided,
            };
        }
        if !restoration.is_on() {
            return Ok(restoration);
        }
        let mut shift = u8::from(bits.flag()?);
        if large_blocks {
            shift += 1;
        } else if shift == 1 {
            shift += u8::from(bits.flag()?);
        }
        let smaller = u8::from(restoration.is_on_chroma() && bits.flag()?);
        let chroma = shift.saturating_sub(smaller);
        restoration.shifts = [shift, chroma, chroma];
        Ok(restoration)
    }

    pub fn is_on(&self) -> bool {
        self.kinds != [RestorationKind::None; 3]
    }

    pub fn is_on_chroma(&self) -> bool {
        self.kinds[1..] != [RestorationKind::None; 2]
    }
}

/// All three. A lossless frame has none of them, nor one with blocks copied from itself.
pub(super) fn read(
    bits: &mut Bits<'_>,
    header: &mut FrameHeader,
    primary: Option<&FrameHeader>,
    sequence: &Sequence,
) -> Result<()> {
    let lossless = header.is_lossless();
    if header.intra_block_copy {
        return Ok(());
    }
    if !lossless {
        header.filter = LoopFilter::read(bits, primary.map(|primary| &primary.filter))?;
        if sequence.cdef {
            header.cdef = Cdef::read(bits)?;
        }
    }
    if sequence.restoration && !(lossless && !header.size.is_scaled()) {
        header.restoration = Restoration::read(bits, sequence.large_blocks)?;
    }
    Ok(())
}
