//! Quantizers and segments (5.9.12 to 5.9.18).

use zengpu_hal::Result;

use super::super::bits::Bits;
use super::FrameHeader;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Quantizer {
    pub base: u8,
    pub luma_dc: i8,
    /// DC and AC of Cb, then of Cr.
    pub chroma: [[i8; 2]; 2],
    /// Whether Cr differs from Cb.
    pub chroma_differs: bool,
    /// Matrices of luma, Cb and Cr.
    pub matrices: Option<[u8; 3]>,
}

impl Quantizer {
    pub(super) fn read(bits: &mut Bits<'_>, separate_chroma: bool) -> Result<Self> {
        let (base, luma_dc) = (bits.byte(8)?, delta(bits)?);
        let chroma_differs = separate_chroma && bits.flag()?;
        let cb = [delta(bits)?, delta(bits)?];
        let cr = if chroma_differs {
            [delta(bits)?, delta(bits)?]
        } else {
            cb
        };
        let matrices = if bits.flag()? {
            let (luma, cb) = (bits.byte(4)?, bits.byte(4)?);
            let cr = if separate_chroma { bits.byte(4)? } else { cb };
            Some([luma, cb, cr])
        } else {
            None
        };
        Ok(Self {
            base,
            luma_dc,
            chroma: [cb, cr],
            chroma_differs,
            matrices,
        })
    }

    fn has_deltas(&self) -> bool {
        self.luma_dc != 0 || self.chroma != [[0; 2]; 2]
    }
}

/// A difference that is only there after a set bit.
fn delta(bits: &mut Bits<'_>) -> Result<i8> {
    Ok(if bits.flag()? {
        bits.signed(7)? as i8
    } else {
        0
    })
}

/// Bits of each segment feature, whether it has a sign, and its largest value.
const FEATURES: [(u32, bool, i32); 8] = [
    (8, true, 255),
    (6, true, 63),
    (6, true, 63),
    (6, true, 63),
    (6, true, 63),
    (3, false, 7),
    (0, false, 0),
    (0, false, 0),
];

/// Settings by segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal: bool,
    pub update_data: bool,
    /// Which features each segment has, by bit.
    pub enabled_features: [u8; 8],
    pub features: [[i16; 8]; 8],
}

impl Segmentation {
    /// `previous` are those of the frame settings are taken over from.
    pub(super) fn read(bits: &mut Bits<'_>, previous: Option<&Self>) -> Result<Self> {
        let mut segments = Self {
            enabled: bits.flag()?,
            ..Self::default()
        };
        if !segments.enabled {
            return Ok(segments);
        }
        if let Some(previous) = previous {
            segments.update_map = bits.flag()?;
            segments.temporal = segments.update_map && bits.flag()?;
            segments.update_data = bits.flag()?;
            segments.enabled_features = previous.enabled_features;
            segments.features = previous.features;
        } else {
            segments.update_map = true;
            segments.update_data = true;
        }
        if segments.update_data {
            segments.read_features(bits)?;
        }
        Ok(segments)
    }

    fn read_features(&mut self, bits: &mut Bits<'_>) -> Result<()> {
        for (enabled, values) in self.enabled_features.iter_mut().zip(&mut self.features) {
            (*enabled, *values) = (0, [0; 8]);
            for (at, (count, signed, most)) in FEATURES.into_iter().enumerate() {
                if bits.flag()? {
                    *enabled |= 1 << at;
                    let value = if signed {
                        bits.signed(count + 1)?
                    } else {
                        bits.bits(count)? as i32
                    };
                    values[at] = value.clamp(-most, most) as i16;
                }
            }
        }
        Ok(())
    }
}

/// How far blocks may change the quantizer and the loop filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockDeltas {
    /// Steps of the quantizer, as a power of two.
    pub quantizer: Option<u8>,
    /// Steps of the loop filter, as a power of two.
    pub filter: Option<u8>,
    /// Whether each direction and plane has a loop filter change of its own.
    pub filter_multi: bool,
}

impl BlockDeltas {
    pub(super) fn read(bits: &mut Bits<'_>, header: &FrameHeader) -> Result<Self> {
        let mut deltas = Self::default();
        if header.quantizer.base == 0 || !bits.flag()? {
            return Ok(deltas);
        }
        deltas.quantizer = Some(bits.byte(2)?);
        if !header.intra_block_copy && bits.flag()? {
            deltas.filter = Some(bits.byte(2)?);
            deltas.filter_multi = bits.flag()?;
        }
        Ok(deltas)
    }
}

impl FrameHeader {
    /// Whether every segment is coded without loss.
    pub(super) fn is_lossless(&self) -> bool {
        let (quantizer, segments) = (&self.quantizer, &self.segmentation);
        let exact = |segment: usize| {
            let change = if segments.enabled_features[segment] & 1 == 1 {
                segments.features[segment][0]
            } else {
                0
            };
            i16::from(quantizer.base) + change <= 0
        };
        !quantizer.has_deltas() && (0..8).all(exact)
    }
}
