//! The sequence header (5.5 of the specification).

use zengpu_hal::{Result, VideoMatrix};

use super::bits::Bits;
use super::obu::Layer;
use super::{damaged, unsupported};

/// Colours of the samples, by their codes in the stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Color {
    /// Bits of a sample, 8 or 10.
    pub depth: u8,
    /// Whether the stream tells the three codes.
    pub described: bool,
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub full_range: bool,
    pub chroma_position: u8,
    /// Whether Cb and Cr have quantizers of their own.
    pub separate_chroma_q: bool,
}

impl Color {
    pub(super) fn video_matrix(self) -> VideoMatrix {
        match self.matrix {
            1 => VideoMatrix::Bt709,
            5 | 6 => VideoMatrix::Bt601,
            9 => VideoMatrix::Bt2020,
            _ => VideoMatrix::Unspecified,
        }
    }
}

/// A choice made for the whole stream, or left to each frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Choice {
    #[default]
    PerFrame,
    Always(bool),
}

/// Lengths of the frame numbers some streams carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameIds {
    /// Bits of a difference, 2 at least.
    pub delta_bits: u8,
    /// Bits of a number more than of a difference, 1 at least.
    pub additional_bits: u8,
}

impl FrameIds {
    pub(super) fn bits(self) -> u32 {
        u32::from(self.delta_bits) + u32::from(self.additional_bits)
    }
}

/// Lengths of the times a buffer model adds to each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Model {
    delay_bits: u8,
    pub(super) removal_bits: u8,
    pub(super) presentation_bits: u8,
}

/// Which layers an operating point has, and whether the buffer model is told for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Point {
    layers: u16,
    modelled: bool,
}

/// What holds for all frames until the next sequence header.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sequence {
    pub still_picture: bool,
    /// One picture with a short header.
    pub reduced: bool,
    /// Bits of a frame's width and height.
    pub size_bits: (u8, u8),
    pub max_size: (u32, u32),
    pub frame_ids: Option<FrameIds>,
    pub large_blocks: bool,
    pub filter_intra: bool,
    pub intra_edge_filter: bool,
    pub interintra_compound: bool,
    pub masked_compound: bool,
    pub warped_motion: bool,
    pub dual_filter: bool,
    /// Bits of an order hint, 0 without.
    pub order_hint_bits: u8,
    pub joint_compound: bool,
    pub reference_motion: bool,
    pub screen_content: Choice,
    pub integer_motion: Choice,
    pub superres: bool,
    pub cdef: bool,
    pub restoration: bool,
    pub color: Color,
    pub film_grain: bool,
    /// Of the operating point played.
    level: u8,
    high_tier: bool,
    equal_intervals: bool,
    /// The header as it came.
    content: Vec<u8>,
    model: Option<Model>,
    points: Vec<Point>,
}

impl Sequence {
    pub(super) fn read(data: &[u8]) -> Result<Self> {
        let bits = &mut Bits::new(data);
        let profile = bits.byte(3)?;
        if profile != 0 {
            return Err(unsupported(&format!("profile {profile}")));
        }
        let mut sequence = Self {
            still_picture: bits.flag()?,
            reduced: bits.flag()?,
            content: data.to_vec(),
            ..Self::default()
        };
        if sequence.reduced {
            sequence.level = bits.byte(5)?;
        } else {
            sequence.read_points(bits)?;
        }
        sequence.read_size(bits)?;
        sequence.large_blocks = bits.flag()?;
        sequence.filter_intra = bits.flag()?;
        sequence.intra_edge_filter = bits.flag()?;
        if !sequence.reduced {
            sequence.read_motion(bits)?;
        }
        sequence.superres = bits.flag()?;
        sequence.cdef = bits.flag()?;
        sequence.restoration = bits.flag()?;
        sequence.color = color(bits)?;
        sequence.film_grain = bits.flag()?;
        Ok(sequence)
    }

    /// Timing and the operating points.
    fn read_points(&mut self, bits: &mut Bits<'_>) -> Result<()> {
        if bits.flag()? {
            // ticks and how many make a second
            bits.skip(64);
            self.equal_intervals = bits.flag()?;
            if self.equal_intervals {
                bits.long()?;
            }
            if bits.flag()? {
                self.model = Some(model(bits)?);
            }
        }
        let delays = bits.flag()?;
        for _ in 0..=bits.byte(5)? {
            let layers = bits.bits(12)? as u16;
            let level = bits.byte(5)?;
            // the lower ones have no tier
            let high_tier = level > 7 && bits.flag()?;
            if self.points.is_empty() {
                (self.level, self.high_tier) = (level, high_tier);
            }
            let modelled = match self.model {
                Some(model) => {
                    bits.flag()? && {
                        bits.skip(2 * usize::from(model.delay_bits) + 1);
                        true
                    }
                }
                None => false,
            };
            if delays && bits.flag()? {
                bits.skip(4);
            }
            self.points.push(Point { layers, modelled });
        }
        Ok(())
    }

    fn read_size(&mut self, bits: &mut Bits<'_>) -> Result<()> {
        self.size_bits = (bits.byte(4)? + 1, bits.byte(4)? + 1);
        let (width, height) = self.size_bits;
        self.max_size = (bits.bits(width.into())? + 1, bits.bits(height.into())? + 1);
        if !self.reduced && bits.flag()? {
            self.frame_ids = Some(FrameIds {
                delta_bits: bits.byte(4)? + 2,
                additional_bits: bits.byte(3)? + 1,
            });
        }
        Ok(())
    }

    /// The tools for frames predicted from others.
    fn read_motion(&mut self, bits: &mut Bits<'_>) -> Result<()> {
        self.interintra_compound = bits.flag()?;
        self.masked_compound = bits.flag()?;
        self.warped_motion = bits.flag()?;
        self.dual_filter = bits.flag()?;
        let ordered = bits.flag()?;
        if ordered {
            self.joint_compound = bits.flag()?;
            self.reference_motion = bits.flag()?;
        }
        self.screen_content = choice(bits)?;
        if self.screen_content != Choice::Always(false) {
            self.integer_motion = choice(bits)?;
        }
        if ordered {
            self.order_hint_bits = bits.byte(3)? + 1;
        }
        Ok(())
    }

    /// The `av1C` box of an MP4 file: version 1, then what the header tells, 8-bit 4:2:0, and the
    /// header itself.
    pub fn config(&self) -> Vec<u8> {
        const SUBSAMPLED: u8 = 0b1100;
        const SIZED_SEQUENCE_UNIT: u8 = 0x0A;
        let (tier, deep) = (u8::from(self.high_tier), u8::from(self.color.depth > 8));
        let samples = tier << 7 | deep << 6 | SUBSAMPLED | self.color.chroma_position;
        let mut config = vec![0x81, self.level, samples, 0, SIZED_SEQUENCE_UNIT];
        let mut len = self.content.len();
        while len >= 0x80 {
            config.push(len as u8 | 0x80);
            len >>= 7;
        }
        config.push(len as u8);
        config.extend_from_slice(&self.content);
        config
    }

    /// The layers played.
    pub(super) fn layers(&self) -> u16 {
        self.points.first().map_or(0, |point| point.layers)
    }

    /// Bits of the time a shown frame carries.
    pub(super) fn presentation_bits(&self) -> usize {
        let model = self.model.filter(|_| !self.equal_intervals);
        model.map_or(0, |model| model.presentation_bits.into())
    }

    /// Bits of the times at which a frame of `layer` leaves the buffer. `None` without a model.
    pub(super) fn removal_bits(&self, layer: Layer) -> Option<usize> {
        let model = self.model?;
        let points = self.points.iter();
        let told = points.filter(|point| point.modelled && layer.is_in(point.layers));
        Some(told.count() * usize::from(model.removal_bits))
    }

    /// How far order hint `a` is after `b`. Hints wrap around.
    pub(super) fn distance(&self, a: u8, b: u8) -> i32 {
        let Some(bits) = self.order_hint_bits.checked_sub(1) else {
            return 0;
        };
        let (difference, sign) = (i32::from(a) - i32::from(b), 1 << bits);
        (difference & (sign - 1)) - (difference & sign)
    }
}

fn model(bits: &mut Bits<'_>) -> Result<Model> {
    let delay_bits = bits.byte(5)? + 1;
    bits.skip(32);
    Ok(Model {
        delay_bits,
        removal_bits: bits.byte(5)? + 1,
        presentation_bits: bits.byte(5)? + 1,
    })
}

fn choice(bits: &mut Bits<'_>) -> Result<Choice> {
    Ok(if bits.flag()? {
        Choice::PerFrame
    } else {
        Choice::Always(bits.flag()?)
    })
}

/// Colours in profile 0.
fn color(bits: &mut Bits<'_>) -> Result<Color> {
    const UNSPECIFIED: u8 = 2;
    /// BT.709 primaries, sRGB transfer, no matrix.
    const RGB: (u8, u8, u8) = (1, 13, 0);
    let depth = if bits.flag()? { 10 } else { 8 };
    if bits.flag()? {
        return Err(unsupported("without colours"));
    }
    let described = bits.flag()?;
    let (primaries, transfer, matrix) = if described {
        (bits.byte(8)?, bits.byte(8)?, bits.byte(8)?)
    } else {
        (UNSPECIFIED, UNSPECIFIED, UNSPECIFIED)
    };
    if (primaries, transfer, matrix) == RGB {
        return Err(damaged("colours"));
    }
    Ok(Color {
        depth,
        described,
        primaries,
        transfer,
        matrix,
        full_range: bits.flag()?,
        chroma_position: bits.byte(2)?,
        separate_chroma_q: bits.flag()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_hints_wrap_around() {
        let sequence = Sequence {
            order_hint_bits: 4,
            ..Sequence::default()
        };
        assert_eq!(sequence.distance(5, 3), 2);
        assert_eq!(sequence.distance(1, 15), 2);
        assert_eq!(sequence.distance(15, 1), -2);
        assert_eq!(Sequence::default().distance(5, 3), 0);
    }
}
