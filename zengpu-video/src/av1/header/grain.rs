//! Film grain put on a frame when it is shown (5.9.30).

use zengpu_hal::Result;

use super::super::bits::Bits;
use super::super::damaged;
use super::{Context, FrameHeader, FrameKind};

/// Strength of the grain at a brightness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GrainPoint {
    pub value: u8,
    pub scaling: u8,
}

/// How grain of Cb or Cr follows luma.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChromaGrain {
    pub factor: u8,
    pub luma_factor: u8,
    pub offset: u16,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FilmGrain {
    pub seed: u16,
    /// The reference everything but the seed was taken over from.
    pub taken_from: Option<u8>,
    pub luma_points: Vec<GrainPoint>,
    pub chroma_from_luma: bool,
    /// Of Cb, then Cr.
    pub chroma_points: [Vec<GrainPoint>; 2],
    /// Less 8.
    pub scaling: u8,
    pub lag: u8,
    /// 128 more than they are.
    pub luma_coefficients: Vec<u8>,
    /// Of Cb, then Cr. 128 more than they are.
    pub chroma_coefficients: [Vec<u8>; 2],
    /// Less 6.
    pub coefficient_shift: u8,
    pub scale_shift: u8,
    pub chroma: [ChromaGrain; 2],
    pub overlap: bool,
    pub clip: bool,
}

/// The grain of a frame that may have some.
pub(super) fn read(
    bits: &mut Bits<'_>,
    header: &FrameHeader,
    context: &Context<'_>,
) -> Result<Option<FilmGrain>> {
    if !bits.flag()? {
        return Ok(None);
    }
    let seed = bits.bits(16)? as u16;
    if header.kind == FrameKind::Inter && !bits.flag()? {
        let from = bits.byte(3)?;
        let grain = context.reference(from.into())?.grain.clone();
        return Ok(grain.map(|grain| FilmGrain {
            seed,
            taken_from: Some(from),
            ..grain
        }));
    }
    let mut grain = FilmGrain {
        seed,
        ..FilmGrain::default()
    };
    grain.read_points(bits)?;
    grain.read_coefficients(bits)?;
    for (chroma, points) in grain.chroma.iter_mut().zip(&grain.chroma_points) {
        if !points.is_empty() {
            *chroma = ChromaGrain {
                factor: bits.byte(8)?,
                luma_factor: bits.byte(8)?,
                offset: bits.bits(9)? as u16,
            };
        }
    }
    grain.overlap = bits.flag()?;
    grain.clip = bits.flag()?;
    Ok(Some(grain))
}

impl FilmGrain {
    fn read_points(&mut self, bits: &mut Bits<'_>) -> Result<()> {
        const MOST_LUMA: usize = 14;
        const MOST_CHROMA: usize = 10;
        self.luma_points = points(bits, MOST_LUMA)?;
        self.chroma_from_luma = bits.flag()?;
        if !self.chroma_from_luma && !self.luma_points.is_empty() {
            for chroma in &mut self.chroma_points {
                *chroma = points(bits, MOST_CHROMA)?;
            }
        }
        Ok(())
    }

    fn read_coefficients(&mut self, bits: &mut Bits<'_>) -> Result<()> {
        self.scaling = bits.byte(2)?;
        self.lag = bits.byte(2)?;
        let lag = usize::from(self.lag);
        let mut count = 2 * lag * (lag + 1);
        if !self.luma_points.is_empty() {
            self.luma_coefficients = bytes(bits, count)?;
            // and one for luma
            count += 1;
        }
        for (coefficients, points) in self.chroma_coefficients.iter_mut().zip(&self.chroma_points) {
            if self.chroma_from_luma || !points.is_empty() {
                *coefficients = bytes(bits, count)?;
            }
        }
        self.coefficient_shift = bits.byte(2)?;
        self.scale_shift = bits.byte(2)?;
        Ok(())
    }
}

fn bytes(bits: &mut Bits<'_>, count: usize) -> Result<Vec<u8>> {
    (0..count).map(|_| bits.byte(8)).collect()
}

fn points(bits: &mut Bits<'_>, most: usize) -> Result<Vec<GrainPoint>> {
    let count = usize::from(bits.byte(4)?);
    if count > most {
        return Err(damaged("film grain"));
    }
    let point = |_| {
        Ok(GrainPoint {
            value: bits.byte(8)?,
            scaling: bits.byte(8)?,
        })
    };
    (0..count).map(point).collect()
}
