//! Motion of the whole frame against each reference (5.9.24 and 5.9.25).

use zengpu_hal::Result;

use super::super::bits::Bits;
use super::FrameHeader;

/// 1, in the matrices.
const ONE: i32 = 1 << 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum MotionKind {
    #[default]
    None,
    Translation,
    /// Rotation and zoom.
    Similarity,
    Affine,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalMotion {
    pub kind: MotionKind,
    pub matrix: [i32; 6],
}

impl Default for GlobalMotion {
    fn default() -> Self {
        Self {
            kind: MotionKind::None,
            matrix: [0, 0, ONE, 0, 0, ONE],
        }
    }
}

impl GlobalMotion {
    fn read(bits: &mut Bits<'_>, previous: &Self, high_precision: bool) -> Result<Self> {
        let mut motion = Self {
            kind: kind(bits)?,
            ..Self::default()
        };
        let matrix = &mut motion.matrix;
        let mut read = |at: usize| {
            let form = Form::new(at, motion.kind, high_precision);
            form.read(bits, previous.matrix[at])
        };
        if motion.kind >= MotionKind::Similarity {
            (matrix[2], matrix[3]) = (read(2)?, read(3)?);
            (matrix[4], matrix[5]) = if motion.kind == MotionKind::Affine {
                (read(4)?, read(5)?)
            } else {
                (-matrix[3], matrix[2])
            };
        }
        if motion.kind >= MotionKind::Translation {
            (matrix[0], matrix[1]) = (read(0)?, read(1)?);
        }
        Ok(motion)
    }
}

fn kind(bits: &mut Bits<'_>) -> Result<MotionKind> {
    Ok(if !bits.flag()? {
        MotionKind::None
    } else if bits.flag()? {
        MotionKind::Similarity
    } else if bits.flag()? {
        MotionKind::Translation
    } else {
        MotionKind::Affine
    })
}

/// How a value of a matrix is in the stream.
struct Form {
    /// Bits of its largest value.
    size: u32,
    /// Bits below 1.
    precision: u32,
    /// Whether it is told against 1.
    diagonal: bool,
}

impl Form {
    fn new(at: usize, kind: MotionKind, high_precision: bool) -> Self {
        let coarse = u32::from(!high_precision);
        let (size, precision) = match (at, kind) {
            (0 | 1, MotionKind::Translation) => (9 - coarse, 3 - coarse),
            (0 | 1, _) => (12, 6),
            _ => (12, 15),
        };
        Self {
            size,
            precision,
            diagonal: at % 3 == 2,
        }
    }

    /// Reads one that is near `previous`.
    fn read(&self, bits: &mut Bits<'_>, previous: i32) -> Result<i32> {
        let shift = 16 - self.precision;
        let (one, base) = if self.diagonal {
            (1 << self.precision, ONE)
        } else {
            (0, 0)
        };
        let near = (previous >> shift) - one;
        let most = 1 << self.size;
        let value = near_value(bits, (2 * most + 1) as u32, (near + most) as u32)?;
        Ok(((value as i32 - most) << shift) + base)
    }
}

/// A value below `end`, in fewer bits the nearer it is to `near`.
fn near_value(bits: &mut Bits<'_>, end: u32, near: u32) -> Result<u32> {
    let near = near.min(end - 1);
    let value = growing(bits, end)?;
    Ok(if near << 1 <= end {
        around(near, value)
    } else {
        end - 1 - around(end - 1 - near, value)
    })
}

/// A value below `end`, in more bits the larger it is.
fn growing(bits: &mut Bits<'_>, end: u32) -> Result<u32> {
    const FIRST: u32 = 3;
    let (mut start, mut width) = (0, FIRST);
    loop {
        let size = 1 << width;
        if end <= start + 3 * size {
            return Ok(start + bits.below(end - start)?);
        }
        if !bits.flag()? {
            return Ok(start + bits.bits(width)?);
        }
        // the first two steps are as long
        if start > 0 {
            width += 1;
        }
        start += size;
    }
}

/// The `value`th number around `near`: below, above, below. Past twice `near` they go on up.
fn around(near: u32, value: u32) -> u32 {
    if value > 2 * near {
        value
    } else if value % 2 == 1 {
        near - value.div_ceil(2)
    } else {
        near + value / 2
    }
}

/// Motion against each reference by name.
pub(super) fn read(
    bits: &mut Bits<'_>,
    header: &FrameHeader,
    primary: Option<&FrameHeader>,
) -> Result<[GlobalMotion; 7]> {
    let mut motion = [GlobalMotion::default(); 7];
    if header.is_intra() {
        return Ok(motion);
    }
    let previous = primary.map_or(motion, |primary| primary.global_motion);
    for (motion, previous) in motion.iter_mut().zip(&previous) {
        *motion = GlobalMotion::read(bits, previous, header.high_precision)?;
    }
    Ok(motion)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_around_one_reach_each_once() {
        for near in [0, 3, 10] {
            let mut all: Vec<_> = (0..30).map(|value| around(near, value)).collect();
            all.sort_unstable();
            assert_eq!(all, Vec::from_iter(0..30));
        }
    }
}
