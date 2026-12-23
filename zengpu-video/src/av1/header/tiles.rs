//! Tiles of a frame (5.9.15).

use zengpu_hal::Result;

use super::super::bits::Bits;
use super::super::damaged;

/// Most tiles across, and down.
const MOST: u32 = 64;
const MAX_WIDTH: u32 = 4096;
const MAX_AREA: u32 = 4096 * 2304;

/// How a frame is cut into tiles.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tiles {
    pub uniform: bool,
    pub columns: Cuts,
    pub rows: Cuts,
    /// The tile whose statistics the next frames start from.
    pub context: u16,
    /// Bytes of a tile's size, 0 for a single tile.
    pub size_bytes: u8,
}

/// Cuts in one direction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cuts {
    /// Where each tile starts and the last one ends, in units of 4 pixels.
    pub starts: Vec<u16>,
    /// Superblocks of each tile, less 1.
    pub sizes: Vec<u16>,
    /// Bits of a tile's number.
    pub(in super::super) bits: u32,
}

/// A direction of the frame.
#[derive(Clone, Copy)]
struct Side {
    /// In units of 4 pixels.
    units: u32,
    /// Units in a superblock, as a power of two.
    shift: u32,
}

impl Side {
    fn new(pixels: u32, large_blocks: bool) -> Self {
        Self {
            units: 2 * pixels.div_ceil(8),
            shift: if large_blocks { 5 } else { 4 },
        }
    }

    fn blocks(self) -> u32 {
        self.units.div_ceil(1 << self.shift)
    }

    fn cut(self, sizes: Vec<u32>, bits: u32) -> Result<Cuts> {
        if sizes.len() > MOST as usize {
            return Err(damaged("tiles"));
        }
        let mut at = 0;
        let mut starts = vec![0];
        for size in &sizes {
            at += size;
            starts.push((at << self.shift).min(self.units) as u16);
        }
        Ok(Cuts {
            starts,
            sizes: sizes.into_iter().map(|size| (size - 1) as u16).collect(),
            bits,
        })
    }

    /// Tiles of one size, at least 2 to the `least`.
    fn even(self, bits: &mut Bits<'_>, least: u32) -> Result<Cuts> {
        let blocks = self.blocks();
        let most = log2(1, blocks.min(MOST));
        let mut count = least;
        while count < most && bits.flag()? {
            count += 1;
        }
        let size = blocks.div_ceil(1 << count);
        let starts = (0..blocks).step_by(size as usize);
        self.cut(starts.map(|at| size.min(blocks - at)).collect(), count)
    }

    /// Tiles that tell their sizes, each `most` blocks at most.
    fn told(self, bits: &mut Bits<'_>, most: u32) -> Result<Cuts> {
        let mut left = self.blocks();
        let mut sizes = Vec::new();
        while left > 0 {
            let size = bits.below(left.min(most))? + 1;
            sizes.push(size);
            left -= size;
        }
        let count = log2(1, sizes.len() as u32);
        self.cut(sizes, count)
    }
}

impl Cuts {
    pub fn count(&self) -> usize {
        self.sizes.len()
    }
}

impl Tiles {
    pub fn count(&self) -> usize {
        self.columns.count() * self.rows.count()
    }

    /// Bits of a tile's number.
    pub(in super::super) fn bits(&self) -> u32 {
        self.columns.bits + self.rows.bits
    }

    pub(super) fn read(
        bits: &mut Bits<'_>,
        (width, height): (u32, u32),
        large_blocks: bool,
    ) -> Result<Self> {
        let (across, down) = (
            Side::new(width, large_blocks),
            Side::new(height, large_blocks),
        );
        let block = across.shift + 2;
        let widest = MAX_WIDTH >> block;
        let area = across.blocks() * down.blocks();
        let least_columns = log2(widest, across.blocks());
        let least = least_columns.max(log2(MAX_AREA >> (2 * block), area));
        let uniform = bits.flag()?;
        let (columns, rows) = if uniform {
            let columns = across.even(bits, least_columns)?;
            let rows = down.even(bits, least.saturating_sub(columns.bits))?;
            (columns, rows)
        } else {
            let columns = across.told(bits, widest)?;
            let area = if least > 0 { area >> (least + 1) } else { area };
            let widest = columns
                .sizes
                .iter()
                .max()
                .map_or(1, |&size| u32::from(size) + 1);
            let rows = down.told(bits, (area / widest).max(1))?;
            (columns, rows)
        };
        let mut tiles = Self {
            uniform,
            columns,
            rows,
            ..Self::default()
        };
        if tiles.bits() > 0 {
            tiles.context = bits.bits(tiles.bits())? as u16;
            tiles.size_bytes = bits.byte(2)? + 1;
        }
        if usize::from(tiles.context) >= tiles.count() {
            return Err(damaged("tiles"));
        }
        Ok(tiles)
    }
}

/// How often `size` is doubled to reach `target`.
fn log2(size: u32, target: u32) -> u32 {
    let mut count = 0;
    while size << count < target {
        count += 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_tiles_cover_the_frame() {
        // two columns of 1920x1080, one row
        let tiles = Tiles::read(&mut Bits::new(&[0b1100_0000, 0]), (1920, 1080), false).unwrap();
        assert_eq!(tiles.columns.starts, [0, 240, 480]);
        assert_eq!(tiles.columns.sizes, [14, 14]);
        assert_eq!(tiles.rows.starts, [0, 270]);
        assert_eq!((tiles.count(), tiles.bits()), (2, 1));
    }

    #[test]
    fn told_tiles_cover_the_frame() {
        // 128 pixels: one block, then the other
        let tiles = Tiles::read(&mut Bits::new(&[0b0000_0000, 0]), (128, 64), false).unwrap();
        assert_eq!(tiles.columns.starts, [0, 16, 32]);
        assert_eq!(tiles.rows.starts, [0, 16]);
    }
}
