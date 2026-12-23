//! The units a packet is made of (5.3 of the specification).

use std::ops::Range;

use zengpu_hal::Result;

use super::bits::Bits;
use super::damaged;

/// What a unit holds, of what is read here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Sequence,
    FrameHeader,
    TileGroup,
    /// A frame header, then a tile group.
    Frame,
    Other,
}

/// The layer a unit belongs to.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Layer {
    pub(super) temporal: u8,
    pub(super) spatial: u8,
}

impl Layer {
    /// Whether an operating point with layers `point` has it. Zero has all.
    pub(super) fn is_in(self, point: u16) -> bool {
        point == 0 || (point >> self.temporal & 1 == 1 && point >> (self.spatial + 8) & 1 == 1)
    }
}

#[derive(Clone, Debug)]
pub(super) struct Unit {
    pub(super) kind: Kind,
    /// `None` when it does not tell.
    pub(super) layer: Option<Layer>,
    /// Where the unit starts in the packet.
    pub(super) start: usize,
    /// Its content.
    pub(super) content: Range<usize>,
}

/// The units of a packet.
pub(super) struct Units<'a> {
    packet: &'a [u8],
    at: usize,
}

impl<'a> Units<'a> {
    pub(super) fn new(packet: &'a [u8]) -> Self {
        Self { packet, at: 0 }
    }

    /// The next unit, `None` at the end.
    pub(super) fn next(&mut self) -> Result<Option<Unit>> {
        let (start, len) = (self.at, self.packet.len());
        if start >= len {
            return Ok(None);
        }
        let bits = &mut Bits::new(&self.packet[start..]);
        let forbidden = bits.flag()?;
        let kind = match bits.byte(4)? {
            1 => Kind::Sequence,
            // the header, and the same one again
            3 | 7 => Kind::FrameHeader,
            4 => Kind::TileGroup,
            6 => Kind::Frame,
            _ => Kind::Other,
        };
        let (extended, sized) = (bits.flag()?, bits.flag()?);
        if forbidden {
            return Err(damaged("unit"));
        }
        bits.skip(1);
        let layer = if extended {
            let layer = Layer {
                temporal: bits.byte(3)?,
                spatial: bits.byte(2)?,
            };
            bits.skip(3);
            Some(layer)
        } else {
            None
        };
        let size = if sized { Some(length(bits)?) } else { None };
        let content = start + bits.bytes();
        let end = size.map_or(Some(len), |size| content.checked_add(size));
        let end = end.filter(|&end| end <= len);
        self.at = end.ok_or_else(|| damaged("unit: cut short"))?;
        Ok(Some(Unit {
            kind,
            layer,
            start,
            content: content..self.at,
        }))
    }
}

/// A length, 7 bits in each byte, the lowest first.
fn length(bits: &mut Bits<'_>) -> Result<usize> {
    let mut value = 0;
    for at in 0..8 {
        let more = bits.flag()?;
        value |= u64::from(bits.bits(7)?) << (7 * at);
        if !more {
            let size = u32::try_from(value).ok();
            return size
                .map(|size| size as usize)
                .ok_or_else(|| damaged("unit size"));
        }
    }
    Err(damaged("unit size"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_packet_is_cut_into_its_units() {
        // a delimiter, a sequence of 2 bytes, a frame without a size
        let packet = [0x12, 0, 0x0A, 2, 7, 7, 0x30, 1, 2, 3];
        let mut units = Units::new(&packet);
        let mut found = Vec::new();
        while let Some(unit) = units.next().unwrap() {
            found.push((unit.kind, unit.content));
        }
        assert_eq!(
            found,
            [
                (Kind::Other, 2..2),
                (Kind::Sequence, 4..6),
                (Kind::Frame, 7..10)
            ]
        );
        assert!(Units::new(&[0x0A, 3, 7, 7]).next().is_err());
    }
}
