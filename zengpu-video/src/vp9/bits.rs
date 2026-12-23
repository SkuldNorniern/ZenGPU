//! Bits of a frame header, the highest of each byte first.

use zengpu_hal::Result;

use super::damaged;

pub(super) struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    pub(super) fn bit(&mut self) -> Result<bool> {
        let byte = self.data.get(self.at / 8);
        let bit = byte.ok_or_else(|| damaged("header"))? >> (7 - self.at % 8) & 1;
        self.at += 1;
        Ok(bit == 1)
    }

    /// `count` bits, 16 at most.
    pub(super) fn bits(&mut self, count: u32) -> Result<u16> {
        let mut value = 0;
        for _ in 0..count {
            value = value << 1 | u16::from(self.bit()?);
        }
        Ok(value)
    }

    /// `count` bits, 8 at most.
    pub(super) fn byte(&mut self, count: u32) -> Result<u8> {
        Ok(self.bits(count)? as u8)
    }

    /// `count` bits, then the sign.
    pub(super) fn signed(&mut self, count: u32) -> Result<i16> {
        let value = self.bits(count)? as i16;
        Ok(if self.bit()? { -value } else { value })
    }

    /// A value that is only there after a set bit.
    pub(super) fn optional<T>(&mut self, read: fn(&mut Self) -> Result<T>) -> Result<Option<T>> {
        if self.bit()? {
            read(self).map(Some)
        } else {
            Ok(None)
        }
    }

    /// The bytes read so far, the last one maybe in part.
    pub(super) fn bytes(&self) -> usize {
        self.at.div_ceil(8)
    }
}
