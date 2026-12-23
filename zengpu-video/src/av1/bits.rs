//! Bits of a header, the highest of each byte first (4.10 of the AV1 specification).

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

    pub(super) fn flag(&mut self) -> Result<bool> {
        let byte = self.data.get(self.at / 8);
        let bit = byte.ok_or_else(|| damaged("header: cut short"))? >> (7 - self.at % 8) & 1;
        self.at += 1;
        Ok(bit == 1)
    }

    /// `count` bits, 32 at most.
    pub(super) fn bits(&mut self, count: u32) -> Result<u32> {
        let mut value = 0;
        for _ in 0..count {
            value = value << 1 | u32::from(self.flag()?);
        }
        Ok(value)
    }

    /// `count` bits, 8 at most.
    pub(super) fn byte(&mut self, count: u32) -> Result<u8> {
        Ok(self.bits(count)? as u8)
    }

    pub(super) fn skip(&mut self, count: usize) {
        self.at += count;
    }

    /// `count` bits, the highest of them the sign.
    pub(super) fn signed(&mut self, count: u32) -> Result<i32> {
        let value = self.bits(count)? as i32;
        let sign = 1 << (count - 1);
        Ok(if value & sign == 0 {
            value
        } else {
            value - 2 * sign
        })
    }

    /// A value below `end`, in as few bits as it takes.
    pub(super) fn below(&mut self, end: u32) -> Result<u32> {
        let width = 32 - end.leading_zeros();
        let short = (1 << width) - end;
        let value = self.bits(width - 1)?;
        if value < short {
            return Ok(value);
        }
        Ok((value << 1) - short + u32::from(self.flag()?))
    }

    /// A value behind as many zeros as it has bits.
    pub(super) fn long(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
        }
        if zeros >= 32 {
            return Ok(u32::MAX);
        }
        Ok(self.bits(zeros)? + ((1 << zeros) - 1))
    }

    /// The bytes read so far, the last one maybe in part.
    pub(super) fn bytes(&self) -> usize {
        self.at.div_ceil(8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_below_an_end_take_the_fewest_bits() {
        // 0, 1, 2 of three: 0, 10, 11
        let mut bits = Bits::new(&[0b0101_1000]);
        let read: Vec<_> = (0..3).map(|_| bits.below(3).unwrap()).collect();
        assert_eq!((read, bits.at), (vec![0, 1, 2], 5));
        // nothing to tell apart
        assert_eq!((bits.below(1).unwrap(), bits.at), (0, 5));
    }

    #[test]
    fn the_highest_bit_is_the_sign() {
        assert_eq!(Bits::new(&[0b1111_1110]).signed(7).unwrap(), -1);
        assert_eq!(Bits::new(&[0b0111_1110]).signed(7).unwrap(), 63);
        assert_eq!(Bits::new(&[0b1000_0000]).signed(7).unwrap(), -64);
    }
}
