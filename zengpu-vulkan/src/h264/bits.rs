//! Bits of a NAL unit, with its emulation prevention bytes skipped.

use zengpu_hal::Result;

use super::damaged;

/// Reads the payload of a NAL unit, after its first byte.
pub(super) struct Bits {
    payload: Vec<u8>,
    at: usize,
    what: &'static str,
}

impl Bits {
    /// `what` names the unit in errors.
    pub(super) fn new(unit: &[u8], what: &'static str) -> Self {
        Self::first(unit, usize::MAX, what)
    }

    /// As [`new`](Self::new), of the first `most` bytes: enough for a header.
    pub(super) fn first(unit: &[u8], most: usize, what: &'static str) -> Self {
        let mut payload = Vec::with_capacity(unit.len().min(most));
        let mut zeros = 0;
        for &byte in unit.iter().skip(1).take(most) {
            if zeros >= 2 && byte == 3 {
                zeros = 0;
                continue;
            }
            zeros = if byte == 0 { zeros + 1 } else { 0 };
            payload.push(byte);
        }
        Self {
            payload,
            at: 0,
            what,
        }
    }

    pub(super) fn bit(&mut self) -> Result<bool> {
        let byte = self.payload.get(self.at / 8);
        let bit = byte.ok_or_else(|| damaged(self.what))? >> (7 - self.at % 8) & 1;
        self.at += 1;
        Ok(bit == 1)
    }

    /// `count` bits, 32 at most.
    pub(super) fn bits(&mut self, count: u32) -> Result<u32> {
        let mut value = 0;
        for _ in 0..count {
            value = value << 1 | u32::from(self.bit()?);
        }
        Ok(value)
    }

    /// An unsigned Exp-Golomb code.
    pub(super) fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while !self.bit()? {
            zeros += 1;
            if zeros > 31 {
                return Err(damaged(self.what));
            }
        }
        Ok((1 << zeros) - 1 + self.bits(zeros)?)
    }

    /// An unsigned Exp-Golomb code of `most` at most.
    pub(super) fn ue_max(&mut self, most: u32) -> Result<u32> {
        let value = self.ue()?;
        if value > most {
            return Err(damaged(self.what));
        }
        Ok(value)
    }

    /// As [`ue_max`](Self::ue_max), for a field of a byte.
    pub(super) fn ue8(&mut self, most: u8) -> Result<u8> {
        Ok(self.ue_max(u32::from(most))? as u8)
    }

    /// A signed Exp-Golomb code.
    pub(super) fn se(&mut self) -> Result<i32> {
        let code = i64::from(self.ue()?);
        let half = (code + 1) / 2;
        Ok(if code % 2 == 1 { half } else { -half } as i32)
    }

    /// A signed Exp-Golomb code for a field of a byte.
    pub(super) fn se8(&mut self) -> Result<i8> {
        i8::try_from(self.se()?).map_err(|_| damaged(self.what))
    }

    /// Whether anything is left before the stop bit.
    pub(super) fn has_more(&self) -> bool {
        let Some(last) = self.payload.iter().rposition(|&byte| byte != 0) else {
            return false;
        };
        let stop = last * 8 + 7 - self.payload[last].trailing_zeros() as usize;
        self.at < stop
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_read_back_and_the_stop_bit_ends_them() {
        // 1 | 010 | 011 | 00100 | 1 (stop)
        let mut bits = Bits::new(&[0, 0b1010_0110, 0b0100_1000], "test");
        assert_eq!(bits.ue().unwrap(), 0);
        assert_eq!(bits.se().unwrap(), 1);
        assert_eq!(bits.se().unwrap(), -1);
        assert!(bits.has_more());
        assert_eq!(bits.ue().unwrap(), 3);
        assert!(!bits.has_more());
    }

    #[test]
    fn emulation_bytes_are_skipped_and_the_end_is_an_error() {
        let mut bits = Bits::new(&[0, 0, 0, 3, 1, 3], "test");
        assert_eq!(bits.bits(32).unwrap(), 0x0000_0103);
        assert!(bits.bit().is_err());
    }
}
