//! 16-bit floats as buffers hold them.

use core::fmt::{Debug, Formatter, Result as FmtResult};

/// IEEE half precision, the elements of `buffer<f16>`. Converts to and from `f32`.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct F16(pub u16);

/// The upper half of an `f32`, the elements of `buffer<bf16>`. Converts to and from `f32`.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct Bf16(pub u16);

/// `bits >> shift`, rounded to nearest with ties to even.
const fn round_shift(bits: u32, shift: u32) -> u32 {
    (bits + (1 << (shift - 1)) - 1 + ((bits >> shift) & 1)) >> shift
}

impl From<f32> for F16 {
    /// Rounds to nearest, ties to even. Too large becomes infinity.
    fn from(value: f32) -> Self {
        let bits = value.to_bits();
        let magnitude = bits & 0x7fff_ffff;
        let exponent = magnitude >> 23;
        let half = if magnitude > 0x7f80_0000 {
            0x7e00 | ((magnitude >> 13) & 0x3ff)
        } else if exponent >= 143 {
            // 2^16 and up
            0x7c00
        } else if exponent >= 113 {
            // the bias goes from 127 to 15, and a carry past the largest value is infinity
            round_shift(magnitude - (112 << 23), 13)
        } else {
            // subnormal, in units of 2^-24, the step of floats at 0.5. Shifts here come out wrong
            // for some negative values with optimizations, rustc 1.99 to 1.101
            (f32::from_bits(magnitude) + 0.5).to_bits() - 0x3f00_0000
        };
        Self(((bits >> 16) & 0x8000 | half) as u16)
    }
}

impl From<F16> for f32 {
    fn from(value: F16) -> Self {
        let sign = u32::from(value.0 & 0x8000) << 16;
        let magnitude = u32::from(value.0 & 0x7fff);
        let bits = match magnitude >> 10 {
            0 => (magnitude as f32 * 2f32.powi(-24)).to_bits(),
            31 => (magnitude << 13) | 0x7f80_0000,
            _ => (magnitude << 13) + (112 << 23),
        };
        f32::from_bits(sign | bits)
    }
}

impl From<f32> for Bf16 {
    /// Rounds to nearest, ties to even. Too large becomes infinity.
    fn from(value: f32) -> Self {
        let bits = value.to_bits();
        Self(if value.is_nan() {
            (bits >> 16) as u16 | 0x40
        } else {
            let magnitude = round_shift(bits & 0x7fff_ffff, 16);
            ((bits >> 16) & 0x8000 | magnitude) as u16
        })
    }
}

impl From<Bf16> for f32 {
    fn from(value: Bf16) -> Self {
        f32::from_bits(u32::from(value.0) << 16)
    }
}

macro_rules! as_f32 {
    ($($ty:ident)*) => {
        $(
            /// As `f32` values: NaN is not itself, and the zeros are equal.
            impl PartialEq for $ty {
                fn eq(&self, other: &Self) -> bool {
                    f32::from(*self) == f32::from(*other)
                }
            }

            impl Debug for $ty {
                fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
                    Debug::fmt(&f32::from(*self), f)
                }
            }
        )*
    };
}

as_f32! { F16 Bf16 }

#[cfg(test)]
mod tests {
    use super::{Bf16, F16};

    #[test]
    fn half_floats_convert_exactly_and_round_to_even() {
        for half in 0..=0x7c00u16 {
            for sign in [0, 0x8000] {
                assert_eq!(F16::from(f32::from(F16(half | sign))).0, half | sign);
            }
            if half < 0x7bff {
                let middle = (f32::from(F16(half)) + f32::from(F16(half + 1))) / 2.0;
                assert_eq!(F16::from(middle).0, half + (half & 1), "{half:#x}");
            }
        }
        assert!(f32::from(F16::from(f32::NAN)).is_nan());
        // halfway to 2^16, and just below
        assert_eq!(F16::from(65519.0).0, 0x7bff);
        assert_eq!(F16::from(65520.0).0, 0x7c00);
        for half in 0..=0x7f80u16 {
            for sign in [0, 0x8000] {
                assert_eq!(Bf16::from(f32::from(Bf16(half | sign))).0, half | sign);
            }
            if half < 0x7f80 {
                let middle = f32::from_bits((u32::from(half) << 16) | 0x8000);
                assert_eq!(Bf16::from(middle).0, half + (half & 1), "{half:#x}");
            }
        }
        assert!(f32::from(Bf16::from(f32::NAN)).is_nan());
    }
}
