//! Plain data as bytes, for buffer writes and reads.

#![allow(unsafe_code)]

use core::mem::size_of_val;
use core::slice::{from_raw_parts, from_raw_parts_mut};

use crate::half::{Bf16, F16};

/// A type that is only its bytes: no padding, and every bit pattern is a valid value.
///
/// Implement it for your own `#[repr(C)]` structs to upload them with [`as_bytes`].
///
/// # Safety
///
/// The type has a fixed layout (`#[repr(C)]` or `#[repr(transparent)]`), every field is `Pod`,
/// and there is no padding between or after the fields. So no `bool`, `char`, enum, reference
/// or pointer.
pub unsafe trait Pod: Copy + 'static {}

macro_rules! pod {
    ($($ty:ty)*) => {
        $(
            // SAFETY: numbers have no padding and take any bit pattern.
            unsafe impl Pod for $ty {}
        )*
    };
}

pod! { u8 i8 u16 i16 u32 i32 u64 i64 f32 f64 }

// SAFETY: a `u16`, and any bits are a float.
unsafe impl Pod for F16 {}
// SAFETY: as `F16`.
unsafe impl Pod for Bf16 {}

// SAFETY: an array is its elements with nothing in between.
unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

/// The bytes of `data`, in the order the GPU reads them.
///
/// ```
/// # use zengpu_hal::{BufferHandle, GpuDevice, Result, as_bytes, as_bytes_mut};
/// # fn example(device: &dyn GpuDevice, buffer: BufferHandle) -> Result<()> {
/// device.write_buffer(buffer, 0, as_bytes(&[1.0f32, 2.0, 3.0]))?;
/// let mut back = [0.0f32; 3];
/// device.read_buffer_into(buffer, 0, as_bytes_mut(&mut back))?;
/// # Ok(())
/// # }
/// ```
pub fn as_bytes<T: Pod>(data: &[T]) -> &[u8] {
    // SAFETY: `T` has no padding, so every byte is initialized, and `u8` has no alignment.
    unsafe { from_raw_parts(data.as_ptr().cast(), size_of_val(data)) }
}

/// [`as_bytes`], to read into.
pub fn as_bytes_mut<T: Pod>(data: &mut [T]) -> &mut [u8] {
    // SAFETY: as in `as_bytes`, and any bytes written leave valid `T` values.
    unsafe { from_raw_parts_mut(data.as_mut_ptr().cast(), size_of_val(data)) }
}

#[cfg(test)]
mod tests {
    use super::{as_bytes, as_bytes_mut};

    #[test]
    fn values_survive_the_trip_through_bytes() {
        let sent = [[1.5f32, -2.0], [f32::MIN_POSITIVE, 0.0]];
        let mut back = [[0.0f32; 2]; 2];
        as_bytes_mut(&mut back).copy_from_slice(as_bytes(&sent));
        assert_eq!(back, sent);
        assert!(as_bytes::<f64>(&[]).is_empty());
    }
}
