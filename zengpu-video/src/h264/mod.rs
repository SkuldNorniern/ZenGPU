//! H.264 headers and reference marking. Progressive 8-bit 4:2:0 only.

mod bits;
mod dpb;
mod params;
mod slice;

use zengpu_hal::{GpuError, Result};

pub use dpb::{Dpb, Reference};
pub use params::{ParameterSets, PicOrder, Pps, ScalingLists, Sps};
pub use slice::{Mark, Marking, SliceHeader};

/// NAL unit types a decoder acts on.
pub mod nal {
    pub const SLICE: u8 = 1;
    /// Slice data in partitions, of the Extended profile.
    pub const PARTITIONS: [u8; 3] = [2, 3, 4];
    pub const IDR_SLICE: u8 = 5;
    pub const SPS: u8 = 7;
    pub const PPS: u8 = 8;
}

/// The type of a NAL unit, 0 for an empty one.
pub fn unit_type(unit: &[u8]) -> u8 {
    unit.first().map_or(0, |byte| byte & 31)
}

/// The slices of the picture in `units`, at least one.
pub fn slices<'a>(units: &[&'a [u8]]) -> Result<Vec<&'a [u8]>> {
    if units
        .iter()
        .any(|unit| nal::PARTITIONS.contains(&unit_type(unit)))
    {
        return Err(unsupported("data partitions"));
    }
    let is_slice = |unit: &&[u8]| matches!(unit_type(unit), nal::SLICE | nal::IDR_SLICE);
    let slices: Vec<_> = units.iter().copied().filter(is_slice).collect();
    if slices.is_empty() {
        return Err(GpuError::Video("no picture in the units".into()));
    }
    Ok(slices)
}

fn damaged(what: &str) -> GpuError {
    GpuError::Video(format!("damaged H.264 {what}"))
}

fn unsupported(what: &str) -> GpuError {
    GpuError::Unsupported(format!("H.264 {what}"))
}
