//! H.264 headers and reference marking, which Vulkan Video leaves to the application. Progressive
//! 8-bit 4:2:0 only.

mod bits;
mod dpb;
mod params;
mod slice;

use zengpu_hal::GpuError;

pub(crate) use dpb::{Dpb, Reference};
pub(crate) use params::{ParameterSets, PicOrder, Pps, ScalingLists, Sps};
pub(crate) use slice::SliceHeader;

/// NAL unit types a decoder acts on.
pub(crate) mod nal {
    pub(crate) const SLICE: u8 = 1;
    /// Slice data in partitions, of the Extended profile.
    pub(crate) const PARTITIONS: [u8; 3] = [2, 3, 4];
    pub(crate) const IDR_SLICE: u8 = 5;
    pub(crate) const SPS: u8 = 7;
    pub(crate) const PPS: u8 = 8;
}

/// The type of a NAL unit, 0 for an empty one.
pub(crate) fn unit_type(unit: &[u8]) -> u8 {
    unit.first().map_or(0, |byte| byte & 31)
}

fn damaged(what: &str) -> GpuError {
    GpuError::Video(format!("damaged H.264 {what}"))
}

fn unsupported(what: &str) -> GpuError {
    GpuError::Unsupported(format!("H.264 {what}"))
}
