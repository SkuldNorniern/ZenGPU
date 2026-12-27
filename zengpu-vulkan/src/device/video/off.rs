//! A codec this build leaves out: its feature is off, so it never decodes.

use super::*;

pub(super) const BUILT: bool = false;

pub(in crate::device) enum Decoder {}

impl Decoder {
    pub(super) fn new(_: &VulkanDevice, _: &VideoLane, _: &[&[u8]]) -> Result<Self> {
        Err(GpuError::Unsupported("codec left out of this build".into()))
    }

    pub(super) fn info<T>(&self) -> T {
        match *self {}
    }

    pub(super) fn engine(&self) -> &Engine {
        match *self {}
    }

    pub(super) fn into_engine(self) -> Engine {
        match self {}
    }

    pub(super) fn reset(&mut self) {
        match *self {}
    }

    pub(super) fn decode(
        &mut self,
        _: &VulkanDevice,
        _: &VideoLane,
        _: &[&[u8]],
        _: VideoPlanes,
    ) -> Result<Submission> {
        match *self {}
    }
}
