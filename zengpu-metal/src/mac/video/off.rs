//! A codec this build leaves out: its feature is off, so it never decodes.

use super::*;

pub(super) const BUILT: bool = false;

pub(super) enum Decoder {}

impl Decoder {
    pub(super) fn new(_: &[&[u8]]) -> Result<Self> {
        Err(GpuError::Unsupported("codec left out of this build".into()))
    }

    pub(super) fn info(&self) -> Result<VideoInfo> {
        match *self {}
    }

    pub(super) fn reset(&mut self) {
        match *self {}
    }

    pub(super) fn decode(
        &mut self,
        _: &MetalDevice,
        _: &VideoUnit,
        _: &[&[u8]],
        _: VideoPlanes,
    ) -> Result<Submission> {
        match *self {}
    }
}
