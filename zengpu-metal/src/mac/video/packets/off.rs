//! A codec this build leaves out: its feature is off, so it never decodes.

use super::*;

pub(super) const BUILT: bool = false;

#[derive(Clone)]
pub(in super::super) enum Stream {}

impl Stream {
    pub(super) fn new() -> Result<Self> {
        Err(GpuError::Unsupported("codec left out of this build".into()))
    }

    pub(super) fn read(&mut self, _: &[u8]) -> Result<Option<Shown>> {
        match *self {}
    }

    pub(super) fn sample<'a>(&self, _: &'a [u8]) -> &'a [u8] {
        match *self {}
    }

    pub(super) fn reset(&mut self) {
        match *self {}
    }
}
