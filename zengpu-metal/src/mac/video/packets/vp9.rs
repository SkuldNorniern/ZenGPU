//! VP9 packets.

use zengpu_video::vp9::{Picture, Step, Stream as Packets};

use super::*;

pub(super) const BUILT: bool = true;

#[derive(Clone, Default)]
pub(in super::super) struct Stream(Packets);

impl Stream {
    pub(super) fn new() -> Result<Self> {
        Ok(Self::default())
    }

    pub(super) fn read(&mut self, packet: &[u8]) -> Result<Option<Shown>> {
        let steps = self.0.read(packet)?;
        let key = steps
            .iter()
            .any(|step| matches!(step, Step::Decode(frame) if frame.header.key));
        Ok(steps.iter().find_map(|step| match step {
            Step::Show(picture) => Some(Shown {
                info: picture.info(),
                size: picture.size,
                key,
                config: config(*picture),
            }),
            Step::Decode(_) => None,
        }))
    }

    pub(super) fn sample<'a>(&self, packet: &'a [u8]) -> &'a [u8] {
        packet
    }

    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }
}

fn config(picture: Picture) -> Config {
    let info = picture.info();
    let profile = if info.depth > 8 { 2 } else { 0 };
    // version 1, the profile, a level that is not told, 4:2:0, and the colours as unspecified,
    // since the pictures come out as they are
    let depth_and_range = info.depth << 4 | 1 << 1 | u8::from(info.full_range);
    Config {
        codec: "VP9",
        code: ffi::VP9,
        name: "vpcC",
        content: vec![1, 0, 0, 0, profile, 0, depth_and_range, 2, 2, 2, 0, 0],
        size: picture.size,
        info,
    }
}
