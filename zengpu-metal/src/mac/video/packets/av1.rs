//! AV1 packets.

use zengpu_video::av1::{FrameKind, Sequence, Step, Stream as Packets};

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
        let key = steps.iter().any(|step| {
            matches!(step, Step::Decode(frame) if frame.picture.header.kind == FrameKind::Key)
        });
        let shown = steps.iter().find_map(|step| match step {
            Step::Show(picture) => Some(picture),
            Step::Decode(_) => None,
        });
        Ok(shown
            .zip(self.0.sequence())
            .map(|(picture, sequence)| Shown {
                info: picture.info(),
                size: picture.size(),
                key,
                config: config(sequence, picture.info()),
            }))
    }

    /// Without the temporal delimiter, as an MP4 file has it.
    pub(super) fn sample<'a>(&self, packet: &'a [u8]) -> &'a [u8] {
        const TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0];
        packet.strip_prefix(&TEMPORAL_DELIMITER).unwrap_or(packet)
    }

    pub(super) fn reset(&mut self) {
        self.0.reset();
    }
}

fn config(sequence: &Sequence, info: VideoInfo) -> Config {
    Config {
        codec: "AV1",
        code: ffi::AV1,
        name: "av1C",
        content: sequence.config(),
        size: sequence.max_size,
        info,
    }
}
