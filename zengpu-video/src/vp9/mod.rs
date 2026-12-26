//! VP9 frames and the references between them. Profile 0, and 2 with 10 bits: 4:2:0.

mod bits;
mod header;

use std::iter::once;
use std::ops::Range;

use zengpu_hal::{GpuError, Result, VideoInfo};

use header::{Carried, Request};

pub use header::{Color, FrameHeader, Interpolation, LoopFilter, Segmentation};

/// Slots a decoder needs: the references a stream keeps, and the picture being decoded.
pub const SLOTS: usize = 9;

/// A frame to decode.
#[derive(Clone, Debug)]
pub struct Frame {
    pub header: FrameHeader,
    /// Where it is in the packet.
    pub data: Range<usize>,
    /// The slot it goes to, which no reference is in.
    pub slot: usize,
    /// The pictures it is predicted from, in the order of the header. Empty for an intra frame.
    pub references: Vec<Picture>,
}

/// A decoded picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picture {
    pub slot: usize,
    pub size: (u32, u32),
    pub color: Color,
}

impl Picture {
    pub fn info(&self) -> VideoInfo {
        VideoInfo::new(self.size, self.color.matrix(), self.color.full_range)
            .with_depth(self.color.depth)
    }
}

/// What a packet asks for, in this order.
#[derive(Clone, Debug)]
pub enum Step {
    Decode(Box<Frame>),
    /// To show a picture. Once in a packet at most.
    Show(Picture),
}

/// Reads a stream packet by packet.
#[derive(Clone, Debug, Default)]
pub struct Stream {
    references: [Option<Picture>; 8],
    carried: Carried,
}

impl Stream {
    /// The steps of `packet`: a frame, or several with an index at the end.
    ///
    /// After an error the stream waits for a key frame.
    pub fn read(&mut self, packet: &[u8]) -> Result<Vec<Step>> {
        let steps = self.steps(packet);
        if steps.is_err() {
            *self = Self::default();
        }
        steps
    }

    fn steps(&mut self, packet: &[u8]) -> Result<Vec<Step>> {
        let mut steps = Vec::new();
        for data in frames(packet)? {
            let sizes = self.references.map(|r| r.map(|picture| picture.size));
            let shown = match header::read(&packet[data.clone()], &mut self.carried, &sizes)? {
                Request::Show(at) => {
                    let picture = self.references[at];
                    Some(picture.ok_or_else(|| damaged("stream: nothing to show again"))?)
                }
                Request::Decode(header) => {
                    let (frame, picture) = self.place(*header, data);
                    steps.push(Step::Decode(Box::new(frame)));
                    header.show.then_some(picture)
                }
            };
            if let Some(picture) = shown {
                // of several, players show the last
                steps.retain(|step| !matches!(step, Step::Show(_)));
                steps.push(Step::Show(picture));
            }
        }
        Ok(steps)
    }

    /// Gives a frame its slots, and takes it in as a reference.
    fn place(&mut self, header: FrameHeader, data: Range<usize>) -> (Frame, Picture) {
        let held = |slot| self.references.iter().flatten().any(|r| r.slot == slot);
        // one more slot than references, so one is free
        let slot = (0..SLOTS).find(|&slot| !held(slot)).unwrap_or_default();
        let references = if header.is_intra() {
            Vec::new()
        } else {
            let named = header.references.iter();
            named.filter_map(|&at| self.references[at]).collect()
        };
        let picture = Picture {
            slot,
            size: header.size,
            color: header.color,
        };
        for (at, reference) in self.references.iter_mut().enumerate() {
            if header.refresh >> at & 1 == 1 {
                *reference = Some(picture);
            }
        }
        let frame = Frame {
            header,
            data,
            slot,
            references,
        };
        (frame, picture)
    }
}

/// Where the frames of `packet` are (Annex B).
fn frames(packet: &[u8]) -> Result<Vec<Range<usize>>> {
    let &last = packet.last().ok_or_else(|| damaged("packet: empty"))?;
    let (count, bytes) = (usize::from(last & 7) + 1, usize::from(last >> 3 & 3) + 1);
    let index = packet.len().checked_sub(2 + count * bytes);
    let index = index.filter(|&at| last >> 5 == 0b110 && packet[at] == last);
    let Some(index) = index else {
        return Ok(once(0..packet.len()).collect());
    };
    let mut frames = Vec::with_capacity(count);
    let mut at = 0;
    for size in packet[index + 1..packet.len() - 1].chunks_exact(bytes) {
        let size = size
            .iter()
            .rev()
            .fold(0, |size, &byte| size << 8 | usize::from(byte));
        let end = at + size;
        if end > index {
            return Err(damaged("packet index"));
        }
        if size > 0 {
            frames.push(at..end);
        }
        at = end;
    }
    Ok(frames)
}

fn damaged(what: &str) -> GpuError {
    GpuError::Video(format!("damaged VP9 {what}"))
}

fn unsupported(what: &str) -> GpuError {
    GpuError::Unsupported(format!("VP9 {what}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::slice;

    #[test]
    fn an_index_cuts_a_packet_into_its_frames() {
        // two frames of 3 and 2 bytes, sizes in one byte
        let packet = [1, 2, 3, 4, 5, 0xC1, 3, 2, 0xC1];
        assert_eq!(frames(&packet).unwrap(), [0..3, 3..5]);
        assert_eq!(frames(&packet[..5]).unwrap(), *slice::from_ref(&(0..5)));
        // sizes past the index
        assert!(frames(&[1, 2, 3, 0xC1, 3, 2, 0xC1]).is_err());
        assert!(frames(&[]).is_err());
    }

    /// A 64x64 frame of `bits` up to its contexts, then plain settings.
    fn frame(bits: &str) -> Vec<u8> {
        // no loop filter, no quantizer changes, no segments, one tile, 1 byte of compressed header
        let bits = format!(
            "{bits}{}{}{:016b}",
            "0".repeat(6 + 3 + 1),
            "0".repeat(8 + 3 + 1 + 1),
            1
        );
        let bytes = bits.as_bytes().chunks(8).map(|byte| {
            let bits = byte.iter().enumerate();
            bits.fold(0, |byte, (at, &bit)| byte | (bit - b'0') << (7 - at))
        });
        bytes.chain([0; 8]).collect()
    }

    /// An error resilient frame predicted from the first reference, kept as `refresh`.
    fn inter(show: u8, refresh: u8) -> Vec<u8> {
        let intra_only = if show == 0 { "0" } else { "" };
        // its size is that of the first reference
        frame(&format!(
            "100001{show}1{intra_only}{refresh:08b}{}1000{:02b}",
            "0".repeat(12),
            0
        ))
    }

    #[test]
    fn profile_2_tells_its_depth() {
        let size = format!("{0:016b}{0:016b}", 63);
        let key = |deepest| {
            let start = format!("10010011{:024b}{deepest}0000", 0x49_83_42);
            Stream::default().read(&frame(&format!("{start}{size}000")))
        };
        let steps = key(0).unwrap();
        let [Step::Decode(_), Step::Show(shown)] = &steps[..] else {
            panic!("{steps:?}");
        };
        assert_eq!(shown.info().depth, 10);
        assert!(matches!(key(1), Err(GpuError::Unsupported(_))));
    }

    #[test]
    fn a_frame_goes_where_no_reference_is() {
        let size = format!("{0:016b}{0:016b}", 63);
        let key = frame(&format!("10000011{:024b}0000{size}000", 0x49_83_42));
        let mut stream = Stream::default();
        assert!(stream.read(&inter(1, 1)).is_err());
        let steps = stream.read(&key).unwrap();
        let [Step::Decode(first), Step::Show(shown)] = &steps[..] else {
            panic!("{steps:?}");
        };
        assert_eq!((first.slot, shown.size), (shown.slot, (64, 64)));
        for at in 1..40_u32 {
            let refresh = 1 << (at % 8);
            let steps = stream.read(&inter(0, refresh)).unwrap();
            let [Step::Decode(frame)] = &steps[..] else {
                panic!("{steps:?}");
            };
            let held = stream.references.iter().flatten();
            assert_eq!(held.filter(|r| r.slot == frame.slot).count(), 1);
            assert!(frame.references.iter().all(|r| r.slot != frame.slot));
        }
        // the third reference, shown again
        let steps = stream.read(&[0b1000_1010]).unwrap();
        assert!(
            matches!(steps[..], [Step::Show(picture)] if Some(picture) == stream.references[2])
        );
    }
}
