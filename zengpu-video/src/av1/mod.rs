//! AV1 frames and the references between them. Profile 0 with colours only.

mod bits;
mod header;
mod obu;
mod sequence;

use std::ops::Range;
use std::sync::Arc;

use zengpu_hal::{GpuError, Result, VideoInfo, VideoTransfer};

use bits::Bits;
use header::{Context, Request};
use obu::{Kind, Unit, Units};

pub use header::{
    BlockDeltas, Cdef, CdefStrength, ChromaGrain, Cuts, FilmGrain, FrameHeader, FrameKind,
    FrameSize, GlobalMotion, GrainPoint, Interpolation, LoopFilter, MotionKind, NO_PRIMARY,
    Quantizer, Restoration, RestorationKind, Segmentation, Tiles, TransformMode,
};
pub use sequence::{Choice, Color, FrameIds, Sequence};

/// Slots a decoder needs: the references a stream keeps, and the picture being decoded.
pub const SLOTS: usize = 9;

/// A decoded picture.
#[derive(Clone, Debug)]
pub struct Picture {
    pub slot: usize,
    pub header: Arc<FrameHeader>,
}

impl Picture {
    pub fn size(&self) -> (u32, u32) {
        (self.header.size.width, self.header.size.height)
    }

    pub fn info(&self) -> VideoInfo {
        let color = self.header.color;
        VideoInfo::new(self.size(), color.video_matrix(), color.full_range)
            .with_depth(color.depth)
            .with_transfer(VideoTransfer::from_code(color.transfer))
    }
}

/// A frame to decode.
#[derive(Clone, Debug)]
pub struct Frame {
    pub sequence: Arc<Sequence>,
    /// What it becomes, in a slot no reference is in.
    pub picture: Picture,
    /// The pictures it is predicted from, by name. Empty for an intra frame.
    pub references: Vec<Picture>,
    /// Where it is in the packet, from its header on.
    pub data: Range<usize>,
    /// Where each tile is in `data`.
    pub tiles: Vec<Range<usize>>,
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
    sequence: Option<Arc<Sequence>>,
    references: [Option<Picture>; 8],
}

/// A frame whose tiles are being read.
struct Open {
    header: FrameHeader,
    data: Range<usize>,
    tiles: Vec<Range<usize>>,
}

impl Stream {
    /// The steps of `packet`, which has all of a shown frame.
    ///
    /// After an error the stream waits for a key frame.
    pub fn read(&mut self, packet: &[u8]) -> Result<Vec<Step>> {
        let steps = self.steps(packet);
        if steps.is_err() {
            self.reset();
        }
        steps
    }

    /// The last sequence header.
    pub fn sequence(&self) -> Option<&Sequence> {
        self.sequence.as_deref()
    }

    /// Forgets the references. The sequence header stays, as key frames may come without.
    pub fn reset(&mut self) {
        self.references = Default::default();
    }

    fn steps(&mut self, packet: &[u8]) -> Result<Vec<Step>> {
        let mut steps = Vec::new();
        let mut open = None;
        let mut units = Units::new(packet);
        while let Some(unit) = units.next()? {
            if unit.kind == Kind::Sequence {
                self.set_sequence(Sequence::read(&packet[unit.content])?);
            } else if self.plays(&unit) {
                self.unit(packet, &unit, &mut open, &mut steps)?;
            }
        }
        if open.is_some() {
            return Err(damaged("frame: tiles missing"));
        }
        Ok(steps)
    }

    fn set_sequence(&mut self, sequence: Sequence) {
        if self.sequence.as_deref() != Some(&sequence) {
            self.sequence = Some(Arc::new(sequence));
        }
    }

    /// Whether `unit` is of a layer that is played.
    fn plays(&self, unit: &Unit) -> bool {
        let point = self.sequence.as_ref().map_or(0, |s| s.layers());
        unit.layer.is_none_or(|layer| layer.is_in(point))
    }

    fn unit(
        &mut self,
        packet: &[u8],
        unit: &Unit,
        open: &mut Option<Open>,
        steps: &mut Vec<Step>,
    ) -> Result<()> {
        match unit.kind {
            Kind::FrameHeader | Kind::Frame if open.is_none() => {
                self.header(packet, unit, open, steps)?;
            }
            Kind::TileGroup => {
                let frame = open.as_mut();
                let frame = frame.ok_or_else(|| damaged("stream: tiles without a frame"))?;
                frame.read_tiles(packet, unit.content.clone())?;
            }
            Kind::Frame => return Err(damaged("frame: tiles missing")),
            // or the header of the open frame again
            _ => {}
        }
        if let Some(frame) = open.take_if(|frame| frame.is_whole()) {
            self.place(frame, steps)?;
        }
        Ok(())
    }

    fn header(
        &mut self,
        packet: &[u8],
        unit: &Unit,
        open: &mut Option<Open>,
        steps: &mut Vec<Step>,
    ) -> Result<()> {
        let context = Context {
            sequence: self.sequence.as_ref().ok_or_else(no_sequence)?,
            references: &self.references,
            layer: unit.layer.unwrap_or_default(),
        };
        let bits = &mut Bits::new(&packet[unit.content.clone()]);
        match header::read(bits, &context)? {
            Request::Show(at) => {
                let picture = self.references[at].clone();
                let picture = picture.ok_or_else(|| damaged("stream: nothing to show again"))?;
                if picture.header.kind == FrameKind::Key {
                    self.references.fill(Some(picture.clone()));
                }
                show(steps, picture);
            }
            Request::Decode(header) => {
                let mut frame = Open {
                    header: *header,
                    data: unit.start..unit.content.end,
                    tiles: Vec::new(),
                };
                if unit.kind == Kind::Frame {
                    let tiles = unit.content.start + bits.bytes();
                    frame.read_tiles(packet, tiles..unit.content.end)?;
                }
                *open = Some(frame);
            }
        }
        Ok(())
    }

    /// Gives a frame its slots, and takes it in as a reference.
    fn place(&mut self, frame: Open, steps: &mut Vec<Step>) -> Result<()> {
        let sequence = self.sequence.clone().ok_or_else(no_sequence)?;
        let header = Arc::new(frame.header);
        let held = |slot| self.references.iter().flatten().any(|r| r.slot == slot);
        // one more slot than references, so one is free
        let slot = (0..SLOTS).find(|&slot| !held(slot)).unwrap_or_default();
        let references = if header.is_intra() {
            Vec::new()
        } else {
            let named = header.references.iter();
            named
                .filter_map(|&at| self.references[at].clone())
                .collect()
        };
        let picture = Picture { slot, header };
        for (at, reference) in self.references.iter_mut().enumerate() {
            if picture.header.refresh >> at & 1 == 1 {
                *reference = Some(picture.clone());
            }
        }
        steps.push(Step::Decode(Box::new(Frame {
            sequence,
            picture: picture.clone(),
            references,
            data: frame.data,
            tiles: frame.tiles,
        })));
        if picture.header.show {
            show(steps, picture);
        }
        Ok(())
    }
}

/// Of several pictures in a packet, players show the last: the finest layer.
fn show(steps: &mut Vec<Step>, picture: Picture) {
    steps.retain(|step| !matches!(step, Step::Show(_)));
    steps.push(Step::Show(picture));
}

impl Open {
    fn is_whole(&self) -> bool {
        self.tiles.len() == self.header.tiles.count()
    }

    /// Takes in the tile group at `group` (5.11.1 of the specification).
    fn read_tiles(&mut self, packet: &[u8], group: Range<usize>) -> Result<()> {
        let tiles = &self.header.tiles;
        let data = &packet[group.clone()];
        let bits = &mut Bits::new(data);
        let (mut first, mut last) = (0, tiles.count() - 1);
        if last > 0 && bits.flag()? {
            first = bits.bits(tiles.bits())? as usize;
            last = bits.bits(tiles.bits())? as usize;
        }
        if first != self.tiles.len() || last < first || last >= tiles.count() {
            return Err(damaged("tiles"));
        }
        let size_bytes = usize::from(tiles.size_bytes);
        let base = group.start - self.data.start;
        let mut at = bits.bytes();
        for tile in first..=last {
            let mut end = data.len();
            if tile != last {
                let size = data.get(at..at + size_bytes);
                let size = size.ok_or_else(|| damaged("tiles: cut short"))?;
                at += size_bytes;
                end = at + 1 + little_endian(size);
            }
            if at >= end || end > data.len() {
                return Err(damaged("tiles: cut short"));
            }
            self.tiles.push(base + at..base + end);
            at = end;
        }
        self.data.end = group.end;
        Ok(())
    }
}

fn little_endian(bytes: &[u8]) -> usize {
    let bytes = bytes.iter().rev();
    bytes.fold(0, |value, &byte| value << 8 | usize::from(byte))
}

fn no_sequence() -> GpuError {
    GpuError::Video("no AV1 sequence header".into())
}

fn damaged(what: &str) -> GpuError {
    GpuError::Video(format!("damaged AV1 {what}"))
}

fn unsupported(what: &str) -> GpuError {
    GpuError::Unsupported(format!("AV1 {what}"))
}
