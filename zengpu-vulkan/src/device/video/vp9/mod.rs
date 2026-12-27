//! VP9 decoding (`VK_KHR_video_decode_vp9`).

use super::record::{Picture, Slot};
use super::*;
use headers::Parts;
use zengpu_video::vp9::{self, Frame, SLOTS, Step, Stream};

mod ffi;
mod headers;

pub(super) const BUILT: bool = true;

/// One stream's decoder.
pub(in crate::device) struct Decoder {
    stream: Stream,
    info: VideoInfo,
    engine: Engine,
}

fn extent((width, height): (u32, u32)) -> vk::Extent2D {
    vk::Extent2D { width, height }
}

fn shape(size: (u32, u32), depth: u8) -> Shape {
    Shape {
        profile: Profile::Vp9 { depth },
        extent: extent(size),
        slots: SLOTS as u32,
        references: 3,
        keeps_output: true,
        checked: false,
    }
}

/// The picture the packet of `steps` shows.
fn shown(steps: &[Step]) -> Option<vp9::Picture> {
    steps.iter().find_map(|step| match step {
        Step::Show(picture) => Some(*picture),
        Step::Decode(_) => None,
    })
}

impl Decoder {
    /// `packets` starts with the first one of the stream.
    pub(super) fn new(device: &VulkanDevice, lane: &VideoLane, packets: &[&[u8]]) -> Result<Self> {
        let first = packets.first().copied().unwrap_or_default();
        let steps = Stream::default().read(first)?;
        let picture = shown(&steps).ok_or_else(no_picture)?;
        let session = Session::new(device, lane, shape(picture.size, picture.color.depth))?;
        Ok(Self {
            stream: Stream::default(),
            info: picture.info(),
            engine: Engine::new(device, lane, session)?,
        })
    }

    pub(super) fn info(&self) -> VideoInfo {
        self.info
    }

    pub(super) fn engine(&self) -> &Engine {
        &self.engine
    }

    pub(super) fn into_engine(self) -> Engine {
        self.engine
    }

    pub(super) fn reset(&mut self) {
        self.stream = Stream::default();
    }

    pub(super) fn decode(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        packets: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        let &[packet] = packets else {
            return Err(GpuError::Video("one VP9 packet at a time".into()));
        };
        let before = self.stream.clone();
        let steps = self.stream.read(packet)?;
        let shown = shown(&steps);
        let mut targets = None;
        if let Some(picture) = shown {
            self.info = picture.info();
            match device.video_targets(planes, self.info) {
                Ok(found) => targets = Some(found),
                Err(error) => {
                    self.stream = before;
                    return Err(error);
                }
            }
        }
        let done = self.run(device, lane, packet, &steps, targets.as_ref());
        if done.is_err() {
            self.stream = Stream::default();
        }
        done?.ok_or_else(no_picture)
    }

    fn run(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        packet: &[u8],
        steps: &[Step],
        targets: Option<&[Target; 2]>,
    ) -> Result<Option<Submission>> {
        let mut submission = None;
        for step in steps {
            match step {
                Step::Decode(frame) => self.frame(device, lane, packet, frame)?,
                Step::Show(picture) => {
                    if let Some(targets) = targets {
                        let shown = self.engine.show(device, picture.slot, (0, 0), targets)?;
                        submission = Some(shown);
                    }
                }
            }
        }
        Ok(submission)
    }

    fn frame(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        packet: &[u8],
        frame: &Frame,
    ) -> Result<()> {
        let header = &frame.header;
        let size = extent(header.size);
        let shape = shape(header.size, header.color.depth);
        let made = &self.engine.session.shape;
        let (most, same) = (made.extent, made.profile == shape.profile);
        if !same || size.width > most.width || size.height > most.height {
            if !header.key {
                return Err(GpuError::Video("VP9 format change off a key frame".into()));
            }
            let session = Session::new(device, lane, shape)?;
            self.engine.replace(device, lane, session)?;
        } else if !self.engine.session.takes(size) {
            return Err(session::too_small(size));
        }
        let mut references: Vec<Slot> = Vec::with_capacity(3);
        for reference in &frame.references {
            // one picture may go by several names
            if references.iter().all(|slot| slot.index != reference.slot) {
                references.push(Slot::new(reference.slot, extent(reference.size)));
            }
        }
        let mut names = [-1; 3];
        for (name, reference) in names.iter_mut().zip(&frame.references) {
            *name = reference.slot as i32;
        }
        let parts = Parts::new(header);
        let std = headers::picture(header, &parts);
        let compressed = header.len as u32;
        let tiles = compressed + header.compressed_len as u32;
        let info = ffi::PictureInfo::new(&std, names, compressed, tiles);
        let picture = Picture {
            setup: Slot::new(frame.slot, size),
            references: &references,
            info: (&raw const info).cast(),
        };
        let data = &packet[frame.data.clone()];
        self.engine.decode(device, lane, &[data], &picture)
    }
}

fn no_picture() -> GpuError {
    GpuError::Video("the VP9 packet shows no picture".into())
}
