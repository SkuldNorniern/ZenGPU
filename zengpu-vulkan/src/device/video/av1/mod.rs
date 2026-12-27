//! AV1 decoding (`VK_KHR_video_decode_av1`).

use super::record::{Picture, Slot};
use super::*;
use headers::{Parts, StdSequence};
use zengpu_video::av1::{self, Frame, FrameKind, SLOTS, Sequence, Step, Stream};

mod headers;

/// Names a frame has for its references.
pub(super) const BUILT: bool = true;

const NAMES: usize = 7;

/// One stream's decoder.
pub(in crate::device) struct Decoder {
    /// As it was made: only a sequence header, if any.
    stream: Stream,
    info: VideoInfo,
    engine: Engine,
    /// The sequence header the session has, and the same as given to the driver. NVIDIA's reads it
    /// at every picture.
    sequence: Option<(Arc<Sequence>, StdSequence)>,
}

fn extent((width, height): (u32, u32)) -> vk::Extent2D {
    vk::Extent2D { width, height }
}

/// What the frames of `sequence` need. Film grain is left out where it is not supported.
fn shape(device: &VulkanDevice, lane: &VideoLane, sequence: &Sequence) -> Shape {
    let depth = sequence.color.depth;
    let profile = |grain| Profile::Av1 { depth, grain };
    let grain = sequence.film_grain && Caps::query(device, lane, profile(true)).is_some();
    Shape {
        profile: profile(grain),
        extent: extent(sequence.max_size),
        slots: SLOTS as u32,
        references: NAMES as u32,
        keeps_output: true,
        // NVIDIA's driver fails on some streams with 8 tiles or more, and shows an old picture
        checked: true,
    }
}

/// The picture the packet of `steps` shows.
fn shown(steps: &[Step]) -> Option<&av1::Picture> {
    steps.iter().find_map(|step| match step {
        Step::Show(picture) => Some(picture),
        Step::Decode(_) => None,
    })
}

impl Decoder {
    /// `packets` has the first one of the stream, and before it the sequence header when that is
    /// kept elsewhere.
    pub(super) fn new(device: &VulkanDevice, lane: &VideoLane, packets: &[&[u8]]) -> Result<Self> {
        let mut stream = Stream::default();
        for packet in packets {
            let steps = stream.read(packet)?;
            let first = steps.iter().find_map(|step| match step {
                Step::Decode(frame) => Some(frame),
                Step::Show(_) => None,
            });
            let (Some(frame), Some(picture)) = (first, shown(&steps)) else {
                continue;
            };
            let session = Session::new(device, lane, shape(device, lane, &frame.sequence))?;
            stream.reset();
            return Ok(Self {
                stream,
                info: picture.info(),
                engine: Engine::new(device, lane, session)?,
                sequence: None,
            });
        }
        Err(no_picture())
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
        self.stream.reset();
    }

    pub(super) fn decode(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        packets: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        let &[packet] = packets else {
            return Err(GpuError::Video("one AV1 packet at a time".into()));
        };
        let before = self.stream.clone();
        let steps = self.stream.read(packet)?;
        let mut targets = None;
        if let Some(picture) = shown(&steps) {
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
            self.stream.reset();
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
                Step::Decode(frame) => {
                    self.prepare(device, lane, frame)?;
                    self.frame(device, lane, &packet[frame.data.clone()], frame)?;
                }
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

    /// Makes the session right for `frame`.
    fn prepare(&mut self, device: &VulkanDevice, lane: &VideoLane, frame: &Frame) -> Result<()> {
        let known = self.sequence.as_ref();
        if !known.is_some_and(|(sequence, _)| Arc::ptr_eq(sequence, &frame.sequence)) {
            let shape = shape(device, lane, &frame.sequence);
            if !self.engine.session.shape.holds(&shape) {
                if frame.picture.header.kind != FrameKind::Key {
                    return Err(GpuError::Video("AV1 format change off a key frame".into()));
                }
                let session = Session::new(device, lane, shape)?;
                self.engine.replace(device, lane, session)?;
            }
            self.engine.wait(device)?;
            let std = StdSequence::new(&frame.sequence);
            let mut av1 = vk::VideoDecodeAV1SessionParametersCreateInfoKHR::default()
                .std_sequence_header(&std.header);
            let session = &mut self.engine.session;
            session.set_parameters(device, lane, &mut av1)?;
            self.sequence = Some((Arc::clone(&frame.sequence), std));
        }
        let size = extent(frame.picture.size());
        let most = self.engine.session.shape.extent;
        if size.width > most.width || size.height > most.height {
            return Err(GpuError::Video("AV1 picture larger than told".into()));
        }
        if !self.engine.session.takes(size) {
            return Err(session::too_small(size));
        }
        Ok(())
    }

    fn frame(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        data: &[u8],
        frame: &Frame,
    ) -> Result<()> {
        let header = &frame.picture.header;
        // one picture may go by several names
        let mut held: Vec<&av1::Picture> = Vec::with_capacity(NAMES);
        for reference in &frame.references {
            if held.iter().all(|other| other.slot != reference.slot) {
                held.push(reference);
            }
        }
        let told: Vec<_> = held.iter().map(|r| headers::reference(&r.header)).collect();
        let infos: Vec<_> = told
            .iter()
            .map(|info| vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(info))
            .collect();
        let references: Vec<_> = held
            .iter()
            .zip(&infos)
            .map(|(r, info)| Slot::new(r.slot, extent(r.size())).with(info))
            .collect();
        let own = headers::reference(header);
        let own = vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(&own);
        let mut names = [-1; NAMES];
        for (name, reference) in names.iter_mut().zip(&frame.references) {
            *name = reference.slot as i32;
        }
        let profile = self.engine.session.shape.profile;
        let grain = matches!(profile, Profile::Av1 { grain: true, .. });
        let parts = Parts::new(header, grain);
        let std = headers::picture(header, &parts);
        let tiles = frame.tiles.iter();
        let (offsets, sizes): (Vec<_>, Vec<_>) = tiles
            .map(|tile| (tile.start as u32, tile.len() as u32))
            .unzip();
        let info = vk::VideoDecodeAV1PictureInfoKHR::default()
            .std_picture_info(&std)
            .reference_name_slot_indices(names)
            .tile_offsets(&offsets)
            .tile_sizes(&sizes);
        let picture = Picture {
            setup: Slot::new(frame.picture.slot, extent(frame.picture.size())).with(&own),
            references: &references,
            info: (&raw const info).cast(),
        };
        self.engine.decode(device, lane, &[data], &picture)
    }
}

fn no_picture() -> GpuError {
    GpuError::Video("the AV1 packet shows no picture".into())
}
