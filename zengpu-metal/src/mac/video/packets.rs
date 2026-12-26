//! VP9 and AV1 with VideoToolbox: codecs whose packets go in whole.

use core_foundation::base::kCFAllocatorDefault;
use core_foundation::data::CFData;
use core_foundation::dictionary::CFDictionary;
use core_foundation::string::CFString;
use zengpu_video::{av1, vp9};

use super::*;

/// The packets read so far.
#[derive(Clone)]
pub(super) enum Stream {
    Vp9(vp9::Stream),
    Av1(av1::Stream),
}

/// The picture a packet shows.
#[derive(Clone)]
struct Shown {
    info: VideoInfo,
    size: (u32, u32),
    /// Whether a key frame comes with it.
    key: bool,
    config: Config,
}

/// What VideoToolbox is told of a stream.
#[derive(Clone)]
struct Config {
    codec: &'static str,
    code: u32,
    /// The box that has it in an MP4 file.
    name: &'static str,
    content: Vec<u8>,
    size: (u32, u32),
    /// Of the picture, for the range and depth of its samples.
    info: VideoInfo,
}

impl Stream {
    pub(super) fn vp9() -> Self {
        Self::Vp9(vp9::Stream::default())
    }

    pub(super) fn av1() -> Self {
        Self::Av1(av1::Stream::default())
    }

    fn read(&mut self, packet: &[u8]) -> Result<Option<Shown>> {
        match self {
            Self::Vp9(stream) => {
                let steps = stream.read(packet)?;
                let key = steps
                    .iter()
                    .any(|step| matches!(step, vp9::Step::Decode(frame) if frame.header.key));
                Ok(steps.iter().find_map(|step| match step {
                    vp9::Step::Show(picture) => Some(Shown {
                        info: picture.info(),
                        size: picture.size,
                        key,
                        config: vp9_config(*picture),
                    }),
                    vp9::Step::Decode(_) => None,
                }))
            }
            Self::Av1(stream) => {
                let steps = stream.read(packet)?;
                let key = steps.iter().any(|step| {
                    matches!(step, av1::Step::Decode(frame)
                        if frame.picture.header.kind == av1::FrameKind::Key)
                });
                let shown = steps.iter().find_map(|step| match step {
                    av1::Step::Show(picture) => Some(picture),
                    av1::Step::Decode(_) => None,
                });
                Ok(shown
                    .zip(stream.sequence())
                    .map(|(picture, sequence)| Shown {
                        info: picture.info(),
                        size: picture.size(),
                        key,
                        config: av1_config(sequence, picture.info()),
                    }))
            }
        }
    }

    /// `packet` as an MP4 file has it.
    fn sample<'a>(&self, packet: &'a [u8]) -> &'a [u8] {
        const TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0];
        match self {
            Self::Vp9(_) => packet,
            Self::Av1(_) => packet.strip_prefix(&TEMPORAL_DELIMITER).unwrap_or(packet),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Vp9(stream) => *stream = vp9::Stream::default(),
            Self::Av1(stream) => stream.reset(),
        }
    }
}

/// One stream's decoder.
pub(super) struct Decoder {
    stream: Stream,
    /// The picture last shown.
    shown: Shown,
    session: Session,
    /// Whether the next key frame needs a new session.
    failed: bool,
}

fn no_picture() -> GpuError {
    GpuError::Video("the packet shows no picture".into())
}

impl Decoder {
    /// `packets` has the first one of the stream, and for AV1 maybe the sequence header before it.
    pub(super) fn new(mut stream: Stream, packets: &[&[u8]]) -> Result<Self> {
        for packet in packets {
            if let Some(shown) = stream.read(packet)? {
                stream.reset();
                return Ok(Self {
                    stream,
                    session: Session::new(shown.config.format()?)?,
                    shown,
                    failed: false,
                });
            }
        }
        Err(no_picture())
    }

    pub(super) fn info(&self) -> VideoInfo {
        self.shown.info
    }

    pub(super) fn reset(&mut self) {
        self.stream.reset();
    }

    pub(super) fn decode(
        &mut self,
        device: &MetalDevice,
        unit: &VideoUnit,
        packets: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        let &[packet] = packets else {
            return Err(GpuError::Video("one packet at a time".into()));
        };
        let before = self.stream.clone();
        let Some(shown) = self.stream.read(packet)? else {
            // later pictures may need what it holds
            let _ = self.session.decode(packet);
            return Err(no_picture());
        };
        let (info, size) = (shown.info, shown.size);
        self.shown = shown;
        let targets = match device.video_targets(planes, info) {
            Ok(targets) => targets,
            Err(error) => {
                self.stream = before;
                return Err(error);
            }
        };
        let image = self.image(packet);
        if image.is_err() {
            self.stream.reset();
            self.failed = true;
        }
        let image = image?;
        let made = image_size(&image);
        if made != size {
            return Err(wrong_size(made, info));
        }
        device.copy_image(unit, image, size, (0, 0), info, targets)
    }

    /// The image of the picture `packet` shows.
    fn image(&mut self, packet: &[u8]) -> Result<CFType> {
        let key = self.shown.key;
        let format = self.shown.config.format()?;
        let refused = if self.failed && key {
            Some(format)
        } else {
            self.session.change(format).err()
        };
        if let Some(format) = refused {
            if !key {
                return Err(GpuError::Video("format change off a key frame".into()));
            }
            self.session = Session::new(format)?;
            self.failed = false;
        }
        self.session.decode(self.stream.sample(packet))
    }
}

fn vp9_config(picture: vp9::Picture) -> Config {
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

fn av1_config(sequence: &av1::Sequence, info: VideoInfo) -> Config {
    Config {
        codec: "AV1",
        code: ffi::AV1,
        name: "av1C",
        content: sequence.config(),
        size: sequence.max_size,
        info,
    }
}

impl Config {
    fn format(&self) -> Result<Format> {
        let content = CFData::from_buffer(&self.content);
        let atoms = CFDictionary::from_CFType_pairs(&[(
            CFString::from_static_string(self.name),
            content.as_CFType(),
        )]);
        // SAFETY: a constant of the framework.
        let key = unsafe {
            CFString::wrap_under_get_rule(
                ffi::kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms,
            )
        };
        let extensions = CFDictionary::from_CFType_pairs(&[(key, atoms.as_CFType())]);
        let (width, height) = self.size;
        // SAFETY: the dictionary outlives the call.
        let description = create(|made| unsafe {
            ffi::CMVideoFormatDescriptionCreate(
                kCFAllocatorDefault,
                self.code,
                width as i32,
                height as i32,
                extensions.as_concrete_TypeRef(),
                made,
            )
        });
        Format::new(self.codec, description, self.info)
    }
}
