//! VP9 and AV1 with VideoToolbox: codecs whose packets go in whole.

use core_foundation::base::kCFAllocatorDefault;
use core_foundation::data::CFData;
use core_foundation::dictionary::CFDictionary;
use core_foundation::string::CFString;

use super::*;

#[cfg(feature = "av1")]
mod av1;
#[cfg(not(feature = "av1"))]
mod av1 {
    pub(super) use super::off::*;
}
#[cfg(not(all(feature = "vp9", feature = "av1")))]
mod off;
#[cfg(feature = "vp9")]
mod vp9;
#[cfg(not(feature = "vp9"))]
mod vp9 {
    pub(super) use super::off::*;
}

pub(super) const AV1: bool = av1::BUILT;
pub(super) const VP9: bool = vp9::BUILT;

/// The packets read so far. Codecs left out of the build are empty, so sizes can differ a lot.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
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
    pub(super) fn vp9() -> Result<Self> {
        vp9::Stream::new().map(Self::Vp9)
    }

    pub(super) fn av1() -> Result<Self> {
        av1::Stream::new().map(Self::Av1)
    }

    fn read(&mut self, packet: &[u8]) -> Result<Option<Shown>> {
        match self {
            Self::Vp9(stream) => stream.read(packet),
            Self::Av1(stream) => stream.read(packet),
        }
    }

    /// `packet` as an MP4 file has it.
    fn sample<'a>(&self, packet: &'a [u8]) -> &'a [u8] {
        match self {
            Self::Vp9(stream) => stream.sample(packet),
            Self::Av1(stream) => stream.sample(packet),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Vp9(stream) => stream.reset(),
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
