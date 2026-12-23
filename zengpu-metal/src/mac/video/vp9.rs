//! VP9 with VideoToolbox.

use core_foundation::base::kCFAllocatorDefault;
use core_foundation::data::CFData;
use core_foundation::dictionary::CFDictionary;
use core_foundation::string::CFString;
use zengpu_video::vp9::{Picture, Step, Stream};

use super::*;

/// One stream's decoder.
pub(super) struct Decoder {
    stream: Stream,
    /// The picture last shown.
    picture: Picture,
    session: Session,
    /// Whether the next key frame needs a new session.
    failed: bool,
}

/// The picture a packet shows, and whether a key frame comes with it.
fn read(stream: &mut Stream, packet: &[u8]) -> Result<Option<(Picture, bool)>> {
    let steps = stream.read(packet)?;
    let key = steps
        .iter()
        .any(|step| matches!(step, Step::Decode(frame) if frame.header.key));
    Ok(steps.iter().find_map(|step| match step {
        Step::Show(picture) => Some((*picture, key)),
        Step::Decode(_) => None,
    }))
}

fn no_picture() -> GpuError {
    GpuError::Video("the VP9 packet shows no picture".into())
}

impl Decoder {
    /// `packets` starts with the first one of the stream.
    pub(super) fn new(packets: &[&[u8]]) -> Result<Self> {
        let first = packets.first().copied().unwrap_or_default();
        let (picture, _) = read(&mut Stream::default(), first)?.ok_or_else(no_picture)?;
        Ok(Self {
            stream: Stream::default(),
            picture,
            session: Session::new(format(picture)?)?,
            failed: false,
        })
    }

    pub(super) fn info(&self) -> VideoInfo {
        self.picture.info()
    }

    pub(super) fn reset(&mut self) {
        self.stream = Stream::default();
    }

    pub(super) fn decode(
        &mut self,
        device: &MetalDevice,
        unit: &VideoUnit,
        packets: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        let &[packet] = packets else {
            return Err(GpuError::Video("one VP9 packet at a time".into()));
        };
        let before = self.stream.clone();
        let Some((picture, key)) = read(&mut self.stream, packet)? else {
            // later pictures may need what it holds
            let _ = self.session.decode(packet);
            return Err(no_picture());
        };
        self.picture = picture;
        let targets = match device.video_targets(planes, picture.info()) {
            Ok(targets) => targets,
            Err(error) => {
                self.stream = before;
                return Err(error);
            }
        };
        let image = self.image(packet, picture, key);
        if image.is_err() {
            self.stream = Stream::default();
            self.failed = true;
        }
        let (image, info) = (image?, picture.info());
        let size = image_size(&image);
        if size != picture.size {
            return Err(wrong_size(size, info));
        }
        device.copy_image(unit, image, size, (0, 0), info, targets)
    }

    fn image(&mut self, packet: &[u8], picture: Picture, key: bool) -> Result<CFType> {
        let format = format(picture)?;
        let refused = if self.failed && key {
            Some(format)
        } else {
            self.session.change(format).err()
        };
        if let Some(format) = refused {
            if !key {
                return Err(GpuError::Video("VP9 format change off a key frame".into()));
            }
            self.session = Session::new(format)?;
            self.failed = false;
        }
        self.session.decode(packet)
    }
}

/// The format of pictures like `picture`.
fn format(picture: Picture) -> Result<Format> {
    // the `vpcC` box: version 1, profile 0, a level that is not told, 8-bit 4:2:0, and the colours
    // as unspecified, since the pictures come out as they are
    let depth_and_range = 8 << 4 | 1 << 1 | u8::from(picture.color.full_range);
    let config = [1, 0, 0, 0, 0, 0, depth_and_range, 2, 2, 2, 0, 0];
    let config = CFData::from_buffer(&config);
    let atoms = CFDictionary::from_CFType_pairs(&[(
        CFString::from_static_string("vpcC"),
        config.as_CFType(),
    )]);
    // SAFETY: a constant of the framework.
    let key = unsafe {
        CFString::wrap_under_get_rule(
            ffi::kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms,
        )
    };
    let extensions = CFDictionary::from_CFType_pairs(&[(key, atoms.as_CFType())]);
    let (width, height) = picture.size;
    // SAFETY: the dictionary outlives the call.
    let description = create(|made| unsafe {
        ffi::CMVideoFormatDescriptionCreate(
            kCFAllocatorDefault,
            ffi::VP9,
            width as i32,
            height as i32,
            extensions.as_concrete_TypeRef(),
            made,
        )
    });
    Format::new("VP9", description, picture.color.full_range)
}
