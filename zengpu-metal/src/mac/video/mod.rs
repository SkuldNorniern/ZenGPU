//! H.264 decoding with VideoToolbox.
//!
//! The video unit writes a picture into an image Metal sees as two textures, and a blit copies it
//! into the caller's.

mod ffi;
mod session;

use std::ptr::null;
use std::sync::{Arc, Mutex};

use block::ConcreteBlock;
use core_foundation::base::{CFType, TCFType, kCFAllocatorDefault};
use metal::foreign_types::ForeignTypeRef;
use metal::{CommandBufferRef, MTLOrigin, MTLPixelFormat, MTLSize, Texture, TextureRef};
use objc::rc::autoreleasepool;
use zengpu_hal::{
    Features, Format as TextureFormat, GpuError, Result, SlotMap, Submission, TextureUsage,
    UsageError, VideoCodec, VideoDecodeCaps, VideoDecoderHandle, VideoInfo, VideoPlanes, marker,
};
use zengpu_video::h264::{ParameterSets, SliceHeader, slices};

use super::device::{MetalDevice, MetalSubmission, lock, stale};
use session::{Format, Session, create};

/// What Apple's video units decode at least. There is no call that tells.
const MAX_SIZE: (u32, u32) = (4096, 2304);

/// Decoders by handle, each with its own lock. `None` once destroyed.
type Decoders = Mutex<SlotMap<marker::VideoDecoder, Arc<Mutex<Option<Decoder>>>>>;

/// The video unit of a device.
pub(crate) struct VideoUnit {
    decoders: Decoders,
    /// Makes textures of decoded images.
    cache: Mutex<CFType>,
}

impl VideoUnit {
    /// `None` when it does not decode.
    pub(crate) fn open(device: &metal::DeviceRef) -> Option<Self> {
        if !ffi::has_h264() {
            return None;
        }
        // SAFETY: a live device, which the cache keeps.
        let cache = create(|made| unsafe {
            ffi::CVMetalTextureCacheCreate(
                kCFAllocatorDefault,
                null(),
                device.as_ptr().cast(),
                null(),
                made,
            )
        });
        cache
            .inspect_err(|status| log::warn!("metal: no video texture cache ({status})"))
            .ok()
            .map(|cache| Self {
                decoders: Mutex::default(),
                cache: Mutex::new(cache),
            })
    }

    /// `plane` of a decoded image as a texture. It lives as long as the object with it.
    fn texture(
        &self,
        image: &CFType,
        plane: usize,
        format: MTLPixelFormat,
        (width, height): (u32, u32),
    ) -> Result<(CFType, Texture)> {
        let cache = lock(&self.cache)?;
        // SAFETY: live objects.
        let kept = create(|made| unsafe {
            ffi::CVMetalTextureCacheCreateTextureFromImage(
                kCFAllocatorDefault,
                cache.as_CFTypeRef(),
                image.as_CFTypeRef(),
                null(),
                format as usize,
                width as usize,
                height as usize,
                plane,
                made,
            )
        });
        let failed = |status| GpuError::Backend(format!("metal: no video texture ({status})"));
        let kept = kept.map_err(failed)?;
        // SAFETY: the texture of a live object, null when it has none.
        let texture = unsafe {
            let texture = ffi::CVMetalTextureGetTexture(kept.as_CFTypeRef());
            if texture.is_null() {
                return Err(failed(0));
            }
            TextureRef::from_ptr(texture.cast()).to_owned()
        };
        Ok((kept, texture))
    }
}

/// One stream's decoder.
struct Decoder {
    sets: ParameterSets,
    /// The sequence set in use.
    active: u8,
    session: Session,
    /// Whether the session has older parameter sets.
    outdated: bool,
    /// Whether it needs a key frame.
    waiting: bool,
    /// Whether that key frame needs a new session.
    failed: bool,
}

// SAFETY: CoreFoundation, VideoToolbox and CoreVideo objects may move between threads.
unsafe impl Send for Decoder {}

impl Decoder {
    fn new(units: &[&[u8]]) -> Result<Self> {
        let mut sets = ParameterSets::default();
        sets.update(units)?;
        let active = sets.sequences.keys().next().copied().unwrap_or_default();
        let session = Session::new(Format::new(&sets, active)?)?;
        Ok(Self {
            sets,
            active,
            session,
            outdated: false,
            waiting: true,
            failed: false,
        })
    }

    fn info(&self) -> Result<VideoInfo> {
        let sps = self.sets.sequences.get(&self.active);
        let sps = sps.ok_or_else(|| GpuError::Video("no H.264 sequence parameter set".into()))?;
        Ok(sps.info())
    }

    /// Takes the parameter sets among `units` in, and those of the picture `header` starts.
    fn prepare(&mut self, units: &[&[u8]], slice: &[u8]) -> Result<SliceHeader> {
        self.outdated |= self.sets.update(units)?;
        let header = SliceHeader::read(slice, &self.sets)?;
        let (sps, _) = self.sets.of(header.pps)?;
        let restart = self.failed && header.is_idr();
        if self.outdated || sps.id != self.active || restart {
            let format = Format::new(&self.sets, sps.id)?;
            let format = if restart {
                Err(format)
            } else {
                self.session.change(format)
            };
            if let Err(format) = format {
                // a new size or profile, which only a key frame can start
                if !header.is_idr() {
                    return Err(GpuError::Video(
                        "H.264 format change off a key frame".into(),
                    ));
                }
                self.session = Session::new(format)?;
                self.failed = false;
            }
            self.active = sps.id;
            self.outdated = false;
        }
        Ok(header)
    }

    fn decode(
        &mut self,
        device: &MetalDevice,
        unit: &VideoUnit,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        let all = slices(units)?;
        let mut header = self.prepare(units, all[0])?;
        let info = self.info()?;
        let targets = device.video_targets(planes, info)?;
        let mut primary = Vec::with_capacity(all.len());
        for slice in all {
            let read = SliceHeader::read(slice, &self.sets)?;
            if read.redundant == 0 {
                header.intra &= read.intra;
                primary.push(slice);
            }
        }
        if self.waiting && !header.intra {
            return Err(GpuError::Video("no H.264 reference to predict from".into()));
        }
        let image = self.session.decode(&primary);
        // after an error it may be of no use any more
        self.failed |= image.is_err();
        self.waiting = image.is_err();
        let image = image?;

        let (sps, _) = self.sets.of(header.pps)?;
        // the image has the visible part, or on some systems all of the picture
        // SAFETY: a live image.
        let size = unsafe {
            (
                ffi::CVPixelBufferGetWidth(image.as_CFTypeRef()) as u32,
                ffi::CVPixelBufferGetHeight(image.as_CFTypeRef()) as u32,
            )
        };
        let origin = if size == (info.width, info.height) {
            (0, 0)
        } else if size == sps.coded() {
            sps.origin()
        } else {
            return Err(GpuError::Unsupported(format!(
                "metal: a {}x{} image for a {}x{} picture",
                size.0, size.1, info.width, info.height
            )));
        };
        device.copy_image(unit, image, size, origin, info, targets)
    }
}

fn destroyed() -> GpuError {
    GpuError::Backend("video decoder destroyed".into())
}

impl MetalDevice {
    fn video_unit(&self) -> Result<&VideoUnit> {
        let unit = self.inner.video.as_ref();
        unit.ok_or(GpuError::UnsupportedFeatures(Features::VIDEO_DECODE))
    }

    fn video_decoder(&self, handle: VideoDecoderHandle) -> Result<Arc<Mutex<Option<Decoder>>>> {
        let decoders = lock(&self.video_unit()?.decoders)?;
        let decoder = decoders.get(handle);
        Ok(Arc::clone(decoder.ok_or_else(|| stale(handle, &decoders))?))
    }

    pub(super) fn video_decode_caps_impl(&self, codec: VideoCodec) -> Option<VideoDecodeCaps> {
        self.inner.video.as_ref()?;
        let (width, height) = MAX_SIZE;
        (codec == VideoCodec::H264).then(|| VideoDecodeCaps::new(width, height))
    }

    pub(super) fn create_video_decoder_impl(
        &self,
        codec: VideoCodec,
        units: &[&[u8]],
    ) -> Result<VideoDecoderHandle> {
        let unit = self.video_unit()?;
        if codec != VideoCodec::H264 {
            return Err(GpuError::Unsupported(format!("decoding {codec:?}")));
        }
        let decoder = Arc::new(Mutex::new(Some(Decoder::new(units)?)));
        Ok(lock(&unit.decoders)?.insert(decoder))
    }

    pub(super) fn video_info_impl(&self, handle: VideoDecoderHandle) -> Result<VideoInfo> {
        let decoder = self.video_decoder(handle)?;
        lock(&decoder)?.as_ref().ok_or_else(destroyed)?.info()
    }

    pub(super) fn decode_video_impl(
        &self,
        handle: VideoDecoderHandle,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        let unit = self.video_unit()?;
        let decoder = self.video_decoder(handle)?;
        let mut decoder = lock(&decoder)?;
        let decoder = decoder.as_mut().ok_or_else(destroyed)?;
        autoreleasepool(|| decoder.decode(self, unit, units, planes))
    }

    pub(super) fn reset_video_decoder_impl(&self, handle: VideoDecoderHandle) -> Result<()> {
        let decoder = self.video_decoder(handle)?;
        lock(&decoder)?.as_mut().ok_or_else(destroyed)?.waiting = true;
        Ok(())
    }

    pub(super) fn destroy_video_decoder_impl(&self, handle: VideoDecoderHandle) {
        let removed = self
            .video_unit()
            .and_then(|unit| Ok(lock(&unit.decoders)?.remove(handle)));
        if let Ok(Some(decoder)) = removed
            && let Ok(mut decoder) = decoder.lock()
        {
            decoder.take();
        }
    }

    /// The textures of `planes`, once they are right for pictures of `info`.
    fn video_targets(&self, planes: VideoPlanes, info: VideoInfo) -> Result<[Texture; 2]> {
        let textures = lock(&self.inner.textures)?;
        let target = |handle, format, (width, height)| {
            let texture = textures.get(handle);
            let texture = texture.ok_or_else(|| stale(handle, &textures))?;
            let desc = &texture.desc;
            if !desc.usage.contains(TextureUsage::TRANSFER_DST) {
                return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                    resource: "video plane",
                    needed: "TRANSFER_DST",
                }));
            }
            if desc.format != format
                || (desc.width, desc.height) != (width, height)
                || desc.depth.max(1) != 1
                || desc.samples.max(1) != 1
            {
                return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                    format!("a video plane is a {width}x{height} {format:?} texture here"),
                )));
            }
            Ok(texture.tex.clone())
        };
        Ok([
            target(
                planes.luma,
                TextureFormat::R8Unorm,
                (info.width, info.height),
            )?,
            target(planes.chroma, TextureFormat::Rg8Unorm, info.chroma_size())?,
        ])
    }

    /// Copies the visible part of `image`, from `origin` on, to `targets`.
    fn copy_image(
        &self,
        unit: &VideoUnit,
        image: CFType,
        size: (u32, u32),
        origin: (u32, u32),
        info: VideoInfo,
        targets: [Texture; 2],
    ) -> Result<Submission> {
        let half = |(x, y): (u32, u32)| (x.div_ceil(2), y.div_ceil(2));
        let (luma_kept, luma) = unit.texture(&image, 0, MTLPixelFormat::R8Unorm, size)?;
        let (chroma_kept, chroma) =
            unit.texture(&image, 1, MTLPixelFormat::RG8Unorm, half(size))?;
        let cmd = self.inner.command_buffer();
        let blit = cmd.new_blit_command_encoder();
        let copies = [
            (&luma, &targets[0], origin, (info.width, info.height)),
            (&chroma, &targets[1], half(origin), info.chroma_size()),
        ];
        for (from, to, (x, y), (width, height)) in copies {
            let at = |x: u32, y: u32| MTLOrigin {
                x: u64::from(x),
                y: u64::from(y),
                z: 0,
            };
            let extent = MTLSize::new(u64::from(width), u64::from(height), 1);
            blit.copy_from_texture(from, 0, 0, at(x, y), extent, to, 0, 0, at(0, 0));
        }
        blit.end_encoding();
        // the video unit writes the next picture into an image nobody keeps
        let kept = (image, luma_kept, chroma_kept);
        let done = ConcreteBlock::new(move |_: &CommandBufferRef| {
            let _ = &kept;
        });
        cmd.add_completed_handler(&done.copy());
        self.inner.commit(&cmd);
        Ok(MetalSubmission::boxed(&self.inner, vec![cmd]))
    }
}
