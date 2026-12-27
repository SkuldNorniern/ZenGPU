//! Decoding with VideoToolbox.
//!
//! The video unit writes a picture into an image Metal sees as two textures, and a blit copies it
//! into the caller's.

mod ffi;
#[cfg(feature = "h264")]
mod h264;
#[cfg(not(feature = "h264"))]
#[path = "off.rs"]
mod h264;
// with neither codec on, a stream is never made
#[cfg_attr(
    not(any(feature = "vp9", feature = "av1")),
    allow(unreachable_code, unused_variables, dead_code)
)]
mod packets;
mod session;

use std::ptr::null;
use std::sync::{Arc, Mutex};

use block::ConcreteBlock;
use core_foundation::base::{CFType, TCFType, kCFAllocatorDefault};
use metal::foreign_types::ForeignTypeRef;
use metal::{CommandBufferRef, MTLOrigin, MTLPixelFormat, MTLSize, Texture, TextureRef};
use objc::rc::autoreleasepool;
use zengpu_hal::{
    Features, GpuError, Result, SlotMap, Submission, TextureUsage, UsageError, VideoCodec,
    VideoDecodeCaps, VideoDecoderHandle, VideoInfo, VideoPlanes, marker,
};

use super::convert::pixel_format;
use super::device::{MetalDevice, MetalSubmission, lock, stale};
use session::{Format, Session, create};

/// What Apple's video units decode at least. There is no call that tells.
const MAX_SIZE: (u32, u32) = (4096, 2304);

/// The codecs known here, with Apple's codes and whether this build has them.
const CODECS: [(VideoCodec, u32, bool); 3] = [
    (VideoCodec::H264, ffi::H264, h264::BUILT),
    (VideoCodec::Vp9, ffi::VP9, packets::VP9),
    (VideoCodec::Av1, ffi::AV1, packets::AV1),
];

/// Decoders by handle, each with its own lock. `None` once destroyed.
type Decoders = Mutex<SlotMap<marker::VideoDecoder, Arc<Mutex<Option<Decoder>>>>>;

/// The video unit of a device.
pub(crate) struct VideoUnit {
    /// What it decodes.
    codecs: Vec<VideoCodec>,
    decoders: Decoders,
    /// Makes textures of decoded images.
    cache: Mutex<CFType>,
}

impl VideoUnit {
    /// `None` when it does not decode.
    pub(crate) fn open(device: &metal::DeviceRef) -> Option<Self> {
        let codecs: Vec<_> = CODECS
            .into_iter()
            .filter(|&(_, code, built)| built && ffi::decodes(code))
            .map(|(codec, ..)| codec)
            .collect();
        if codecs.is_empty() {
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
                codecs,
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
enum Decoder {
    H264(h264::Decoder),
    Packets(Box<packets::Decoder>),
}

// SAFETY: CoreFoundation, VideoToolbox and CoreVideo objects may move between threads.
unsafe impl Send for Decoder {}

impl Decoder {
    fn new(codec: VideoCodec, units: &[&[u8]]) -> Result<Self> {
        let stream = match codec {
            VideoCodec::H264 => return h264::Decoder::new(units).map(Self::H264),
            VideoCodec::Vp9 => packets::Stream::vp9()?,
            VideoCodec::Av1 => packets::Stream::av1()?,
            _ => return Err(GpuError::Unsupported(format!("decoding {codec:?}"))),
        };
        let decoder = packets::Decoder::new(stream, units)?;
        Ok(Self::Packets(Box::new(decoder)))
    }

    fn info(&self) -> Result<VideoInfo> {
        match self {
            Self::H264(decoder) => decoder.info(),
            Self::Packets(decoder) => Ok(decoder.info()),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::H264(decoder) => decoder.reset(),
            Self::Packets(decoder) => decoder.reset(),
        }
    }

    fn decode(
        &mut self,
        device: &MetalDevice,
        unit: &VideoUnit,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        match self {
            Self::H264(decoder) => decoder.decode(device, unit, units, planes),
            Self::Packets(decoder) => decoder.decode(device, unit, units, planes),
        }
    }
}

/// Width and height of a decoded image.
fn image_size(image: &CFType) -> (u32, u32) {
    let image = image.as_CFTypeRef();
    // SAFETY: a live image.
    unsafe {
        (
            ffi::CVPixelBufferGetWidth(image) as u32,
            ffi::CVPixelBufferGetHeight(image) as u32,
        )
    }
}

fn wrong_size((width, height): (u32, u32), info: VideoInfo) -> GpuError {
    GpuError::Unsupported(format!(
        "metal: a {width}x{height} image for a {}x{} picture",
        info.width, info.height
    ))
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
        let unit = self.inner.video.as_ref()?;
        let (width, height) = MAX_SIZE;
        let known = unit.codecs.contains(&codec);
        known.then(|| VideoDecodeCaps::new(width, height))
    }

    pub(super) fn create_video_decoder_impl(
        &self,
        codec: VideoCodec,
        units: &[&[u8]],
    ) -> Result<VideoDecoderHandle> {
        let unit = self.video_unit()?;
        if !unit.codecs.contains(&codec) {
            return Err(GpuError::Unsupported(format!("decoding {codec:?}")));
        }
        let decoder = Arc::new(Mutex::new(Some(Decoder::new(codec, units)?)));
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
        lock(&decoder)?.as_mut().ok_or_else(destroyed)?.reset();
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
        let [luma, chroma] = info.plane_formats();
        Ok([
            target(planes.luma, luma, (info.width, info.height))?,
            target(planes.chroma, chroma, info.chroma_size())?,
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
        let [luma, chroma] = info.plane_formats().map(pixel_format);
        let (luma_kept, luma) = unit.texture(&image, 0, luma, size)?;
        let (chroma_kept, chroma) = unit.texture(&image, 1, chroma, half(size))?;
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
