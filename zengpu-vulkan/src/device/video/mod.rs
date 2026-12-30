//! Decoding on the video queue (`VK_KHR_video_decode_queue`).
//!
//! A picture is decoded on the video queue into an image only that queue writes, then copied into
//! the caller's textures on the main one. A timeline semaphore keeps the two in turn.

use super::*;
use crate::barrier;
use zengpu_hal::{VideoCodec, VideoDecodeCaps, VideoDecoderHandle, VideoInfo, VideoPlanes};

#[cfg(feature = "av1")]
mod av1;
#[cfg(not(feature = "av1"))]
mod av1 {
    pub(super) use super::off::*;
}
mod engine;
mod ffi;
#[cfg(feature = "h264")]
mod h264;
#[cfg(not(feature = "h264"))]
mod h264 {
    pub(super) use super::off::*;
}
mod lane;
#[cfg(not(all(feature = "h264", feature = "vp9", feature = "av1")))]
mod off;
mod profile;
mod record;
mod session;
mod status;
mod upload;
#[cfg(feature = "vp9")]
mod vp9;
#[cfg(not(feature = "vp9"))]
mod vp9 {
    pub(super) use super::off::*;
}

use engine::Engine;
pub(super) use ffi::Features as Vp9Features;
pub(super) use lane::Support;
pub(crate) use lane::VideoLane;
use profile::{Caps, Profile, with_profile};
use record::Target;
use session::{Session, Shape};
use status::Statuses;

/// Decoders by handle, each with its own lock.
///
/// `None` once destroyed.
pub(super) type Decoders = Mutex<SlotMap<marker::VideoDecoder, Arc<Mutex<Option<Decoder>>>>>;

/// The value of another timeline that a submission waits for, and the one it reaches.
#[derive(Clone, Copy)]
pub(super) struct Link {
    pub(super) timeline: vk::Semaphore,
    pub(super) wait: u64,
    pub(super) signal: u64,
}

impl From<Link> for Handoff {
    fn from(link: Link) -> Self {
        Self {
            wait: Some((
                (link.timeline, link.wait),
                vk::PipelineStageFlags::ALL_COMMANDS,
            )),
            signal: Some((link.timeline, link.signal)),
        }
    }
}

/// One stream's decoder. Codecs left out of the build are empty, so sizes can differ a lot.
#[allow(clippy::large_enum_variant)]
pub(super) enum Decoder {
    H264(h264::Decoder),
    Vp9(vp9::Decoder),
    Av1(av1::Decoder),
}

impl Decoder {
    fn new(
        device: &VulkanDevice,
        lane: &VideoLane,
        codec: VideoCodec,
        units: &[&[u8]],
    ) -> Result<Self> {
        if !lane.decodes(codec) {
            return Err(GpuError::Unsupported(format!("decoding {codec:?}")));
        }
        match codec {
            VideoCodec::H264 => h264::Decoder::new(device, lane, units).map(Self::H264),
            VideoCodec::Vp9 => vp9::Decoder::new(device, lane, units).map(Self::Vp9),
            VideoCodec::Av1 => av1::Decoder::new(device, lane, units).map(Self::Av1),
            _ => Err(GpuError::Unsupported(format!("decoding {codec:?}"))),
        }
    }

    fn info(&self) -> Result<VideoInfo> {
        match self {
            Self::H264(decoder) => decoder.info(),
            Self::Vp9(decoder) => Ok(decoder.info()),
            Self::Av1(decoder) => Ok(decoder.info()),
        }
    }

    fn decode(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Point> {
        match self {
            Self::H264(decoder) => decoder.decode(device, lane, units, planes),
            Self::Vp9(decoder) => decoder.decode(device, lane, units, planes),
            Self::Av1(decoder) => decoder.decode(device, lane, units, planes),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::H264(decoder) => decoder.reset(),
            Self::Vp9(decoder) => decoder.reset(),
            Self::Av1(decoder) => decoder.reset(),
        }
    }

    /// Waits until the GPU is done with all that was asked so far.
    fn wait(&self, device: &VulkanDevice) -> Result<()> {
        match self {
            Self::H264(decoder) => decoder.engine().wait(device),
            Self::Vp9(decoder) => decoder.engine().wait(device),
            Self::Av1(decoder) => decoder.engine().wait(device),
        }
    }

    /// Frees everything. The GPU must be done with it.
    fn destroy(self, device: &VulkanDevice, lane: &VideoLane) {
        match self {
            Self::H264(decoder) => decoder.into_engine(),
            Self::Vp9(decoder) => decoder.into_engine(),
            Self::Av1(decoder) => decoder.into_engine(),
        }
        .destroy(device, lane);
    }
}

impl VulkanDevice {
    fn video_lane(&self) -> Result<&VideoLane> {
        let lane = self.inner.video_lane.as_ref();
        lane.ok_or(GpuError::UnsupportedFeatures(Features::VIDEO_DECODE))
    }

    fn video_decoder(&self, handle: VideoDecoderHandle) -> Result<Arc<Mutex<Option<Decoder>>>> {
        let decoders = self.video_decoders.lock().unwrap();
        let decoder = decoders.get(handle);
        Ok(Arc::clone(decoder.ok_or_else(|| stale(handle, &decoders))?))
    }

    pub(super) fn video_decode_caps_impl(&self, codec: VideoCodec) -> Option<VideoDecodeCaps> {
        let lane = self.inner.video_lane.as_ref()?;
        if !lane.decodes(codec) {
            return None;
        }
        let caps = Caps::query(self, lane, Profile::widest(codec)?)?;
        Some(VideoDecodeCaps::new(caps.max.width, caps.max.height))
    }

    pub(super) fn create_video_decoder_impl(
        &self,
        codec: VideoCodec,
        units: &[&[u8]],
    ) -> Result<VideoDecoderHandle> {
        let lane = self.video_lane()?;
        let decoder = Decoder::new(self, lane, codec, units)?;
        let decoder = Arc::new(Mutex::new(Some(decoder)));
        Ok(self.video_decoders.lock().unwrap().insert(decoder))
    }

    pub(super) fn video_info_impl(&self, handle: VideoDecoderHandle) -> Result<VideoInfo> {
        let decoder = self.video_decoder(handle)?;
        let decoder = decoder.lock().unwrap();
        decoder.as_ref().ok_or_else(destroyed)?.info()
    }

    pub(super) fn decode_video_impl(
        &self,
        handle: VideoDecoderHandle,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Point> {
        let lane = self.video_lane()?;
        let decoder = self.video_decoder(handle)?;
        let mut decoder = decoder.lock().unwrap();
        let decoder = decoder.as_mut().ok_or_else(destroyed)?;
        decoder.decode(self, lane, units, planes)
    }

    pub(super) fn reset_video_decoder_impl(&self, handle: VideoDecoderHandle) -> Result<()> {
        let decoder = self.video_decoder(handle)?;
        let mut decoder = decoder.lock().unwrap();
        decoder.as_mut().ok_or_else(destroyed)?.reset();
        Ok(())
    }

    pub(super) fn destroy_video_decoder_impl(&self, handle: VideoDecoderHandle) {
        let removed = self.video_decoders.lock().unwrap().remove(handle);
        let decoder = removed.and_then(|decoder| decoder.lock().unwrap().take());
        if let (Some(decoder), Some(lane)) = (decoder, &self.inner.video_lane) {
            // a lost device is done too
            let _ = decoder.wait(self);
            decoder.destroy(self, lane);
        }
    }

    /// Frees the decoders left, on an idle device.
    pub(super) fn destroy_video_decoders(&self) {
        let left: Vec<_> = self.video_decoders.lock().unwrap().drain().collect();
        for decoder in left {
            let decoder = decoder.lock().unwrap().take();
            if let (Some(decoder), Some(lane)) = (decoder, &self.inner.video_lane) {
                decoder.destroy(self, lane);
            }
        }
    }
}

fn destroyed() -> GpuError {
    GpuError::Backend("video decoder destroyed".into())
}
