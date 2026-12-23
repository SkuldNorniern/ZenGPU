//! H.264 decoding on the video queue (`VK_KHR_video_decode_h264`).
//!
//! A picture is decoded on the video queue into an image only that queue writes, then copied into
//! the caller's textures on the main one. A timeline semaphore keeps the two in turn.

use super::*;
use crate::barrier;
use zengpu_hal::{VideoCodec, VideoDecodeCaps, VideoDecoderHandle, VideoInfo, VideoPlanes};
use zengpu_video::h264::{Dpb, ParameterSets, SliceHeader, slices};

mod headers;
mod lane;
mod profile;
mod record;
mod session;
mod upload;

pub(crate) use lane::VideoLane;
pub(super) use lane::{EXTENSIONS, decode_family};
use profile::{Caps, HIGH, with_profile};
use record::Picture;
use session::Session;
use upload::Uploads;

/// Decoders by handle, each with its own lock.
///
/// `None` once destroyed.
pub(super) type Decoders = Mutex<SlotMap<marker::VideoDecoder, Arc<Mutex<Option<Decoder>>>>>;

/// Waits for `value` on `timeline`.
fn wait(device: &VulkanDevice, timeline: vk::Semaphore, value: u64) -> Result<()> {
    let (semaphores, values) = ([timeline], [value]);
    let info = vk::SemaphoreWaitInfo::default()
        .semaphores(&semaphores)
        .values(&values);
    unsafe { device.inner.device.wait_semaphores(&info, u64::MAX) }
        .map_err(|e| map_vk_err("vkWaitSemaphores", e))
}

/// The value of another timeline that a submission waits for, and the one it reaches.
#[derive(Clone, Copy)]
pub(super) struct Link {
    pub(super) timeline: vk::Semaphore,
    pub(super) wait: u64,
    pub(super) signal: u64,
}

/// One stream's decoder.
pub(super) struct Decoder {
    sets: ParameterSets,
    /// The sequence set in use.
    active: u8,
    session: Session,
    dpb: Dpb,
    uploads: Uploads,
    timeline: vk::Semaphore,
    /// The last value the timeline is to reach.
    submitted: u64,
}

impl Decoder {
    fn new(device: &VulkanDevice, lane: &VideoLane, units: &[&[u8]]) -> Result<Self> {
        let mut sets = ParameterSets::default();
        sets.update(units)?;
        let sps = sets.sequences.values().next();
        let sps = sps.ok_or_else(|| GpuError::Video("no H.264 sequence parameter set".into()))?;
        let active = sps.id;
        let session = Session::new(device, lane, sps, &sets)?;
        let uploads = match Uploads::new(device, lane) {
            Ok(uploads) => uploads,
            Err(error) => {
                session.destroy(device, lane);
                return Err(error);
            }
        };
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        match unsafe { device.inner.device.create_semaphore(&info, None) } {
            Ok(timeline) => Ok(Self {
                sets,
                active,
                session,
                dpb: Dpb::default(),
                uploads,
                timeline,
                submitted: 0,
            }),
            Err(error) => {
                uploads.destroy(device);
                session.destroy(device, lane);
                Err(map_vk_err("vkCreateSemaphore", error))
            }
        }
    }

    fn info(&self) -> Result<VideoInfo> {
        let sps = self.sets.sequences.get(&self.active);
        let sps = sps.ok_or_else(|| GpuError::Video("no H.264 sequence parameter set".into()))?;
        Ok(sps.info())
    }

    /// Waits until the GPU is done with all that was asked so far.
    fn wait(&self, device: &VulkanDevice) -> Result<()> {
        wait(device, self.timeline, self.submitted)
    }

    /// Takes the parameter sets among `units` in, and those of the picture set `slice` names.
    fn prepare(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        units: &[&[u8]],
        slice: &[u8],
    ) -> Result<SliceHeader> {
        self.session.outdated |= self.sets.update(units)?;
        let header = SliceHeader::read(slice, &self.sets)?;
        let (sps, _) = self.sets.of(header.pps)?;
        if !self.session.fits(sps) {
            // a new size or profile, which only a key frame can start
            if !header.is_idr() {
                return Err(GpuError::Video(
                    "H.264 format change off a key frame".into(),
                ));
            }
            self.wait(device)?;
            let session = Session::new(device, lane, sps, &self.sets)?;
            mem::replace(&mut self.session, session).destroy(device, lane);
            self.dpb = Dpb::default();
        } else if self.session.outdated {
            self.wait(device)?;
            self.session.set_parameters(device, lane, &self.sets)?;
        }
        self.active = sps.id;
        Ok(header)
    }

    fn decode(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        let all = slices(units)?;
        let mut header = self.prepare(device, lane, units, all[0])?;
        let (sps, _) = self.sets.of(header.pps)?;
        let targets = device.video_targets(planes, sps)?;

        let mut primary = Vec::with_capacity(all.len());
        for unit in all {
            let slice = SliceHeader::read(unit, &self.sets)?;
            if slice.redundant == 0 {
                header.intra &= slice.intra;
                primary.push(unit);
            }
        }
        // a picture that fails leaves the references as they were
        let mut dpb = self.dpb.clone();
        let order = dpb.begin(sps, &header)?;
        let slot = dpb.free_slot(self.session.slots());
        let slot = slot.ok_or_else(|| GpuError::Video("no free H.264 reference".into()))?;
        if !header.intra && dpb.references().iter().all(|r| r.slot.is_none()) {
            return Err(GpuError::Video("no H.264 reference to predict from".into()));
        }
        let picture = Picture {
            header: &header,
            sps: sps.id,
            order,
            slot,
            references: dpb.references(),
        };
        let upload = self.uploads.next();
        wait(device, self.timeline, upload.done)?;
        upload.fill(device, &self.session, &primary)?;
        let dev = &device.inner.device;
        self.session.record(dev, lane, upload, &picture)?;
        let decoded = Link {
            timeline: self.timeline,
            wait: self.submitted,
            signal: self.submitted + 1,
        };
        lane.submit(dev, upload.cmd, decoded)?;
        upload.done = decoded.signal;
        self.submitted = decoded.signal;
        self.session.fresh = false;
        let origin = sps.origin();
        dpb.end(sps, &header, order, slot);
        self.dpb = dpb;

        let copied = Link {
            wait: self.submitted,
            signal: self.submitted + 1,
            ..decoded
        };
        let submission = device.copy_picture(&self.session, slot, origin, &targets, copied)?;
        self.submitted = copied.signal;
        Ok(submission)
    }

    /// Frees everything. The GPU must be done with it.
    fn destroy(self, device: &VulkanDevice, lane: &VideoLane) {
        self.uploads.destroy(device);
        self.session.destroy(device, lane);
        unsafe { device.inner.device.destroy_semaphore(self.timeline, None) };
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
        let caps = match codec {
            VideoCodec::H264 => Caps::query(self, lane, HIGH)?,
            _ => return None,
        };
        Some(VideoDecodeCaps::new(caps.max.width, caps.max.height))
    }

    pub(super) fn create_video_decoder_impl(
        &self,
        codec: VideoCodec,
        units: &[&[u8]],
    ) -> Result<VideoDecoderHandle> {
        let lane = self.video_lane()?;
        if codec != VideoCodec::H264 {
            return Err(GpuError::Unsupported(format!("decoding {codec:?}")));
        }
        let decoder = Arc::new(Mutex::new(Some(Decoder::new(self, lane, units)?)));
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
    ) -> Result<Submission> {
        let lane = self.video_lane()?;
        let decoder = self.video_decoder(handle)?;
        let mut decoder = decoder.lock().unwrap();
        let decoder = decoder.as_mut().ok_or_else(destroyed)?;
        decoder.decode(self, lane, units, planes)
    }

    pub(super) fn reset_video_decoder_impl(&self, handle: VideoDecoderHandle) -> Result<()> {
        let decoder = self.video_decoder(handle)?;
        let mut decoder = decoder.lock().unwrap();
        decoder.as_mut().ok_or_else(destroyed)?.dpb = Dpb::default();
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
