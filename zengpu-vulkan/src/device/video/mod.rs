//! H.264 decoding on the video queue (`VK_KHR_video_decode_h264`).
//!
//! A picture is decoded on the video queue into an image only that queue writes, then copied into
//! the caller's textures on the main one. A timeline semaphore keeps the two in turn.

use super::*;
use crate::barrier;
use crate::h264::{Dpb, ParameterSets, SliceHeader, nal, unit_type};
use zengpu_hal::{VideoCodec, VideoDecodeCaps, VideoDecoderHandle, VideoInfo, VideoPlanes};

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
        if units
            .iter()
            .any(|unit| nal::PARTITIONS.contains(&unit_type(unit)))
        {
            return Err(GpuError::Unsupported("H.264 data partitions".into()));
        }
        let is_slice = |unit: &&&[u8]| matches!(unit_type(unit), nal::SLICE | nal::IDR_SLICE);
        let first = units.iter().find(is_slice);
        let first = first.ok_or_else(|| GpuError::Video("no picture in the units".into()))?;
        let mut header = self.prepare(device, lane, units, first)?;
        let (sps, _) = self.sets.of(header.pps)?;
        let targets = device.video_targets(planes, sps)?;

        let mut slices = Vec::with_capacity(units.len());
        for unit in units.iter().filter(is_slice) {
            let slice = SliceHeader::read(unit, &self.sets)?;
            if slice.redundant == 0 {
                header.intra &= slice.intra;
                slices.push(*unit);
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
        upload.fill(device, &self.session, &slices)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use zengpu_hal::{AdapterRequest, GpuInstance, TextureRead, TextureRegion};

    use crate::instance::VulkanInstance;

    /// Writes the bits of a NAL unit.
    struct Unit {
        bytes: Vec<u8>,
        free: u32,
    }

    impl Unit {
        fn new(first: u8) -> Self {
            Self {
                bytes: vec![first],
                free: 0,
            }
        }

        fn bits(mut self, count: u32, value: u32) -> Self {
            for at in (0..count).rev() {
                if self.free == 0 {
                    self.bytes.push(0);
                    self.free = 8;
                }
                self.free -= 1;
                let last = self.bytes.last_mut().unwrap();
                *last |= ((value >> at & 1) as u8) << self.free;
            }
            self
        }

        fn codes(self, values: &[u32]) -> Self {
            values.iter().fold(self, |unit, value| {
                unit.bits(2 * (value + 1).ilog2() + 1, value + 1)
            })
        }

        fn samples(mut self, samples: impl Iterator<Item = u8>) -> Self {
            self.bytes.extend(samples);
            self.free = 0;
            self
        }

        fn end(self) -> Vec<u8> {
            self.bits(1, 1).bytes
        }
    }

    /// Macroblocks across and down.
    const MBS: (usize, usize) = (4, 3);
    /// The visible picture: two pixels cut off on the right and at the bottom.
    const SIZE: (u32, u32) = (62, 46);

    fn luma(x: usize, y: usize) -> u8 {
        (1 + (x * 3 + y * 5) % 250) as u8
    }

    fn chroma(plane: usize, x: usize, y: usize) -> u8 {
        (1 + (x * 7 + y * 2 + plane * 90) % 250) as u8
    }

    fn sequence() -> Vec<u8> {
        // Baseline, level 3, picture order as decoded, one reference
        Unit::new(0x67)
            .bits(24, 0x42_c0_1e)
            .codes(&[0, 0, 2, 1])
            .bits(1, 0)
            .codes(&[MBS.0 as u32 - 1, MBS.1 as u32 - 1])
            .bits(3, 0b111)
            .codes(&[0, 1, 0, 1])
            .bits(1, 0)
            .end()
    }

    fn picture_set() -> Vec<u8> {
        Unit::new(0x68)
            .codes(&[0, 0])
            .bits(2, 0)
            .codes(&[0, 0, 0])
            .bits(3, 0)
            .codes(&[0, 0, 0])
            .bits(3, 0b100)
            .end()
    }

    /// A key frame whose samples are stored as they are.
    fn key_frame() -> Vec<u8> {
        let mut unit = Unit::new(0x65)
            .codes(&[0, 7, 0])
            .bits(4, 0)
            .codes(&[0])
            .bits(2, 0)
            .codes(&[0, 1]);
        for mb in 0..MBS.0 * MBS.1 {
            let (x, y) = (mb % MBS.0 * 16, mb / MBS.0 * 16);
            let lumas = (0..256).map(|i| luma(x + i % 16, y + i / 16));
            let chromas = (0..128).map(|i| chroma(i / 64, x / 2 + i % 8, y / 2 + i % 64 / 8));
            unit = unit.codes(&[25]).samples(lumas.chain(chromas));
        }
        unit.end()
    }

    /// A picture that repeats the one before.
    fn repeat() -> Vec<u8> {
        Unit::new(0x41)
            .codes(&[0, 5, 0])
            .bits(4, 1)
            .bits(3, 0)
            .codes(&[0, 1, (MBS.0 * MBS.1) as u32])
            .end()
    }

    fn plane(dev: &dyn GpuDevice, format: Format, (width, height): (u32, u32)) -> TextureHandle {
        dev.create_texture(TextureDesc {
            width,
            height,
            depth: 1,
            format,
            usage: TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        })
        .unwrap()
    }

    fn assert_picture(dev: &dyn GpuDevice, planes: VideoPlanes, info: VideoInfo) {
        let (width, height) = info.chroma_size();
        let read = dev
            .read_textures(&[
                TextureRead::new(
                    planes.luma,
                    TextureRegion::rect(0, 0, info.width, info.height),
                ),
                TextureRead::new(planes.chroma, TextureRegion::rect(0, 0, width, height)),
            ])
            .unwrap();
        read.wait(Duration::from_secs(10)).unwrap();
        let mut found = vec![0; (info.width * info.height) as usize];
        read.read_into(0, &mut found).unwrap();
        let wide = info.width as usize;
        for (at, &sample) in found.iter().enumerate() {
            assert_eq!(sample, luma(at % wide, at / wide), "luma {at}");
        }
        let mut found = vec![0; (2 * width * height) as usize];
        read.read_into(1, &mut found).unwrap();
        let wide = width as usize;
        for (at, pair) in found.chunks(2).enumerate() {
            let (x, y) = (at % wide, at / wide);
            assert_eq!(pair, [chroma(0, x, y), chroma(1, x, y)], "chroma {at}");
        }
    }

    #[test]
    fn stored_samples_come_back_and_a_skipped_picture_repeats_them() {
        let _gpu = crate::test_gpu_lock();
        let Ok(instance) = VulkanInstance::new() else {
            return;
        };
        let Some(adapter) = instance.request_adapter(AdapterRequest::default()) else {
            return;
        };
        let request = DeviceRequest {
            required: Features::VIDEO_DECODE,
            ..DeviceRequest::default()
        };
        // not every GPU decodes video
        let Ok(dev) = adapter.open(request) else {
            return;
        };
        let dev = dev.as_ref();
        let (sps, pps, key, repeat) = (sequence(), picture_set(), key_frame(), repeat());
        let decoder = dev
            .create_video_decoder(VideoCodec::H264, &[&sps, &pps])
            .unwrap();
        let info = dev.video_info(decoder).unwrap();
        assert_eq!((info.width, info.height), SIZE);
        let make = || VideoPlanes {
            luma: plane(dev, Format::R8Unorm, SIZE),
            chroma: plane(dev, Format::Rg8Unorm, info.chroma_size()),
        };
        let (first, second) = (make(), make());

        // nothing to predict from yet
        assert!(dev.decode_video(decoder, &[&repeat], first).is_err());
        dev.decode_video(decoder, &[&sps, &pps, &key], first)
            .unwrap();
        dev.decode_video(decoder, &[&repeat], second).unwrap();
        assert_picture(dev, first, info);
        assert_picture(dev, second, info);

        dev.reset_video_decoder(decoder).unwrap();
        assert!(dev.decode_video(decoder, &[&repeat], first).is_err());
        dev.destroy_video_decoder(decoder);
        assert!(dev.decode_video(decoder, &[&key], first).is_err());
        for planes in [first, second] {
            dev.destroy_texture(planes.luma);
            dev.destroy_texture(planes.chroma);
        }
    }
}
