//! H.264 decoding (`VK_KHR_video_decode_h264`).

use super::record::{Picture, Slot};
use super::*;
use headers::{StdPps, StdSps};
use zengpu_video::h264::{Dpb, ParameterSets, Reference, SliceHeader, Sps, slices};

mod headers;

const START_CODE: &[u8] = &[0, 0, 1];

/// One stream's decoder.
pub(in crate::device) struct Decoder {
    sets: ParameterSets,
    /// The sequence set in use.
    active: u8,
    dpb: Dpb,
    engine: Engine,
    /// Whether the session has older parameter sets.
    outdated: bool,
}

fn shape(sps: &Sps) -> Shape {
    let (width, height) = sps.coded();
    let references = u32::from(sps.max_refs.max(1));
    Shape {
        profile: Profile::H264(sps.profile),
        extent: vk::Extent2D { width, height },
        // and the picture being decoded
        slots: references + 1,
        references,
        keeps_output: false,
    }
}

fn no_sequence() -> GpuError {
    GpuError::Video("no H.264 sequence parameter set".into())
}

impl Decoder {
    pub(super) fn new(device: &VulkanDevice, lane: &VideoLane, units: &[&[u8]]) -> Result<Self> {
        let mut sets = ParameterSets::default();
        sets.update(units)?;
        let sps = sets.sequences.values().next().ok_or_else(no_sequence)?;
        let active = sps.id;
        let session = Session::new(device, lane, shape(sps))?;
        Ok(Self {
            sets,
            active,
            dpb: Dpb::default(),
            engine: Engine::new(device, lane, session)?,
            outdated: true,
        })
    }

    pub(super) fn info(&self) -> Result<VideoInfo> {
        let sps = self.sets.sequences.get(&self.active);
        Ok(sps.ok_or_else(no_sequence)?.info())
    }

    pub(super) fn engine(&self) -> &Engine {
        &self.engine
    }

    pub(super) fn into_engine(self) -> Engine {
        self.engine
    }

    pub(super) fn reset(&mut self) {
        self.dpb = Dpb::default();
    }

    /// Takes the parameter sets among `units` in, and those of the picture set `slice` names.
    fn prepare(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        units: &[&[u8]],
        slice: &[u8],
    ) -> Result<SliceHeader> {
        self.outdated |= self.sets.update(units)?;
        let header = SliceHeader::read(slice, &self.sets)?;
        let (sps, _) = self.sets.of(header.pps)?;
        if !self.engine.session.shape.holds(&shape(sps)) {
            // a new size or profile, which only a key frame can start
            if !header.is_idr() {
                return Err(GpuError::Video(
                    "H.264 format change off a key frame".into(),
                ));
            }
            let session = Session::new(device, lane, shape(sps))?;
            self.engine.replace(device, lane, session)?;
            self.dpb = Dpb::default();
            self.outdated = true;
        }
        if self.outdated {
            self.engine.wait(device)?;
            set_parameters(device, lane, &mut self.engine.session, &self.sets)?;
            self.outdated = false;
        }
        self.active = sps.id;
        Ok(header)
    }

    pub(super) fn decode(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        units: &[&[u8]],
        planes: VideoPlanes,
    ) -> Result<Submission> {
        let all = slices(units)?;
        let mut header = self.prepare(device, lane, units, all[0])?;
        let (sps, _) = self.sets.of(header.pps)?;
        let targets = device.video_targets(planes, sps.info())?;

        let mut primary = Vec::with_capacity(2 * all.len());
        let mut offsets = Vec::with_capacity(all.len());
        let mut at = 0;
        for unit in all {
            let slice = SliceHeader::read(unit, &self.sets)?;
            if slice.redundant == 0 {
                header.intra &= slice.intra;
                primary.extend([START_CODE, unit]);
                offsets.push(at as u32);
                at += START_CODE.len() + unit.len();
            }
        }
        // a picture that fails leaves the references as they were
        let mut dpb = self.dpb.clone();
        let order = dpb.begin(sps, &header)?;
        let slot = dpb.free_slot(self.engine.session.shape.slots as usize);
        let slot = slot.ok_or_else(|| GpuError::Video("no free H.264 reference".into()))?;
        if !header.intra && dpb.references().iter().all(|r| r.slot.is_none()) {
            return Err(GpuError::Video("no H.264 reference to predict from".into()));
        }
        let extent = self.engine.session.shape.extent;
        let own = headers::reference(&Reference {
            slot: Some(slot),
            frame_num: header.frame_num,
            long: None,
            order,
        });
        let own = vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(&own);
        let held: Vec<_> = dpb
            .references()
            .iter()
            .filter_map(|r| Some((r.slot?, headers::reference(r))))
            .collect();
        let infos: Vec<_> = held
            .iter()
            .map(|(_, info)| vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(info))
            .collect();
        let references: Vec<_> = held
            .iter()
            .zip(&infos)
            .map(|((slot, _), info)| Slot::new(*slot, extent).with(info))
            .collect();
        let std = headers::picture(&header, sps.id, order);
        let info = vk::VideoDecodeH264PictureInfoKHR::default()
            .std_picture_info(&std)
            .slice_offsets(&offsets);
        let picture = Picture {
            setup: Slot::new(slot, extent).with(&own),
            references: &references,
            info: (&raw const info).cast(),
        };
        self.engine.decode(device, lane, &primary, &picture)?;
        let origin = sps.origin();
        dpb.end(sps, &header, order, slot);
        self.dpb = dpb;
        self.engine.show(device, slot, origin, &targets)
    }
}

/// Hands the driver all of `sets`. The GPU must be done with the ones before.
fn set_parameters(
    device: &VulkanDevice,
    lane: &VideoLane,
    session: &mut Session,
    sets: &ParameterSets,
) -> Result<()> {
    let sequences: Vec<StdSps> = sets.sequences.values().map(StdSps::new).collect();
    // one that names a sequence set not sent yet has to wait
    let known = sets.pictures.values();
    let known = known.filter(|pps| sets.sequences.contains_key(&pps.sps));
    let pictures: Vec<StdPps> = known.map(StdPps::new).collect();
    let sps: Vec<_> = sequences.iter().map(|sps| sps.set).collect();
    let pps: Vec<_> = pictures.iter().map(|pps| pps.set).collect();
    let add = vk::VideoDecodeH264SessionParametersAddInfoKHR::default()
        .std_sp_ss(&sps)
        .std_pp_ss(&pps);
    let mut h264 = vk::VideoDecodeH264SessionParametersCreateInfoKHR::default()
        .max_std_sps_count(sps.len() as u32)
        .max_std_pps_count(pps.len() as u32)
        .parameters_add_info(&add);
    let info = vk::VideoSessionParametersCreateInfoKHR::default()
        .video_session(session.handle)
        .push_next(&mut h264);
    let mut made = vk::VideoSessionParametersKHR::null();
    let create = lane.coding.fp().create_video_session_parameters_khr;
    unsafe { create(device.inner.device.handle(), &info, null(), &mut made) }
        .result()
        .map_err(|e| map_vk_err("vkCreateVideoSessionParametersKHR", e))?;
    session.drop_parameters(device, lane);
    session.parameters = made;
    Ok(())
}
