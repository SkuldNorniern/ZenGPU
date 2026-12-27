//! H.264 with VideoToolbox.

use core_foundation::base::{CFAllocatorRef, CFTypeRef, kCFAllocatorDefault};
use zengpu_video::h264::{ParameterSets, SliceHeader, slices};

use super::*;

pub(super) const BUILT: bool = true;

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        allocator: CFAllocatorRef,
        count: usize,
        sets: *const *const u8,
        sizes: *const usize,
        length_bytes: i32,
        format: *mut CFTypeRef,
    ) -> ffi::Status;
}

/// The bytes of a slice's length before it.
const LENGTH_BYTES: usize = 4;

/// One stream's decoder.
pub(super) struct Decoder {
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

impl Decoder {
    pub(super) fn new(units: &[&[u8]]) -> Result<Self> {
        let mut sets = ParameterSets::default();
        sets.update(units)?;
        let active = sets.sequences.keys().next().copied().unwrap_or_default();
        let session = Session::new(format(&sets, active)?)?;
        Ok(Self {
            sets,
            active,
            session,
            outdated: false,
            waiting: true,
            failed: false,
        })
    }

    pub(super) fn info(&self) -> Result<VideoInfo> {
        let sps = self.sets.sequences.get(&self.active);
        let sps = sps.ok_or_else(|| GpuError::Video("no H.264 sequence parameter set".into()))?;
        Ok(sps.info())
    }

    pub(super) fn reset(&mut self) {
        self.waiting = true;
    }

    /// Takes the parameter sets among `units` in, and those of the picture `header` starts.
    fn prepare(&mut self, units: &[&[u8]], slice: &[u8]) -> Result<SliceHeader> {
        self.outdated |= self.sets.update(units)?;
        let header = SliceHeader::read(slice, &self.sets)?;
        let (sps, _) = self.sets.of(header.pps)?;
        let restart = self.failed && header.is_idr();
        if self.outdated || sps.id != self.active || restart {
            let format = format(&self.sets, sps.id)?;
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

    pub(super) fn decode(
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
        // each slice after its length, as VideoToolbox takes them
        let mut data = Vec::with_capacity(all.iter().map(|s| s.len() + LENGTH_BYTES).sum());
        for slice in all {
            let read = SliceHeader::read(slice, &self.sets)?;
            if read.redundant == 0 {
                header.intra &= read.intra;
                let len = u32::try_from(slice.len());
                let len = len.map_err(|_| GpuError::Video("slice too long".into()))?;
                data.extend_from_slice(&len.to_be_bytes());
                data.extend_from_slice(slice);
            }
        }
        if self.waiting && !header.intra {
            return Err(GpuError::Video("no H.264 reference to predict from".into()));
        }
        let image = self.session.decode(&data);
        // after an error it may be of no use any more
        self.failed |= image.is_err();
        self.waiting = image.is_err();
        let image = image?;

        let (sps, _) = self.sets.of(header.pps)?;
        // the image has the visible part, or on some systems all of the picture
        let size = image_size(&image);
        let origin = if size == (info.width, info.height) {
            (0, 0)
        } else if size == sps.coded() {
            sps.origin()
        } else {
            return Err(wrong_size(size, info));
        };
        device.copy_image(unit, image, size, origin, info, targets)
    }
}

/// The format of pictures that use the sequence set `active`.
fn format(sets: &ParameterSets, active: u8) -> Result<Format> {
    let sps = sets.sequences.get(&active);
    let sps = sps.ok_or_else(|| GpuError::Video("no H.264 sequence parameter set".into()))?;
    // the size comes from the first one
    let units: Vec<&[u8]> = sets.units(active).collect();
    let starts: Vec<*const u8> = units.iter().map(|unit| unit.as_ptr()).collect();
    let sizes: Vec<usize> = units.iter().map(|unit| unit.len()).collect();
    // SAFETY: as many starts and sizes as units, which outlive the call.
    let description = create(|made| unsafe {
        CMVideoFormatDescriptionCreateFromH264ParameterSets(
            kCFAllocatorDefault,
            units.len(),
            starts.as_ptr(),
            sizes.as_ptr(),
            LENGTH_BYTES as i32,
            made,
        )
    });
    Format::new("H.264", description, sps.info())
}
