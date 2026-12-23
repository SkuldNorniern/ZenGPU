//! Sequence and picture parameter sets.

use std::collections::BTreeMap;

use zengpu_hal::{Result, VideoInfo, VideoMatrix};

use super::bits::Bits;
use super::{damaged, nal, unit_type, unsupported};

/// Profiles whose sequence sets name a chroma format, bit depths and scaling lists.
const WITH_CHROMA_FORMAT: [u8; 13] = [100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135];

/// Scaling lists as written. A list neither present nor default falls back, which the driver does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScalingLists {
    pub(crate) present: u16,
    pub(crate) default: u16,
    pub(crate) small: [[u8; 16]; 6],
    pub(crate) large: [[u8; 64]; 6],
}

impl ScalingLists {
    /// The first `count` lists: six of 4x4, then those of 8x8.
    fn read(bits: &mut Bits, count: usize) -> Result<Self> {
        let mut lists = Self {
            present: 0,
            default: 0,
            small: [[16; 16]; 6],
            large: [[16; 64]; 6],
        };
        for index in 0..count {
            if !bits.bit()? {
                continue;
            }
            lists.present |= 1 << index;
            let list: &mut [u8] = match index.checked_sub(6) {
                None => &mut lists.small[index],
                Some(large) => &mut lists.large[large],
            };
            if read_list(bits, list)? {
                lists.default |= 1 << index;
            }
        }
        Ok(lists)
    }
}

/// Whether the list is the default one.
fn read_list(bits: &mut Bits, list: &mut [u8]) -> Result<bool> {
    let (mut last, mut next) = (8, 8);
    for (index, value) in list.iter_mut().enumerate() {
        if next != 0 {
            next = (last + bits.se()?).rem_euclid(256);
            if index == 0 && next == 0 {
                return Ok(true);
            }
        }
        if next != 0 {
            last = next;
        }
        *value = last as u8;
    }
    Ok(false)
}

/// How a picture's place in output order is coded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PicOrder {
    Lsb {
        log2_max: u32,
    },
    Cycle {
        delta_always_zero: bool,
        non_ref: i32,
        top_to_bottom: i32,
        refs: Vec<i32>,
    },
    DecodeOrder,
}

/// A sequence parameter set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Sps {
    pub(crate) id: u8,
    pub(crate) profile: u8,
    /// `constraint_set0_flag` in bit 0, up to `constraint_set5_flag`.
    pub(crate) constraints: u8,
    pub(crate) level: u8,
    pub(crate) lossless: bool,
    pub(crate) scaling: Option<ScalingLists>,
    pub(crate) log2_max_frame_num: u32,
    pub(crate) pic_order: PicOrder,
    pub(crate) max_refs: u8,
    pub(crate) gaps_allowed: bool,
    pub(crate) width_mbs: u32,
    pub(crate) height_mbs: u32,
    pub(crate) direct_8x8: bool,
    /// Left, right, top and bottom, in chroma samples.
    pub(crate) crop: Option<[u32; 4]>,
    full_range: bool,
    matrix: VideoMatrix,
}

impl Sps {
    fn read(unit: &[u8]) -> Result<Self> {
        let mut bits = Bits::new(unit, "sequence parameter set");
        let profile = bits.bits(8)? as u8;
        let constraints = (bits.bits(8)? as u8).reverse_bits() & 63;
        let level = bits.bits(8)? as u8;
        let id = bits.ue8(31)?;
        let mut lossless = false;
        let mut scaling = None;
        if WITH_CHROMA_FORMAT.contains(&profile) {
            if bits.ue()? != 1 {
                return Err(unsupported("chroma other than 4:2:0"));
            }
            if bits.ue()? != 0 || bits.ue()? != 0 {
                return Err(unsupported("of more than 8 bits"));
            }
            lossless = bits.bit()?;
            if bits.bit()? {
                scaling = Some(ScalingLists::read(&mut bits, 8)?);
            }
        }
        let log2_max_frame_num = bits.ue_max(12)? + 4;
        let pic_order = read_pic_order(&mut bits)?;
        let max_refs = bits.ue8(16)?;
        let gaps_allowed = bits.bit()?;
        let width_mbs = bits.ue_max(MAX_MBS - 1)? + 1;
        let height_mbs = bits.ue_max(MAX_MBS - 1)? + 1;
        if !bits.bit()? {
            return Err(unsupported("interlaced video"));
        }
        let direct_8x8 = bits.bit()?;
        let crop = if bits.bit()? {
            Some([bits.ue()?, bits.ue()?, bits.ue()?, bits.ue()?])
        } else {
            None
        };
        let (full_range, matrix) = if bits.bit()? {
            read_color(&mut bits)?
        } else {
            (false, VideoMatrix::Unspecified)
        };
        let sps = Self {
            id,
            profile,
            constraints,
            level,
            lossless,
            scaling,
            log2_max_frame_num,
            pic_order,
            max_refs,
            gaps_allowed,
            width_mbs,
            height_mbs,
            direct_8x8,
            crop,
            full_range,
            matrix,
        };
        sps.visible().ok_or_else(|| damaged("cropping"))?;
        Ok(sps)
    }

    /// Width and height of the coded picture.
    pub(crate) fn coded(&self) -> (u32, u32) {
        (self.width_mbs * 16, self.height_mbs * 16)
    }

    /// Left, top, width and height of the visible part, `None` when nothing is left of it.
    fn visible(&self) -> Option<[u32; 4]> {
        let (width, height) = self.coded();
        let [left, right, top, bottom] = self.crop.unwrap_or_default();
        let across = left.checked_add(right)?.checked_mul(2)?;
        let down = top.checked_add(bottom)?.checked_mul(2)?;
        let width = width.checked_sub(across).filter(|&width| width > 0)?;
        let height = height.checked_sub(down).filter(|&height| height > 0)?;
        Some([left * 2, top * 2, width, height])
    }

    /// Left and top of the visible part.
    pub(crate) fn origin(&self) -> (u32, u32) {
        let [left, top, ..] = self.visible().unwrap_or_default();
        (left, top)
    }

    pub(crate) fn info(&self) -> VideoInfo {
        let [.., width, height] = self.visible().unwrap_or_default();
        VideoInfo::new((width, height), self.matrix, self.full_range)
    }
}

/// The largest side of any level, in macroblocks, with room to spare.
const MAX_MBS: u32 = 1024;

fn read_pic_order(bits: &mut Bits) -> Result<PicOrder> {
    Ok(match bits.ue_max(2)? {
        0 => PicOrder::Lsb {
            log2_max: bits.ue_max(12)? + 4,
        },
        1 => {
            let delta_always_zero = bits.bit()?;
            let non_ref = bits.se()?;
            let top_to_bottom = bits.se()?;
            let count = bits.ue_max(255)?;
            PicOrder::Cycle {
                delta_always_zero,
                non_ref,
                top_to_bottom,
                refs: (0..count).map(|_| bits.se()).collect::<Result<_>>()?,
            }
        }
        _ => PicOrder::DecodeOrder,
    })
}

/// The start of the usability information, up to the colours: whether samples use the full range,
/// and the matrix.
fn read_color(bits: &mut Bits) -> Result<(bool, VideoMatrix)> {
    const EXTENDED_SAR: u32 = 255;
    if bits.bit()? && bits.bits(8)? == EXTENDED_SAR {
        bits.bits(32)?;
    }
    if bits.bit()? {
        bits.bit()?;
    }
    if !bits.bit()? {
        return Ok((false, VideoMatrix::Unspecified));
    }
    bits.bits(3)?;
    let full_range = bits.bit()?;
    if !bits.bit()? {
        return Ok((full_range, VideoMatrix::Unspecified));
    }
    bits.bits(16)?;
    let matrix = match bits.bits(8)? {
        1 => VideoMatrix::Bt709,
        5 | 6 => VideoMatrix::Bt601,
        9 => VideoMatrix::Bt2020,
        _ => VideoMatrix::Unspecified,
    };
    Ok((full_range, matrix))
}

/// A picture parameter set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Pps {
    pub(crate) id: u8,
    pub(crate) sps: u8,
    pub(crate) cabac: bool,
    /// Whether slices carry the picture order of the bottom field.
    pub(crate) bottom_order: bool,
    /// Entries of the two reference lists when a slice does not tell, less one.
    pub(crate) list_sizes: [u8; 2],
    pub(crate) weighted: bool,
    pub(crate) weighted_bi: u8,
    pub(crate) init_qp: i8,
    pub(crate) init_qs: i8,
    pub(crate) chroma_qp: [i8; 2],
    pub(crate) deblocking_control: bool,
    pub(crate) constrained_intra: bool,
    pub(crate) redundant: bool,
    pub(crate) transform_8x8: bool,
    pub(crate) scaling: Option<ScalingLists>,
}

impl Pps {
    fn read(unit: &[u8]) -> Result<Self> {
        let mut bits = Bits::new(unit, "picture parameter set");
        let id = bits.ue8(255)?;
        let sps = bits.ue8(31)?;
        let cabac = bits.bit()?;
        let bottom_order = bits.bit()?;
        if bits.ue()? != 0 {
            return Err(unsupported("slice groups"));
        }
        let mut pps = Self {
            id,
            sps,
            cabac,
            bottom_order,
            list_sizes: [bits.ue8(31)?, bits.ue8(31)?],
            weighted: bits.bit()?,
            weighted_bi: bits.bits(2)? as u8,
            init_qp: bits.se8()?,
            init_qs: bits.se8()?,
            chroma_qp: [bits.se8()?; 2],
            deblocking_control: bits.bit()?,
            constrained_intra: bits.bit()?,
            redundant: bits.bit()?,
            transform_8x8: false,
            scaling: None,
        };
        if bits.has_more() {
            pps.transform_8x8 = bits.bit()?;
            if bits.bit()? {
                let large = if pps.transform_8x8 { 2 } else { 0 };
                pps.scaling = Some(ScalingLists::read(&mut bits, 6 + large)?);
            }
            pps.chroma_qp[1] = bits.se8()?;
        }
        Ok(pps)
    }
}

/// The parameter sets a stream has sent so far, by id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ParameterSets {
    pub(crate) sequences: BTreeMap<u8, Sps>,
    pub(crate) pictures: BTreeMap<u8, Pps>,
}

impl ParameterSets {
    /// Takes the sets among `units` in, and tells whether that changed anything.
    pub(crate) fn update(&mut self, units: &[&[u8]]) -> Result<bool> {
        let mut changed = false;
        for unit in units {
            match unit_type(unit) {
                nal::SPS => {
                    let sps = Sps::read(unit)?;
                    changed |= self.sequences.get(&sps.id) != Some(&sps);
                    self.sequences.insert(sps.id, sps);
                }
                nal::PPS => {
                    let pps = Pps::read(unit)?;
                    changed |= self.pictures.get(&pps.id) != Some(&pps);
                    self.pictures.insert(pps.id, pps);
                }
                _ => {}
            }
        }
        Ok(changed)
    }

    /// The picture set `id` and its sequence set.
    pub(crate) fn of(&self, id: u8) -> Result<(&Sps, &Pps)> {
        let pps = self.pictures.get(&id);
        let pps = pps.ok_or_else(|| damaged("stream: no such picture parameter set"))?;
        let sps = self.sequences.get(&pps.sps);
        let sps = sps.ok_or_else(|| damaged("stream: no such sequence parameter set"))?;
        Ok((sps, pps))
    }
}
