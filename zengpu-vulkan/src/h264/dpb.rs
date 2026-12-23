//! The reference pictures a stream keeps, and the place of each picture in output order.

use zengpu_hal::Result;

use super::damaged;
use super::params::{PicOrder, Sps};
use super::slice::{Mark, Marking, SliceHeader};

/// A picture kept for reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reference {
    /// Where its samples are, `None` for one the stream skipped.
    pub(crate) slot: Option<usize>,
    pub(crate) frame_num: u32,
    /// The index of a long-term one.
    pub(crate) long: Option<u32>,
    /// Picture order of the top and bottom field.
    pub(crate) order: [i32; 2],
}

/// Where the last picture and the last reference left off.
#[derive(Clone, Copy, Debug, Default)]
struct Last {
    ref_frame_num: u32,
    frame_num: u32,
    frame_num_offset: i32,
    order_msb: i32,
    order_lsb: i32,
}

/// The decoded picture buffer.
#[derive(Clone, Debug, Default)]
pub(crate) struct Dpb {
    refs: Vec<Reference>,
    last: Last,
    /// Whether a key frame came yet.
    started: bool,
}

impl Dpb {
    /// The pictures the next one may be predicted from.
    pub(crate) fn references(&self) -> &[Reference] {
        &self.refs
    }

    /// The first of the `count` slots no reference is in.
    pub(crate) fn free_slot(&self, count: usize) -> Option<usize> {
        (0..count).find(|&slot| self.refs.iter().all(|r| r.slot != Some(slot)))
    }

    /// Prepares for the picture of `header` and gives its picture order.
    pub(crate) fn begin(&mut self, sps: &Sps, header: &SliceHeader) -> Result<[i32; 2]> {
        if header.is_idr() {
            *self = Self {
                started: true,
                ..Self::default()
            };
        } else if !self.started {
            // recovery from any other picture: predicted from what is not there
            if !header.intra {
                return Err(damaged("stream: no key frame yet"));
            }
            self.started = true;
            self.last.ref_frame_num = header.frame_num;
        }
        self.fill_gap(sps, header.frame_num);
        self.order(sps, header)
    }

    /// Frame numbers left out count as references that hold nothing.
    fn fill_gap(&mut self, sps: &Sps, frame_num: u32) {
        let max = 1 << sps.log2_max_frame_num;
        if frame_num == self.last.ref_frame_num {
            return;
        }
        let missing = (frame_num + max - self.last.ref_frame_num - 1) % max;
        // more than fit would only push each other out
        for back in (1..=missing.min(u32::from(sps.max_refs))).rev() {
            let skipped = (frame_num + max - back) % max;
            self.slide(sps, skipped);
            self.refs.push(Reference {
                slot: None,
                frame_num: skipped,
                long: None,
                order: [0; 2],
            });
            self.advance_offset(max, skipped);
            self.last.ref_frame_num = skipped;
        }
    }

    /// The offset of frame numbers once `frame_num` is the last one.
    fn advance_offset(&mut self, max: u32, frame_num: u32) -> i32 {
        if self.last.frame_num > frame_num {
            self.last.frame_num_offset = self.last.frame_num_offset.wrapping_add(max as i32);
        }
        self.last.frame_num = frame_num;
        self.last.frame_num_offset
    }

    fn order(&mut self, sps: &Sps, header: &SliceHeader) -> Result<[i32; 2]> {
        let deltas = header.order_deltas;
        let offset = self.advance_offset(1 << sps.log2_max_frame_num, header.frame_num);
        let number = offset.wrapping_add(header.frame_num as i32);
        let order = match &sps.pic_order {
            PicOrder::Lsb { log2_max } => {
                let (max, lsb) = (1_i32 << log2_max, header.order_lsb as i32);
                let Last {
                    order_msb,
                    order_lsb,
                    ..
                } = self.last;
                let msb = if lsb < order_lsb && order_lsb - lsb >= max / 2 {
                    order_msb.checked_add(max)
                } else if lsb > order_lsb && lsb - order_lsb > max / 2 {
                    order_msb.checked_sub(max)
                } else {
                    Some(order_msb)
                };
                let msb = msb.ok_or_else(|| damaged("picture order"))?;
                if header.is_reference() {
                    self.last.order_msb = msb;
                    self.last.order_lsb = lsb;
                }
                let top = msb.wrapping_add(lsb);
                [top, top.wrapping_add(deltas[0])]
            }
            PicOrder::Cycle {
                non_ref,
                top_to_bottom,
                refs,
                ..
            } => {
                let top = cycle_order(refs, number, header.is_reference(), *non_ref)
                    .wrapping_add(deltas[0]);
                [
                    top,
                    top.wrapping_add(*top_to_bottom).wrapping_add(deltas[1]),
                ]
            }
            PicOrder::DecodeOrder => {
                let order = number.wrapping_mul(2);
                [order - i32::from(!header.is_reference()); 2]
            }
        };
        Ok(order)
    }

    /// Takes the picture in as the stream marks it. `slot` is where it was decoded to.
    pub(crate) fn end(&mut self, sps: &Sps, header: &SliceHeader, order: [i32; 2], slot: usize) {
        let mut picture = Reference {
            slot: Some(slot),
            frame_num: header.frame_num,
            long: None,
            order,
        };
        match &header.marking {
            Marking::None => return,
            Marking::Refresh { long } => picture.long = long.then_some(0),
            Marking::Sliding => self.slide(sps, header.frame_num),
            Marking::Adaptive(marks) => {
                for &mark in marks {
                    self.mark(sps, header.frame_num, mark, &mut picture);
                }
                // a stream that keeps too many anyway
                if self.refs.len() >= usize::from(sps.max_refs.max(1)) {
                    self.slide(sps, header.frame_num);
                }
            }
        }
        self.last.ref_frame_num = picture.frame_num;
        self.refs.push(picture);
    }

    fn mark(&mut self, sps: &Sps, frame_num: u32, mark: Mark, picture: &mut Reference) {
        let max = 1 << sps.log2_max_frame_num;
        let back = |diff: u32| (frame_num + max - (diff + 1) % max) % max;
        match mark {
            Mark::Drop(diff) => {
                let number = back(diff);
                self.refs
                    .retain(|r| r.long.is_some() || r.frame_num != number);
            }
            Mark::DropLong(index) => self.refs.retain(|r| r.long != Some(index)),
            Mark::MakeLong(diff, index) => {
                let number = back(diff);
                self.refs.retain(|r| r.long != Some(index));
                let found = |r: &&mut Reference| r.long.is_none() && r.frame_num == number;
                if let Some(reference) = self.refs.iter_mut().find(found) {
                    reference.long = Some(index);
                }
            }
            Mark::LimitLong(count) => self.refs.retain(|r| r.long.is_none_or(|i| i < count)),
            Mark::Reset => {
                self.refs.clear();
                let first = picture.order[0].min(picture.order[1]);
                picture.order = picture.order.map(|order| order.wrapping_sub(first));
                picture.frame_num = 0;
                self.last = Last {
                    order_lsb: picture.order[0],
                    ..Last::default()
                };
            }
            Mark::KeepLong(index) => {
                self.refs.retain(|r| r.long != Some(index));
                picture.long = Some(index);
            }
        }
    }

    /// Makes room for one more: the oldest short-term reference goes when all are taken.
    fn slide(&mut self, sps: &Sps, frame_num: u32) {
        let max = 1 << sps.log2_max_frame_num;
        while self.refs.len() >= usize::from(sps.max_refs.max(1)) {
            // how far back each one is, over the wrap of the numbers
            let age = |r: &Reference| (frame_num + max - r.frame_num) % max;
            let short = self
                .refs
                .iter()
                .enumerate()
                .filter(|(_, r)| r.long.is_none());
            let oldest = short.max_by_key(|(_, r)| age(r)).map(|(at, _)| at);
            self.refs.remove(oldest.unwrap_or(0));
        }
    }
}

/// The picture order of a cycle before the deltas of the slice (8.2.1.2).
fn cycle_order(refs: &[i32], number: i32, reference: bool, non_ref: i32) -> i32 {
    let len = refs.len() as i32;
    let count = if len == 0 { 0 } else { number };
    let count = if !reference && count > 0 {
        count - 1
    } else {
        count
    };
    let mut order = 0_i32;
    if count > 0 {
        let sum = refs
            .iter()
            .fold(0_i32, |sum, delta| sum.wrapping_add(*delta));
        let (cycles, at) = ((count - 1) / len, (count - 1) % len);
        order = cycles.wrapping_mul(sum);
        for delta in refs.iter().take(at as usize + 1) {
            order = order.wrapping_add(*delta);
        }
    }
    if reference {
        order
    } else {
        order.wrapping_add(non_ref)
    }
}
