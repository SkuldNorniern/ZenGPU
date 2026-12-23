//! Which references a frame is predicted from (5.9.2, 5.9.22 and 7.8).

use zengpu_hal::Result;

use super::super::bits::Bits;
use super::super::damaged;
use super::super::sequence::{FrameIds, Sequence};
use super::{Context, FrameHeader};

/// Places of the names.
const LAST: usize = 0;
const GOLDEN: usize = 3;
const BACKWARD: usize = 4;
const ALTERNATE2: usize = 5;
const ALTERNATE: usize = 6;

pub(super) fn read(
    bits: &mut Bits<'_>,
    header: &mut FrameHeader,
    context: &Context<'_>,
) -> Result<()> {
    let sequence = context.sequence;
    header.short_signaling = sequence.order_hint_bits > 0 && bits.flag()?;
    if header.short_signaling {
        let (last, golden) = (bits.bits(3)? as usize, bits.bits(3)? as usize);
        header.references = deduced(header.order_hint, last, golden, context)?;
    }
    for name in 0..header.references.len() {
        if !header.short_signaling {
            header.references[name] = bits.bits(3)? as usize;
        }
        if let Some(ids) = sequence.frame_ids {
            header.expected_ids[name] = expected_id(bits, header.id, ids)?;
        }
    }
    for (name, at) in header.references.into_iter().enumerate() {
        let hint = context.reference(at)?.order_hint;
        header.order_hints[name] = hint;
        let later = sequence.distance(hint, header.order_hint) > 0;
        header.sign_bias |= u8::from(later) << (name + 1);
    }
    Ok(())
}

fn expected_id(bits: &mut Bits<'_>, id: u32, ids: FrameIds) -> Result<u32> {
    let back = bits.bits(ids.delta_bits.into())? + 1;
    Ok(id.wrapping_sub(back) & ((1 << ids.bits()) - 1))
}

/// How far the references are from a frame, and which have a name.
struct Candidates {
    distances: [i32; 8],
    used: [bool; 8],
}

impl Candidates {
    /// Those without a name.
    fn free(&self) -> impl Iterator<Item = usize> {
        (0..8).filter(|&at| !self.used[at])
    }

    fn take(&mut self, at: Option<usize>) -> Option<usize> {
        if let Some(at) = at {
            self.used[at] = true;
        }
        at
    }

    /// The nearest one before the frame, the last of several.
    fn before(&mut self) -> Option<usize> {
        let before = self.free().filter(|&at| self.distances[at] < 0);
        self.take(before.max_by_key(|&at| self.distances[at]))
    }

    /// The nearest one not before the frame, the first of several.
    fn after(&mut self) -> Option<usize> {
        let after = self.free().filter(|&at| self.distances[at] >= 0);
        self.take(after.min_by_key(|&at| self.distances[at]))
    }

    /// The furthest one not before the frame, the last of several.
    fn furthest(&mut self) -> Option<usize> {
        let after = self.free().filter(|&at| self.distances[at] >= 0);
        self.take(after.max_by_key(|&at| self.distances[at]))
    }
}

/// The references of a frame that only tells two of them.
fn deduced(hint: u8, last: usize, golden: usize, context: &Context<'_>) -> Result<[usize; 7]> {
    let mut found = Candidates {
        distances: [0; 8],
        used: [false; 8],
    };
    for (at, distance) in found.distances.iter_mut().enumerate() {
        let reference = context.reference(at)?.order_hint;
        *distance = context.sequence.distance(reference, hint);
    }
    if found.distances[last] >= 0 || found.distances[golden] >= 0 {
        return Err(damaged("frame: references out of order"));
    }
    let mut names = [None; 7];
    names[LAST] = found.take(Some(last));
    names[GOLDEN] = found.take(Some(golden));
    names[ALTERNATE] = found.furthest();
    names[BACKWARD] = found.after();
    names[ALTERNATE2] = found.after();
    // what is left goes by age, the names before golden first
    for name in &mut names {
        if name.is_none() {
            *name = found.before();
        }
    }
    let oldest = (0..8).min_by_key(|&at| found.distances[at]).unwrap_or(last);
    Ok(names.map(|at| at.unwrap_or(oldest)))
}

/// The nearest references before and after the frame, or the two nearest before. By name from 1
/// up, the lower one first.
pub(super) fn skipped(header: &FrameHeader, sequence: &Sequence) -> Option<[u8; 2]> {
    let distances = header
        .order_hints
        .map(|hint| sequence.distance(hint, header.order_hint));
    // the first of several at one distance
    let before = |limit: i32| {
        let names = (0..7).rev().filter(|&name| distances[name] < limit);
        names.max_by_key(|&name| distances[name])
    };
    let forward = before(0)?;
    let after = (0..7).filter(|&name| distances[name] > 0);
    let second = after
        .min_by_key(|&name| distances[name])
        .or_else(|| before(distances[forward]))?;
    Some([forward.min(second) as u8 + 1, forward.max(second) as u8 + 1])
}
