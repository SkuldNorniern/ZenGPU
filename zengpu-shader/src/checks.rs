//! The `index-checks` feature: kernels that say where they read or wrote past an end.

use std::iter::repeat_n;
use std::time::Duration;

use zengpu_hal::{GpuError, Point, Result, UsageError};

use crate::ZslShader;
use crate::buffer::Buffer;
use crate::device::SharedDevice;

/// Words of the report ahead of the lengths, as `zslc::ir::checks` lays it out.
const LENS: usize = 8;

/// The checked version of a kernel.
#[doc(hidden)]
pub struct Checked {
    pub shader: ZslShader,
    /// What it indexes: buffers first, as bound.
    pub places: &'static [CheckedPlace],
}

#[doc(hidden)]
pub struct CheckedPlace {
    pub name: &'static str,
    /// Elements the kernel counts for one item.
    pub words: u32,
    /// Items, unless it is a buffer.
    pub len: Option<u32>,
}

/// Where one call says what went wrong.
pub(crate) struct Report {
    kernel: &'static str,
    places: &'static [CheckedPlace],
    lens: Vec<usize>,
    buffer: Buffer<u32>,
}

impl Report {
    /// For a call of buffers with `lens` items each.
    pub fn new(
        device: &SharedDevice,
        kernel: &'static str,
        checked: &'static Checked,
        lens: Vec<usize>,
    ) -> Result<Self> {
        let words = lens.iter().zip(checked.places).map(|(&len, place)| {
            let words = len.saturating_mul(place.words as usize);
            u32::try_from(words).unwrap_or(u32::MAX)
        });
        let start: Vec<u32> = repeat_n(0, LENS).chain(words).collect();
        Ok(Self {
            kernel,
            places: checked.places,
            buffer: Buffer::from_slice(device, &start)?,
            lens,
        })
    }

    pub fn slot(&self, device: &SharedDevice) -> Result<u32> {
        self.buffer.slot(device, "report")
    }

    /// Waits for the call, `Err` when it left what it indexes.
    pub fn check(&self, device: &SharedDevice, done: Point) -> Result<()> {
        device.wait(done, Duration::MAX)?;
        let mut said = [0u32; LENS];
        self.buffer.read_into(0, &mut said)?;
        let [found, place, index, x, y, z, ..] = said;
        if found == 0 {
            return Ok(());
        }
        let place = place as usize;
        let CheckedPlace { name, words, len } = self.places[place];
        Err(GpuError::InvalidUsage(UsageError::IndexOutOfRange {
            kernel: self.kernel,
            name,
            index: index / words,
            len: len.map_or_else(|| self.lens[place], |len| len as usize),
            thread: [x, y, z],
        }))
    }
}
