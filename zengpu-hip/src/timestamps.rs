//! Device timestamps from timing-enabled events. Ticks are nanoseconds since the earliest event
//! of the pool, so only differences carry meaning.

use std::ptr::null_mut;

use zengpu_hal::{GpuError, Result, UsageError};

use crate::ffi::*;
use crate::{HIP_ERROR_NOT_READY, HIP_SUCCESS, HipCore, HipStream};

pub(crate) struct TimestampPool {
    events: Vec<HipEvent>,
    written: Vec<bool>,
}

// SAFETY: hipEvent_t is an opaque handle and HIP event calls are thread-safe.
unsafe impl Send for TimestampPool {}

impl TimestampPool {
    /// Needs `core`, the owning device, current on the thread.
    pub(crate) fn new(core: &HipCore, count: u32) -> Result<Self> {
        let mut pool = Self {
            events: Vec::with_capacity(count as usize),
            written: vec![false; count as usize],
        };
        for _ in 0..count {
            let mut event: HipEvent = null_mut();
            core.check(
                unsafe { hipEventCreateWithFlags(&mut event, 0) },
                "hipEventCreateWithFlags",
            )?;
            pool.events.push(event);
        }
        Ok(pool)
    }

    pub(crate) fn record(&mut self, core: &HipCore, stream: HipStream, index: u32) -> Result<()> {
        let event = *self.events.get(index as usize).ok_or_else(|| {
            GpuError::InvalidUsage(UsageError::BindingMismatch(format!(
                "hip: timestamp index {index} outside a pool of {}",
                self.events.len()
            )))
        })?;
        unsafe { core.check(hipEventRecord(event, stream), "hipEventRecord")? };
        self.written[index as usize] = true;
        Ok(())
    }

    /// `None` while any event is unwritten or still pending. Never waits.
    pub(crate) fn read(&self, core: &HipCore) -> Result<Option<Vec<u64>>> {
        if self.written.iter().any(|&w| !w) {
            return Ok(None);
        }
        for &event in &self.events {
            match unsafe { hipEventQuery(event) } {
                HIP_SUCCESS => {}
                HIP_ERROR_NOT_READY => return Ok(None),
                code => {
                    core.check(code, "hipEventQuery")?;
                    return Ok(None);
                }
            }
        }
        let Some(&first) = self.events.first() else {
            return Ok(Some(Vec::new()));
        };
        let mut millis = Vec::with_capacity(self.events.len());
        for &event in &self.events {
            let mut ms = 0f32;
            unsafe {
                core.check(
                    hipEventElapsedTime(&mut ms, first, event),
                    "hipEventElapsedTime",
                )?
            };
            millis.push(f64::from(ms));
        }
        let earliest = millis.iter().copied().fold(0.0, f64::min);
        Ok(Some(
            millis
                .into_iter()
                .map(|ms| ((ms - earliest) * 1e6).round() as u64)
                .collect(),
        ))
    }

    /// Waits for pending writes so the events can be destroyed.
    pub(crate) fn destroy(self) {
        for (event, written) in self.events.into_iter().zip(self.written) {
            unsafe {
                if written {
                    hipEventSynchronize(event);
                }
                hipEventDestroy(event);
            }
        }
    }
}
