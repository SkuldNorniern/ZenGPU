//! Device timestamps from timing-enabled events. Ticks are nanoseconds since the earliest event
//! of the pool, so only differences carry meaning.

use std::ptr::null_mut;

use zengpu_hal::{GpuError, Result, UsageError};

use crate::error::cu;
use crate::sys;

pub(crate) struct TimestampPool {
    events: Vec<sys::CUevent>,
    written: Vec<bool>,
}

// SAFETY: CUevent is an opaque handle and event calls are thread-safe.
unsafe impl Send for TimestampPool {}

impl TimestampPool {
    /// The owning context must be current.
    pub(crate) fn new(count: u32) -> Result<Self> {
        let mut pool = Self {
            events: Vec::with_capacity(count as usize),
            written: vec![false; count as usize],
        };
        for _ in 0..count {
            let mut event: sys::CUevent = null_mut();
            // SAFETY: context is current; writes one event handle. Flags 0 keep timing on.
            if let Err(error) = cu(unsafe { sys::cuEventCreate(&mut event, 0) }) {
                pool.destroy();
                return Err(error);
            }
            pool.events.push(event);
        }
        Ok(pool)
    }

    /// Marks slot `index` written and returns its event, for `cuEventRecord` by the caller.
    pub(crate) fn claim(&mut self, index: u32) -> Result<sys::CUevent> {
        let event = *self.events.get(index as usize).ok_or_else(|| {
            GpuError::InvalidUsage(UsageError::BindingMismatch(format!(
                "cuda: timestamp index {index} outside a pool of {}",
                self.events.len()
            )))
        })?;
        self.written[index as usize] = true;
        Ok(event)
    }

    /// `None` while any event is unwritten or still pending. Never waits. The context must be
    /// current.
    pub(crate) fn read(&self) -> Result<Option<Vec<u64>>> {
        if self.written.iter().any(|&w| !w) {
            return Ok(None);
        }
        for &event in &self.events {
            // SAFETY: event is live and owned by this pool.
            match unsafe { sys::cuEventQuery(event) } {
                0 => {}
                sys::CUDA_ERROR_NOT_READY => return Ok(None),
                code => {
                    cu(code)?;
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
            // SAFETY: both events are live and complete; writes one float.
            cu(unsafe { sys::cuEventElapsedTime(&mut ms, first, event) })?;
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

    /// Waits for pending writes so the events can be destroyed. The context must be current.
    pub(crate) fn destroy(self) {
        for (event, written) in self.events.into_iter().zip(self.written) {
            // SAFETY: each event is destroyed once, after its last record completed.
            unsafe {
                if written {
                    sys::cuEventSynchronize(event);
                }
                sys::cuEventDestroy_v2(event);
            }
        }
    }
}
